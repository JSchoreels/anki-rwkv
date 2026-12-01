"""Card-content stages of the data export, Tier B (content filters DX03, embeddings DX04): skeleton, no installs.

Tier B is LATER than the review-log export (Tier A, DX01): nothing here runs on real notes yet, and no Tier B data is
exported or published. docs/DATA_EXPORT.md ("Tier B") has the design, the threat model and the go criteria.

Stages: clean -> filters (drop, never redact, when unsure) -> embed -> reduce + quantize -> (inversion test gate).

  clean      HTML tags, media references ([sound:...], <img ...>), cloze markers and whitespace; media never leaves
  filters    each returns the reasons it would drop a note; a note with any reason is dropped
             - PiiFilter            emails, phones, URLs (any host outside a small reference allowlist), street
                                    addresses, ID numbers (SSN, IBAN, payment cards with a Luhn check, national
                                    numbers), self-identifying names ("my name is", "Name:", @handles, a named
                                    patient / relative with a condition)
             - PersonalHealthFilter FIRST-PERSON or named-person health framing only ("I was diagnosed with",
                                    "I take sertraline 50 mg", "my therapist", journal-like dated notes), NOT medical
                                    vocabulary: study cards on drugs, diseases, anatomy and sexual health pass
             - VeryPrivateFilter    first-person sexual life, personal finances, credentials (passwords, PINs, keys)
             - NsfwFilter           explicit / pornographic slang; clinical anatomy and reproductive-health words
                                    are not on the list
             - SharedDeckFilter     copyright: note GUID seen in 2+ donors' collections, or a known shared-deck
                                    marker in the note type, tags or deck name
  embed      Embedder interface; the only no-install implementation is HashingEmbedder, a TEST stand-in (bag of
             character n-grams): it is trivially invertible and never publishable
  reduce     ExportTransform: projection fitted on PUBLIC text only (PCA via numpy SVD) to 16-64 dimensions, then
             int8 (or int4) quantization
  attack     nearest_neighbour_attack + inversion_metrics: the no-install part of the inversion test gate (a retrieval
             attack over a public candidate pool; exact-match %, token F1, PII recovery). The learned inverter
             (vec2text-style) needs installs (see the install proposal in docs/DATA_EXPORT.md).

  python scripts/check_dx_content.py    (synthetic tests, incl. the medical-curriculum false-positive rate)
"""

import html
import re
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# notes and cleaning


@dataclass
class Note:
    guid: str
    fields: list
    notetype: str = ""
    tags: str = ""
    deck: str = ""


@dataclass
class Verdict:
    keep: bool
    reasons: list = field(default_factory=list)  # "filter:rule" labels only, never the matched text


_TAG = re.compile(r"<[^>]+>")
_SOUND = re.compile(r"\[sound:[^\]]*\]")
_CLOZE = re.compile(r"\{\{c\d+::(.*?)(?:::[^}]*)?\}\}", re.S)
_WS = re.compile(r"\s+")


def clean(text):
    """Visible text of one field: no media references, no HTML, no cloze syntax."""
    text = _SOUND.sub(" ", text or "")
    text = re.sub(r"<img[^>]*>", " ", text, flags=re.I)
    text = re.sub(r"<br\s*/?>|</div>|</p>|</li>", "\n", text, flags=re.I)
    text = _CLOZE.sub(r"\1", text)
    text = html.unescape(_TAG.sub(" ", text))
    return _WS.sub(" ", text).strip()


def note_text(note):
    return " \n ".join(clean(f) for f in note.fields)


# ---------------------------------------------------------------------------------------------------------------
# filters

class Filter:
    name = "filter"

    def reasons(self, note, text):
        raise NotImplementedError


def _luhn(digits):
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


REFERENCE_HOSTS = ("wikipedia.org", "wiktionary.org", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov", "who.int",
                   "jisho.org", "forvo.com", "britannica.com", "radiopaedia.org", "doi.org")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_URL = re.compile(r"\b(?:https?://|www\.)([^\s/<>\"']+)[^\s<>\"']*", re.I)
_PHONE = re.compile(r"(?<![\w.,/-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d{2,4}(?:[\s.-]\d{2,4}){2,4}(?![\w.,/-])")
_INTL_PHONE = re.compile(r"(?<!\w)\+\d{1,3}[\s.-]?\d{6,12}(?!\w)")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_NATIONAL = re.compile(r"(?<!\d)\d{2}\.\d{2}\.\d{2}-\d{3}\.\d{2}(?!\d)")  # e.g. Belgian national number
_ID_LABEL = re.compile(r"\b(passport|social security|national (id|insurance|register)|driver'?s licen[cs]e|"
                       r"tax (id|number)|student (id|number)|employee (id|number))\b[^.\n]{0,20}\d{4,}", re.I)
_STREET = re.compile(r"\b(?i:i|we) live (?:at|on)\b|\b\d{1,5}[A-Za-z]?,? (?:[A-Z][\w'-]+ ){1,4}(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|"
                     r"Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Court|Way|Place|Square)\b|\b(?:rue|avenue|chauss[ée]e|"
                     r"boulevard|straat|laan|stra(?:ss|ß)e|via|calle) [A-Za-z][\w' -]{2,40}?,? \d{1,5}\b|\b[A-Z][a-z]+"
                     r"(?:stra(?:ss|ß)e|straat|laan|weg|gasse) \d{1,5}\b")
_SELF_NAME = re.compile(r"\b(my name is|i am called|je m'appelle|ich hei(?:ss|ß)e|me llamo|mi chiamo)\s+[A-Z]",
                        re.I)
_NAME_LABEL = re.compile(r"(?m)^\s*(name|full name|nom|naam|signed|signature)\s*:\s*[A-Z][a-z]+", re.I)
_HANDLE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{3,30}\b(?!\.)")
_RELATION = (r"(?:my|our) (?:mother|mum|mom|father|dad|sister|brother|son|daughter|wife|husband|partner|"
             r"boyfriend|girlfriend|friend|grandma|grandmother|grandpa|grandfather|aunt|uncle|cousin|boss|colleague|"
             r"roommate|neighbou?r|patient)")
_NAMED_PERSON = re.compile(rf"\b(?:{_RELATION}|patient|client|resident) [A-Z][a-z]+(?: [A-Z][a-z]+)?\b")


class PiiFilter(Filter):
    name = "pii"

    def reasons(self, note, text):
        out = []
        if _EMAIL.search(text):
            out.append("pii:email")
        for m in _URL.finditer(text):
            host = m[1].lower().rstrip(".,;:)")
            if not any(host == h or host.endswith("." + h) for h in REFERENCE_HOSTS):
                out.append("pii:url")
                break
        if _SSN.search(text) or _NATIONAL.search(text) or _ID_LABEL.search(text) or _IBAN.search(text):
            out.append("pii:id-number")
        for m in _CARD.finditer(text):
            digits = re.sub(r"\D", "", m[0])
            if 13 <= len(digits) <= 19 and _luhn(digits) and len(set(digits)) > 1:
                out.append("pii:payment-card")
                break
        phone_text = _URL.sub(" ", text)
        for m in list(_PHONE.finditer(phone_text)) + list(_INTL_PHONE.finditer(phone_text)):
            digits = re.sub(r"\D", "", m[0])
            raw = m[0].strip()
            # phone shape: international (+), trunk prefix 0, area code in brackets, or the US 3-3-4 pattern;
            # space-grouped numbers such as 299 792 458 (constants, populations) are not phones
            shaped = raw.startswith(("+", "0", "(")) or re.fullmatch(r"\d{3}[.-]\d{3}[.-]\d{4}", raw)
            if 8 <= len(digits) <= 15 and shaped and not re.fullmatch(r"(19|20)\d{2}[\s.-]\d{1,2}[\s.-]\d{1,2}", raw):
                out.append("pii:phone")
                break
        if _STREET.search(text):
            out.append("pii:address")
        if _SELF_NAME.search(text) or _NAME_LABEL.search(text) or _HANDLE.search(text):
            out.append("pii:name")
        return out


# Health framing. A health term on its own is study material; private = tied to the writer or to a named person.
_HEALTH = (r"(?:diagnos\w*|disorder|disease|syndrome|depress\w*|anxiety|panic attack\w*|adhd|autis\w*|bipolar|"
           r"schizo\w*|ptsd|ocd|eating disorder|anorexi\w*|bulimi\w*|suicid\w*|self[- ]harm|cancer|tumou?r|chemo\w*|"
           r"hiv|aids|hepatitis|herpes|chlamydia|gonorrh\w*|syphilis|std|sti|pregnan\w*|miscarr\w*|abortion|"
           r"infertil\w*|diabet\w*|epilep\w*|asthma|migraine\w*|insomnia|surgery|operation|biopsy|scan|mri|"
           r"blood (?:test|work)|test results?|symptoms?|relapse\w*|rehab|addict\w*|withdrawal|overdose|therapy|"
           r"therapist|psychiatrist|psychologist|counsel+or|medication|meds|pills?|prescription|dose|dosage|"
           r"antidepressant\w*|ssri\w*|sertraline|fluoxetine|escitalopram|citalopram|paroxetine|venlafaxine|"
           r"bupropion|lithium|quetiapine|olanzapine|aripiprazole|methylphenidate|ritalin|adderall|"
           r"lisdexamfetamine|insulin|metformin|levothyroxine|prep|antiretroviral\w*|contracepti\w*|"
           r"birth control|the pill|ivf|hormones?|hrt|testosterone|estrogen|oestrogen|clinic|hospital\w*|ward|"
           r"doctor|gp|appointment|sick leave|disab\w*)")
_FIRST_PERSON_HEALTH = re.compile(
    rf"(?<![?\w])(?:i(?:'m| am| was| have been| got| have| had| take| took| am taking| started| stopped| quit| "
    rf"switched| missed| need| needed| suffer(?:ed)? from| relapsed| was told| was referred| was put on)|"
    rf"i've been|i'll start)\b[^.?!\n]{{0,60}}\b{_HEALTH}\b"
    rf"|\bmy (?:own )?{_HEALTH}\b"
    rf"|(?<![?\w])i(?:'ve| have)? (?:relapsed|self[- ]harmed|overdosed|purged|binged|fainted|threw up)\b"
    rf"|\b(?:diagnosed|prescribed)\b[^.?!\n]{{0,20}}\b(?:me|myself)\b", re.I)
# a question or a hypothetical about the reader ("what should I give", "if I have a patient") is study framing
_STUDY_FRAME = re.compile(r"(?<!\w)(?:what|which|when|how|why|should|would|could|can|do|does|if|when)\b[^.?!\n]{0,25}"
                          r"\bi\b[^.?!\n]{0,40}(?:\?|patient)", re.I)
_DOSE_FOR_ME = re.compile(r"\b(?:i|my)\b[^.?!\n]{0,40}\b\d+(?:\.\d+)? ?(?:mg|mcg|µg|ug|ml|iu|units?)\b"
                          r"|\b\d+(?:\.\d+)? ?(?:mg|mcg|µg|ug|ml|iu)\b[^.?!\n]{0,30}\b(?:for me|i take|i took)\b", re.I)
_JOURNAL = re.compile(r"(?im)^(?:\s*(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?|day \d+|today|yesterday|"
                      r"this morning|last night)\b[ :,-]+[^\n]{0,80}\b(?:i|me|my)\b)")
_JOURNAL_FEELING = re.compile(r"\b(?:i|me|my)\b[^.?!\n]{0,40}\b(?:felt|feel|feeling|cried|panicked|couldn't sleep|"
                              r"slept|mood|session|therapist|meds|pills?)\b", re.I)
_NAMED_CONDITION = re.compile(
    # names are matched case-sensitively (capitalised); the relation words and health terms are not
    rf"\b(?i:{_RELATION}|patient|client) [A-Z][a-z]+(?: [A-Z][a-z]+)?\b[^.?!\n]{{0,60}}\b(?i:{_HEALTH})\b"
    rf"|\b[A-Z][a-z]+ [A-Z][a-z]+ (?:was|has been|got|is being) (?:diagnosed|treated|admitted|hospitali[sz]ed|"
    rf"tested positive)\b")


class PersonalHealthFilter(Filter):
    name = "health"

    def reasons(self, note, text):
        out = []
        for sentence in re.split(r"(?<=[.?!\n])\s+", text):
            if _FIRST_PERSON_HEALTH.search(sentence) and not _STUDY_FRAME.search(sentence):
                out.append("health:first-person")
                break
        if _DOSE_FOR_ME.search(text) and not _STUDY_FRAME.search(text):
            out.append("health:personal-dose")
        if _JOURNAL.search(text) and _JOURNAL_FEELING.search(text):
            out.append("health:journal")
        if _NAMED_CONDITION.search(text):
            out.append("health:named-person")
        return list(dict.fromkeys(out))


_SEX_SELF = re.compile(r"\b(?:i|we)\b[^.?!\n]{0,30}\b(?:slept with|hooked up|had sex|made love|cheated|sext\w*|"
                       r"nudes?)\b|\bmy (?:sex life|kinks?|fetish\w*|one[- ]night stand|affair|ex[- ]?(?:boyfriend|"
                       r"girlfriend|partner))\b", re.I)
_MONEY_SELF = re.compile(r"\bmy (?:salary|wage|income|bank account|account number|savings|debts?|loan|mortgage|rent|"
                         r"credit score|tax return|pay ?slip|net worth|bitcoin wallet|seed phrase)\b|\b(?:i|we) "
                         r"(?:earn|owe|make|pay|paid|borrowed)\b[^.?!\n]{0,20}[$€£¥]\s?\d|\b(?:i|we) (?:earn|owe|"
                         r"make|pay|paid|borrowed)\b[^.?!\n]{0,20}\d[\d,.]* ?(?:€|eur|euros?|dollars?|usd|pounds?|gbp)",
                         re.I)
_CREDENTIAL = re.compile(r"\b(?:password|passwd|passcode|pass phrase|passphrase|pin(?: code)?|login|username|"
                         r"user name|2fa|backup codes?|recovery codes?|seed phrase|api key|secret key|access token)\b"
                         r"\s*(?:is|=|:)\s*\S+"
                         r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}|\bAKIA[0-9A-Z]{16}\b|"
                         r"\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bxox[abp]-[A-Za-z0-9-]{10,}", re.I)


class VeryPrivateFilter(Filter):
    name = "private"

    def reasons(self, note, text):
        out = []
        if _SEX_SELF.search(text):
            out.append("private:sexual-life")
        if _MONEY_SELF.search(text):
            out.append("private:finances")
        if _CREDENTIAL.search(text):
            out.append("private:credential")
        return out


# Explicit slang only. Clinical words (penis, vagina, vulva, clitoris, intercourse, ejaculation, erection, orgasm,
# coitus, STI names, breast, nipple, anus, rectum, testis, ...) are study vocabulary and are NOT listed.
_NSFW = re.compile(r"\b(?:porn\w*|nsfw|xxx|hentai|onlyfans|blow ?job|hand ?job|rim ?job|cum(?:shot|ming)?|"
                   r"jizz|creampie|gangbang|bukkake|milf|dildo|fleshlight|pussy|cunt|twat|tits|titties|boobies|"
                   r"cock(?!roach|tail|pit|atoo|ney|ade|ayne|erel|le)s?|dicks?(?=\W*(?:pic|suck|size|in))|horny|"
                   r"sexting|nudes|fuck\w*|slut\w*|whore\w*|bdsm|camgirl|escort service)\b", re.I)


class NsfwFilter(Filter):
    name = "nsfw"

    def reasons(self, note, text):
        return ["nsfw:explicit"] if _NSFW.search(text) else []


SHARED_DECK_MARKERS = re.compile(
    r"anking|ankihub|#?ak_step|zanki|lightyear|brosencephalon|pepper ?(micro|pharm)|dorian|boards ?and ?beyond|"
    r"sketchy|pathoma|first ?aid|uworld|amboss|bootcamp|kaishi|core ?[0-9]k|jlpt ?tango|refold|"
    r"spoonfed|ultimate ?geography|world ?capitals|tango ?n[1-5]|genki|wanikani|migaku|anime ?mining|"
    r"duolingo|mcat ?(milesdown|jack ?squat)|miledown|jacksparrow|ankiweb ?shared", re.I)


class SharedDeckFilter(Filter):
    """Copyright: commercial or shared-deck content. `guid_donors` maps a note GUID to the number of donors whose
    collections hold it (over ALL donors, also those who did not consent): 2+ = imported from a shared source."""
    name = "shared"

    def __init__(self, guid_donors=None, min_donors=2):
        self.guid_donors = guid_donors or {}
        self.min_donors = min_donors

    def reasons(self, note, text):
        out = []
        if self.guid_donors.get(note.guid, 0) >= self.min_donors:
            out.append("shared:guid-in-several-donors")
        if SHARED_DECK_MARKERS.search(" ".join((note.notetype, note.tags, note.deck))):
            out.append("shared:deck-marker")
        return out


def default_filters(guid_donors=None):
    return [PiiFilter(), PersonalHealthFilter(), VeryPrivateFilter(), NsfwFilter(), SharedDeckFilter(guid_donors)]


def check_note(note, filters):
    text = note_text(note)
    reasons = [r for f in filters for r in f.reasons(note, text)]
    return Verdict(keep=not reasons and bool(text), reasons=reasons or ([] if text else ["empty"]))


# ---------------------------------------------------------------------------------------------------------------
# embeddings, reduction, inversion test

class Embedder:
    """Interface for a content embedder. Real candidates (install proposal in docs/DATA_EXPORT.md): granite-embedding
    97m multilingual r2 (int8), EmbeddingGemma. `publishable` is False until the user approves the model and the
    inversion test gate passes."""
    name = "embedder"
    dim = 0
    license = ""
    publishable = False

    def embed(self, texts):
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """TEST stand-in, no install: hashed character 3-grams, L2-normalised. A bag of n-grams is close to the text
    itself (a dictionary attack inverts it), so it is never publishable."""
    name = "hashing-char3-test-only"
    license = "n/a"
    publishable = False

    def __init__(self, dim=256):
        self.dim = dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            t = f"  {t.lower()}  "
            for j in range(len(t) - 2):
                h = _fnv(t[j:j + 3])  # stable across runs (hash() is salted)
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norm, 1e-9)


def _fnv(s):
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


class ExportTransform:
    """Reduce + quantize: a projection fitted on PUBLIC text embeddings only (PCA via numpy SVD) to `dim` dimensions,
    then symmetric per-dimension quantization to `bits` (8 -> int8, 4 -> values in -7..7 stored as int8)."""

    def __init__(self, dim=32, bits=8):
        self.dim, self.bits = dim, bits
        self.mean = self.components = self.scale = None

    def fit(self, public_embeddings):
        x = np.asarray(public_embeddings, np.float64)
        self.mean = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.components = vt[:self.dim]
        z = (x - self.mean) @ self.components.T
        levels = 2 ** (self.bits - 1) - 1
        self.scale = np.maximum(np.abs(z).max(axis=0), 1e-9) / levels
        return self

    def apply(self, embeddings):
        z = (np.asarray(embeddings, np.float64) - self.mean) @ self.components.T
        levels = 2 ** (self.bits - 1) - 1
        return np.clip(np.round(z / self.scale), -levels, levels).astype(np.int8)

    def bytes_per_note(self):
        return self.dim * self.bits // 8


def nearest_neighbour_attack(exported, candidate_codes, candidate_texts):
    """Retrieval inversion with no install: for each exported vector, the public candidate whose code is nearest."""
    a = np.asarray(exported, np.float32)
    b = np.asarray(candidate_codes, np.float32)
    d = (a * a).sum(1)[:, None] - 2 * a @ b.T + (b * b).sum(1)[None, :]
    return [candidate_texts[i] for i in d.argmin(axis=1)]


def _tokens(text):
    return re.findall(r"\w+", text.lower())


def inversion_metrics(originals, reconstructions, secrets_per_note=None):
    """exact-match %, mean token F1, and (with secrets_per_note: the PII strings planted in each note) the % of
    planted secrets that appear in the reconstruction."""
    exact, f1s, hit, total = 0, [], 0, 0
    for i, (o, r) in enumerate(zip(originals, reconstructions)):
        exact += _WS.sub(" ", o.strip().lower()) == _WS.sub(" ", r.strip().lower())
        to, tr = _tokens(o), _tokens(r)
        common = sum(min(to.count(t), tr.count(t)) for t in set(to))
        f1s.append(0.0 if not common else 2 * common / (len(to) + len(tr)))
        for s in (secrets_per_note or [[]] * len(originals))[i]:
            total += 1
            hit += s.lower() in r.lower()
    n = max(len(originals), 1)
    return {"exact_match_pct": 100.0 * exact / n, "token_f1": float(np.mean(f1s)) if f1s else 0.0,
            "pii_recovery_pct": 100.0 * hit / total if total else None}

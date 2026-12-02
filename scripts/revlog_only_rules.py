"""The revlog-only donation rules (docs/REVLOG_ONLY_EXPORT.md, version revlog-only-v1) as code.

Shared by scripts/conform_revlog_only.py (builds a conformed copy) and scripts/check_revlog_only.py (checks any
package against the rules). No dependency outside the standard library: Anki's protobuf configs are read and written
with the small wire-format codec below, driven by per-message field tables copied from the fork's .proto files
(`proto/anki/notetypes.proto`, `decks.proto`, `deck_config.proto`). A field number not in a table is dropped by
`clean_message` and reported by `message_violations`.
"""

import json
import re
import struct
from hashlib import sha1

RULES_VERSION = "revlog-only-v1"
KNOWN_RULES = (RULES_VERSION,)
RULES_KEY = "donationCampaignRules"
COLLECTION_ID_KEY = "donationCampaignCollectionId"
UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Rust's field_checksum(""): first 4 bytes of sha1("") as a big-endian u32
EMPTY_CSUM = int.from_bytes(sha1(b"").digest()[:4], "big")
assert EMPTY_CSUM == 3661210606

# ---------------------------------------------------------------- protobuf wire format

VARINT, FIXED64, LEN, FIXED32 = 0, 1, 2, 5


def _read_varint(buf, pos):
    result = shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")


def _varint(value):
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def parse_message(buf):
    """[(field number, wire type, value)]: value is an int for varints, bytes otherwise. Raises ValueError on
    malformed input (groups, wire types 3/4, truncation)."""
    buf = bytes(buf)
    out, pos = [], 0
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        num, wire = key >> 3, key & 7
        if num == 0:
            raise ValueError("field number 0")
        if wire == VARINT:
            value, pos = _read_varint(buf, pos)
        elif wire == FIXED64:
            value, pos = buf[pos:pos + 8], pos + 8
        elif wire == FIXED32:
            value, pos = buf[pos:pos + 4], pos + 4
        elif wire == LEN:
            n, pos = _read_varint(buf, pos)
            value, pos = buf[pos:pos + n], pos + n
        else:
            raise ValueError(f"unsupported wire type {wire}")
        if pos > len(buf):
            raise ValueError("truncated field")
        out.append((num, wire, value))
    return out


def encode_message(fields):
    out = bytearray()
    for num, wire, value in fields:
        out += _varint((num << 3) | wire)
        if wire == VARINT:
            out += _varint(value)
        elif wire == LEN:
            out += _varint(len(value)) + value
        else:
            out += value
    return bytes(out)


def _packed_varints_ok(value):
    try:
        pos = 0
        while pos < len(value):
            _, pos = _read_varint(value, pos)
        return True
    except ValueError:
        return False


# field kinds: "v" varint, "f" float/fixed32, "pf" repeated float (packed or not), "pv" repeated varint,
# ("m", spec) sub-message, "font" short font-name string, "date" YYYY-MM-DD string,
# "deck_other" / "preset_other" JSON blobs reduced to their whitelist. Fields not listed are dropped.
def _wire_ok(kind, wire, value):
    if kind == "v":
        return wire == VARINT
    if kind == "f":
        return wire == FIXED32
    if kind == "pf":
        return wire == FIXED32 or (wire == LEN and len(value) % 4 == 0)
    if kind == "pv":
        return wire == VARINT or (wire == LEN and _packed_varints_ok(value))
    return wire == LEN


CARD_REQUIREMENT = {1: "v", 2: "v", 3: "pv"}
NOTETYPE_CONFIG = {1: "v", 2: "v", 4: "v", 7: "v", 8: ("m", CARD_REQUIREMENT), 9: "v", 10: "v"}
FIELD_CONFIG = {1: "v", 2: "v", 3: "font", 4: "v", 6: "v", 7: "v", 8: "v", 9: "v", 10: "v", 11: "v"}
TEMPLATE_CONFIG = {}  # reset to an empty config
DECK_COMMON = {1: "v", 2: "v", 3: "v", 4: "v", 5: "v", 6: "v", 7: "v", 255: "deck_other"}
DAY_LIMIT = {1: "v", 2: "v"}
DECK_NORMAL = {1: "v", 2: "v", 3: "v", 5: "v", 6: "v", 7: "v", 8: ("m", DAY_LIMIT), 9: ("m", DAY_LIMIT), 10: "f"}
SEARCH_TERM = {2: "v", 3: "v"}
DECK_FILTERED = {1: "v", 2: ("m", SEARCH_TERM), 3: "pf", 4: "v", 5: "v", 6: "v", 7: "v"}
DECK_KIND = {1: ("m", DECK_NORMAL), 2: ("m", DECK_FILTERED)}
_DC_FLOAT_LISTS = (1, 2, 3, 4, 5, 6, 52, 56, 57, 58, 61, 62, 64, 65)
_DC_FLOATS = (11, 12, 13, 14, 15, 37, 40, 41, 42, 47, 48, 49, 50, 59, 60)
_DC_VARINTS = (9, 10, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 43,
               44, 51, 53, 54, 55, 63, 66, 67, 68, 69, 70, 71, 72, 73, 74, 78, 79, 82, 83, 84, 85, 86, 87, 88, 90)
# 45 param_search and 89 new_card_gather_field (field name) are not listed: dropped = emptied
DECK_CONFIG = {**{n: "pf" for n in _DC_FLOAT_LISTS}, **{n: "f" for n in _DC_FLOATS},
               **{n: "v" for n in _DC_VARINTS}, 46: "date", 255: "preset_other"}

PRESET_OTHER_BOOLS = ("fsrs7IncludeSameDayOptimize", "fsrs7IncludeSameDayEvaluate", "fsrs7EnableSchedulingPenalties")
PRESET_OTHER_OPTIONS = ("intraday_learning_mix", "intraday_learning_before_reviews")
DECK_OTHER_FLAG = "jschoreels.rwkv.respect_subdeck_minimums"
FONT_MAX = 128


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def preset_other(obj):
    """The kept part of a preset's `other` JSON object (dict in, dict out)."""
    if not isinstance(obj, dict):
        return {}
    kept = {k: obj[k] for k in PRESET_OTHER_BOOLS if isinstance(obj.get(k), bool)}
    opts = obj.get("jschoreels.deckoptions")
    if isinstance(opts, dict):
        o = {k: opts[k] for k in PRESET_OTHER_OPTIONS if k in opts and (_is_num(opts[k]) or isinstance(opts[k], bool))}
        if o:
            kept["jschoreels.deckoptions"] = o
    return kept


def deck_other(obj):
    return {DECK_OTHER_FLAG: True} if isinstance(obj, dict) and obj.get(DECK_OTHER_FLAG) is True else {}


def _json_blob(value, reducer):
    try:
        obj = json.loads(bytes(value).decode("utf-8")) if value else {}
    except (ValueError, UnicodeDecodeError):
        obj = {}
    kept = reducer(obj)
    return json.dumps(kept, separators=(",", ":")).encode() if kept else b""


def clean_message(spec, blob):
    """Re-encode `blob` keeping only what `spec` allows (fields in wire order). Malformed input -> empty message."""
    try:
        fields = parse_message(blob)
    except ValueError:
        return b""
    out = []
    for num, wire, value in fields:
        kind = spec.get(num)
        if kind is None or not _wire_ok(kind, wire, value):
            continue
        if isinstance(kind, tuple):
            value = clean_message(kind[1], value)
        elif kind == "font":
            try:
                text = value.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(text) > FONT_MAX or not text:
                continue
        elif kind == "date":
            try:
                if not DATE.fullmatch(value.decode("ascii")):
                    continue
            except UnicodeDecodeError:
                continue
        elif kind in ("deck_other", "preset_other"):
            value = _json_blob(value, deck_other if kind == "deck_other" else preset_other)
            if not value:
                continue
        out.append((num, wire, value))
    return encode_message(out)


def message_violations(spec, blob, where):
    """Rule violations of an existing protobuf blob (list of short strings, empty = conformant)."""
    try:
        fields = parse_message(blob)
    except ValueError as e:
        return [f"{where}: undecodable ({e})"]
    bad = []
    for num, wire, value in fields:
        kind = spec.get(num)
        if kind is None:
            bad.append(f"{where}: field {num} not allowed")
            continue
        if not _wire_ok(kind, wire, value):
            bad.append(f"{where}: field {num} has wire type {wire}")
            continue
        if isinstance(kind, tuple):
            bad += message_violations(kind[1], value, f"{where}.{num}")
        elif kind == "font":
            try:
                ok = 0 < len(value.decode("utf-8")) <= FONT_MAX
            except UnicodeDecodeError:
                ok = False
            if not ok:
                bad.append(f"{where}: font name field {num} invalid")
        elif kind == "date":
            if not DATE.fullmatch(value.decode("ascii", "replace")):
                bad.append(f"{where}: date field {num} is not YYYY-MM-DD")
        elif kind in ("deck_other", "preset_other"):
            reducer = deck_other if kind == "deck_other" else preset_other
            try:
                obj = json.loads(value.decode("utf-8")) if value else {}
            except (ValueError, UnicodeDecodeError):
                obj = None
            if obj is None or reducer(obj) != obj:
                bad.append(f"{where}: other field holds data outside the whitelist")
    return bad


# ---------------------------------------------------------------- card data, config, names

CARD_DATA_INT = ("pos", "lrt", "review_step_secs", "rwkv_reset_after")
CARD_DATA_NUM = ("s", "d", "dr", "decay", "s_int", "s_fast")


def _card_value_ok(key, value):
    if key in CARD_DATA_INT:
        return isinstance(value, int) and not isinstance(value, bool)
    return key in CARD_DATA_NUM and _is_num(value)


def clean_card_data(data):
    """Kept card data keys, values as stored (re-encoded compactly; {} for invalid data)."""
    try:
        obj = json.loads(data) if data else None
    except (ValueError, TypeError):
        obj = None
    if not isinstance(obj, dict):
        return "{}"
    return json.dumps({k: v for k, v in obj.items() if _card_value_ok(k, v)}, separators=(",", ":"))


def card_data_ok(data):
    if data in ("", "{}"):
        return True
    try:
        obj = json.loads(data)
    except (ValueError, TypeError):
        return False
    return isinstance(obj, dict) and all(_card_value_ok(k, v) for k, v in obj.items())


def _int_or_null(v):
    return v is None or (isinstance(v, int) and not isinstance(v, bool))


CONFIG_TYPES = {
    "creationOffset": _int_or_null, "localOffset": _int_or_null,
    "rollover": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "schedVer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "sched2021": lambda v: isinstance(v, bool),
    "collapseTime": _is_num,
    "newSpread": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "dayLearnFirst": lambda v: isinstance(v, bool),
    "lastUnburied": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "applyAllParentLimits": lambda v: isinstance(v, bool),
    "newCardsIgnoreReviewLimit": lambda v: isinstance(v, bool),
    "fsrs": lambda v: isinstance(v, bool),
    "fsrsShortTermWithStepsEnabled": lambda v: isinstance(v, bool),
    "fsrsLearningQueuesDisabled": lambda v: isinstance(v, bool),
    "fsrsLegacyEvaluate": lambda v: isinstance(v, bool),
    "loadBalancerEnabled": lambda v: isinstance(v, bool),
    COLLECTION_ID_KEY: lambda v: isinstance(v, str) and bool(UUID4.fullmatch(v)),
    RULES_KEY: lambda v: v in KNOWN_RULES,
}


def clean_config(items):
    """{key: value} of the kept collection settings (rules key and collection id are set by the caller)."""
    return {k: v for k, v in items.items() if k in CONFIG_TYPES and k not in (RULES_KEY,) and CONFIG_TYPES[k](v)}


def config_violations(items):
    bad = [f"config key {k!r} not allowed" for k in items if k not in CONFIG_TYPES]
    bad += [f"config key {k!r} has a disallowed value" for k, v in items.items()
            if k in CONFIG_TYPES and not CONFIG_TYPES[k](v)]
    if items.get(RULES_KEY) not in KNOWN_RULES:
        bad.append(f"config key {RULES_KEY} missing or unknown")
    return bad


def deck_display_names(decks, sep):
    """{deck id: anonymized name} for {deck id: real name} (levels joined with sep). A level without a deck of its own
    is named after the smallest id of the decks below it, so every deck under the same missing level gets the same
    prefix and the tree (parent = name minus its last level) survives."""
    by_name = {name: did for did, name in decks.items()}
    missing = {}
    for did, name in decks.items():
        comps = name.split(sep)
        for level in range(len(comps) - 1):
            prefix = sep.join(comps[:level + 1])
            if prefix not in by_name:
                missing[prefix] = min(did, missing.get(prefix, did))
    out = {}
    for did, name in decks.items():
        parts, prefix = [], None
        for level, comp in enumerate(name.split(sep)):
            prefix = comp if prefix is None else prefix + sep + comp
            pid = by_name.get(prefix)
            parts.append(f"Deck {pid}" if pid is not None else f"Deck {missing.get(prefix, did)}-{level}")
        parts[-1] = f"Deck {did}"  # the deck's own level (also when a duplicate name maps elsewhere)
        out[did] = sep.join(parts)
    return out


DECK_LEVEL = re.compile(r"Deck -?\d+(-\d+)?")


def deck_name_ok(did, name, sep):
    parts = name.split(sep)
    return parts[-1] == f"Deck {did}" and all(DECK_LEVEL.fullmatch(p) for p in parts)


# ---------------------------------------------------------------- schema 11 JSON (col.models / decks / dconf)

NT_KEYS = {"id", "name", "type", "mod", "usn", "sortf", "did", "tmpls", "flds", "css", "latexPre", "latexPost",
           "latexsvg", "req", "originalStockKind", "originalId"}
FIELD_KEYS = {"name", "ord", "sticky", "rtl", "font", "size", "description", "plainText", "collapsed",
              "excludeFromSearch", "id", "tag", "preventDeletion"}
TEMPLATE_KEYS = {"name", "ord", "qfmt", "afmt", "bqfmt", "bafmt", "did", "bfont", "bsize"}
DECK_KEYS = {"id", "mod", "name", "usn", "lrnToday", "revToday", "newToday", "timeToday", "collapsed",
             "browserCollapsed", "desc", "md", "dyn", "conf", "extendNew", "extendRev", "reviewLimit", "newLimit",
             "reviewLimitToday", "newLimitToday", "desiredRetention", "resched", "terms", "separate", "delays",
             "previewDelay", "previewAgainSecs", "previewHardSecs", "previewGoodSecs", DECK_OTHER_FLAG}
DCONF_KEYS = {"id", "newSortOrder", "replayq", "newPerDayMinimum", "usn", "autoplay", "dyn", "maxTaken",
              "reviewOrder", "buryInterdayLearning", "newMix", "mod", "timer", "name", "interdayLearningMix",
              "newGatherPriority", "fsrsWeights", "fsrsParams5", "fsrsParams6", "fsrsParams7",
              "fsrsMinimumIntervalSecs", "fsrsDynamicDesiredRetentionEnabled", "fsrsDynamicDesiredRetentionParams",
              "fsrsDynamicDesiredRetentionWeights", "fsrsDynamicDesiredRetentionAvgDrs",
              "fsrsDynamicDesiredRetentionFsrsEqWeights", "fsrsDynamicDesiredRetentionFsrsEqDrs",
              "fsrsDynamicDesiredRetentionMin", "fsrsDynamicDesiredRetentionMax", "fsrsVersion", "desiredRetention",
              "stopTimerOnAnswer", "secondsToShowQuestion", "secondsToShowAnswer", "questionAction", "answerAction",
              "waitForAudio", "sm2Retention", "weightSearch", "ignoreRevlogsBeforeDate", "rwkvReviewEnabled", "rwkvReviewBatchSize",
              "rwkvReviewRefreshInterval", "rwkvReviewRefreshOnExit", "rwkvReviewAllowSameDayReview",
              "sameDayReviewsIgnoreReviewLimit", "rwkvReviewInstantOrderEnabled", "rwkvReviewDynamicPresetReplay",
              "rwkvReviewCandidateRefreshEnabled", "rwkvReviewEnforceGradeOrder", "rwkvReviewMinimumReviewsPerDay",
              "rwkvReviewNewCardsIgnoreMinimumReviews", "rwkvReviewPresetTagStateEnabled",
              "rwkvReviewJapaneseFeatureStateEnabled", "rwkvReviewSelfCorrectionEnabled", "easyDaysPercentages",
              "historicalRetention", "new", "rev", "lapse", *PRESET_OTHER_BOOLS, "jschoreels.deckoptions"}
DCONF_SUB = {"new": {"order", "delays", "bury", "perDay", "initialFactor", "ints"},
             "rev": {"maxIvl", "hardFactor", "ease4", "ivlFct", "perDay", "bury"},
             "lapse": {"leechFails", "mult", "leechAction", "leechOnlyIfYoung", "delays", "minInt"}}


NUMERIC_STRING = re.compile(r"-?\d{1,19}")


def _no_strings(value):
    """Value with its text removed: an integer written as a string (old Anki versions wrote some ids, preset ids and
    times that way, and Anki still reads them) becomes that integer, any other string becomes "" (Anki's serde needs
    the key's type), strings inside lists are dropped; numbers, booleans and null are kept."""
    if isinstance(value, str):
        return int(value) if NUMERIC_STRING.fullmatch(value) else ""
    if isinstance(value, list):
        return [_no_strings(v) for v in value if not isinstance(v, str)]
    if isinstance(value, dict):
        return {k: _no_strings(v) for k, v in value.items()}
    return value


def _has_strings(value):
    """Whether the value holds any non-empty string."""
    if isinstance(value, str):
        return value != ""
    if isinstance(value, list):
        return any(_has_strings(v) for v in value)
    if isinstance(value, dict):
        return any(_has_strings(v) for v in value.values())
    return False


REQ_KINDS = ("any", "all", "none")


def _clean_req(req):
    """Schema 11 card requirements [[card ord, "any"|"all"|"none", [field ords]], ...]."""
    out = []
    for r in req if isinstance(req, list) else []:
        if (isinstance(r, list) and len(r) == 3 and isinstance(r[0], int) and r[1] in REQ_KINDS
                and isinstance(r[2], list) and all(isinstance(x, int) for x in r[2])):
            out.append(r)
    return out


def clean_notetype_json(nt):
    out = {k: _no_strings(v) for k, v in nt.items() if k in NT_KEYS and k not in ("name", "flds", "tmpls", "req")}
    out.update(name=f"Notetype {out.get('id')}", css="", latexPre="", latexPost="")
    if "req" in nt:
        out["req"] = _clean_req(nt["req"])
    flds = []
    for i, f in enumerate(nt.get("flds") or []):
        g = {k: _no_strings(v) for k, v in f.items() if k in FIELD_KEYS and k not in ("name", "font", "description")}
        ord_ = f.get("ord") if isinstance(f.get("ord"), int) else i
        g.update(name=f"Field {ord_ + 1}", description="")
        font = f.get("font")
        g["font"] = font if isinstance(font, str) and 0 < len(font) <= FONT_MAX else ""
        flds.append(g)
    tmpls = []
    for i, t in enumerate(nt.get("tmpls") or []):
        ord_ = t.get("ord") if isinstance(t.get("ord"), int) else i
        tmpls.append({"name": f"Card {ord_ + 1}", "ord": t.get("ord"), "qfmt": "", "afmt": "", "bqfmt": "",
                      "bafmt": "", "did": None, "bfont": "", "bsize": 0})
    out["flds"], out["tmpls"] = flds, tmpls
    return out


def notetype_json_violations(nt):
    bad = [f"notetype key {k!r} not allowed" for k in nt if k not in NT_KEYS]
    if nt.get("name") != f"Notetype {nt.get('id')}":
        bad.append("notetype name not anonymized")
    for k in ("css", "latexPre", "latexPost"):
        if nt.get(k):
            bad.append(f"notetype {k} not empty")
    for k, v in nt.items():
        if k not in ("name", "css", "latexPre", "latexPost", "flds", "tmpls", "req") and _has_strings(v):
            bad.append(f"notetype {k} holds text")
    if "req" in nt and _clean_req(nt["req"]) != nt["req"]:
        bad.append("notetype req holds text")
    for i, f in enumerate(nt.get("flds") or []):
        bad += [f"field key {k!r} not allowed" for k in f if k not in FIELD_KEYS]
        if f.get("name") != f"Field {(f.get('ord') if isinstance(f.get('ord'), int) else i) + 1}":
            bad.append("field name not anonymized")
        if f.get("description"):
            bad.append("field description not empty")
        if any(_has_strings(v) for k, v in f.items() if k not in ("name", "font", "description")):
            bad.append("field holds text")
    for i, t in enumerate(nt.get("tmpls") or []):
        bad += [f"template key {k!r} not allowed" for k in t if k not in TEMPLATE_KEYS]
        if t.get("name") != f"Card {(t.get('ord') if isinstance(t.get('ord'), int) else i) + 1}":
            bad.append("template name not anonymized")
        if any(t.get(k) for k in ("qfmt", "afmt", "bqfmt", "bafmt", "bfont")):
            bad.append("template text not empty")
    return bad


def clean_deck_json(deck, name):
    out = {}
    for k, v in deck.items():
        if k not in DECK_KEYS or k == "name":
            continue
        if k == "desc":
            v = ""
        elif k == "terms":
            v = [["", *(_no_strings(t[1:]) if isinstance(t, list) else [])] for t in (v or [])]
        elif k == DECK_OTHER_FLAG:
            if v is not True:
                continue
        else:
            v = _no_strings(v)
        out[k] = v
    out["name"] = name
    return out


def deck_json_violations(deck):
    bad = [f"deck key {k!r} not allowed" for k in deck if k not in DECK_KEYS]
    if not deck_name_ok(deck.get("id"), deck.get("name", ""), "::"):
        bad.append("deck name not anonymized")
    if deck.get("desc"):
        bad.append("deck description not empty")
    for t in deck.get("terms") or []:
        if not isinstance(t, list) or (t and t[0] != "") or _has_strings(t[1:]):
            bad.append("filtered deck search not empty")
    for k, v in deck.items():
        if k not in ("name", "desc", "terms") and _has_strings(v):
            bad.append(f"deck {k} holds text")
    return bad


def clean_dconf_json(conf):
    out = {}
    for k, v in conf.items():
        if k not in DCONF_KEYS or k == "name":
            continue
        if k in DCONF_SUB:
            v = {sk: _no_strings(sv) for sk, sv in v.items() if sk in DCONF_SUB[k]} if isinstance(v, dict) else {}
        elif k == "ignoreRevlogsBeforeDate":
            v = v if isinstance(v, str) and DATE.fullmatch(v) else ""
        elif k in PRESET_OTHER_BOOLS:
            if not isinstance(v, bool):
                continue
        elif k == "jschoreels.deckoptions":
            v = preset_other({k: v}).get(k)
            if not v:
                continue
        else:
            v = _no_strings(v)
        out[k] = v
    out["name"] = f"Preset {out.get('id')}"
    return out


def dconf_json_violations(conf):
    bad = [f"preset key {k!r} not allowed" for k in conf if k not in DCONF_KEYS]
    if conf.get("name") != f"Preset {conf.get('id')}":
        bad.append("preset name not anonymized")
    for k, v in conf.items():
        if k in DCONF_SUB and isinstance(v, dict):
            bad += [f"preset {k}.{sk} not allowed" for sk in v if sk not in DCONF_SUB[k]]
        if k == "ignoreRevlogsBeforeDate":
            if v not in ("", None) and not (isinstance(v, str) and DATE.fullmatch(v)):
                bad.append("preset ignoreRevlogsBeforeDate is not a date")
        elif k == "jschoreels.deckoptions":
            if preset_other({k: v}).get(k) != v:
                bad.append("preset jschoreels.deckoptions outside the whitelist")
        elif k != "name" and _has_strings(v):
            bad.append(f"preset {k} holds text")
    return bad


# ---------------------------------------------------------------- partner tables

FUSHI_META_KEYS = {"format", "version", "donor_id", "exported_at", "app_version", "scheduler", "utc_offset_min",
                   "rollover_hour"}
FUSHI_META_VALUE = re.compile(r"[A-Za-z0-9._:+-]{0,64}")
FUSHI_ORIGINS = ("anki", "fushi")

# ---------------------------------------------------------------- canonical Anki DDL (schema 11 and 18)

DDL_COMMON = {
    "notes": "CREATE TABLE notes (id integer PRIMARY KEY, guid text NOT NULL, mid integer NOT NULL, mod integer "
             "NOT NULL, usn integer NOT NULL, tags text NOT NULL, flds text NOT NULL, sfld integer NOT NULL, csum "
             "integer NOT NULL, flags integer NOT NULL, data text NOT NULL)",
    "cards": "CREATE TABLE cards (id integer PRIMARY KEY, nid integer NOT NULL, did integer NOT NULL, ord integer "
             "NOT NULL, mod integer NOT NULL, usn integer NOT NULL, type integer NOT NULL, queue integer NOT NULL, "
             "due integer NOT NULL, ivl integer NOT NULL, factor integer NOT NULL, reps integer NOT NULL, lapses "
             "integer NOT NULL, left integer NOT NULL, odue integer NOT NULL, odid integer NOT NULL, flags integer "
             "NOT NULL, data text NOT NULL)",
    "revlog": "CREATE TABLE revlog (id integer PRIMARY KEY, cid integer NOT NULL, usn integer NOT NULL, ease "
              "integer NOT NULL, ivl integer NOT NULL, lastIvl integer NOT NULL, factor integer NOT NULL, time "
              "integer NOT NULL, type integer NOT NULL)",
    "col": "CREATE TABLE col (id integer PRIMARY KEY, crt integer NOT NULL, mod integer NOT NULL, scm integer NOT "
           "NULL, ver integer NOT NULL, dty integer NOT NULL, usn integer NOT NULL, ls integer NOT NULL, conf text "
           "NOT NULL, models text NOT NULL, decks text NOT NULL, dconf text NOT NULL, tags text NOT NULL)",
}
DDL_V11 = {**DDL_COMMON,
           "graves": "CREATE TABLE graves (usn integer NOT NULL, oid integer NOT NULL, type integer NOT NULL)"}
DDL_V18 = {**DDL_COMMON,
           "deck_config": "CREATE TABLE deck_config (id integer PRIMARY KEY NOT NULL, name text NOT NULL COLLATE "
                          "unicase, mtime_secs integer NOT NULL, usn integer NOT NULL, config blob NOT NULL)",
           "config": "CREATE TABLE config (KEY text NOT NULL PRIMARY KEY, usn integer NOT NULL, mtime_secs integer "
                     "NOT NULL, val blob NOT NULL) without rowid",
           "fields": "CREATE TABLE fields (ntid integer NOT NULL, ord integer NOT NULL, name text NOT NULL COLLATE "
                     "unicase, config blob NOT NULL, PRIMARY KEY (ntid, ord)) without rowid",
           "templates": "CREATE TABLE templates (ntid integer NOT NULL, ord integer NOT NULL, name text NOT NULL "
                        "COLLATE unicase, mtime_secs integer NOT NULL, usn integer NOT NULL, config blob NOT NULL, "
                        "PRIMARY KEY (ntid, ord)) without rowid",
           "notetypes": "CREATE TABLE notetypes (id integer NOT NULL PRIMARY KEY, name text NOT NULL COLLATE unicase, "
                        "mtime_secs integer NOT NULL, usn integer NOT NULL, config blob NOT NULL)",
           "decks": "CREATE TABLE decks (id integer PRIMARY KEY NOT NULL, name text NOT NULL COLLATE unicase, "
                    "mtime_secs integer NOT NULL, usn integer NOT NULL, common blob NOT NULL, kind blob NOT NULL)",
           "tags": "CREATE TABLE tags (tag text NOT NULL PRIMARY KEY COLLATE unicase, usn integer NOT NULL, "
                   "collapsed boolean NOT NULL, config blob NULL) without rowid",
           "graves": "CREATE TABLE graves (oid integer NOT NULL, type integer NOT NULL, usn integer NOT NULL, "
                     "PRIMARY KEY (oid, type)) WITHOUT ROWID"}
INDEXES_COMMON = [
    "CREATE INDEX ix_notes_usn ON notes (usn)", "CREATE INDEX ix_cards_usn ON cards (usn)",
    "CREATE INDEX ix_revlog_usn ON revlog (usn)", "CREATE INDEX ix_cards_nid ON cards (nid)",
    "CREATE INDEX ix_cards_sched ON cards (did, queue, due)", "CREATE INDEX ix_revlog_cid ON revlog (cid)",
    "CREATE INDEX ix_notes_csum ON notes (csum)"]
INDEXES_V18 = INDEXES_COMMON + [
    "CREATE UNIQUE INDEX idx_fields_name_ntid ON fields (name, ntid)",
    "CREATE UNIQUE INDEX idx_templates_name_ntid ON templates (name, ntid)",
    "CREATE INDEX idx_templates_usn ON templates (usn)", "CREATE UNIQUE INDEX idx_notetypes_name ON notetypes (name)",
    "CREATE INDEX idx_notetypes_usn ON notetypes (usn)", "CREATE UNIQUE INDEX idx_decks_name ON decks (name)",
    "CREATE INDEX idx_notes_mid ON notes (mid)", "CREATE INDEX idx_cards_odid ON cards (odid) WHERE odid != 0",
    "CREATE INDEX idx_graves_pending ON graves (usn)"]
FUSHI_DDL = {"fushi_revlog_origin": "CREATE TABLE fushi_revlog_origin (id INTEGER PRIMARY KEY, origin TEXT NOT NULL)",
             "fushi_donation_meta": "CREATE TABLE fushi_donation_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"}
ALLOWED_TABLES_V11 = set(DDL_V11) | set(FUSHI_DDL) | {"sqlite_stat1", "sqlite_stat4", "sqlite_sequence"}
ALLOWED_TABLES_V18 = set(DDL_V18) | set(FUSHI_DDL) | {"sqlite_stat1", "sqlite_stat4", "sqlite_sequence"}


def sqlite_uri(path, readonly=True):
    """SQLite URI for a path (percent-encoded: donor file names can hold '#', '?' or '%'); read-only + immutable by
    default, so no journal or lock file is ever created next to an input."""
    from pathlib import Path
    from urllib.parse import quote
    p = quote(Path(path).resolve().as_posix(), safe="/:")
    return f"file:/{p}?mode=ro&immutable=1" if readonly else f"file:/{p}"


def unicase(a, b):
    a, b = a.casefold(), b.casefold()
    return (a > b) - (a < b)


def is_v18(con, schema="main"):
    return con.execute(f"select count(*) from {schema}.sqlite_master where type='table' and name='notetypes'"
                       ).fetchone()[0] > 0


# ---------------------------------------------------------------- package members

MEDIA_EMPTY_V3 = b""  # MediaEntries with no entry encodes to zero bytes
META_V3 = encode_message([(1, VARINT, 3)])
COLLECTION_MEMBERS = ("collection.anki21b", "collection.anki21", "collection.anki2")


def float32(b):
    return struct.unpack("<f", b)[0]

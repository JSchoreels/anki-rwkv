"""Public-dataset consent rules (D-1202-02), shared by scripts/dx_export.py and scripts/publish_donations_page.py.

Light on purpose (standard library only): the campaign page imports it without numpy or pandas. Rules and threat
model: docs/DATA_EXPORT.md, section 5 step 1 and section 7. In short: consent binds one exact campaign file, its
canonical Worker name anki-<donor ID>-<UTC time>.<ext>; a file is releasable when every consents row for that name is
a yes with a text version in RELEASABLE_TEXT_VERSIONS, the row's collection ID is the name's donor ID, and the local
withdrawal ledger withdraws neither the donor ID nor the hash of ANY file of that donor ID. Only campaign files are
eligible.

Filter before merge (issue #9): files that are not releasable are dropped before a donor's files are merged (the
release build stages only releasable files), so an early upload without consent never keeps a later upload with a yes
out of the dataset. Each upload is a full snapshot of the review history, so a later yes covers the reviews that an
earlier upload also held. For the same reason a file hash withdrawal withdraws the whole donor ID
(withdrawn_donors): the donor's other uploads hold the withdrawn file's reviews too.

Malformed consents or ledger files stop the caller with SystemExit (fail closed: a dropped `no` row would publish a
withdrawn file); the page catches it and keeps its last published figures.
"""

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revlog_only_rules import RULES_VERSION  # noqa: E402  (the conformer's current rules, for conform records)

LOCAL_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "anki-rwkv-donations"
DEFAULT_LEDGER = LOCAL_DIR / "consent-ledger.json"
DEFAULT_CONSENTS = LOCAL_DIR / "consents.json"  # wrangler d1 execute --json output (donation-worker/README.md)
DEFAULT_CONFORM_STATE = LOCAL_DIR / "revlog-only-state"  # scripts/conform_revlog_only.py's state dir
LEDGER_SCHEMA = "anki-rwkv-consent-ledger/2"
LEDGER_KEYS = {"entry_id", "withdrawn_utc", "donor_uuids", "file_sha256", "evidence"}
CONSENT_COLUMNS = ("collection_id", "public_sharing", "recorded_at", "text_version", "destination")
# The consent texts whose yes allows publishing the review logs (Tier A): dx-consent-v1 (the fork's checkbox),
# dx-consent-v2 (FSRS Helper's MIT notice) and dx-consent-v4 (the per-upload opt-in both clients show: the choice
# applies to that upload only, withdrawal is by DM). dx-consent-v3 is NOT releasable: its wording promised that
# unticking the box withdraws earlier uploads, which the per-file rule no longer honours (an unticked box covers only
# its own upload), so a v3 yes is not counted (fail closed; v3 never shipped in a release). A version without
# published wording never counts. Card content (Tier B) needs its own opt-in later; no text covers it today.
RELEASABLE_TEXT_VERSIONS = ("dx-consent-v1", "dx-consent-v2", "dx-consent-v4")
ELIGIBLE_SOURCES = ("campaign",)  # Fushi waits for a decision; research shares are never eligible
NEVER_SOURCES = ("LMSherlock", "Expertium")

# The exact name the donation Worker gives a campaign upload: anki-<donor ID>-<UTC time>.<format>. Anything else
# (a Dropbox autorename such as "... (1).colpkg", a file inside a zip, a hand-named file) has no canonical name, so
# no per-file consent is ever found for it (fail closed).
CAMPAIGN_UPLOAD = re.compile(r"anki-((?i:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}))"
                             r"(-[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}-[0-9]{2}-[0-9]{2}\.[0-9]{3}Z\.[A-Za-z0-9]+)")


def campaign_upload(name):
    """The canonical Worker name of a campaign upload (anki-<donor ID lowercased>-<UTC time>.<ext>, the rest as is),
    from its file name or its Dropbox path (the basename must match whole), else None."""
    match = CAMPAIGN_UPLOAD.fullmatch((name or "").replace("\\", "/").rsplit("/", 1)[-1])
    return f"anki-{match[1].lower()}{match[2]}" if match else None


def load_ledger(path):
    """The local withdrawal ledger, or an empty one when the file does not exist. Entries hold withdrawals only:
    positive consent comes from the Worker's per-upload consents (D-1202-02), never from the ledger."""
    path = Path(path)
    if not path.exists():
        return {"schema": LEDGER_SCHEMA, "entries": []}
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if ledger.get("schema") == "anki-rwkv-consent-ledger/1":
        sys.exit("consent ledger: schema anki-rwkv-consent-ledger/1 is no longer read. Consent now comes only from the "
                 f"Worker's consents table (--consents); rewrite the ledger as {LEDGER_SCHEMA} with withdrawal entries "
                 "only (entry_id, withdrawn_utc, donor_uuids and/or file_sha256, optional evidence)")
    if ledger.get("schema") != LEDGER_SCHEMA:
        sys.exit(f"consent ledger: unknown schema {ledger.get('schema')!r} (expected {LEDGER_SCHEMA})")
    for entry in ledger.get("entries", []):
        if set(entry) - LEDGER_KEYS:
            sys.exit(f"consent ledger entry with unknown key(s) {sorted(set(entry) - LEDGER_KEYS)}")
        if not entry.get("entry_id") or not isinstance(entry.get("withdrawn_utc"), str) \
                or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", entry["withdrawn_utc"][:10]):
            sys.exit("consent ledger entry without entry_id or a withdrawn_utc date")
        covers = [entry.get("donor_uuids") or [], entry.get("file_sha256") or []]
        if not any(covers) or not all(isinstance(c, list) and all(isinstance(v, str) for v in c) for c in covers):
            sys.exit(f"consent ledger entry {entry['entry_id']}: list what it withdraws in donor_uuids and/or "
                     "file_sha256")
    return ledger


def ledger_withdrawn(ledger):
    """(donor IDs, file hashes) withdrawn by the ledger, lowercased."""
    uuids, hashes = set(), set()
    for entry in ledger.get("entries", []):
        uuids.update(v.lower() for v in entry.get("donor_uuids") or [])
        hashes.update(v.lower() for v in entry.get("file_sha256") or [])
    return uuids, hashes


def load_consents(path):
    """The Worker's consents rows, from the JSON of `wrangler d1 execute ... --json` (a list of result objects
    {"results": [rows], "success": true, ...}) or a bare list of rows. A missing file means no consents. Malformed
    input stops the export: a dropped `no` row would publish a withdrawn file."""
    if path is None or not Path(path).exists():
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        sys.exit("consents: expected a JSON list (wrangler d1 execute --json output, or a list of rows)")
    rows = []
    for item in data:
        if isinstance(item, dict) and "results" in item:
            if item.get("success") is not True or not isinstance(item["results"], list):
                sys.exit("consents: a wrangler result that did not succeed")
            rows.extend(item["results"])
        else:
            rows.append(item)
    for row in rows:
        if not isinstance(row, dict) or set(CONSENT_COLUMNS) - set(row):
            sys.exit(f"consents: every row needs the columns {', '.join(CONSENT_COLUMNS)}")
        if not isinstance(row["collection_id"], str) or row["public_sharing"] not in (0, 1) \
                or isinstance(row["public_sharing"], bool) or not isinstance(row["recorded_at"], int) \
                or not isinstance(row["text_version"], (str, type(None))) \
                or not isinstance(row["destination"], (str, type(None))):
            sys.exit("consents: a row with an unexpected value type")
    return rows


def donors_with_hashes(hashes, files):
    """Donor IDs of the files that carry one of these (lowercased) hashes. files: (canonical Worker name or None,
    iterable of that file's hashes) pairs, e.g. a donation file's own hash and, for a revlog-only copy, its source's
    hash."""
    out = set()
    if hashes:
        for name, file_hashes in files:
            if name and {str(h or "").lower() for h in file_hashes} & hashes:
                out.add(name[len("anki-"):len("anki-") + 36])
    return out


def withdrawn_donors(ledger, files=()):
    """Donor IDs (lowercased) the ledger withdraws: its donor_uuids, plus the donor ID of every file (see
    donors_with_hashes) whose hash it lists. A file hash entry withdraws the donor ID as a whole because every upload
    is a full snapshot: the withdrawn file's reviews are also in the donor's other uploads (issue #9)."""
    uuids, hashes = ledger_withdrawn(ledger)
    return set(uuids) | donors_with_hashes(hashes, files)


def releasable_uploads(consent_rows, ledger, also_withdrawn=()):
    """The releasable campaign files: {canonical Worker name: the yes row that covers it}. Consent binds one exact
    file, extension included: a file is releasable only when a consents row whose destination basename is its
    canonical name says yes with a text version in RELEASABLE_TEXT_VERSIONS, EVERY row with that destination is such
    a yes (several rows for one destination only come from a same-millisecond collision), the row's collection ID is
    the name's donor ID, and the ledger does not withdraw that donor ID. A `no` (or a missing header) covers only the
    file of its own request and never withdraws other files: withdrawing earlier uploads is a DM, recorded in the
    ledger. Rows without a parsable destination cover nothing. File hash withdrawals are applied per file by the
    callers, which know the hashes; a caller that knows the donor IDs of the withdrawn hashes (withdrawn_donors)
    passes them in also_withdrawn, so that every file of those donors is left out."""
    withdrawn_uuids = ledger_withdrawn(ledger)[0] | {str(u).lower() for u in also_withdrawn}
    by_name = {}
    for row in consent_rows:
        name = campaign_upload(row["destination"]) if row["destination"] else None
        if name:
            by_name.setdefault(name, []).append(row)
    releasable = {}
    for name, rows in by_name.items():
        donor = name[len("anki-"):len("anki-") + 36]
        if donor not in withdrawn_uuids and all(
                row["public_sharing"] == 1 and row["text_version"] in RELEASABLE_TEXT_VERSIONS
                and row["collection_id"].lower() == donor for row in rows):
            releasable[name] = rows[0]
    return releasable


def file_consent(entry_file, releasable, withdrawn_hashes):
    """The yes row that makes one file of the donor map releasable (by its canonical Worker name), else None."""
    name = entry_file.get("upload_name")
    if not name or (entry_file.get("sha256") or "").lower() in withdrawn_hashes:
        return None
    return releasable.get(name)


def norm_path(path):
    return os.path.normcase(str(Path(path).resolve()))


def conform_index(state_dir):
    """{normalized conformed output path: state record} from scripts/conform_revlog_only.py's state files. Only
    records with status "ok", the current RULES_VERSION and a 64-hex output_sha256 (the conformed file's hash, which
    staging verifies) count; an output claimed by two records maps to None."""
    index = {}
    for path in sorted(Path(state_dir).rglob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (isinstance(rec, dict) and rec.get("status") == "ok" and rec.get("rules") == RULES_VERSION
                and isinstance(rec.get("input"), str) and isinstance(rec.get("output"), str)
                and isinstance(rec.get("output_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", rec["output_sha256"])):
            continue
        key = norm_path(rec["output"])
        index[key] = None if key in index else rec
    return index


def consent_source(path, index):
    """(consent key name, conform record) of one donation file. Without a conform index (original uploads) the key is
    the file's own name and the record None; with one (revlog-only copies), the key is the basename of the `input` of
    the copy's valid state record, never the copy's own name, and (None, None) when there is no such record."""
    if index is None:
        return Path(path).name, None
    rec = index.get(norm_path(path))
    if rec is None:
        return None, None
    return rec["input"].replace("\\", "/").rsplit("/", 1)[-1], rec


def staged_file_releasable(source_name, rec, staged_sha, releasable, withdrawn_hashes):
    """The per-file rule of dx_export.stage once the bytes are known: the consent key is releasable, a conformed copy
    still has the bytes its record names (staged_sha == output_sha256), and the ledger withdraws neither the staged
    bytes' hash nor the source's hash. staged_sha may be None only for an original file when no hash is withdrawn."""
    if campaign_upload(source_name) not in releasable:
        return False
    if rec is not None and staged_sha != rec["output_sha256"]:
        return False
    hashes = {str(staged_sha or "").lower()} | ({str(rec.get("sha256") or "").lower()} if rec is not None else set())
    return not (hashes & withdrawn_hashes)

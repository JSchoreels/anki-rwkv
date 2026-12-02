"""Review-log export (DX01): build a Tier A data export (review logs only, no text) from the donations dataset.

Design and threat model: docs/DATA_EXPORT.md. CPU only; nothing here uploads, publishes or installs anything.

Pipeline:
  input     the output of scripts/donations_to_dataset.py (show-time layout, one user per donor) and its
            --donor-map file (user -> files: sha256, folder label, campaign donor ID, canonical Worker name); both
            stay local
  stage     (release builds) dx_export.py --stage-to DIR first copies only the releasable files into a new folder; the
            converter then runs on that folder, so a donor's non-releasable files never merge into the user. With
            --conform-state the folders hold revlog-only conformed copies (scripts/conform_revlog_only.py): each copy
            inherits consent only from its own source (the input of its valid state record) and is staged under the
            source's name, only when the staged bytes match the record's output_sha256
  consent   a user is exported only when EVERY file of it comes from an eligible folder (campaign) and is releasable
            (releasable_uploads, D-1202-02): consent binds one exact file, its canonical Worker name
            anki-<donor ID>-<UTC time>.<ext>, extension included. Every consents row for that file must be a yes with a
            text version in RELEASABLE_TEXT_VERSIONS, and the local ledger must not withdraw its donor ID or file
            hash. A `no` covers only its own file; earlier uploads are withdrawn only by DM, through the ledger.
            Consents come from the Worker's D1 consents table (--consents, wrangler --json output; missing = none).
            Files without a canonical name (Dropbox renames) are never releasable. The research shares (LMSherlock,
            Expertium) and the anki-revlogs-10k rows are never eligible. The withdrawal ledger lives outside the
            repository (default %LOCALAPPDATA%/anki-rwkv-donations/consent-ledger.json); a missing ledger is an empty
            ledger. --pretend-all-consented skips consent for LOCAL scanner tests only: the manifest then says so and
            is never publishable.
  re-key    per export, with a fresh random secret that is not stored: user ids 1..N in random order; per user,
            card, note, deck and preset ids become a random permutation of 1..n (deck parent 0 stays 0). Raw Anki ids
            (creation timestamps in ms) and the converter's user ids never reach the export.
  strip     review_time (absolute show time) is dropped; with --relative-review-time a column review_seconds =
            seconds since the user's first shown review is written instead. No names, tags, text, media, file
            names, deck or preset names exist in the input; the schema allowlist keeps it that way.
  k-anon    the quasi-identifier (size bucket = floor(log4 reviews), span bucket = floor(log4(days + 1))) must be
            shared by at least --k exported users; users in smaller cells are suppressed, and an export with fewer
            than --k users is written empty.
  write     export dir: manifest.json + revlogs|cards|decks/user_id=N/data.parquet (int64, no pandas metadata, no
            index). A local report with the aggregate exclusion counts is written NEXT TO the export dir
            (<out>.local-report.json), never inside it.

Then run scripts/dx_scan.py on the export dir; it fails on any violation.

  python scripts/dx_export.py --stage-to DIR --folder SRC [--folder SRC2] [--conform-state DIR] [--consents FILE]
         [--ledger FILE]
  python scripts/dx_export.py --dataset DIR --donor-map FILE --out DIR [--consents FILE] [--ledger FILE]
         [--pretend-all-consented] [--sample-users N] [--k 5] [--relative-review-time] [--version dx-a-YYYYMMDD]
"""

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from donations_to_dataset import campaign_upload  # noqa: E402  (one parser for file names and Worker paths)
from revlog_only_rules import RULES_VERSION  # noqa: E402  (the conformer's current rules, for --conform-state)
DONATION_ROOTS = ("D:/Dropbox",)  # read-only donation folders: never write there
LOCAL_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "anki-rwkv-donations"
DEFAULT_LEDGER = LOCAL_DIR / "consent-ledger.json"
DEFAULT_CONSENTS = LOCAL_DIR / "consents.json"  # wrangler d1 execute --json output (donation-worker/README.md)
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
SCOPE_TIER_A = "publish-review-logs"
ELIGIBLE_SOURCES = ("campaign",)  # Fushi waits for a decision; research shares are never eligible
NEVER_SOURCES = ("LMSherlock", "Expertium")
SCHEMA = {
    "revlogs": ["card_id", "day_offset", "rating", "state", "duration", "elapsed_days", "elapsed_seconds"],
    "cards": ["card_id", "note_id", "deck_id"],
    "decks": ["deck_id", "parent_id", "preset_id"],
}
RELATIVE_TIME_COLUMN = "review_seconds"
EXPORT_FORMAT = "anki-rwkv-dx"
LICENSES = ("undecided", "CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "ODC-BY-1.0")


# ---------------------------------------------------------------------------------------------------------------
# consent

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


def releasable_uploads(consent_rows, ledger):
    """The releasable campaign files: {canonical Worker name: the yes row that covers it}. Consent binds one exact
    file, extension included: a file is releasable only when a consents row whose destination basename is its
    canonical name says yes with a text version in RELEASABLE_TEXT_VERSIONS, EVERY row with that destination is such
    a yes (several rows for one destination only come from a same-millisecond collision), the row's collection ID is
    the name's donor ID, and the ledger does not withdraw that donor ID. A `no` (or a missing header) covers only the
    file of its own request and never withdraws other files: withdrawing earlier uploads is a DM, recorded in the
    ledger. Rows without a parsable destination cover nothing. File hash withdrawals are applied per file by the
    callers, which know the hashes."""
    withdrawn_uuids, _ = ledger_withdrawn(ledger)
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


def select_users(donor_map, releasable, ledger, pretend):
    """Users to export ({user: the yes rows of its files}) and the aggregate reasons for the others. A user is
    exported only when every file comes from an eligible source and is releasable."""
    keep = {}
    _, withdrawn_hashes = ledger_withdrawn(ledger)
    counts = {"users_in_build": 0, "excluded_research_source": 0, "excluded_ineligible_source": 0,
              "excluded_no_consent": 0, "excluded_withdrawn_or_partial": 0, "eligible": 0}
    for user, files in donor_map["users"].items():
        counts["users_in_build"] += 1
        sources = {f["source"] for f in files}
        if sources & set(NEVER_SOURCES):
            counts["excluded_research_source"] += 1
            continue
        if not sources <= set(ELIGIBLE_SOURCES):
            counts["excluded_ineligible_source"] += 1
            continue
        if pretend:
            keep[int(user)] = []
            counts["eligible"] += 1
            continue
        rows = [file_consent(f, releasable, withdrawn_hashes) for f in files]
        if all(rows):
            keep[int(user)] = rows
            counts["eligible"] += 1
        elif any(rows):
            counts["excluded_withdrawn_or_partial"] += 1
        else:
            counts["excluded_no_consent"] += 1
    return keep, counts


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


def norm_path(path):
    return os.path.normcase(str(Path(path).resolve()))


def stage(folders, out, consents_path, ledger_path, conform_state=None):
    """Copy (never move) every releasable donation file, that the ledger does not withdraw, into the new folder `out`
    for the converter. Without conform_state the folders hold original uploads, keyed by their own exact name. With
    conform_state (scripts/conform_revlog_only.py's state dir) the folders hold conformed copies: each inherits
    consent only from its own source, the `input` of the valid state record whose `output` is that file, and is
    staged under the source's name. A conformed copy is staged only when the hash of the STAGED bytes equals the
    record's output_sha256 (a file replaced after its record was written never inherits consent); the source hash and
    that verified hash are both checked against the ledger. Prints and returns aggregate counts only."""
    out = check_output_path(out)
    sources = [Path(f).resolve() for f in folders]
    if any(out == f or f in out.parents for f in sources):
        sys.exit(f"{out}: the staging folder cannot be inside a source folder")
    ledger = load_ledger(ledger_path)
    releasable = releasable_uploads(load_consents(consents_path), ledger)
    _, withdrawn_hashes = ledger_withdrawn(ledger)
    index = conform_index(conform_state) if conform_state else None
    counts = {"files_seen": 0, "staged": 0, "not_releasable": 0, "withdrawn_by_file_hash": 0, "no_conform_record": 0,
              "conformed_hash_mismatch": 0}
    out.mkdir(parents=True, exist_ok=True)
    for folder in sources:
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            counts["files_seen"] += 1
            rec = None
            if index is None:
                source_name = path.name
            else:
                rec = index.get(norm_path(path))
                if rec is None:
                    counts["no_conform_record"] += 1
                    continue
                source_name = rec["input"].replace("\\", "/").rsplit("/", 1)[-1]
            if campaign_upload(source_name) not in releasable:
                counts["not_releasable"] += 1
                continue
            staged = out / source_name
            if staged.exists():
                sys.exit("two staged files would get the same name")
            # copy first, then hash the staged copy: the bytes checked are the bytes the converter reads
            shutil.copy2(path, staged)
            if rec is None and not withdrawn_hashes:
                counts["staged"] += 1
                continue
            digest = sha256_file(staged)
            if rec is not None and digest != rec["output_sha256"]:
                staged.unlink()
                counts["conformed_hash_mismatch"] += 1
                continue
            source_hash = {str(rec.get("sha256") or "").lower()} if rec is not None else set()
            if ({digest} | source_hash) & withdrawn_hashes:
                staged.unlink()
                counts["withdrawn_by_file_hash"] += 1
                continue
            counts["staged"] += 1
    print(json.dumps(counts, indent=1))
    return counts


# ---------------------------------------------------------------------------------------------------------------
# re-keying and k-anonymity

def permutation_map(values, rng, keep_zero=False):
    """Random bijection of the distinct values onto 1..n (0 stays 0 with keep_zero)."""
    uniq = np.unique(np.asarray(values, dtype=np.int64))
    if keep_zero:
        uniq = uniq[uniq != 0]
    new = rng.permutation(uniq.size).astype(np.int64) + 1
    return uniq, new


def apply_map(column, mapping, keep_zero=False):
    uniq, new = mapping
    col = np.asarray(column, dtype=np.int64)
    out = np.zeros(col.shape, np.int64)
    nz = col != 0 if keep_zero else np.ones(col.shape, bool)
    idx = np.searchsorted(uniq, col[nz])
    if idx.size and (idx.max(initial=0) >= uniq.size or not np.array_equal(uniq[idx], col[nz])):
        raise ValueError("value outside the id map")
    out[nz] = new[idx]
    return out


def rekey_user(revlogs, cards, decks, rng):
    """Card / note / deck / preset ids -> per-user random permutations of 1..n."""
    card_map = permutation_map(np.r_[revlogs["card_id"].to_numpy(), cards["card_id"].to_numpy()], rng)
    note_map = permutation_map(cards["note_id"].to_numpy(), rng)
    deck_map = permutation_map(np.r_[cards["deck_id"].to_numpy(), decks["deck_id"].to_numpy(),
                                     decks["parent_id"].to_numpy()], rng, keep_zero=True)
    preset_map = permutation_map(decks["preset_id"].to_numpy(), rng)
    revlogs = revlogs.assign(card_id=apply_map(revlogs["card_id"], card_map))
    cards = pd.DataFrame({"card_id": apply_map(cards["card_id"], card_map),
                          "note_id": apply_map(cards["note_id"], note_map),
                          "deck_id": apply_map(cards["deck_id"], deck_map, keep_zero=True)})
    cards = cards.iloc[rng.permutation(len(cards))]  # row order of the source = creation order: shuffled
    decks = pd.DataFrame({"deck_id": apply_map(decks["deck_id"], deck_map, keep_zero=True),
                          "parent_id": apply_map(decks["parent_id"], deck_map, keep_zero=True),
                          "preset_id": apply_map(decks["preset_id"], preset_map)})
    decks = decks.iloc[rng.permutation(len(decks))]
    return revlogs, cards, decks


def quasi_identifier(n_reviews, max_day_offset):
    """Coarse per-user cell for the k-anonymity rule: (floor(log4 reviews), floor(log4(history days + 1)))."""
    # factor-4 buckets, in integers (floor(log4 x) = (bit_length - 1) // 2): on the 12-01 sample, log2 buckets at
    # k = 5 suppressed 35% of the users (30% of the reviews), log4 buckets 10% of the users (3% of the reviews)
    def log4(x):
        return (max(int(x), 1).bit_length() - 1) // 2
    return log4(n_reviews), log4(max(int(max_day_offset), 0) + 1)


def k_anonymous(cells, k):
    """Indices of the users whose cell holds at least k users; the export is empty below k users in total."""
    count = {}
    for c in cells:
        count[c] = count.get(c, 0) + 1
    keep = [i for i, c in enumerate(cells) if count[c] >= k]
    return keep if len(keep) >= k else []


# ---------------------------------------------------------------------------------------------------------------
# writing

def write_table(path, frame):
    """int64 columns only, no index, no pandas / schema metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame.reset_index(drop=True).astype("int64"), preserve_index=False)
    pq.write_table(table.replace_schema_metadata(None), path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_output_path(out):
    out = Path(out).resolve()
    if REPO in out.parents or out == REPO:
        if (REPO / "data") not in out.parents:
            sys.exit(f"{out}: exports inside the repository go under data/ (gitignored)")
    if any(str(out).replace("\\", "/").lower().startswith(r.lower()) for r in DONATION_ROOTS):
        sys.exit(f"{out}: never write into the donation folders")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    return out


def read_user(dataset, user, relative_time):
    rev = pd.read_parquet(dataset / "revlogs" / f"user_id={user}")
    cards = pd.read_parquet(dataset / "cards" / f"user_id={user}")
    decks = pd.read_parquet(dataset / "decks" / f"user_id={user}")
    cols = list(SCHEMA["revlogs"])
    if relative_time:
        rev = rev.assign(**{RELATIVE_TIME_COLUMN: (rev["review_time"] - rev["review_time"].min()) // 1000})
        cols.append(RELATIVE_TIME_COLUMN)
    return rev[cols], cards[SCHEMA["cards"]], decks[SCHEMA["decks"]]


def export(dataset, donor_map_path, out, ledger_path, pretend=False, sample_users=0, k=5, relative_time=False,
           version=None, release_candidate=False, seed=None, consents_path=None):
    dataset, out = Path(dataset), check_output_path(out)
    donor_map = json.loads(Path(donor_map_path).read_text(encoding="utf-8"))
    ledger = load_ledger(ledger_path)
    if release_candidate and pretend:
        sys.exit("--release-candidate cannot be combined with --pretend-all-consented")
    t0 = time.time()
    releasable = releasable_uploads(load_consents(consents_path), ledger)
    selected, counts = select_users(donor_map, releasable, ledger, pretend)
    users = sorted(selected)
    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))
    if sample_users and len(users) > sample_users:
        users = sorted(rng.choice(users, sample_users, replace=False).tolist())
        counts["sampled"] = sample_users
    # k-anonymity on the coarse cell, from the day_offset column only (one user at a time)
    cells = []
    for user in users:
        day = pd.read_parquet(dataset / "revlogs" / f"user_id={user}", columns=["day_offset"])["day_offset"]
        cells.append(quasi_identifier(len(day), int(day.max()) if len(day) else 0))
    kept = k_anonymous(cells, k)
    counts["suppressed_k_anonymity"] = len(users) - len(kept)
    users = [users[i] for i in kept]
    # the yes rows behind the exported users' files (none with pretend consent)
    rows_used = {tuple(row[c] for c in CONSENT_COLUMNS) for user in users for row in selected[user]}
    text_versions = sorted({row[3] for row in rows_used})
    order = rng.permutation(len(users))  # export user ids 1..N in random order
    out.mkdir(parents=True, exist_ok=True)
    totals = {"users": 0, "reviews": 0, "cards": 0, "notes": 0, "decks": 0}
    for new_id, pos in enumerate(order, start=1):
        rev, cards, decks = read_user(dataset, users[pos], relative_time)
        rev, cards, decks = rekey_user(rev, cards, decks, rng)
        for table, frame in (("revlogs", rev), ("cards", cards), ("decks", decks)):
            write_table(out / table / f"user_id={new_id}" / "data.parquet", frame)
        totals["users"] += 1
        totals["reviews"] += len(rev)
        totals["cards"] += len(cards)
        totals["notes"] += int(cards["note_id"].nunique())
        totals["decks"] += len(decks)
    files = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*.parquet"))}
    schema = dict(SCHEMA)
    if relative_time:
        schema = {**schema, "revlogs": [*SCHEMA["revlogs"], RELATIVE_TIME_COLUMN]}
    manifest = {
        "format": EXPORT_FORMAT, "format_version": 1, "tier": "A",
        "version": version or f"dx-a-{time.strftime('%Y%m%d')}",
        "created_utc": time.strftime("%Y-%m-%d", time.gmtime()),
        "license": "undecided",
        "schema": schema,
        "ids": "re-keyed per export: random permutation of 1..n per user and table; not stable across versions",
        "time": "relative: day_offset from the user's first day; no absolute dates",
        "k_anonymity": {"k": k, "quasi_identifier": "floor(log4 reviews), floor(log4(history days + 1))"},
        # "ledger_entries_used" counts the Worker consents rows (yes, per upload) behind the exported files: the key
        # name is kept because scripts/dx_scan.py's G6 allowlist accepts only it
        "consent": {"scope": SCOPE_TIER_A, "ledger_entries_used": len(rows_used),
                    "text_versions": text_versions, "pretend_all_consented": bool(pretend)},
        "dry_run": not release_candidate,
        "publishable": bool(release_candidate and not pretend and totals["users"] > 0),
        **totals,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    report = {"generated": time.strftime("%Y-%m-%dT%H:%M"), "export": str(out), **counts, **totals,
              "seconds": round(time.time() - t0, 1)}
    report_path = out.parent / f"{out.name}.local-report.json"
    report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return manifest, report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", help="scripts/donations_to_dataset.py output (show-time layout)")
    ap.add_argument("--donor-map", help="the converter's --donor-map file of the same build")
    ap.add_argument("--out", help="new export dir, outside the repository or under data/")
    ap.add_argument("--stage-to", help="instead of exporting: copy the releasable donation files of --folder into "
                                       "this new dir, for the converter")
    ap.add_argument("--folder", action="append", default=[], help="with --stage-to: a donation folder (read only)")
    ap.add_argument("--conform-state", help="with --stage-to: scripts/conform_revlog_only.py's state dir; the --folder "
                                            "arguments are then conformed folders")
    ap.add_argument("--consents", default=str(DEFAULT_CONSENTS),
                    help="the Worker's consents table as wrangler d1 execute --json output (missing = no consents)")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="withdrawal ledger (missing = empty)")
    ap.add_argument("--pretend-all-consented", action="store_true",
                    help="LOCAL scanner tests only: every eligible-source user counts as consented; never publishable")
    ap.add_argument("--sample-users", type=int, default=0)
    ap.add_argument("--k", type=int, default=5, help="k-anonymity: minimum users per quasi-identifier cell")
    ap.add_argument("--relative-review-time", action="store_true")
    ap.add_argument("--version", default=None)
    ap.add_argument("--release-candidate", action="store_true",
                    help="mark the manifest as a release candidate (dry_run false); publication still needs the "
                         "user's OK (first publication, DX05)")
    ap.add_argument("--seed", type=int, default=None, help="tests only: fixed re-key secret")
    args = ap.parse_args()
    if args.stage_to:
        if not args.folder:
            ap.error("--stage-to needs at least one --folder")
        stage(args.folder, args.stage_to, args.consents, args.ledger, args.conform_state)
        return
    if not (args.dataset and args.donor_map and args.out):
        ap.error("--dataset, --donor-map and --out are required (or use --stage-to)")
    manifest, report = export(args.dataset, args.donor_map, args.out, args.ledger, args.pretend_all_consented,
                              args.sample_users, args.k, args.relative_review_time, args.version,
                              args.release_candidate, args.seed, consents_path=args.consents)
    agg = {k: v for k, v in report.items() if k not in ("export", "generated")}
    print(json.dumps({"manifest_users": manifest["users"], "manifest_reviews": manifest["reviews"],
                      "publishable": manifest["publishable"], **agg}, indent=1))


if __name__ == "__main__":
    main()

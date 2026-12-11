"""Review-log export (DX01): build a Tier A data export (review logs only, no text) from the donations dataset.

Design and threat model: docs/DATA_EXPORT.md. CPU only; nothing here uploads, publishes or installs anything.

Pipeline:
  input     the output of scripts/donations_to_dataset.py (show-time layout, one user per donor) and its
            --donor-map file (user -> files: sha256, folder label, campaign donor ID, canonical Worker name); both
            stay local
  stage     (release builds) dx_export.py --stage-to DIR first copies only the releasable files into a new folder; the
            converter then runs on that folder, so a donor's non-releasable files never merge into the user: consent
            is filtered per file BEFORE the merge (issue #9). Every upload is a full snapshot of the review history, so
            a donor whose early upload had no consent and whose later upload says yes is exported with the reviews of
            the later upload, which include the earlier ones. With
            --conform-state the folders hold revlog-only conformed copies (scripts/conform_revlog_only.py): each copy
            inherits consent only from its own source (the input of its valid state record) and is staged under the
            source's name, only when the staged bytes match the record's output_sha256
  consent   per file (releasable_uploads, D-1202-02): consent binds one exact file, its canonical Worker name
            anki-<donor ID>-<UTC time>.<ext>, extension included. Every consents row for that file must be a yes with a
            text version in RELEASABLE_TEXT_VERSIONS, and the local ledger must not withdraw its donor ID or the hash
            of any file of that donor ID (a file hash withdrawal withdraws the donor ID as a whole: its other uploads
            are snapshots that hold the same reviews). A `no` covers only its own file; earlier uploads are withdrawn
            only by DM, through the ledger. The export step cannot split a merged user, so on a build that was not
            staged a user is exported only when every file of it is releasable; a user with some releasable files is
            counted as excluded_partial_stage_first (staging first exports its releasable files).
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
# consent rules live in scripts/dx_consent.py (shared with the campaign page's dataset milestones); the names are
# re-exported here for the callers and tests that read them from dx_export
from dx_consent import (  # noqa: E402,F401
    CAMPAIGN_UPLOAD, CONSENT_COLUMNS, DEFAULT_CONFORM_STATE, DEFAULT_CONSENTS, DEFAULT_LEDGER, ELIGIBLE_SOURCES,
    LEDGER_KEYS, LEDGER_SCHEMA, LOCAL_DIR, NEVER_SOURCES, RELEASABLE_TEXT_VERSIONS, RULES_VERSION, campaign_upload,
    conform_index, consent_source, file_consent, ledger_withdrawn, load_consents, load_ledger, norm_path,
    releasable_uploads, staged_file_releasable, withdrawn_donors)
DONATION_ROOTS = ("D:/Dropbox",)  # read-only donation folders: never write there
SCOPE_TIER_A = "publish-review-logs"
SCHEMA = {
    "revlogs": ["card_id", "day_offset", "rating", "state", "duration", "elapsed_days", "elapsed_seconds"],
    "cards": ["card_id", "note_id", "deck_id"],
    "decks": ["deck_id", "parent_id", "preset_id"],
}
RELATIVE_TIME_COLUMN = "review_seconds"
EXPORT_FORMAT = "anki-rwkv-dx"
LICENSES = ("undecided", "CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "ODC-BY-1.0")


# ---------------------------------------------------------------------------------------------------------------
# consent (rules: scripts/dx_consent.py)

def select_users(donor_map, releasable, ledger, pretend):
    """Users to export ({user: the yes rows of its files}) and the aggregate reasons for the others. A user is
    exported only when every file comes from an eligible source and is releasable: the export cannot split a merged
    user, so consent is filtered per file before the merge, by staging (stage). A user with a file of a withdrawn
    donor ID (by ID, or by the hash of any of that donor's files) is excluded_withdrawn; a user with some releasable
    files is excluded_partial_stage_first (a build made from --stage-to holds only its releasable files)."""
    keep = {}
    _, withdrawn_hashes = ledger_withdrawn(ledger)
    withdrawn = withdrawn_donors(ledger, ((f.get("upload_name"), [f.get("sha256")])
                                          for files in donor_map["users"].values() for f in files))
    counts = {"users_in_build": 0, "excluded_research_source": 0, "excluded_ineligible_source": 0,
              "excluded_no_consent": 0, "excluded_withdrawn": 0, "excluded_partial_stage_first": 0, "eligible": 0}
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
        donors = {(f.get("donor_uuid") or "").lower() for f in files} | {
            f["upload_name"][len("anki-"):len("anki-") + 36] for f in files if campaign_upload(f.get("upload_name"))}
        if donors & withdrawn:
            counts["excluded_withdrawn"] += 1
            continue
        rows = [file_consent(f, releasable, withdrawn_hashes) for f in files]
        if all(rows):
            keep[int(user)] = rows
            counts["eligible"] += 1
        elif any(rows):
            counts["excluded_partial_stage_first"] += 1
        else:
            counts["excluded_no_consent"] += 1
    return keep, counts


def stage(folders, out, consents_path, ledger_path, conform_state=None):
    """Copy (never move) every releasable donation file, that the ledger does not withdraw, into the new folder `out`
    for the converter. Without conform_state the folders hold original uploads, keyed by their own exact name. With
    conform_state (scripts/conform_revlog_only.py's state dir) the folders hold conformed copies: each inherits
    consent only from its own source, the `input` of the valid state record whose `output` is that file, and is
    staged under the source's name. A conformed copy is staged only when the hash of the STAGED bytes equals the
    record's output_sha256 (a file replaced after its record was written never inherits consent); the source hash and
    that verified hash are both checked against the ledger. Consent is filtered here, per file, before the converter
    merges a donor's files (issue #9): a donor's releasable files are staged even when other uploads of it are not.
    A file hash withdrawal withdraws its donor ID as a whole (withdrawn_donors): when the ledger lists hashes, every
    file of a donor ID with a candidate is hashed (original uploads; a conformed copy also matches its source's hash
    from its state record) and no file of a donor with a withdrawn hash is staged. Prints and returns aggregate
    counts only."""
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
    entries = [(path, *consent_source(path, index)) for folder in sources
               for path in sorted(p for p in folder.iterdir() if p.is_file())]
    hash_withdrawn = set()
    if withdrawn_hashes:  # the donor ID of a withdrawn hash: hash every file of the donors with a candidate
        donor_of = lambda name: name[len("anki-"):len("anki-") + 36] if name else None  # noqa: E731
        candidates = {donor_of(campaign_upload(s)) for _, s, _ in entries if s and campaign_upload(s) in releasable}
        files = [(campaign_upload(s), [sha256_file(path), (rec or {}).get("sha256"), (rec or {}).get("output_sha256")])
                 for path, s, rec in entries if s and donor_of(campaign_upload(s)) in candidates]
        hash_withdrawn = withdrawn_donors(ledger, files)
    for path, source_name, rec in entries:
        counts["files_seen"] += 1
        if source_name is None:
            counts["no_conform_record"] += 1
            continue
        if campaign_upload(source_name) not in releasable:
            counts["not_releasable"] += 1
            continue
        if campaign_upload(source_name)[len("anki-"):len("anki-") + 36] in hash_withdrawn:
            counts["withdrawn_by_file_hash"] += 1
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
        if not staged_file_releasable(source_name, rec, digest, releasable, withdrawn_hashes):
            staged.unlink()
            mismatch = rec is not None and digest != rec["output_sha256"]
            counts["conformed_hash_mismatch" if mismatch else "withdrawn_by_file_hash"] += 1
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

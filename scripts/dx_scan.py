"""Export scanner (DX01): the gates a data export must pass before anyone may look at publishing it.

Exits 0 only when every gate passes; prints one line per violation (aggregate text, never a value from the data) and
exits 1 otherwise. docs/DATA_EXPORT.md ("Output scanners") explains each gate.

  G1 layout        only manifest.json and <table>/user_id=N/data.parquet, N = 1..users, every user in every table
  G2 schema        exact column lists of the manifest's schema (an allowlist), all int64, no index, no file metadata
  G3 values        rating 1-4, state 0-6, duration 0..2^32-1, day_offset >= 0, elapsed_* >= -1, review_seconds >= 0;
                   no value that looks like an absolute ms timestamp (>= 1e11) in any column
  G4 dense ids     per user, card / note / deck / preset ids are exactly 1..n (deck parent 0 = none): raw Anki ids
                   (creation timestamps) cannot pass; references (revlogs -> cards ids, decks parents) stay in range
  G5 source ids    with --source-dataset: no exported id value above 1e6 equals an id of the source build (belt and
                   braces for G4), and no exported user id is a source user id
  G6 strings       manifest keys and string values match an allowlist (fixed values, version / date / hash / path
                   patterns); no other text anywhere
  G7 consistency   manifest counts and per-file sha256 match the files
  G8 k-anonymity   every user's (floor(log2 reviews), floor(log2(history days + 1))) cell holds at least --k users
                   (and the manifest's k is at least --k); a non-empty export has at least --k users
  G9 publication   with --for-publication: manifest publishable, not a dry run, no pretend consent, licence decided

  python scripts/dx_scan.py EXPORT_DIR [--k 5] [--source-dataset DIR] [--for-publication]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dx_export as dx  # noqa: E402

TABLES = ("revlogs", "cards", "decks")
USER_DIR = re.compile(r"^(revlogs|cards|decks)/user_id=([1-9]\d*)/data\.parquet$")
TIMESTAMP_LIKE = 100_000_000_000  # 1e11: ms timestamps since 1973 are above it; durations / intervals are below
MANIFEST_KEYS = {"format", "format_version", "tier", "version", "created_utc", "license", "schema", "ids", "time",
                 "k_anonymity", "consent", "dry_run", "publishable", "users", "reviews", "cards", "notes", "decks",
                 "files"}
FIXED_STRINGS = {
    dx.EXPORT_FORMAT, "A", *dx.LICENSES, dx.SCOPE_TIER_A, dx.RELATIVE_TIME_COLUMN,
    "re-keyed per export: random permutation of 1..n per user and table; not stable across versions",
    "relative: day_offset from the user's first day; no absolute dates",
    "floor(log2 reviews), floor(log2(history days + 1))",
    *(c for cols in dx.SCHEMA.values() for c in cols),
}
STRING_PATTERNS = (re.compile(r"^dx-a-\d{8}(-[a-z0-9]{1,12})?$"),      # version
                   re.compile(r"^\d{4}-\d{2}-\d{2}$"),                    # date
                   re.compile(r"^[0-9a-f]{64}$"),                         # sha256
                   re.compile(r"^dx-consent-v\d{1,3}$"))                  # consent text version
VALUE_RULES = {"rating": (1, 4), "state": (0, 6), "duration": (0, 2**32 - 1), "day_offset": (0, None),
               "elapsed_days": (-1, None), "elapsed_seconds": (-1, None), dx.RELATIVE_TIME_COLUMN: (0, None)}


def strings_of(value, path=""):
    """(path, string) of every string value, and every dict key outside the known nested key sets."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from strings_of(v, f"{path}/{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from strings_of(v, f"{path}/{i}")


def string_allowed(path, s):
    if path.startswith("/files/"):
        return False  # file hashes are values; their keys are checked as paths below
    return s in FIXED_STRINGS or any(p.match(s) for p in STRING_PATTERNS)


def scan(root, k=5, source_dataset=None, for_publication=False):
    root = Path(root)
    problems = []
    add = problems.append
    mpath = root / "manifest.json"
    if not mpath.is_file():
        return ["G1 manifest.json missing"]
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except ValueError:
        return ["G6 manifest.json is not valid JSON"]

    # G6 strings ------------------------------------------------------------------------------------------------
    if set(manifest) - MANIFEST_KEYS:
        add(f"G6 manifest has {len(set(manifest) - MANIFEST_KEYS)} unexpected top-level key(s)")
    nested = {"schema": set(TABLES), "k_anonymity": {"k", "quasi_identifier"},
              "consent": {"scope", "ledger_entries_used", "text_versions", "pretend_all_consented"}}
    for key, allowed in nested.items():
        if isinstance(manifest.get(key), dict) and set(manifest[key]) - allowed:
            add(f"G6 manifest {key} has unexpected key(s)")
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    for rel, digest in files.items():
        if not USER_DIR.match(rel):
            add("G6 manifest lists a file path outside the allowed layout")
        if not (isinstance(digest, str) and STRING_PATTERNS[2].match(digest)):
            add("G6 manifest file hash is not a sha256")
    bad = sum(1 for p, s in strings_of({k2: v for k2, v in manifest.items() if k2 != "files"})
              if not string_allowed(p, s))
    if bad:
        add(f"G6 {bad} manifest string value(s) outside the allowlist")

    # G2 schema allowlist from the manifest, itself checked against the exporter's schema
    schema = manifest.get("schema") or {}
    for table in TABLES:
        allowed = list(dx.SCHEMA[table]) + ([dx.RELATIVE_TIME_COLUMN] if table == "revlogs" else [])
        cols = schema.get(table)
        if not isinstance(cols, list) or cols[:len(dx.SCHEMA[table])] != dx.SCHEMA[table] or set(cols) - set(allowed):
            add(f"G2 manifest schema for {table} is not the allowed schema")
    if manifest.get("tier") != "A":
        add("G2 this scanner covers Tier A exports only")

    # G1 layout -------------------------------------------------------------------------------------------------
    users = manifest.get("users") if isinstance(manifest.get("users"), int) else -1
    found = {}
    for p in root.rglob("*"):
        if p.is_dir():
            continue
        rel = p.relative_to(root).as_posix()
        if rel == "manifest.json":
            continue
        m = USER_DIR.match(rel)
        if not m:
            add("G1 a file outside the allowed layout")
            continue
        found.setdefault(m[1], set()).add(int(m[2]))
    expected = set(range(1, users + 1)) if users >= 0 else set()
    for table in TABLES:
        if found.get(table, set()) != expected:
            add(f"G1 {table}: user folders are not exactly 1..{users}")
    if set(files) != {f"{t}/user_id={u}/data.parquet" for t in TABLES for u in expected}:
        add("G7 manifest file list does not match the files")

    # G5 source ids ---------------------------------------------------------------------------------------------
    source_ids, source_users = None, set()
    if source_dataset:
        src = Path(source_dataset)
        source_ids = set()
        for table, cols in (("revlogs", ["card_id"]), ("cards", ["card_id", "note_id", "deck_id"]),
                            ("decks", ["deck_id", "parent_id", "preset_id"])):
            for part in (src / table).glob("user_id=*"):
                source_users.add(int(part.name.split("=")[1]))
                frame = pq.read_table(part / "data.parquet", columns=cols)
                for c in cols:
                    v = frame[c].to_numpy()
                    source_ids.update(np.unique(v[v > 1_000_000]).tolist())
        if expected & source_users:
            add("G5 an exported user id is a user id of the source build")

    # G2 / G3 / G4 / G7 / G8 per user ---------------------------------------------------------------------------
    totals = {"reviews": 0, "cards": 0, "notes": 0, "decks": 0}
    cells = []
    for u in sorted(expected):
        frames = {}
        for table in TABLES:
            path = root / table / f"user_id={u}" / "data.parquet"
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if files.get(rel) != dx.sha256_file(path):
                add(f"G7 {table}: a file hash does not match the manifest")
            pf = pq.ParquetFile(path)
            meta = pf.schema_arrow.metadata
            if meta:
                add(f"G2 {table}: file carries schema metadata")
            t = pf.read()
            if t.column_names != schema.get(table):
                add(f"G2 {table}: columns differ from the manifest schema")
                continue
            if any(str(f.type) != "int64" for f in t.schema):
                add(f"G2 {table}: a column is not int64")
                continue
            frames[table] = {c: t[c].to_numpy() for c in t.column_names}
        if len(frames) != 3:
            continue
        rev, cards, decks = frames["revlogs"], frames["cards"], frames["decks"]
        for table, cols in frames.items():
            for c, v in cols.items():
                if v.size and v.max() >= TIMESTAMP_LIKE:
                    add(f"G3 {table}.{c}: a value looks like an absolute timestamp")
                lo, hi = VALUE_RULES.get(c, (None, None))
                if v.size and ((lo is not None and v.min() < lo) or (hi is not None and v.max() > hi)):
                    add(f"G3 {table}.{c}: a value outside its allowed range")
        # G4 dense ids
        card_ids = np.unique(np.r_[rev["card_id"], cards["card_id"]])
        if not np.array_equal(card_ids, np.arange(1, card_ids.size + 1)):
            add("G4 card ids are not exactly 1..n")
        if np.unique(cards["card_id"]).size != cards["card_id"].size:
            add("G4 a card id repeats in the cards table")
        note_ids = np.unique(cards["note_id"])
        if not np.array_equal(note_ids, np.arange(1, note_ids.size + 1)):
            add("G4 note ids are not exactly 1..n")
        deck_ids = np.unique(np.r_[cards["deck_id"], decks["deck_id"], decks["parent_id"]])
        deck_ids = deck_ids[deck_ids != 0]
        if not np.array_equal(deck_ids, np.arange(1, deck_ids.size + 1)):
            add("G4 deck ids are not exactly 1..n (0 = no parent)")
        preset_ids = np.unique(decks["preset_id"])
        if not np.array_equal(preset_ids, np.arange(1, preset_ids.size + 1)):
            add("G4 preset ids are not exactly 1..n")
        if source_ids is not None:
            for table, cols in frames.items():
                for c, v in cols.items():
                    if c.endswith("_id") and source_ids.intersection(np.unique(v[v > 1_000_000]).tolist()):
                        add(f"G5 {table}.{c}: an id of the source build appears in the export")
        totals["reviews"] += rev["card_id"].size
        totals["cards"] += cards["card_id"].size
        totals["notes"] += note_ids.size
        totals["decks"] += decks["deck_id"].size
        cells.append(dx.quasi_identifier(rev["day_offset"].size,
                                         int(rev["day_offset"].max()) if rev["day_offset"].size else 0))
    for key, value in totals.items():
        if manifest.get(key) != value:
            add(f"G7 manifest {key} does not match the files")

    # G8 k-anonymity --------------------------------------------------------------------------------------------
    mk = (manifest.get("k_anonymity") or {}).get("k")
    if not isinstance(mk, int) or mk < k:
        add(f"G8 manifest k is below the required {k}")
    if cells:
        if len(cells) < k:
            add(f"G8 the export has fewer than {k} users")
        count = {}
        for c in cells:
            count[c] = count.get(c, 0) + 1
        rare = sum(1 for c in cells if count[c] < k)
        if rare:
            add(f"G8 {rare} user(s) in a quasi-identifier cell with fewer than {k} users")

    # G9 publication --------------------------------------------------------------------------------------------
    consent = manifest.get("consent") or {}
    if consent.get("pretend_all_consented") and manifest.get("publishable"):
        add("G9 a pretend-consent export is marked publishable")
    if for_publication:
        if not manifest.get("publishable") or manifest.get("dry_run") is not False:
            add("G9 the manifest is not a publishable release candidate")
        if consent.get("pretend_all_consented"):
            add("G9 pretend consent")
        if manifest.get("license") == "undecided":
            add("G9 licence undecided")
        if users < 1:
            add("G9 empty export")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("export")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--source-dataset", default=None)
    ap.add_argument("--for-publication", action="store_true")
    args = ap.parse_args()
    problems = scan(args.export, args.k, args.source_dataset, args.for_publication)
    uniq = list(dict.fromkeys(problems))
    for p in uniq:
        print(f"FAIL {p}")
    print(f"dx_scan: {'PASS' if not uniq else 'FAIL'} ({len(uniq)} distinct violation(s))")
    sys.exit(1 if uniq else 0)


if __name__ == "__main__":
    main()

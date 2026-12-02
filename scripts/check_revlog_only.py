"""Check donation packages against the revlog-only rules (docs/REVLOG_ONLY_EXPORT.md, revlog-only-v1).

Usage:
  python scripts/check_revlog_only.py PACKAGE [PACKAGE ...]   exit 1 if any package breaks a rule
  python scripts/check_revlog_only.py --dir D:/anki-rwkv-revlog-only   every package below a folder (aggregate only)
  python scripts/check_revlog_only.py --self-test             synthetic collections (temp dir, no real data)

Reads .colpkg / .apkg (zip with collection.anki21b, collection.anki21 or collection.anki2), plain .anki2 / .anki21
SQLite files and zstd .anki21b files, schema 11 (JSON in `col`) and schema 18 (separate tables, protobuf configs).
Works on our conformed copies and on exports of the FSRS Helper add-on or the Anki-RWKV fork. Every violation is a
short message without any donor text. .zip archives are checked member by member; .revlog research exports have no
text by construction and are skipped.
"""

import argparse
import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revlog_only_rules as R  # noqa: E402
from donor_inventory import zstd_decompress_stream  # noqa: E402

MAX_LISTED = 20


def _count(con, sql):
    return con.execute(sql).fetchone()[0]


def check_sqlite(path):
    """Violations of one collection database (list of strings; empty = conformant)."""
    con = sqlite3.connect(R.sqlite_uri(path), uri=True)
    try:
        con.create_collation("unicase", R.unicase)
        con.create_function("card_data_ok", 1, R.card_data_ok, deterministic=True)
        return _check_con(con)
    except sqlite3.DatabaseError as e:
        return [f"unreadable database ({type(e).__name__})"]
    finally:
        con.close()


def _check_con(con):
    bad = []
    v18 = R.is_v18(con)
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    allowed = R.ALLOWED_TABLES_V18 if v18 else R.ALLOWED_TABLES_V11
    bad += [f"table {t!r} not allowed" for t in sorted(tables - allowed)]
    bad += [f"view or trigger {n!r} not allowed" for (n,) in
            con.execute("select name from sqlite_master where type in ('view', 'trigger')")]
    # notes
    for what, sql in (
            ("field text", "flds != replace(hex(zeroblob(length(flds) - length(replace(flds, char(31), '')))), "
                           "'00', char(31))"),
            ("sort field", "sfld != ''"), ("checksum", f"csum != {R.EMPTY_CSUM}"), ("tags", "tags != ''"),
            ("guid", "guid != cast(id as text)"), ("flags", "flags != 0"), ("data", "data != ''")):
        n = _count(con, f"select count(*) from notes where {sql}")
        if n:
            bad.append(f"{n} notes with {what}")
    n = _count(con, "select count(*) from notes where id not in (select nid from cards)")
    if n:
        bad.append(f"{n} notes without cards")
    n = _count(con, "select count(*) from cards where not card_data_ok(data)")
    if n:
        bad.append(f"{n} cards with card data outside the whitelist")
    if "graves" in tables and _count(con, "select count(*) from graves"):
        bad.append("graves not empty")
    if "tags" in tables and _count(con, "select count(*) from tags"):
        bad.append("tags table not empty")
    col = con.execute("select conf, models, decks, dconf, tags from col").fetchall()
    if len(col) != 1:
        return bad + ["col must have exactly one row"]
    conf, models, decks, dconf, tags = col[0]
    if v18:
        if any(v not in ("", "{}") for v in (conf, models, decks, dconf, tags)):
            bad.append("col JSON columns not empty in a schema 18 collection")
        bad += _check_v18(con)
    else:
        bad += _check_v11(con, conf, models, decks, dconf, tags)
    bad += _check_fushi(con, tables)
    return bad


def _check_v18(con):
    bad = []
    for did, name, common, kind in con.execute("select id, name, common, kind from decks"):
        if not R.deck_name_ok(did, name, "\x1f"):
            bad.append("deck name not anonymized")
        bad += R.message_violations(R.DECK_COMMON, common or b"", "deck.common")
        bad += R.message_violations(R.DECK_KIND, kind or b"", "deck.kind")
    for pid, name, config in con.execute("select id, name, config from deck_config"):
        if name != f"Preset {pid}":
            bad.append("preset name not anonymized")
        bad += R.message_violations(R.DECK_CONFIG, config or b"", "preset.config")
    for mid, name, config in con.execute("select id, name, config from notetypes"):
        if name != f"Notetype {mid}":
            bad.append("notetype name not anonymized")
        bad += R.message_violations(R.NOTETYPE_CONFIG, config or b"", "notetype.config")
    for ord_, name, config in con.execute("select ord, name, config from fields"):
        if name != f"Field {ord_ + 1}":
            bad.append("field name not anonymized")
        bad += R.message_violations(R.FIELD_CONFIG, config or b"", "field.config")
    for ord_, name, config in con.execute("select ord, name, config from templates"):
        if name != f"Card {ord_ + 1}":
            bad.append("template name not anonymized")
        if config:
            bad.append("template config not empty")
    items = {}
    for key, val in con.execute("select key, val from config"):
        try:
            items[key] = json.loads(bytes(val).decode("utf-8"))
        except (ValueError, UnicodeDecodeError, TypeError):
            bad.append("config value not JSON")
            items[key] = None
    bad += R.config_violations(items)
    return bad


def _check_v11(con, conf, models, decks, dconf, tags):
    bad = []
    try:
        conf, models, decks, dconf, tags = (json.loads(x) for x in (conf, models, decks, dconf, tags))
    except (ValueError, TypeError):
        return ["col JSON unreadable"]
    if tags not in ({}, None):
        bad.append("col.tags not empty")
    bad += R.config_violations(conf if isinstance(conf, dict) else {})
    for m in (models or {}).values():
        bad += R.notetype_json_violations(m)
    for d in (decks or {}).values():
        bad += R.deck_json_violations(d)
    for c in (dconf or {}).values():
        bad += R.dconf_json_violations(c)
    return bad


def _check_fushi(con, tables):
    bad = []
    if "fushi_revlog_origin" in tables:
        if _count(con, "select count(*) from fushi_revlog_origin where origin not in ('anki', 'fushi')"):
            bad.append("fushi_revlog_origin holds an unknown origin")
    if "fushi_donation_meta" in tables:
        for key, value in con.execute("select key, value from fushi_donation_meta"):
            if key not in R.FUSHI_META_KEYS or not isinstance(value, str) or not R.FUSHI_META_VALUE.fullmatch(value):
                bad.append("fushi_donation_meta row outside the whitelist")
    return bad


def _check_stub(path):
    """Anki's own `collection.anki2` stub next to a newer collection: no reviews, at most one note."""
    con = sqlite3.connect(R.sqlite_uri(path), uri=True)
    try:
        if _count(con, "select count(*) from revlog") or _count(con, "select count(*) from notes") > 1:
            return ["legacy collection.anki2 next to the collection holds data"]
        return []
    except sqlite3.DatabaseError:
        return ["legacy collection.anki2 unreadable"]
    finally:
        con.close()


def check_package(path, scratch=None):
    """Violations of one file (package, SQLite or zstd collection)."""
    path = Path(path)
    own = scratch is None
    scratch = Path(scratch or tempfile.mkdtemp(prefix="check-revlog-only-"))
    try:
        low = path.name.lower()
        if low.endswith(".revlog"):
            return []
        if low.endswith(".anki21b"):
            db = scratch / "c.sqlite"
            with open(path, "rb") as src, open(db, "wb") as dst:
                zstd_decompress_stream(src, dst)
            return check_sqlite(db)
        if not zipfile.is_zipfile(path):
            return check_sqlite(path)
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if low.endswith(".zip") and not names & set(R.COLLECTION_MEMBERS):
                bad = []
                for k, info in enumerate(zf.infolist()):
                    nested = scratch / f"n{k}.pkg"
                    with zf.open(info) as src, open(nested, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    bad += check_package(nested, scratch)
                    nested.unlink()
                return bad
            return _check_zip(zf, names, scratch)
    finally:
        if own:
            shutil.rmtree(scratch, ignore_errors=True)


def _check_zip(zf, names, scratch):
    bad = [f"unexpected member {'<media file>' if n.isdigit() else repr(n)}" for n in sorted(names)
           if n not in (*R.COLLECTION_MEMBERS, "media", "meta")]
    latest = "collection.anki21b" in names
    if "meta" in names:
        try:
            meta = dict((n, v) for n, w, v in R.parse_message(zf.read("meta")))
        except ValueError:
            meta = {}
        if meta.get(1) not in (1, 2, 3):
            bad.append("meta version unknown")
    if "media" in names:
        raw = zf.read("media")
        try:
            if latest:
                out = io.BytesIO()
                zstd_decompress_stream(io.BytesIO(raw), out)
                entries = [f for f in R.parse_message(out.getvalue()) if f[0] == 1]
                if entries:
                    bad.append("media map lists files")
            elif json.loads(raw.decode("utf-8") or "{}") != {}:
                bad.append("media map lists files")
        except (ValueError, RuntimeError, UnicodeDecodeError):
            bad.append("media map unreadable")
    main = next((n for n in R.COLLECTION_MEMBERS if n in names), None)
    if main is None:
        return bad + ["no collection in package"]
    db = scratch / "main.sqlite"
    with zf.open(main) as src, open(db, "wb") as dst:
        if main.endswith("anki21b"):
            zstd_decompress_stream(src, dst)
        else:
            shutil.copyfileobj(src, dst, 1 << 20)
    bad += check_sqlite(db)
    db.unlink()
    if main != "collection.anki2" and "collection.anki2" in names:
        stub = scratch / "stub.sqlite"
        with zf.open("collection.anki2") as src, open(stub, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        bad += _check_stub(stub)
        stub.unlink()
    return bad


def check_dir(root):
    """Aggregate result over every donation file below root: {files, passed, failed, violations: {msg: files}}."""
    agg = {"files": 0, "passed": 0, "failed": 0, "skipped_revlog": 0, "violations": {}}
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".colpkg", ".apkg", ".zip", ".anki2", ".anki21", ".revlog"):
            continue
        agg["files"] += 1
        if p.suffix.lower() == ".revlog":
            agg["skipped_revlog"] += 1
            continue
        bad = check_package(p)
        agg["failed" if bad else "passed"] += 1
        for b in set(bad):
            agg["violations"][b] = agg["violations"].get(b, 0) + 1
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("packages", nargs="*")
    ap.add_argument("--dir", help="check every package below this folder (prints aggregate counts only)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        import check_revlog_only_selftest as T
        sys.exit(T.main())
    if args.dir:
        agg = check_dir(args.dir)
        print(json.dumps(agg, indent=1))
        sys.exit(1 if agg["failed"] else 0)
    failed = 0
    for p in args.packages:
        bad = check_package(p)
        if bad:
            failed += 1
            print(f"FAIL {p}: {len(bad)} violations")
            for b in bad[:MAX_LISTED]:
                print(f"  - {b}")
        else:
            print(f"OK   {p}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

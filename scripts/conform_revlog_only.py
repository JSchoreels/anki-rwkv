"""Conform donated Anki collections to the revlog-only rules (docs/REVLOG_ONLY_EXPORT.md, revlog-only-v1).

Usage:
  python scripts/conform_revlog_only.py --out D:/anki-rwkv-revlog-only [--workers 4] [--prune] [FOLDER ...]
  python scripts/conform_revlog_only.py --one INPUT --out-file OUT.colpkg     (single file, for tests)

Each donation file of each folder (default: the four donation folders of scripts/publish_donations_page.py) gets one
conformed copy at OUT/<folder name>/<file name>, built from scratch in a new SQLite database (the input is opened
read-only and never modified):
  .apkg / .colpkg / .anki2 / .anki21  -> <name>.colpkg (an existing .colpkg keeps its name): a collection package
       with the same schema as the input. Schema 18: meta v3 + zstd collection.anki21b + empty media map (what Anki
       writes with legacy=False). Schema 11: legacy package, collection.anki21 + "{}" media map.
  .zip of packages -> <name>.zip holding one conformed package per inner package (members keep their names, with
       ".colpkg" appended unless they already end with it), so one-archive donor grouping still works.
  .revlog (Anki's research export: ids and numbers only, already revlog-only) -> copied unchanged.

The donor shared the whole collection, so every card, every revlog row (including rows of deleted cards) and every
note with a card is kept; text is removed column by column as the rules say. After writing, every output is checked
with scripts/check_revlog_only.py, and its revlog rows and card scheduling columns are compared with the input's
(count and sha256 of all rows in id order). A failed check deletes the output and records the failure.

Idempotent and resumable: a state file per input (in %LOCALAPPDATA%/anki-rwkv-donations/revlog-only-state, outside
the repository: it names files) records the input's size, mtime, sha256 and the rules version; an input whose size
and mtime (or else sha256) match is skipped. Parallel-safe: one lock file per output, outputs are written to a
temporary name and renamed. Files modified less than --settle seconds ago are left for the next run. --prune deletes
conformed copies (and state) whose input no longer exists (withdrawn donors), only inside --out.

Memory: rows are copied by SQL (ATTACH, INSERT ... SELECT) and zstd works in 1 MB blocks, so a process stays far
under 1 GB on the largest collections. Stdout carries aggregate counts only, never file or donor names.
"""

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revlog_only_rules as R  # noqa: E402
from donor_inventory import DONATION_SUFFIXES, ZSTD_DLL, _Buf, extract_collection, sha256_file  # noqa: E402

HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "anki-rwkv-donations"
STATE = HOME / "revlog-only-state"
DEFAULT_OUT = Path("D:/anki-rwkv-revlog-only")
CONFORMER_VERSION = 1  # bump when the output for the same input and rules changes
CARD_SCHED = "id, nid, did, ord, mod, usn, type, queue, due, ivl, factor, reps, lapses, left, odue, odid, flags"
REVLOG_COLS = "id, cid, usn, ease, ivl, lastIvl, factor, time, type"


# ---------------------------------------------------------------- zstd (Git for Windows libzstd.dll)

def zstd_compress_stream(src, dst, level=3, chunk=1 << 20):
    lib = ctypes.CDLL(ZSTD_DLL)
    lib.ZSTD_createCCtx.restype = ctypes.c_void_p
    lib.ZSTD_CCtx_setParameter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ZSTD_CCtx_setParameter.restype = ctypes.c_size_t
    lib.ZSTD_compressStream2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Buf), ctypes.POINTER(_Buf), ctypes.c_int]
    lib.ZSTD_compressStream2.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
    cctx = lib.ZSTD_createCCtx()
    lib.ZSTD_CCtx_setParameter(cctx, 100, level)  # ZSTD_c_compressionLevel
    out_mem = ctypes.create_string_buffer(chunk * 2)
    try:
        while True:
            data = src.read(chunk)
            end = not data
            in_mem = ctypes.create_string_buffer(data, len(data)) if data else None
            inb = _Buf(ctypes.cast(in_mem, ctypes.c_void_p) if data else None, len(data), 0)
            while True:
                outb = _Buf(ctypes.cast(out_mem, ctypes.c_void_p), len(out_mem), 0)
                ret = lib.ZSTD_compressStream2(cctx, ctypes.byref(outb), ctypes.byref(inb), 2 if end else 0)
                if lib.ZSTD_isError(ret):
                    raise RuntimeError("zstd compression error")
                dst.write(out_mem.raw[: outb.pos])
                if end and ret == 0:
                    return
                if not end and inb.pos == inb.size:
                    break
    finally:
        lib.ZSTD_freeCCtx(cctx)


def zstd_bytes(data):
    import io
    out = io.BytesIO()
    zstd_compress_stream(io.BytesIO(data), out)
    return out.getvalue()


def write_package(db_path, out_path, v18):
    """Collection package as Anki writes it: schema 18 -> meta v3 + zstd collection.anki21b + zstd empty media map;
    schema 11 -> legacy collection.anki21 (deflated) + "{}" media map."""
    with zipfile.ZipFile(out_path, "w") as zf:
        if v18:
            zf.writestr(zipfile.ZipInfo("meta"), R.META_V3)
            with open(db_path, "rb") as src, zf.open(zipfile.ZipInfo("collection.anki21b"), "w",
                                                     force_zip64=True) as dst:
                zstd_compress_stream(src, dst)
            zf.writestr(zipfile.ZipInfo("media"), zstd_bytes(R.MEDIA_EMPTY_V3))
        else:
            info = zipfile.ZipInfo("collection.anki21")
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(db_path, "rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            zf.writestr(zipfile.ZipInfo("media"), b"{}")


# ---------------------------------------------------------------- the conformed database

def _blank_fields(flds):
    return "\x1f" * flds.count("\x1f") if isinstance(flds, str) else ""


def _rows_digest(con, sql):
    h, n = hashlib.sha256(), 0
    for row in con.execute(sql):
        h.update(repr(row).encode())
        n += 1
    return n, h.hexdigest()


def review_digests(con, schema):
    return {"revlog": _rows_digest(con, f"select {REVLOG_COLS} from {schema}.revlog order by id"),
            "cards": _rows_digest(con, f"select {CARD_SCHED} from {schema}.cards order by id")}


def _collection_id(existing, seed):
    if isinstance(existing, str) and R.UUID4.fullmatch(existing):
        return existing
    return str(uuid.UUID(bytes=hashlib.sha256(f"revlog-only:{seed}".encode()).digest()[:16], version=4))


def _keep_deck_ids(con, all_names, sep):
    """Home and current decks of the cards, their ancestors and deck 1."""
    ids = {r[0] for r in con.execute("select did from src.cards union select odid from src.cards where odid != 0")}
    ids.add(1)
    by_name = {n: d for d, n in all_names.items()}
    for did in list(ids):
        name = all_names.get(did)
        if name is None:
            continue
        parts = name.split(sep)
        for i in range(1, len(parts)):
            pid = by_name.get(sep.join(parts[:i]))
            if pid is not None:
                ids.add(pid)
    return {d for d in ids if d in all_names}


def conform_db(src_path, out_path, seed):
    """Build the conformed SQLite database out_path from src_path (read-only). Returns (v18, stats)."""
    out_path = Path(out_path)
    out_path.unlink(missing_ok=True)
    con = sqlite3.connect(R.sqlite_uri(out_path, readonly=False), uri=True)
    try:
        con.create_collation("unicase", R.unicase)
        con.create_function("blank_fields", 1, _blank_fields, deterministic=True)
        con.create_function("card_data", 1, R.clean_card_data, deterministic=True)
        con.execute("pragma journal_mode = off")
        con.execute("pragma synchronous = off")
        con.execute("pragma page_size = 4096")
        con.execute("attach database ? as src", (R.sqlite_uri(src_path),))
        v18 = R.is_v18(con, "src")
        ddl = R.DDL_V18 if v18 else R.DDL_V11
        for sql in ddl.values():
            con.execute(sql)
        src_tables = {r[0] for r in con.execute("select name from src.sqlite_master where type='table'")}
        con.execute(f"insert into revlog select {REVLOG_COLS} from src.revlog")
        con.execute(f"insert into cards select {CARD_SCHED}, card_data(data) from src.cards")
        con.execute(f"insert into notes select id, cast(id as text), mid, mod, usn, '', blank_fields(flds), '', "
                    f"{R.EMPTY_CSUM}, 0, '' from src.notes where id in (select nid from src.cards)")
        mids = {r[0] for r in con.execute("select distinct mid from notes")}
        col = con.execute("select id, crt, mod, scm, ver, dty, usn, ls, conf, models, decks, dconf, tags "
                          "from src.col").fetchone()
        if v18:
            _conform_v18_tables(con, mids, seed)
            con.execute("insert into col values (?,?,?,?,?,?,?,?,'','','','','')", col[:8])
        else:
            conf, models, decks, dconf = _conform_v11_json(con, col, mids, seed)
            con.execute("insert into col values (?,?,?,?,?,?,?,?,?,?,?,?,'{}')",
                        (*col[:8], json.dumps(conf), json.dumps(models), json.dumps(decks), json.dumps(dconf)))
        fushi = _copy_fushi(con, src_tables)
        for sql in (R.INDEXES_V18 if v18 else R.INDEXES_COMMON):
            con.execute(sql)
        con.commit()
        stats = {"v18": v18, "fushi_tables": fushi,
                 "notes_dropped_without_cards": con.execute(
                     "select count(*) from src.notes where id not in (select nid from src.cards)").fetchone()[0],
                 "revlog_rows_without_card": con.execute(
                     "select count(*) from revlog where cid not in (select id from cards)").fetchone()[0],
                 "input": review_digests(con, "src"), "output": review_digests(con, "main")}
        con.execute("detach database src")
        return v18, stats
    finally:
        con.close()


def _proto_rows(con, sql):
    return [list(r) for r in con.execute(sql)]


def _conform_v18_tables(con, mids, seed):
    # decks
    rows = {r[0]: r for r in con.execute("select id, name, mtime_secs, usn, common, kind from src.decks")}
    names = {d: r[1] for d, r in rows.items()}
    keep = _keep_deck_ids(con, names, "\x1f")
    anon = R.deck_display_names({d: names[d] for d in keep}, "\x1f")
    presets = {1}
    for d in sorted(keep):
        _, _, mtime, usn, common, kind = rows[d]
        kind = R.clean_message(R.DECK_KIND, kind or b"")
        for num, wire, value in R.parse_message(kind):
            if num == 1:  # normal deck: config_id
                presets.update(v for n, w, v in R.parse_message(value) if n == 1 and w == R.VARINT)
        con.execute("insert into decks values (?,?,?,?,?,?)",
                    (d, anon[d], mtime, usn, R.clean_message(R.DECK_COMMON, common or b""), kind))
    # presets
    for pid in sorted(presets):
        r = con.execute("select id, mtime_secs, usn, config from src.deck_config where id = ?", (pid,)).fetchone()
        if r:
            con.execute("insert into deck_config values (?,?,?,?,?)",
                        (r[0], f"Preset {r[0]}", r[1], r[2], R.clean_message(R.DECK_CONFIG, r[3] or b"")))
    # note types, fields, templates
    for mid in sorted(mids):
        r = con.execute("select id, mtime_secs, usn, config from src.notetypes where id = ?", (mid,)).fetchone()
        if not r:
            continue
        con.execute("insert into notetypes values (?,?,?,?,?)",
                    (mid, f"Notetype {mid}", r[1], r[2], R.clean_message(R.NOTETYPE_CONFIG, r[3] or b"")))
        for ntid, ord_, config in con.execute("select ntid, ord, config from src.fields where ntid = ?", (mid,)):
            con.execute("insert into fields values (?,?,?,?)",
                        (ntid, ord_, f"Field {ord_ + 1}", R.clean_message(R.FIELD_CONFIG, config or b"")))
        con.execute("insert into templates select ntid, ord, 'Card ' || (ord + 1), mtime_secs, usn, x'' "
                    "from src.templates where ntid = ?", (mid,))
    # config
    items = {}
    for key, val in con.execute("select key, val from src.config"):
        try:
            items[key] = json.loads(bytes(val).decode("utf-8"))
        except (ValueError, UnicodeDecodeError, TypeError):
            pass
    kept = R.clean_config(items)
    kept[R.COLLECTION_ID_KEY] = _collection_id(items.get(R.COLLECTION_ID_KEY), seed)
    kept[R.RULES_KEY] = R.RULES_VERSION
    con.executemany("insert into config values (?, 0, 0, ?)",
                    [(k, json.dumps(v, separators=(",", ":")).encode()) for k, v in sorted(kept.items())])


def _loads(text):
    try:
        obj = json.loads(text) if text else {}
    except (ValueError, TypeError):
        obj = {}
    return obj if isinstance(obj, dict) else {}


def _conform_v11_json(con, col, mids, seed):
    conf, models, decks, dconf = (_loads(col[i]) for i in (8, 9, 10, 11))
    names = {}
    for k, d in decks.items():
        try:
            names[int(k)] = d.get("name", "") if isinstance(d, dict) else ""
        except ValueError:
            continue
    keep = _keep_deck_ids(con, names, "::")
    anon = R.deck_display_names({d: names[d] for d in keep}, "::")
    out_decks, presets = {}, {1}
    for k, d in decks.items():
        try:
            did = int(k)
        except ValueError:
            continue
        if did not in keep or not isinstance(d, dict):
            continue
        out_decks[k] = R.clean_deck_json(d, anon[did])
        if not d.get("dyn") and isinstance(d.get("conf"), (int, str)):
            try:
                presets.add(int(d["conf"]))
            except ValueError:
                pass
    out_dconf = {k: R.clean_dconf_json(c) for k, c in dconf.items()
                 if isinstance(c, dict) and k.lstrip("-").isdigit() and int(k) in presets}
    out_models = {k: R.clean_notetype_json(m) for k, m in models.items()
                  if isinstance(m, dict) and k.lstrip("-").isdigit() and int(k) in mids}
    kept = R.clean_config(conf)
    kept[R.COLLECTION_ID_KEY] = _collection_id(conf.get(R.COLLECTION_ID_KEY), seed)
    kept[R.RULES_KEY] = R.RULES_VERSION
    return kept, out_models, out_decks, out_dconf


def _copy_fushi(con, src_tables):
    copied = []
    if "fushi_revlog_origin" in src_tables:
        con.execute(R.FUSHI_DDL["fushi_revlog_origin"])
        con.execute("insert into fushi_revlog_origin select id, origin from src.fushi_revlog_origin "
                    "where id in (select id from revlog) and origin in ('anki', 'fushi')")
        copied.append("fushi_revlog_origin")
    if "fushi_donation_meta" in src_tables:
        con.execute(R.FUSHI_DDL["fushi_donation_meta"])
        for key, value in con.execute("select key, value from src.fushi_donation_meta").fetchall():
            if key in R.FUSHI_META_KEYS and isinstance(value, str) and R.FUSHI_META_VALUE.fullmatch(value):
                con.execute("insert into fushi_donation_meta values (?, ?)", (key, value))
        copied.append("fushi_donation_meta")
    return copied


def conform_collection(src_sqlite, out_pkg, scratch, seed):
    """src SQLite -> checked package at out_pkg (via a temp file). Returns stats; raises on any failure."""
    import check_revlog_only as C
    db = Path(scratch) / f"conf-{os.getpid()}-{uuid.uuid4().hex[:8]}.sqlite"
    tmp = Path(str(out_pkg) + f".tmp{os.getpid()}")
    try:
        v18, stats = conform_db(src_sqlite, db, seed)
        if stats["input"] != stats["output"]:
            raise RuntimeError("review data differs between input and output")
        bad = C.check_sqlite(db)
        if bad:
            raise RuntimeError(f"conformed database breaks the rules: {bad[:3]}")
        write_package(db, tmp, v18)
        bad = C.check_package(tmp)
        if bad:
            raise RuntimeError(f"conformed package breaks the rules: {bad[:3]}")
        os.replace(tmp, out_pkg)
        stats["db_bytes"] = db.stat().st_size
        return stats
    finally:
        db.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- donation files

def output_name(name):
    low = name.lower()
    if low.endswith((".colpkg", ".zip", ".revlog")):
        return name
    return name + ".colpkg"


def conform_file(entry, out_file, scratch):
    """Conform one donation file. Returns (kind, [per-collection stats])."""
    entry, out_file = Path(entry), Path(out_file)
    low = entry.name.lower()
    sha = sha256_file(entry)
    if low.endswith(".revlog"):
        tmp = Path(str(out_file) + f".tmp{os.getpid()}")
        shutil.copyfile(entry, tmp)
        os.replace(tmp, out_file)
        return "revlog", sha, []
    if low.endswith((".anki2", ".anki21")):
        return "sqlite", sha, [conform_collection(entry, out_file, scratch, sha)]
    if low.endswith((".apkg", ".colpkg")):
        with zipfile.ZipFile(entry) as zf:
            path, _inner = extract_collection(zf, Path(scratch), f"x{os.getpid()}")
        if path is None:
            raise RuntimeError("no collection in package")
        try:
            return "package", sha, [conform_collection(path, out_file, scratch, sha)]
        finally:
            Path(path).unlink(missing_ok=True)
    if low.endswith(".zip"):
        stats = []
        tmpzip = Path(str(out_file) + f".tmp{os.getpid()}")
        try:
            with zipfile.ZipFile(entry) as outer, zipfile.ZipFile(tmpzip, "w") as out:
                for k, info in enumerate(outer.infolist()):
                    if not info.filename.lower().endswith((".apkg", ".colpkg")):
                        continue
                    nested = Path(scratch) / f"n{os.getpid()}-{k}.pkg"
                    pkg = Path(scratch) / f"o{os.getpid()}-{k}.colpkg"
                    try:
                        with outer.open(info) as src, open(nested, "wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
                        nsha = sha256_file(nested)
                        with zipfile.ZipFile(nested) as zf:
                            path, _inner = extract_collection(zf, Path(scratch), f"x{os.getpid()}-{k}")
                        if path is None:
                            continue
                        try:
                            stats.append(conform_collection(path, pkg, scratch, nsha))
                        finally:
                            Path(path).unlink(missing_ok=True)
                        out.write(pkg, output_name(info.filename), compress_type=zipfile.ZIP_STORED)
                    finally:
                        nested.unlink(missing_ok=True)
                        pkg.unlink(missing_ok=True)
            os.replace(tmpzip, out_file)
        finally:
            tmpzip.unlink(missing_ok=True)
        return "zip", sha, stats
    raise RuntimeError("unsupported file type")


def _state_path(state_dir, folder_name, name):
    return Path(state_dir) / folder_name / (name + ".json")


def _up_to_date(entry, out_file, state_file):
    if not out_file.exists() or not state_file.exists():
        return False, None
    try:
        st = json.loads(state_file.read_text(encoding="utf-8"))
    except ValueError:
        return False, None
    if st.get("rules") != R.RULES_VERSION or st.get("conformer") != CONFORMER_VERSION or st.get("status") != "ok":
        return False, None
    s = entry.stat()
    if st.get("size") == s.st_size and st.get("mtime_ns") == s.st_mtime_ns:
        return True, None
    sha = sha256_file(entry)
    if sha == st.get("sha256"):
        st.update(size=s.st_size, mtime_ns=s.st_mtime_ns)
        _write_json(state_file, st)
        return True, sha
    return False, sha


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _lock(path, stale_s=6 * 3600):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - path.stat().st_mtime < stale_s:
            return False
        path.unlink(missing_ok=True)
        return _lock(path, stale_s)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def process_entry(entry, out_dir, settle, state_dir=None):
    """Worker: conform one donation file if needed. Returns an aggregate-only result dict."""
    entry, out_dir = Path(entry), Path(out_dir)
    folder_name = entry.parent.name
    out_file = out_dir / folder_name / output_name(entry.name)
    state_file = _state_path(state_dir or STATE, folder_name, entry.name)
    s = entry.stat()
    if time.time() - s.st_mtime < settle:
        return {"status": "settling"}
    ok, _ = _up_to_date(entry, out_file, state_file)
    if ok:
        return {"status": "up_to_date", "in_bytes": s.st_size, "out_bytes": out_file.stat().st_size}
    lock = out_file.with_name(out_file.name + ".lock")
    if not _lock(lock):
        return {"status": "locked"}
    t0 = time.time()
    scratch = Path(tempfile.mkdtemp(prefix="revlog-only-", dir=str(HOME)))
    try:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        kind, sha, stats = conform_file(entry, out_file, scratch)
        state = {"status": "ok", "rules": R.RULES_VERSION, "conformer": CONFORMER_VERSION, "input": str(entry),
                 "output": str(out_file), "size": s.st_size, "mtime_ns": s.st_mtime_ns, "sha256": sha, "kind": kind,
                 "out_bytes": out_file.stat().st_size, "seconds": round(time.time() - t0, 1), "collections": stats,
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _write_json(state_file, state)
        return {"status": "conformed", "kind": kind, "in_bytes": s.st_size, "out_bytes": state["out_bytes"],
                "collections": len(stats), "v11": sum(1 for x in stats if not x["v18"]),
                "revlog_rows": sum(x["output"]["revlog"][0] for x in stats),
                "cards": sum(x["output"]["cards"][0] for x in stats),
                "deleted_card_rows": sum(x["revlog_rows_without_card"] for x in stats),
                "seconds": state["seconds"], "peak_gb": _peak_gb()}
    except Exception as e:  # noqa: BLE001 (recorded per file, aggregate on stdout)
        out_file.unlink(missing_ok=True)
        _write_json(state_file, {"status": "failed", "rules": R.RULES_VERSION, "conformer": CONFORMER_VERSION,
                                 "input": str(entry), "error": f"{type(e).__name__}: {e}"[:500],
                                 "size": s.st_size, "mtime_ns": s.st_mtime_ns})
        return {"status": "failed", "error": type(e).__name__, "in_bytes": s.st_size}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        lock.unlink(missing_ok=True)


def _peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**30, 3)
    except Exception:  # noqa: BLE001
        return None


def donation_entries(folder):
    return [e for e in sorted(Path(folder).iterdir()) if e.is_file() and e.suffix.lower() in DONATION_SUFFIXES]


def prune(folders, out_dir, state_dir=None):
    """Delete conformed copies (and their state) whose input file no longer exists. Only touches out_dir/STATE."""
    removed = 0
    for folder in folders:
        folder = Path(folder)
        sub = Path(out_dir) / folder.name
        if not folder.is_dir() or not sub.is_dir():
            continue
        wanted = {output_name(e.name) for e in donation_entries(folder)}
        for f in sub.iterdir():
            if f.is_file() and f.suffix.lower() in DONATION_SUFFIXES and f.name not in wanted:
                f.unlink()
                removed += 1
        sdir = Path(state_dir or STATE) / folder.name
        if sdir.is_dir():
            names = {e.name for e in donation_entries(folder)}
            for s in sdir.glob("*.json"):
                if s.name[:-5] not in names:
                    s.unlink()
    return removed


def run(folders, out_dir, workers=4, settle=120, do_prune=False, quiet=False, state_dir=None):
    """Conform every donation file of the folders. Returns aggregate counts (no names)."""
    t0 = time.time()
    HOME.mkdir(parents=True, exist_ok=True)
    entries = [e for f in folders if Path(f).is_dir() for e in donation_entries(f)]
    agg = {"files": len(entries), "conformed": 0, "up_to_date": 0, "failed": 0, "settling": 0, "locked": 0,
           "collections": 0, "v11_collections": 0, "revlog_rows": 0, "cards": 0, "deleted_card_rows": 0,
           "in_bytes": 0, "out_bytes": 0, "max_worker_peak_gb": 0.0, "errors": {}}
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(process_entry, str(e), str(out_dir), settle, str(state_dir or STATE)) for e in entries]
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                r = {"status": "failed", "error": type(e).__name__}
            st = r["status"]
            agg[st] = agg.get(st, 0) + 1
            if st == "failed":
                agg["errors"][r["error"]] = agg["errors"].get(r["error"], 0) + 1
            agg["in_bytes"] += r.get("in_bytes", 0) if st in ("conformed", "up_to_date") else 0
            agg["out_bytes"] += r.get("out_bytes", 0)
            if st == "conformed":
                agg["collections"] += r["collections"]
                agg["v11_collections"] += r["v11"]
                for k in ("revlog_rows", "cards", "deleted_card_rows"):
                    agg[k] += r[k]
                agg["max_worker_peak_gb"] = max(agg["max_worker_peak_gb"], r.get("peak_gb") or 0)
            done += 1
            if not quiet and (done % 100 == 0 or done == len(futs)):
                print(f"[conform] {done}/{len(futs)} files, {agg['conformed']} conformed, {agg['failed']} failed, "
                      f"{time.time() - t0:.0f} s", flush=True)
    if do_prune:
        agg["pruned"] = prune(folders, out_dir, state_dir)
    agg["seconds"] = round(time.time() - t0, 1)
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="*", help="donation folders (default: the four donation folders)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output root (outside Dropbox and the repository)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settle", type=int, default=120, help="skip files modified less than this many seconds ago")
    ap.add_argument("--prune", action="store_true", help="delete conformed copies whose input no longer exists")
    ap.add_argument("--one", help="conform a single file (tests); needs --out-file")
    ap.add_argument("--out-file")
    args = ap.parse_args()
    if args.one:
        scratch = Path(tempfile.mkdtemp(prefix="revlog-only-"))
        try:
            kind, _sha, stats = conform_file(args.one, args.out_file, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        print(json.dumps({"kind": kind, "collections": len(stats)}))
        return
    if args.folders:
        folders = args.folders
    else:
        from publish_donations_page import DEFAULT_FOLDERS
        folders = [str(f) for f in DEFAULT_FOLDERS]
    out = Path(args.out).resolve()
    for f in folders:
        if Path(f).resolve() in (out, *out.parents) or out in (Path(f).resolve(), *Path(f).resolve().parents):
            sys.exit("--out must not be inside a donation folder (or contain one)")
    print(json.dumps(run(folders, out, args.workers, args.settle, args.prune), indent=1))


if __name__ == "__main__":
    main()

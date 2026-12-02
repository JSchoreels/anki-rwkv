"""Conform donated Anki collections to the revlog-only rules (docs/REVLOG_ONLY_EXPORT.md, revlog-only-v1).

Usage:
  python scripts/conform_revlog_only.py --out D:/anki-rwkv-revlog-only [--workers 4] [--prune] [FOLDER ...]
  python scripts/conform_revlog_only.py --one INPUT --out-file OUT.colpkg     (single file, for tests)

Each donation file of each folder (default: the original donation folders, publish_donations_page.ORIGINAL_FOLDERS)
gets one conformed copy with the SAME file name at OUT/<folder name>/<file name>, built from scratch in a new SQLite
database (the input is opened read-only and never modified), with the input's creation and modification times:
  .apkg / .colpkg -> a collection package with the input's schema. Schema 18: meta v3 + zstd collection.anki21b +
       empty media map (what Anki writes with legacy=False). Schema 11: legacy package, collection.anki21 + "{}".
  .anki2 / .anki21 (bare SQLite) -> the bare conformed SQLite database.
  .zip of packages -> a .zip holding one conformed package per inner package (same member names).
  .revlog (Anki's research export: ids and numbers only, already revlog-only) -> copied unchanged.
The Fushi feed state (_fushi_batches.json) is copied next to the copies. Same names and times mean the inventory
(scripts/donations_incremental.py) reads the conformed folders exactly as it read the originals: labels, Fushi donor
ids, one-archive grouping and upload times are unchanged.

The donor shared the whole collection, so every card, every revlog row (including rows of deleted cards) and every
note with a card is kept; text is removed column by column as the rules say. After writing, every output is checked
with scripts/check_revlog_only.py, and its revlog rows and card scheduling columns are compared with the input's
(count and sha256 of all rows in id order). A failed check deletes the output and records the failure.

Idempotent and resumable: a state file per input (in %LOCALAPPDATA%/anki-rwkv-donations/revlog-only-state, outside
the repository: it names files) records the input's size, mtime, sha256 and the rules version; an input whose size
and mtime (or else sha256) match is skipped. Parallel-safe: one lock file per output, outputs are written to a
temporary name and renamed. Files modified less than --settle seconds ago are left for the next run. --prune deletes
the copies (and state) of withdrawn Fushi donors, only inside --out; a copy whose original was deleted is kept (the
originals will be removed once conformed), unless --prune-missing.

Collection Archive (user 12-02, scripts/archive_donations.py): in the three non-Fushi folders each original moves to
--archive-root/<folder name>/<file name> and its verified copy takes its place; the state record gets an "archive"
block. Such a placed copy (same size and mtime as placed, or else the placed SHA-256 plus the donationCampaignRules
marker) is never conformed as a new donation: the conformer reads the archived original instead, so the record keeps
the original's hash. A name whose original sits in the archive is never pruned, not even with --prune-missing.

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
DEFAULT_OUT = Path("D:/anki-rwkv-revlog-only")  # = publish_donations_page.CONFORMED_ROOT
CONFORMER_VERSION = 4  # bump when the output for the same input and rules changes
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


def conform_collection(src_sqlite, out_pkg, scratch, seed, plain=False):
    """src SQLite -> checked package at out_pkg (via a temp file; plain=True writes the bare SQLite database instead,
    for .anki2 / .anki21 inputs). Returns stats; raises on any failure."""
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
        stats["db_bytes"] = db.stat().st_size
        if plain:
            shutil.copyfile(db, tmp)  # the scratch folder can be on another drive than the output
        else:
            write_package(db, tmp, v18)
        bad = C.check_package(tmp)
        if bad:
            raise RuntimeError(f"conformed output breaks the rules: {bad[:3]}")
        os.replace(tmp, out_pkg)
        return stats
    finally:
        db.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- donation files

def output_name(name):
    """The conformed copy keeps the input's file name, so labels, Fushi donor ids (file stems), one-archive grouping
    and the inventory's per-file history keep working unchanged on the conformed folder."""
    return name


FUSHI_STATE = "_fushi_batches.json"  # Fushi feed state (donor id -> version); the inventory reads arrival times there


def copy_file_times(src, dst):
    """Give dst the creation and modification times of src (the inventory dates an upload by its creation time)."""
    st = os.stat(src)
    os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    if os.name != "nt":
        return
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                                ctypes.c_uint32, ctypes.c_void_p]
    k32.SetFileTime.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k32.CreateFileW(str(dst), 0x100, 0x7, None, 3, 0x02000000, None)  # FILE_WRITE_ATTRIBUTES, OPEN_EXISTING
    if h in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_last_error(), "CreateFileW failed")
    try:
        birth_ns = getattr(st, "st_birthtime_ns", None) or int(getattr(st, "st_birthtime", st.st_ctime) * 1e9)
        ft = lambda ns: ctypes.c_uint64(ns // 100 + 116444736000000000)  # noqa: E731 (FILETIME ticks)
        created, modified = ft(birth_ns), ft(st.st_mtime_ns)
        if not k32.SetFileTime(h, ctypes.byref(created), None, ctypes.byref(modified)):
            raise OSError(ctypes.get_last_error(), "SetFileTime failed")
    finally:
        k32.CloseHandle(h)


def sync_state_files(folders, out_dir):
    """Copy each folder's Fushi feed state next to the conformed copies (atomic; only when it changed)."""
    for folder in folders:
        src = Path(folder) / FUSHI_STATE
        if not src.is_file():
            continue
        dst = Path(out_dir) / Path(folder).name / FUSHI_STATE
        data = src.read_bytes()
        if dst.is_file() and dst.read_bytes() == data:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(dst) + f".tmp{os.getpid()}")
        tmp.write_bytes(data)
        os.replace(tmp, dst)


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
        return "sqlite", sha, [conform_collection(entry, out_file, scratch, sha, plain=True)]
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


def _read_state(state_file):
    try:
        return json.loads(Path(state_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def output_matches_state(out_file, state):
    """Whether the conformed copy at out_file is the exact file the conformer wrote and checked: its state record is
    "ok" for the current rules and its output_sha256 equals the file's SHA-256. Fails closed: a record without the
    hash (written before conformer version 4) or a copy replaced after the record was written is refused."""
    want = state.get("output_sha256") if isinstance(state, dict) else None
    if state.get("status") != "ok" or state.get("rules") != R.RULES_VERSION or not isinstance(want, str):
        return False
    try:
        return sha256_file(out_file) == want.lower()
    except OSError:
        return False


ARCHIVE_KEY = "archive"  # state block written by scripts/archive_donations.py when the original moved to the archive


def _marker_sqlite(db):
    con = sqlite3.connect(R.sqlite_uri(db), uri=True)
    try:
        if R.is_v18(con):
            row = con.execute("select val from config where key = ?", (R.RULES_KEY,)).fetchone()
            return json.loads(bytes(row[0]).decode("utf-8")) if row else None
        row = con.execute("select conf from col").fetchone()
        conf = json.loads(row[0]) if row and row[0] else {}
        return conf.get(R.RULES_KEY) if isinstance(conf, dict) else None
    except (sqlite3.DatabaseError, ValueError, TypeError, UnicodeDecodeError):
        return None
    finally:
        con.close()


def rules_markers(path, scratch, name=None):
    """The donationCampaignRules value of every collection in a donation file (a .zip: of each inner package); None
    for a collection without it. A .revlog research export holds no collection: []. The file kind comes from `name`
    (default: the path's own name; a staging file passes the donation's name)."""
    path, scratch = Path(path), Path(scratch)
    low = (name or path.name).lower()
    if low.endswith(".revlog"):
        return []
    if low.endswith((".anki2", ".anki21")):
        return [_marker_sqlite(path)]

    def from_package(pkg, tag):
        with zipfile.ZipFile(pkg) as zf:
            db, _inner = extract_collection(zf, scratch, tag)
        if db is None:
            return None
        try:
            return _marker_sqlite(db)
        finally:
            Path(db).unlink(missing_ok=True)

    if low.endswith((".apkg", ".colpkg")):
        return [from_package(path, f"m{os.getpid()}")]
    if low.endswith(".zip"):
        out = []
        with zipfile.ZipFile(path) as outer:
            for k, info in enumerate(outer.infolist()):
                if not info.filename.lower().endswith((".apkg", ".colpkg")):
                    continue
                nested = scratch / f"mn{os.getpid()}-{k}.pkg"
                try:
                    with outer.open(info) as src, open(nested, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    out.append(from_package(nested, f"m{os.getpid()}-{k}"))
                finally:
                    nested.unlink(missing_ok=True)
        return out
    return [None]


def has_rules_marker(path, name=None):
    """Every collection of the file carries donationCampaignRules = the current rules version (and there is one)."""
    HOME.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="revlog-only-marker-", dir=str(HOME)))
    try:
        found = rules_markers(path, scratch, name)
        return bool(found) and all(v == R.RULES_VERSION for v in found)
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError):
        return False
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def archived_source(entry, state, deep=True):
    """What the donation file `entry` is, for a state record that scripts/archive_donations.py marked as archived
    (the original moved to the Collection Archive, its revlog-only copy placed under the same name). Returns
    (kind, archive path):
      ("none", None)      the record has no archive block: entry is an original in place (the usual case)
      ("copy", path)      entry is the placed copy: same size and mtime as placed, or else (deep) its SHA-256 is the
                          placed one AND it carries the donationCampaignRules marker; path = the archived original
      ("original", None)  entry is the original itself again (size and mtime, or SHA-256, of the record's input)
      ("unknown", None)   not deep and the stat check is not enough (the conformer then looks deeper)
      ("conflict", None)  an unknown file under an archived name, or the archived original is gone: never conformed
                          (that would replace the record that maps the original's hash to its copy)."""
    a = state.get(ARCHIVE_KEY) if isinstance(state, dict) else None
    if not isinstance(a, dict) or not isinstance(a.get("path"), str):
        return "none", None
    s = Path(entry).stat()
    if not (s.st_size == a.get("placed_size") and s.st_mtime_ns == a.get("placed_mtime_ns")):
        if s.st_size == state.get("size") and s.st_mtime_ns == state.get("mtime_ns"):
            return "original", None
        if not deep:
            return "unknown", None
        sha = sha256_file(entry)
        if sha == state.get("sha256"):
            return "original", None
        if sha != a.get("placed_sha256") or not has_rules_marker(entry):
            return "conflict", None
    arch = Path(a["path"])
    return ("copy", arch) if arch.is_file() else ("conflict", None)


def _failed_before(entry, state_file):
    """The same input (size and mtime) already failed with the current rules: not retried (use --retry-failed)."""
    st, s = _read_state(state_file), entry.stat()
    return (st.get("status") == "failed" and st.get("rules") == R.RULES_VERSION
            and st.get("conformer") == CONFORMER_VERSION and st.get("size") == s.st_size
            and st.get("mtime_ns") == s.st_mtime_ns)


def _up_to_date(entry, out_file, state_file):
    if not out_file.exists() or not state_file.exists():
        return False, None
    st = _read_state(state_file)
    if st.get("rules") != R.RULES_VERSION or st.get("conformer") != CONFORMER_VERSION or st.get("status") != "ok":
        return False, None
    # a record without the copy's hash, or a copy whose size changed since, is not trusted: conform again
    if not st.get("output_sha256") or out_file.stat().st_size != st.get("out_bytes"):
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


def process_entry(entry, out_dir, settle, state_dir=None, retry_failed=False):
    """Worker: conform one donation file if needed. Returns an aggregate-only result dict."""
    entry, out_dir = Path(entry), Path(out_dir)
    folder_name = entry.parent.name
    out_file = out_dir / folder_name / output_name(entry.name)
    state_file = _state_path(state_dir or STATE, folder_name, entry.name)
    if time.time() - entry.stat().st_mtime < settle:
        return {"status": "settling"}
    # a revlog-only copy that scripts/archive_donations.py placed under the original's name is never conformed as a
    # new donation: its source is the archived original (same bytes, hash and times as when it arrived)

    def decide():
        prior = _read_state(state_file)
        akind, archived = archived_source(entry, prior)
        if akind == "conflict":
            return {"status": "failed", "error": "ArchivedNameReused", "in_bytes": 0}  # record left as it is
        block = prior.get(ARCHIVE_KEY) if akind in ("copy", "original") else None
        if akind == "copy":
            e = entry.stat()
            if (e.st_size, e.st_mtime_ns) != (block.get("placed_size"), block.get("placed_mtime_ns")):
                block = dict(block, placed_size=e.st_size, placed_mtime_ns=e.st_mtime_ns)
                _write_json(state_file, dict(prior, **{ARCHIVE_KEY: block}))  # verified by hash + marker
        src = archived if akind == "copy" else entry
        st = src.stat()
        if not retry_failed and _failed_before(src, state_file):
            return {"status": "failed_before", "in_bytes": st.st_size}
        ok, _ = _up_to_date(src, out_file, state_file)
        if ok:
            return {"status": "up_to_date", "in_bytes": st.st_size, "out_bytes": out_file.stat().st_size}
        return src, st, block, prior

    d = decide()
    if isinstance(d, dict):
        return d
    lock = out_file.with_name(out_file.name + ".lock")
    if not _lock(lock):
        return {"status": "locked"}
    try:
        d = decide()  # again under the lock: an archive move may have finished in between
    except BaseException:
        lock.unlink(missing_ok=True)
        raise
    if isinstance(d, dict):
        lock.unlink(missing_ok=True)
        return d
    source, s, archive_block, prior = d
    t0 = time.time()
    scratch = Path(tempfile.mkdtemp(prefix="revlog-only-", dir=str(HOME)))
    try:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        kind, sha, stats = conform_file(source, out_file, scratch)
        copy_file_times(source, out_file)
        out_sha = sha256_file(out_file)  # the final file at its final path, after the rename
        # "input" stays the arrival path (its file name is the consent key of scripts/dx_export.py)
        state = {"status": "ok", "rules": R.RULES_VERSION, "conformer": CONFORMER_VERSION, "input": str(entry),
                 "output": str(out_file), "size": s.st_size, "mtime_ns": s.st_mtime_ns, "sha256": sha, "kind": kind,
                 "out_bytes": out_file.stat().st_size, "output_sha256": out_sha, "seconds": round(time.time() - t0, 1), "collections": stats,
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if archive_block:
            state[ARCHIVE_KEY] = archive_block
        _write_json(state_file, state)
        return {"status": "conformed", "kind": kind, "in_bytes": s.st_size, "out_bytes": state["out_bytes"],
                "collections": len(stats), "v11": sum(1 for x in stats if not x["v18"]),
                "revlog_rows": sum(x["output"]["revlog"][0] for x in stats),
                "cards": sum(x["output"]["cards"][0] for x in stats),
                "deleted_card_rows": sum(x["revlog_rows_without_card"] for x in stats),
                "seconds": state["seconds"], "peak_gb": _peak_gb()}
    except Exception as e:  # noqa: BLE001 (recorded per file, aggregate on stdout)
        out_file.unlink(missing_ok=True)
        failed = {"status": "failed", "rules": R.RULES_VERSION, "conformer": CONFORMER_VERSION,
                  "input": str(entry), "error": f"{type(e).__name__}: {e}"[:500],
                  "size": s.st_size, "mtime_ns": s.st_mtime_ns}
        if archive_block:  # keep the link to the archived original (and its hash) for the next try
            failed.update({ARCHIVE_KEY: archive_block, "sha256": prior.get("sha256")})
        _write_json(state_file, failed)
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


def _withdrawn(folder, all_missing):
    """Copies to delete among those whose original is gone. The originals are kept only for a while (user 12-02: they
    will be deleted once conformed), so a missing original alone never deletes its copy. A copy goes when its donor
    withdrew: in a folder synced from the Fushi feed, a donor that the feed state no longer lists (fetch_fushi_batch.py
    removes withdrawn donors from it); elsewhere only with --prune-missing (a withdrawal handled by hand)."""
    if all_missing:
        return lambda name: True
    try:
        donors = json.loads((folder / FUSHI_STATE).read_text(encoding="utf-8")).get("donors")
    except (OSError, ValueError):
        return lambda name: False
    if not isinstance(donors, dict):
        return lambda name: False
    return lambda name: Path(name).stem not in donors


def present_names(folder, archive_root=None):
    """Names of the donation files of a folder, plus those whose original sits in the Collection Archive
    (archive_root/<folder name>/): a moved original is not a withdrawal (scripts/archive_donations.py)."""
    folder = Path(folder)
    names = {e.name for e in donation_entries(folder)} if folder.is_dir() else set()
    if archive_root is not None and (Path(archive_root) / folder.name).is_dir():
        names |= {e.name for e in donation_entries(Path(archive_root) / folder.name)}
    return names


def prune(folders, out_dir, state_dir=None, all_missing=False, archive_root=None):
    """Delete the conformed copies (and their state) of withdrawn donations (see _withdrawn). Only touches out_dir
    and the state folder, never the original folders. A name present in the folder or in its archive subfolder is
    never withdrawn, even with all_missing (a withdrawal by hand deletes both the main-folder file and the archived
    original first)."""
    removed = 0
    for folder in folders:
        folder = Path(folder)
        sub = Path(out_dir) / folder.name
        if not folder.is_dir() or not sub.is_dir():
            continue
        gone = _withdrawn(folder, all_missing)
        names = present_names(folder, archive_root)
        wanted = {output_name(n) for n in names}
        for f in sub.iterdir():
            if f.is_file() and f.suffix.lower() in DONATION_SUFFIXES and f.name not in wanted and gone(f.name):
                f.unlink()
                removed += 1
        sdir = Path(state_dir or STATE) / folder.name
        if sdir.is_dir():
            for s in sdir.glob("*.json"):
                if s.name[:-5] not in names and gone(s.name[:-5]):
                    s.unlink()
    return removed


def pending(folders, out_dir, settle=120, state_dir=None, archive_root=None):
    """Settled inputs whose conformed copy is missing or stale, plus copies whose input is gone (stat only). A copy
    placed by scripts/archive_donations.py is judged by its archived original."""
    n, now = 0, time.time()
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        names = {output_name(x) for x in present_names(folder, archive_root)}
        for e in donation_entries(folder):
            s = e.stat()
            if now - s.st_mtime < settle:
                continue
            state_file = _state_path(state_dir or STATE, folder.name, e.name)
            st = _read_state(state_file)
            kind, archived = archived_source(e, st, deep=False)
            if kind in ("unknown", "conflict"):
                n += 1
                continue
            if kind == "copy":
                s = archived.stat()
            same = st.get("size") == s.st_size and st.get("mtime_ns") == s.st_mtime_ns and                 st.get("rules") == R.RULES_VERSION and st.get("conformer") == CONFORMER_VERSION
            if not same or (st.get("status") == "ok" and not (Path(out_dir) / folder.name / output_name(e.name)).exists()):
                n += 1
        sub = Path(out_dir) / folder.name
        gone = _withdrawn(folder, False)
        if sub.is_dir():
            n += sum(1 for f in sub.iterdir() if f.is_file() and f.suffix.lower() in DONATION_SUFFIXES
                     and f.name not in names and gone(f.name))
    return n


def run(folders, out_dir, workers=4, settle=120, do_prune=False, quiet=False, state_dir=None, retry_failed=False,
        prune_missing=False, archive_root=None):
    """Conform every donation file of the folders. Returns aggregate counts (no names)."""
    t0 = time.time()
    HOME.mkdir(parents=True, exist_ok=True)
    entries = [e for f in folders if Path(f).is_dir() for e in donation_entries(f)]
    sync_state_files([f for f in folders if Path(f).is_dir()], out_dir)
    agg = {"files": len(entries), "conformed": 0, "up_to_date": 0, "failed": 0, "failed_before": 0, "settling": 0,
           "locked": 0,
           "collections": 0, "v11_collections": 0, "revlog_rows": 0, "cards": 0, "deleted_card_rows": 0,
           "in_bytes": 0, "out_bytes": 0, "max_worker_peak_gb": 0.0, "errors": {}}
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(process_entry, str(e), str(out_dir), settle, str(state_dir or STATE), retry_failed) for e in entries]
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
        agg["pruned"] = prune(folders, out_dir, state_dir, prune_missing, archive_root)
    agg["seconds"] = round(time.time() - t0, 1)
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="*", help="donation folders (default: the four donation folders)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output root (outside Dropbox and the repository)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settle", type=int, default=120, help="skip files modified less than this many seconds ago")
    ap.add_argument("--prune", action="store_true", help="delete the copies of withdrawn Fushi donors (no longer in the "
                    "feed state); a copy whose original was merely deleted is kept")
    ap.add_argument("--prune-missing", action="store_true", help="with --prune: delete EVERY copy whose original is gone "
                    "(a withdrawal handled by hand; never while originals are being cleaned up)")
    ap.add_argument("--retry-failed", action="store_true", help="retry inputs that failed before (same size/mtime)")
    ap.add_argument("--archive-root", default=None, help="Collection Archive root (default: publish_donations_page."
                    "ARCHIVE_ROOT): names whose original sits there are never pruned")
    ap.add_argument("--quiet", action="store_true", help="one summary line (for the donations watcher)")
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
        from publish_donations_page import ORIGINAL_FOLDERS
        folders = [str(f) for f in ORIGINAL_FOLDERS]
    out = Path(args.out).resolve()
    for f in folders:
        if Path(f).resolve() in (out, *out.parents) or out in (Path(f).resolve(), *Path(f).resolve().parents):
            sys.exit("--out must not be inside a donation folder (or contain one)")
    if args.archive_root is None:
        from publish_donations_page import ARCHIVE_ROOT
        args.archive_root = ARCHIVE_ROOT
    agg = run(folders, out, args.workers, args.settle, args.prune, quiet=args.quiet, retry_failed=args.retry_failed,
              prune_missing=args.prune_missing, archive_root=args.archive_root)
    if not args.quiet:
        print(json.dumps(agg, indent=1))
    elif agg["conformed"] or agg["failed"] or agg.get("pruned"):
        print(f"CONFORMED {agg['conformed']} files ({agg['collections']} collections, {agg['revlog_rows']:,} revlog "
              f"rows), {agg['failed']} failed, {agg.get('pruned', 0)} pruned; {agg['seconds']:.0f} s")
    else:
        print(f"UNCHANGED {agg['up_to_date']} conformed copies up to date ({agg['settling']} settling, "
              f"{agg['failed_before']} failed before)")
    sys.exit(1 if agg["failed"] else 0)


if __name__ == "__main__":
    main()

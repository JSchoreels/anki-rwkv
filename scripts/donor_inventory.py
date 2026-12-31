"""Inventory of donated Anki collections: reviews, cards, date range, duplicates and likely-same-donor groups.

Reads .apkg / .colpkg / .anki2 / .anki21 files (and .zip archives of them) and .revlog research exports from a
donation folder, read-only. Packages are extracted to a scratch directory outside the repository; zstd-compressed
collections (collection.anki21b) are decompressed with the libzstd.dll that ships with Git for Windows (ctypes, no
install). A .revlog file (Anki's "export dataset for research", protobuf anki.stats.Dataset, decoded by
scripts/anki_dataset_proto.py) is converted to a small SQLite in the scratch directory with the tables the
inventory queries (revlog, cards, decks; empty notes / notetypes) plus a one-row `research_export` table that marks
it and keeps next_day_at. It has no deck names or note text, so its reviews get the subject "Unknown".

Outputs:
  --report  local JSON with one row per collection (includes file names = donor labels: keep it local, never commit)
  --aggregate  aggregate-only JSON (counts, no names, no ids) that may be published

Several folders may be given (the campaign first, then partner folders); --source-labels names each one in the
aggregate's reviews_by_source / donors_by_source.

Memory: review ids are kept as sorted unique int64 numpy arrays with a parallel uint8 array of category codes
(about 9 bytes per review). main() reads one file at a time into a per-file cache and runs the cross-file steps by
ranges (scripts/donations_incremental.py), so the full run stays under a few GB; the page refresh uses the same code
with a persistent cache and reads only new files.

Donors (group_donors): files sharing >= 95% of the smaller file's answered review ids (subset, older/newer backup,
.revlog of the same collection), with the same donor ID in their names or sent in one archive are one donor (SAME_SHARE). reviews_unique = the union of each donor's review ids, minus reviews copied into several donors' files
(cross_donor_copies: shared decks exported with their history). Tests: scripts/check_donor_grouping.py.
reviews_after_review_dedup additionally removes review-level duplicates (scripts/review_dedup.py, DQ06): near-duplicate
rows, whole-second copies of ms reviews and inherited history across donors; each file's review rows wait in the
per-file cache until then (deleted at the end). Tests: scripts/check_review_dedup.py.

Privacy: never commit the --report output or any extracted collection; only the aggregate may be published.
"""

import argparse
import ctypes
import hashlib
import json
import re
import sqlite3
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anki_dataset_proto  # noqa: E402
import review_dedup  # noqa: E402

ZSTD_DLL = r"C:\Program Files\Git\mingw64\bin\libzstd.dll"
COLLECTION_NAMES = ("collection.anki21b", "collection.anki21", "collection.anki2")


class _Buf(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def zstd_decompress_stream(src, dst, chunk=1 << 20):
    lib = ctypes.CDLL(ZSTD_DLL)
    lib.ZSTD_createDStream.restype = ctypes.c_void_p
    lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_decompressStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Buf), ctypes.POINTER(_Buf)]
    lib.ZSTD_decompressStream.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
    ds = lib.ZSTD_createDStream()
    lib.ZSTD_initDStream(ds)
    out_mem = ctypes.create_string_buffer(chunk * 4)
    try:
        while True:
            data = src.read(chunk)
            if not data:
                break
            in_mem = ctypes.create_string_buffer(data, len(data))
            inb = _Buf(ctypes.cast(in_mem, ctypes.c_void_p), len(data), 0)
            while inb.pos < inb.size:
                outb = _Buf(ctypes.cast(out_mem, ctypes.c_void_p), len(out_mem), 0)
                ret = lib.ZSTD_decompressStream(ds, ctypes.byref(outb), ctypes.byref(inb))
                if lib.ZSTD_isError(ret):
                    raise RuntimeError("zstd error")
                dst.write(out_mem.raw[: outb.pos])
            # flush remaining output for this input
            while True:
                outb = _Buf(ctypes.cast(out_mem, ctypes.c_void_p), len(out_mem), 0)
                ret = lib.ZSTD_decompressStream(ds, ctypes.byref(outb), ctypes.byref(_Buf(None, 0, 0)))
                if lib.ZSTD_isError(ret):
                    raise RuntimeError("zstd error")
                dst.write(out_mem.raw[: outb.pos])
                if outb.pos < len(out_mem):
                    break
    finally:
        lib.ZSTD_freeDStream(ds)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract_collection(zf, scratch, tag):
    names = {i.filename: i for i in zf.infolist()}
    for name in COLLECTION_NAMES:
        info = names.get(name)
        if info is None:
            continue
        if name == "collection.anki2" and info.file_size < 200_000 and "collection.anki21b" in names:
            continue  # legacy stub next to the real collection
        out = scratch / f"{tag}.sqlite"
        with zf.open(info) as src, open(out, "wb") as dst:
            if name.endswith("anki21b"):
                zstd_decompress_stream(src, dst)
            else:
                while block := src.read(1 << 20):
                    dst.write(block)
        return out, name
    return None, None


def revlog_to_sqlite(src, out):
    """Research export (.revlog) -> SQLite with the collection tables the scripts read. Columns as rslib's
    revlog_entry_to_proto fills them: button_chosen = ease, review_kind = type, taken_millis = time,
    ease_factor = factor, interval = ivl, last_interval = lastIvl. Cards have odid 0 (the export already gives the
    original deck). Decks keep their exported parent and preset ids; the name is empty (not exported)."""
    data = anki_dataset_proto.read_dataset(src)
    out = Path(out)
    out.unlink(missing_ok=True)
    con = sqlite3.connect(out)
    con.executescript("""
        pragma journal_mode = off; pragma synchronous = off;
        create table revlog (id integer primary key, cid integer, usn integer, ease integer, ivl integer,
                             lastIvl integer, factor integer, time integer, type integer);
        create table cards (id integer primary key, nid integer, did integer, odid integer);
        create table decks (id integer primary key, name text, parent_id integer, preset_id integer);
        create table notes (id integer primary key, mid integer, flds text);
        create table notetypes (id integer primary key, name text);
        create table research_export (next_day_at integer);
    """)
    r, c, d = data["revlogs"], data["cards"], data["decks"]
    # "insert or replace": a repeated id keeps its last row, as the dict-like reads of the scripts would
    con.executemany("insert or replace into revlog values (?,?,?,?,?,?,?,?,?)",
                    zip(r["id"], r["cid"], r["usn"], r["button_chosen"], r["interval"], r["last_interval"],
                        r["ease_factor"], r["taken_millis"], r["review_kind"]))
    con.executemany("insert or replace into cards values (?,?,?,0)", zip(c["id"], c["note_id"], c["deck_id"]))
    con.executemany("insert or replace into decks values (?,'',?,?)", zip(d["id"], d["parent_id"], d["preset_id"]))
    con.execute("insert into research_export values (?)", (data["next_day_at"],))
    con.commit()
    con.close()
    return out


def research_export_next_day_at(cur):
    """next_day_at (s) of a converted .revlog research export, None for a real collection."""
    try:
        row = cur.execute("select next_day_at from research_export").fetchone()
    except sqlite3.OperationalError:
        return None
    return int(row[0] or 0) if row else 0


DONATION_SUFFIXES = (".apkg", ".colpkg", ".anki2", ".anki21", ".zip", ".revlog")


def donation_entries(folder):
    """The donation files of one folder in inventory order (by suffix: state files and partial downloads skipped)."""
    return [e for e in sorted(Path(folder).iterdir()) if e.is_file() and e.suffix.lower() in DONATION_SUFFIXES]


def entry_sources(entry, scratch, tag):
    """Yield (label, path_of_sqlite, container_kind, file_sha256) for the collections of one donation file; extracted
    files go to scratch under names starting with tag (the caller deletes them after reading)."""
    entry = Path(entry)
    sha = sha256_file(entry)
    low = entry.name.lower()
    if low.endswith((".anki2", ".anki21")):
        yield entry.name, entry, "sqlite", sha
    elif low.endswith(".revlog"):
        yield entry.name, revlog_to_sqlite(entry, scratch / f"{tag}r.sqlite"), "revlog", sha
    elif low.endswith((".apkg", ".colpkg")):
        with zipfile.ZipFile(entry) as zf:
            path, inner = extract_collection(zf, scratch, f"{tag}c")
        if path:
            yield entry.name, path, inner, sha
    elif low.endswith(".zip"):
        with zipfile.ZipFile(entry) as outer:
            for k, info in enumerate(outer.infolist()):
                if info.filename.lower().endswith((".apkg", ".colpkg")):
                    nested = scratch / f"{tag}n{k:04d}.pkg"
                    with outer.open(info) as src, open(nested, "wb") as dst:
                        while block := src.read(1 << 20):
                            dst.write(block)
                    nested_sha = sha256_file(nested)
                    with zipfile.ZipFile(nested) as zf:
                        path, inner = extract_collection(zf, scratch, f"{tag}c{k:04d}")
                    nested.unlink()
                    if path:
                        yield f"{entry.name}::{info.filename}", path, inner, nested_sha


def iter_sources(folder, scratch, prefix=""):
    """Yield (label, path_of_sqlite, container_kind, file_sha256) for every collection of a donation folder."""
    for n, entry in enumerate(donation_entries(folder)):
        yield from entry_sources(entry, scratch, f"{prefix}f{n:05d}")


# "Unknown": research exports (.revlog) have no deck names or note text, so their subject cannot be told
CATEGORIES = ("Japanese", "Chinese", "Korean", "Medicine", "Other languages", "Other", "Unknown")
CODES = (*CATEGORIES, "Deleted cards")  # uint8 category code = index here
CODE = {c: i for i, c in enumerate(CODES)}
DELETED = CODE["Deleted cards"]
UNKNOWN = CODE["Unknown"]
# Same person (user 12-31, strict on purpose): the same donor ID in the file names (the add-on's, stable across
# uploads), or at least SAME_SHARE of the smaller file's review ids in the other file, on the same cards. Studying at
# the same time never counts: with 10,000 donors that rule merged 1,340 pairs, 1,320 of them two people answering
# at the same moment. The card check drops whole-second ids, which match any busy history by accident.
SAME_SHARE = 0.95
CARD_CHECK_SHARE = 0.1  # pairs sharing less are never one person, a duplicate or contained: their cards are not read
DONOR_UUID = re.compile(r"(?:^|[/:])anki-([0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})-",
                        re.I)  # client uploads: anki-<donor ID>-<UTC time>.colpkg or .revlog (donations-integration)
KEY_MASK = 0xFFFFFFFF
_MED = re.compile(r"anking|zanki|step ?[123]|usmle|comlex|mcat|nclex|nursing|medic|pharm|anatom|physio|patho|"
                  r"microbio|biochem|boards|lightyear|pepper|sketchy|pathoma|b&b|bnb|uworld|amboss|immunol|clinical",
                  re.I)
_JA = re.compile(r"japan|日本|kaishi|jlpt|n[1-5]|kanji|漢字|core ?[26]k|tango|wanikani|kana|文法|漢検|漢檢", re.I)
_ZH = re.compile(r"chinese|mandarin|hsk|cantonese|中文|汉语|漢語", re.I)
_KO = re.compile(r"korean|hangul|한국|topik", re.I)
_LANG = re.compile(r"spanish|french|german|italian|portug|russian|dutch|swedish|polish|arabic|hebrew|greek|latin|"
                   r"turkish|vietnam|thai|hindi|english|vocab|language|langue|idioma|sprache|esperanto|ukrain", re.I)


def _script_shares(text):
    kana = han = hangul = cyr = letters = 0
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            kana += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0xAC00 <= o <= 0xD7AF:
            hangul += 1
        elif 0x0400 <= o <= 0x04FF:
            cyr += 1
        if ch.isalpha():
            letters += 1
    n = max(1, letters)
    return kana / n, han / n, hangul / n, cyr / n


def classify_deck(name, notetypes, sample_text):
    """Broad subject of a deck from its name, its note types and a sample of its note text (never stored)."""
    label = f"{name} {' '.join(notetypes)}"
    kana, han, hangul, cyr = _script_shares(sample_text)
    if _MED.search(label):
        return "Medicine"
    if kana >= 0.02 or _JA.search(label):
        return "Japanese"
    if hangul >= 0.05 or _KO.search(label):
        return "Korean"
    if han >= 0.05 or _ZH.search(label):
        return "Chinese"
    if cyr >= 0.05 or _LANG.search(label):
        return "Other languages"
    return "Other"


def _deck_names(cur):
    try:
        return {did: name.replace("", "::") for did, name in cur.execute("select id, name from decks")}
    except sqlite3.OperationalError:
        decks = json.loads(cur.execute("select decks from col").fetchone()[0])
        return {int(k): v["name"] for k, v in decks.items()}


def _notetype_names(cur):
    try:
        return dict(cur.execute("select id, name from notetypes"))
    except sqlite3.OperationalError:
        models = json.loads(cur.execute("select models from col").fetchone()[0])
        return {int(k): v["name"] for k, v in models.items()}


def reviews_by_category(cur):
    decks, models = _deck_names(cur), _notetype_names(cur)
    per_deck = dict(cur.execute("select c.did, count(*) from revlog r join cards c on c.id = r.cid "
                                "where r.ease between 1 and 4 group by c.did"))
    orphan = cur.execute("select count(*) from revlog r left join cards c on c.id = r.cid "
                         "where r.ease between 1 and 4 and c.id is null").fetchone()[0]
    out = dict.fromkeys(CATEGORIES, 0)
    out["Deleted cards"] = orphan
    deck_cat = {}
    research = research_export_next_day_at(cur) is not None
    for did, n in per_deck.items():
        if research:  # no deck name, no note text
            deck_cat[did] = "Unknown"
            out["Unknown"] += n
            continue
        rows = cur.execute("select n.mid, n.flds from cards c join notes n on n.id = c.nid where c.did = ? "
                           "limit 300", (did,)).fetchall()
        mids = {models.get(m, "") for m, _ in rows}
        text = " ".join(f[:400] for _, f in rows)
        deck_cat[did] = classify_deck(decks.get(did, ""), mids, text)
        out[deck_cat[did]] += n
    # category of every answered review id, so a donor who sent both a collection and deck exports of it is
    # counted once per review (the same review id appears in both files): sorted unique int64 ids plus a parallel
    # uint8 array of category codes (numpy, not dicts: ~9 bytes per review instead of ~100)
    # key: (rating, answer duration) of the row, to tell a copied review (same id, same row) from two different
    # reviews that share a millisecond id by chance (some clients write whole seconds); the card id is left out
    # because an exporter may remap it (Fushi's feed does)
    # ev: the row's fields for the review-level dedup (scripts/review_dedup.py; time decoded as rslib does, as
    # scripts/donations_to_dataset.py reads it; known = the file holds the card), aligned with the ids
    pairs = np.fromiter(cur.execute("select r.id, coalesce(c.did, -1), "
                                    f"(r.ease * 1000003 + coalesce(cast(r.time as integer), 0)) & {KEY_MASK}, "
                                    "r.cid, r.ease, case when typeof(r.time) = 'integer' and r.time between 0 and "
                                    "4294967295 then r.time else 0 end, "
                                    "c.id is not null "
                                    "from revlog r left join cards c on c.id = r.cid where r.ease between 1 and 4"),
                        dtype=[("rid", np.int64), ("did", np.int64), ("key", np.uint32), ("cid", np.int64),
                               ("ease", np.int8), ("time", np.int64), ("known", np.bool_)])
    pairs = pairs[np.argsort(pairs["rid"], kind="stable")]
    if pairs.size > 1:  # a repeated id keeps its last row, as a dict would
        pairs = pairs[np.append(pairs["rid"][1:] != pairs["rid"][:-1], True)]
    rids, dids, keys = pairs["rid"].copy(), pairs["did"].copy(), pairs["key"].copy()
    ev = np.empty(pairs.size, review_dedup.EVENT_DT)
    ev["id"] = rids
    for name in ("cid", "ease", "time", "known"):
        ev[name] = pairs[name]
    del pairs
    udid, inv = np.unique(dids, return_inverse=True)
    table = np.array([CODE[deck_cat.get(int(d), "Deleted cards")] for d in udid], dtype=np.uint8)
    cats = table[inv.reshape(-1)] if rids.size else np.zeros(0, np.uint8)
    return out, rids, cats, keys, ev


def read_collection(path, keys=False, events=False):
    """(row, ids, cats) of one collection; with keys=True also the uint32 row keys of the ids (review_keys), with
    events=True also the review_dedup.EVENT_DT rows of the ids (after the keys when both)."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    cur = con.cursor()
    q = lambda sql: cur.execute(sql).fetchone()  # noqa: E731
    row = {}
    row["revlog_rows"] = q("select count(*) from revlog")[0]
    # reviews as in the benchmark: answered with a button (ease 1-4), not manual / rescheduled entries
    row["reviews"] = q("select count(*) from revlog where ease between 1 and 4 and type in (0,1,2,3)")[0]
    row["cards_reviewed"] = q("select count(distinct cid) from revlog where ease between 1 and 4")[0]
    row["cards"] = q("select count(*) from cards")[0]
    row["notes"] = q("select count(*) from notes")[0]
    # date range ignores impossible dates (wrong device clocks): Anki did not exist before 2006
    lo, hi = q("select min(id), max(id) from revlog where ease between 1 and 4 and id >= 1136073600000")
    row["first_review"] = datetime.fromtimestamp(lo / 1000, timezone.utc).date().isoformat() if lo else None
    row["last_review"] = datetime.fromtimestamp(hi / 1000, timezone.utc).date().isoformat() if hi else None
    row["review_days"] = q("select count(distinct id/86400000) from revlog where ease between 1 and 4")[0]
    # ids: the answered review ids (ease 1-4), sorted and unique; cats: their category codes
    row["reviews_by_category"], ids, cats, row_keys, ev = reviews_by_category(cur)
    con.close()
    return (row, ids, cats) + ((row_keys,) if keys else ()) + ((ev,) if events else ())


def count_shared(a, b):
    """Number of values in both sorted unique int64 arrays (exact); disjoint id ranges are skipped at once."""
    if not a.size or not b.size or a[-1] < b[0] or b[-1] < a[0]:
        return 0
    lo, hi = max(a[0], b[0]), min(a[-1], b[-1])
    a = a[np.searchsorted(a, lo):np.searchsorted(a, hi, side="right")]
    b = b[np.searchsorted(b, lo):np.searchsorted(b, hi, side="right")]
    if a.size > b.size:
        a, b = b, a
    if not a.size:
        return 0
    # same count as np.intersect1d(a, b, assume_unique=True).size, without sorting the concatenation
    idx = np.minimum(np.searchsorted(b, a), b.size - 1)
    return int(np.count_nonzero(b[idx] == a))


def merge_group(idlist, catlist):
    """Unique reviews of one donor and its reviews per category, merging the donor's files in order.

    Same rule as a dict filled file by file: a review takes the category of the first file that knows its card's
    subject, else "Unknown" (a research export knows the card but not its subject), else "Deleted cards". The
    categories come back in the order a review of each first appears (file order, then id), so
    the output and the tie-break of max() match the per-review dict this replaces."""
    if len(idlist) == 1:
        uid, ucat, first = idlist[0], catlist[0], None
    else:
        allid = np.concatenate(idlist)
        allcat = np.concatenate(catlist)
        rank = np.concatenate([np.full(a.size, r, np.int32) for r, a in enumerate(idlist)])
        weak = (allcat == UNKNOWN).astype(np.int8) + 2 * (allcat == DELETED)
        order = np.lexsort((rank, weak, allid))  # by id, known subject first, then Unknown, Deleted, file order
        sid = allid[order]
        start = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]]) if sid.size else np.zeros(0, np.int64)
        uid, ucat = sid[start], allcat[order][start]
        first = np.minimum.reduceat(rank[order], start) if start.size else np.zeros(0, np.int32)
        del allid, allcat, rank, order, sid
    if not uid.size:
        return 0, {}
    counts = np.bincount(ucat, minlength=len(CODES))
    seq = ucat if first is None else ucat[np.lexsort((uid, first))]  # dict insertion order: first file, then id
    codes, pos = np.unique(seq, return_index=True)
    per = {CODES[c]: int(counts[c]) for c in codes[np.argsort(pos)]}
    return int(uid.size), per


def peak_memory_gb():
    try:
        import psutil  # optional: only for the log line
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
    except Exception:  # noqa: BLE001
        return None


def same_cards(ids_a, cids_a, ids_b, cids_b):
    """True when most review ids shared by two files (sorted unique ids, their card ids) are reviews of one card."""
    a, b = np.asarray(ids_a), np.asarray(ids_b)
    if len(cids_a) != a.size or len(cids_b) != b.size:
        return True  # cards unknown: keep the shared ids
    _, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    return bool(i.size) and 2 * int((np.asarray(cids_a)[i] == np.asarray(cids_b)[j]).sum()) >= i.size


def donor_id(name):
    m = DONOR_UUID.search(name or "")
    return m[1].lower() if m else None


def cross_donor_copies(groups, idsets, keysets):
    """Reviews held by more than one donor group as the same row (same review id, rating and duration): a shared
    deck exported with its history carries its author's reviews into other people's collections. Those donors stay
    apart (the shared ids are a few % of either file), and each copied review is counted once overall. Ids shared
    by chance (different rows: some clients write whole-second ids) stay separate reviews. Returns the number of
    extra copies, to subtract from the sum of the groups' unique reviews."""
    ids, keys = [], []
    for members in groups.values():
        gi = np.concatenate([idsets[i] for i in members])
        gk = np.concatenate([keysets[i] for i in members])
        gi, first = np.unique(gi, return_index=True)  # the group's union (key of the first file holding the id)
        ids.append(gi)
        keys.append(gk[first])
        del gk, first
    if not ids:
        return 0
    ids, keys = np.concatenate(ids), np.concatenate(keys)
    order = np.lexsort((keys, ids))
    ids, keys = ids[order], keys[order]
    del order
    # one entry per (group, id): a run of k equal (id, key) entries is one review held by k groups = k - 1 copies
    return int(np.count_nonzero((ids[1:] == ids[:-1]) & (keys[1:] == keys[:-1]))) if ids.size > 1 else 0


def review_dedup_total(groups, size, load_events, progress=None):
    """Reviews after the review-level dedup (scripts/review_dedup.py) and its counts. groups: group_donors' groups;
    size: answered reviews per file (priority: biggest file first, then file order, as the converter merges);
    load_events(i): file i's review_dedup.EVENT_DT rows. Per donor: the exact-id union, minus (c) whole-second copies
    across its files and (b) near-duplicate rows; then (a) copies of the same reviews held by several donors
    (inherited history, kept by one holder). Returns (total, stats); stats are aggregate counts only."""
    stats = {"reviews_union": 0, "second_precision_copies": 0, "donors_second_precision": 0,
             "near_duplicates": 0, "donors_near_duplicates": 0}
    cross = []
    for members in sorted(groups.values(), key=lambda m: m[0]):
        prio = sorted(members, key=lambda i: (-size[i], i))
        ev, rank = review_dedup.donor_union([load_events(i) for i in prio])
        drop_c, drop_b = review_dedup.within_donor(ev)
        stats["reviews_union"] += int(ev.size)
        stats["second_precision_copies"] += int(drop_c.sum())
        stats["donors_second_precision"] += int(drop_c.any())
        stats["near_duplicates"] += int(drop_b.sum())
        stats["donors_near_duplicates"] += int(drop_b.any())
        cross.append(review_dedup.cross_rows(ev[~(drop_c | drop_b)]))
        del ev, rank
    drops, cstats = review_dedup.cross_donor(cross, progress=progress)
    stats.update({f"cross_donor_{k}": v for k, v in cstats.items()})
    stats["donors_losing_reviews"] = int(sum(1 for k, d in enumerate(drops) if d.any()))
    total = sum(int(c.size) for c in cross) - cstats["copies_dropped"]
    return total, stats


def group_donors(rows, idsets, cids_of=None):
    """Exact duplicates, mostly-contained files and same-donor groups of the collections read by main().

    cids_of(i) gives the card ids of idsets[i] (needed to tell copies from ids equal by accident).
    rows: per-collection dicts with label and file_sha256 (annotated in place: duplicate_of, contained_in,
    donor_group, shared_review_ids); idsets: their sorted unique answered review ids. Returns (n, sizes, groups),
    groups = {root index: [member indices]} (members in file order). Also used by scripts/donations_to_dataset.py."""
    n = len(rows)
    size = [int(a.size) for a in idsets]
    # shared review ids of every pair (computed once; used by the duplicate, containment and same-donor rules)
    shared = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i):
            sh = count_shared(idsets[i], idsets[j])
            if cids_of and sh and sh >= CARD_CHECK_SHARE * min(size[i], size[j]) and not same_cards(
                    idsets[i], cids_of(i), idsets[j], cids_of(j)):
                sh = 0
            shared[i, j] = shared[j, i] = sh
    # exact duplicates: same file, or same set of review ids
    for i in range(n):
        rows[i]["duplicate_of"] = None
        rows[i]["contained_in"] = None
        for j in range(i):
            if rows[i]["file_sha256"] == rows[j]["file_sha256"] or (
                    size[i] and size[i] == size[j] and shared[i, j] == size[i]):
                rows[i]["duplicate_of"] = rows[j]["label"]
                break
    # partial overlap: share of this collection's review ids found in a bigger collection
    for i in range(n):
        if rows[i]["duplicate_of"] or not size[i]:
            continue
        best = (0.0, None)
        for j in range(n):
            if i == j or not size[j] or size[j] <= size[i]:
                continue
            share = int(shared[i, j]) / size[i]
            if share > best[0]:
                best = (share, rows[j]["label"])
        if best[0] >= 0.5:
            rows[i]["contained_in"] = {"label": best[1], "share": round(best[0], 4)}
    # same-donor groups: union-find over shared review ids and donor IDs (preset ids are not used: shared decks and
    # default presets make them collide across people)
    parent = list(range(n))
    pair_notes = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i):
            sh = int(shared[i, j])
            small = min(size[i], size[j])
            pair_notes.append((i, j, sh, small))
            if small > 0 and sh >= SAME_SHARE * small:
                parent[find(i)] = find(j)
    first = {}
    for i in range(n):
        if uid := donor_id(rows[i]["label"]):
            parent[find(i)] = find(first.setdefault(uid, i))
    # files from one archive were sent by one donor
    for i in range(n):
        for j in range(i):
            if "::" in rows[i]["label"] and rows[i]["label"].split("::")[0] == rows[j]["label"].split("::")[0]:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    for gid, (root, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0])):
        for i in members:
            rows[i]["donor_group"] = gid
    for i, j, sh, small in pair_notes:
        if sh:
            rows[i].setdefault("shared_review_ids", []).append({"with": rows[j]["label"], "shared": sh})
    return n, size, groups


def main():
    """Full run: every file is read again (into a fresh per-file cache in the scratch directory, deleted afterwards),
    then the cross-file steps of scripts/donations_incremental.py, which apply the functions above by review-id and
    hash ranges so memory stays bounded (the in-memory version needed about 12 GB for 2,900 collections)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="+", help="donation folders; the first is the campaign, later ones are partners")
    ap.add_argument("--scratch", required=True, help="directory OUTSIDE the repository for extracted collections")
    ap.add_argument("--report", required=True, help="local per-collection JSON (has donor labels: never commit)")
    ap.add_argument("--aggregate", required=True, help="aggregate-only JSON (publishable)")
    ap.add_argument("--keep", action="store_true", help="keep the per-file cache")
    ap.add_argument("--source-labels", help="comma-separated public label per folder, e.g. campaign,LMSherlock")
    ap.add_argument("--workers", type=int, default=4, help="processes reading the files")
    ap.add_argument("--snapshot", help="JSON list of 'folder name/file name' to restrict to (equality checks)")
    args = ap.parse_args()
    import donations_incremental as inc
    t0 = time.time()
    labels = tuple(args.source_labels.split(",") if args.source_labels else ["campaign", "partner"])
    snap = set(json.loads(Path(args.snapshot).read_text(encoding="utf-8"))) if args.snapshot else None
    res = inc.full_run(args.folder, args.scratch, labels=labels, workers=args.workers, keep=args.keep, snapshot=snap)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(res["rows"], ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.aggregate).parent.mkdir(parents=True, exist_ok=True)
    Path(args.aggregate).write_text(json.dumps(res["agg"], indent=1), encoding="utf-8")
    print(json.dumps(res["agg"], indent=1))
    print(f"[inventory] {res['agg']['collections']} collections in {time.time() - t0:.0f} s, peak memory "
          f"{peak_memory_gb()} GB", file=sys.stderr)


if __name__ == "__main__":
    main()

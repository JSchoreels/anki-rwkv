"""Incremental inventory of the donation folders, and the campaign page's history by upload time.

A refresh used to rerun scripts/donor_inventory.py over every package (50-75 minutes for 2,900 packages and 32 GB on
12-01). Here each donation file is read once: its per-collection results (the inventory row, the sorted answered
review ids with their categories and row keys, the review rows of the review-level dedup and the 10-minute review
windows) are cached as .npy files under %LOCALAPPDATA%/anki-rwkv-donations/inventory-cache (outside the repository),
keyed by folder + file name + size + mtime + CACHE_VERSION. A refresh opens only new or changed files. The cross-file
steps run from the cache, never by reopening packages, with the same rules and the same file order as the full run:

- donor grouping (donor_inventory.group_donors): the shared review ids and the window rule of every pair of
  collections are cached (pairs.npz, only pairs that share ids or pass the window rule); a new collection is compared
  with all others once;
- per-donor unions and subjects (merge_group) and the review-level dedup inside one donor (review_dedup.donor_union,
  within_donor) are cached per donor, keyed by its collections;
- reviews held by several donors (cross_donor_copies) are counted over review-id ranges, and the cross-donor dedup
  (review_dedup.cross_donor) builds its candidate pairs over hash ranges, so memory stays bounded (< 6 GB).

A file is read only when it has not changed for SETTLE_S (120 s; a file still being written waits for the next cycle).
A file that cannot be read is retried; after ERROR_AFTER_S (15 min) it is counted as unreadable, as the full
run counts it. A file changed in place (a Fushi donor's newer export) keeps its old review ids as a "ghost" so the
reviews it already had keep their first upload time; a file that disappears (withdrawn) is purged from the cache.

History by upload time: each file has an arrival time: for the campaign folder, the upload time in the Worker's
canonical file name (anki-<donor ID>-<YYYY-MM-DDTHH-MM-SS.mmmZ>.<ext>; Dropbox can sync a file to this PC hours
later, e.g. while the PC is off), else the local creation time; the upload time from the Fushi feed state (_fushi_batches.json, version
"<ms epoch>-<size>") for Fushi, and the first day for the one-off LMSherlock and Expertium shares. A review belongs to
the earliest-arriving file holding it (a later duplicate adds only what is new), a donor counts from its first file
with reviews. Privacy: the page only ever shows points on a BIN_MS grid (15 minutes) that each add at least
MIN_DONORS_PER_POINT (5) donors, and the totals of donations.json are those of the last point (files that arrived
before it); see publish_donations_page.py.

usage (manual): donations_incremental.py --aggregate OUT.json [--cache DIR] [--settle 0] [--snapshot LIST.json]
writes the aggregate of every processed file (what a full donor_inventory.py run gives) for the equality check.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import donor_inventory as inv  # noqa: E402
import review_dedup as rd  # noqa: E402

CACHE_VERSION = 1  # bump when donor_inventory's per-file reading changes (cached results would be stale)
HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "anki-rwkv-donations"
DEFAULT_CACHE = HOME / "inventory-cache"
EXTRACT_ROOT = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "anki-rwkv-donations-inc"
SOURCES = ("campaign", "LMSherlock", "Expertium", "Fushi")
ONE_OFF = ("LMSherlock", "Expertium")  # bulk shares counted from the first day
FUSHI_STATE = "_fushi_batches.json"
SETTLE_S = 120
ERROR_AFTER_S = 900
BIN_MS = 15 * 60_000
MIN_DONORS_PER_POINT = 5
CHUNK_REVIEWS = 25_000_000  # reviews per id / hash range of the range passes (memory bound, ~1.5 GB)
DT = {"ids": np.int64, "cats": np.uint8, "keys": np.uint32, "ev": rd.EVENT_DT}


def log(msg):
    print(f"[incremental {datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def memory_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return {"peak_working_set": round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2),
                "peak_private": round(getattr(mi, "peak_pagefile", 0) / 2**30, 2)}
    except Exception:  # noqa: BLE001
        return {}


def _sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:24]


def _replace(src, dst, tries=20):
    """os.replace that waits out a scanner briefly holding a new file (Windows: PermissionError, access denied)."""
    for k in range(tries):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.25 * (k + 1))


def _atomic_json(path, obj):
    tmp = Path(str(path) + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    _replace(tmp, path)


# ------------------------------------------------------------------------------------------------- .npy access
_HDR = {}


def npy_read(path, start=0, stop=None):
    """Rows [start, stop) of a 1-d .npy file, read into memory. The range passes read this way rather than through
    memory maps, whose touched pages would all count in the process working set (6.6 GB on 2,000 files)."""
    path = str(path)
    if path not in _HDR:
        with open(path, "rb") as f:
            major, _ = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
            shape, _, dtype = read(f)
            _HDR[path] = (f.tell(), dtype, shape[0])
    off, dtype, n = _HDR[path]
    stop = n if stop is None else min(stop, n)
    if stop <= start:
        return np.zeros(0, dtype)
    return np.fromfile(path, dtype=dtype, count=stop - start, offset=off + start * dtype.itemsize)


def npy_bounds(path, n, edges):
    """[0, searchsorted(edges)..., n] of a sorted .npy file (a short-lived memory map touches only a few pages)."""
    if not n:
        return np.zeros(len(edges) + 2, np.int64)
    a = np.load(path, mmap_mode="r")
    out = np.r_[0, np.searchsorted(a, edges), n]
    del a
    return out


def npy_sample(path, n, k=200):
    if not n:
        return np.zeros(0, np.int64)
    a = np.load(path, mmap_mode="r")
    out = np.array(a[:: max(1, n // k)])
    del a
    return out


# ---------------------------------------------------------------------------------------------------------- scan


def fushi_upload_ms(folder):
    """Fushi feed state: donor id -> upload time (ms) of the version we hold ("<ms epoch>-<size>" etags)."""
    try:
        donors = json.loads((Path(folder) / FUSHI_STATE).read_text(encoding="utf-8")).get("donors", {})
    except Exception:  # noqa: BLE001 - no state (other folders) or being rewritten: fall back to file times
        return {}
    out = {}
    for k, v in donors.items():
        m = re.match(r'^"?(\d{12,14})-\d+"?$', str(v))
        if m:
            out[k] = int(m.group(1))
    return out


WORKER_NAME_TIME = re.compile(r"^anki-.+-(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})\.(\d{3})Z\.[A-Za-z0-9]+$")


def worker_upload_ms(name):
    """Upload time (ms, UTC) from the Worker's canonical file name, or None (renamed or other files)."""
    m = WORKER_NAME_TIME.match(name)
    if not m:
        return None
    try:
        t = datetime.strptime(f"{m[1]} {m[2]}:{m[3]}:{m[4]}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return int(t.timestamp() * 1000) + int(m[5])


def scan(folders, labels=SOURCES, settle=SETTLE_S, now=None):
    """Donation files in the full run's order (donor_inventory.donation_entries per folder, folders in order)."""
    now = time.time() if now is None else now
    items = []
    for si, folder in enumerate(folders):
        folder = Path(folder)
        source = labels[min(si, len(labels) - 1)]
        fushi = fushi_upload_ms(folder)
        for e in inv.donation_entries(folder):
            st = e.stat()
            birth = getattr(st, "st_birthtime", st.st_ctime)
            arrival = fushi.get(e.stem) or worker_upload_ms(e.name) or int(birth * 1000)
            items.append({
                "si": si, "source": source, "folder": folder.name, "name": e.name, "path": str(e),
                "size": st.st_size, "mtime_ns": st.st_mtime_ns, "arrival": None if source in ONE_OFF else arrival,
                "fkey": _sha(f"{CACHE_VERSION}|{folder.name}|{e.name}|{st.st_size}|{st.st_mtime_ns}"),
                # a modification time in the future (the uploader's clock) must not hold the file back forever
                "age": now - max(st.st_mtime if st.st_mtime <= now else 0, birth),
                "settled": now - max(st.st_mtime if st.st_mtime <= now else 0, birth) >= settle,
            })
    return items


def path_id(item):
    return f"{item['folder']}/{item['name']}"


# ------------------------------------------------------------------------------------------------- per-file cache


def _save_arrays(d, k, ids, cats, keys, ev):
    np.save(d / f"{k}.ids.npy", ids)
    np.save(d / f"{k}.cats.npy", cats)
    np.save(d / f"{k}.keys.npy", keys)
    np.save(d / f"{k}.ev.npy", ev)


def _sub(label, kind, sha, row, ids):
    return {"label": label, "kind": kind, "sha": sha, "row": row, "n": int(ids.size),
            "lo": int(ids[0]) if ids.size else 0, "hi": int(ids[-1]) if ids.size else 0}


def extract_file(item, cache, error=None, tolerate=False):
    """Read one donation file into cache/files/<fkey>/ (one set of arrays per collection inside). A collection that
    cannot be read raises (the file is retried on a later cycle: the failure may be transient) unless tolerate, which
    gives it the full inventory's unreadable-collection row. With error set, write one unreadable row for the whole
    file (it cannot even be opened). Returns the meta."""
    files = Path(cache) / "files"
    final = files / item["fkey"]
    tmp = files / f"{item['fkey']}.tmp{os.getpid()}"
    scratch = EXTRACT_ROOT / f"w{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        subs = []
        if error is None:
            for k, (label, path, kind, sha) in enumerate(inv.entry_sources(item["path"], scratch, "x")):
                try:
                    row, ids, cats, keys, ev = inv.read_collection(path, keys=True, events=True)
                except Exception as exc:  # noqa: BLE001 - one bad collection must not stop the inventory
                    if not tolerate:
                        raise RuntimeError(f"collection {k} unreadable: {type(exc).__name__}: {exc}") from exc
                    row, ids, cats = {"error": str(exc)[:200]}, np.zeros(0, np.int64), np.zeros(0, np.uint8)
                    keys, ev = np.zeros(0, np.uint32), np.zeros(0, rd.EVENT_DT)
                finally:
                    if Path(path).parent == scratch:
                        Path(path).unlink(missing_ok=True)
                _save_arrays(tmp, k, ids, cats, keys, ev)
                subs.append(_sub(label, kind, sha, row, ids))
        else:
            try:
                sha = inv.sha256_file(item["path"])
            except Exception:  # noqa: BLE001
                sha = "unreadable:" + item["fkey"]
            ids = np.zeros(0, np.int64)
            _save_arrays(tmp, 0, ids, np.zeros(0, np.uint8), np.zeros(0, np.uint32), np.zeros(0, rd.EVENT_DT))
            subs.append(_sub(item["name"], "error", sha, {"error": str(error)[:200]}, ids))
        meta = {k: item[k] for k in ("folder", "name", "size", "mtime_ns", "arrival", "source")}
        meta["subs"] = subs
        _atomic_json(tmp / "meta.json", meta)
        shutil.rmtree(final, ignore_errors=True)
        _replace(tmp, final)
        return meta
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(scratch, ignore_errors=True)


def _extract_job(args):
    item, cache = args
    t0 = time.time()
    try:
        return item["fkey"], extract_file(item, cache), None, time.time() - t0
    except Exception as exc:  # noqa: BLE001 - retried next cycle (a file may still be syncing)
        return item["fkey"], None, f"{type(exc).__name__}: {exc}"[:300], time.time() - t0


class Cache:
    """The cache directory: index.json (file metas, ghosts, read failures), files/, ghosts/, pairs.npz, groups/."""

    def __init__(self, root):
        self.root = Path(root)
        self.files = self.root / "files"
        self.ghost_dir = self.root / "ghosts"
        self.groups = self.root / "groups"
        for d in (self.files, self.ghost_dir, self.groups):
            d.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        idx = {}
        if self.index_path.exists():
            try:
                idx = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                idx = {}
        if idx.get("version") != CACHE_VERSION:
            idx = {"version": CACHE_VERSION, "files": {}, "ghosts": {}, "failures": {}}
            for meta in self.files.glob("*/meta.json"):  # rebuild the index from the per-file metas
                if ".tmp" not in meta.parent.name:
                    idx["files"][meta.parent.name] = json.loads(meta.read_text(encoding="utf-8"))
        self.index = idx

    def save(self):
        _atomic_json(self.index_path, self.index)

    def path(self, fkey, k, name):
        return self.files / fkey / f"{k}.{name}.npy"

    def arr(self, fkey, k, name, n):
        """Memory-mapped (for a few lookups); read() for data that is used whole."""
        if not n:
            return np.zeros(0, DT[name])
        return np.load(self.path(fkey, k, name), mmap_mode="r")

    def read(self, fkey, k, name, n):
        return npy_read(self.path(fkey, k, name)) if n else np.zeros(0, DT[name])

    def ghost_path(self, gkey, k):
        return self.ghost_dir / gkey / f"{k}.ids.npy"


def refresh(folders, cache, labels=SOURCES, settle=SETTLE_S, error_after=ERROR_AFTER_S, workers=4, snapshot=None,
            now=None):
    """Bring the cache up to date with the folders. Returns (cols, pending, t_first, items): cols = the processed
    collections in the full run's order (dicts), pending = files not read yet (unsettled or failing)."""
    now = time.time() if now is None else now
    items = scan(folders, labels, settle, now)
    if snapshot is not None:
        items = [it for it in items if path_id(it) in snapshot]
    idx = cache.index
    by_path = {path_id(it): it for it in items}
    current = {it["fkey"] for it in items}
    # files changed in place keep their old review ids as a ghost (first upload time); vanished files are purged
    purged = []
    for fkey in [k for k in idx["files"] if k not in current]:
        meta = idx["files"][fkey]
        pid = f"{meta['folder']}/{meta['name']}"
        folder_path = next((Path(f) for f in folders if Path(f).name == meta["folder"]), None)
        exists = folder_path is not None and (folder_path / meta["name"]).exists()
        if exists and pid in by_path:  # a newer version of the file: keep the old ids as a ghost
            gdir = cache.ghost_dir / fkey
            gdir.mkdir(parents=True, exist_ok=True)
            for k, sub in enumerate(meta["subs"]):
                if sub["n"]:
                    shutil.copyfile(cache.files / fkey / f"{k}.ids.npy", gdir / f"{k}.ids.npy")
            idx["ghosts"].setdefault(pid, []).append(
                {"key": fkey, "arrival": meta.get("arrival"), "subs": [s["n"] for s in meta["subs"]]})
            shutil.rmtree(cache.files / fkey, ignore_errors=True)
            del idx["files"][fkey]
        elif not exists:  # withdrawn or deleted: nothing of it stays in the cache
            purged.append(fkey)
            shutil.rmtree(cache.files / fkey, ignore_errors=True)
            del idx["files"][fkey]
            for g in idx["ghosts"].pop(pid, []):
                shutil.rmtree(cache.ghost_dir / g["key"], ignore_errors=True)
    if purged:
        purge_groups(cache, purged)
    for fkey in [k for k in idx["failures"] if k not in current]:
        del idx["failures"][fkey]
    # read the new or changed files that have settled
    todo = [it for it in items if it["fkey"] not in idx["files"] and it["settled"]]
    t0 = time.time()
    if todo:
        log(f"reading {len(todo)} new or changed files ({workers} workers)")
        jobs = [(it, str(cache.root)) for it in todo]
        if workers > 1 and len(todo) > 2:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_extract_job, jobs, chunksize=1))
        else:
            results = [_extract_job(j) for j in jobs]
        by_key = {it["fkey"]: it for it in todo}
        for done, (fkey, meta, err, secs) in enumerate(results, 1):
            it = by_key[fkey]
            if meta is None:
                f = idx["failures"].setdefault(fkey, {"first": now, "count": 0})
                f["count"] += 1
                f["error"] = err
                log(f"a file could not be read ({':'.join(err.split(':')[:3])[:100]}; attempt {f['count']})")
                if now - f["first"] >= error_after or error_after <= 0:
                    # settled for long (or a full run): one more plain try, then the full run's rules (unreadable
                    # collections counted as errors), then one error row for a file that cannot be opened at all
                    for tolerate in (False, True):
                        try:
                            meta = extract_file(it, cache.root, tolerate=tolerate)
                            break
                        except Exception as exc:  # noqa: BLE001
                            err = f"{type(exc).__name__}: {exc}"[:300]
                    if meta is None:
                        meta = extract_file(it, cache.root, error=err)
                    del idx["failures"][fkey]
            if meta is not None:
                idx["files"][fkey] = meta
                idx["failures"].pop(fkey, None)
        log(f"read {len(todo)} files in {time.time() - t0:.0f} s")
    # arrival times as of this scan (the Fushi state can name a newer upload of the same file)
    for it in items:
        if it["fkey"] in idx["files"]:
            idx["files"][it["fkey"]]["arrival"] = it["arrival"]
    cache.save()
    known = [it["arrival"] for it in items if it["arrival"] is not None]
    t_first = min(known) if known else int(now * 1000)
    cols, pending = [], []
    for it in items:
        meta = idx["files"].get(it["fkey"])
        if meta is None:
            pending.append(it)
            continue
        pid = path_id(it)
        ghosts = idx["ghosts"].get(pid, [])
        arrival = t_first if it["arrival"] is None else it["arrival"]
        first = min([arrival] + [g["arrival"] for g in ghosts if g.get("arrival") is not None])
        for k, sub in enumerate(meta["subs"]):
            cols.append({"ckey": f"{it['fkey']}:{k}", "fkey": it["fkey"], "k": k, "pid": pid, "source": it["source"],
                         "label": sub["label"], "kind": sub["kind"], "sha": sub["sha"], "row": sub["row"],
                         "n": sub["n"], "lo": sub["lo"], "hi": sub["hi"], "arrival": arrival, "first_arrival": first,
                         "ghosts": ghosts, "folder": it["folder"], "name": it["name"], "size": it["size"],
                         "mtime_ns": it["mtime_ns"]})
    return cols, pending, t_first, items


def purge_groups(cache, ckeys_or_fkeys):
    """Delete the per-donor caches that hold any of these files (withdrawn donors leave nothing behind)."""
    gone = set(ckeys_or_fkeys)
    for meta in cache.groups.glob("*.json"):
        try:
            keys = json.loads(meta.read_text(encoding="utf-8")).get("ckeys", [])
        except Exception:  # noqa: BLE001
            keys = []
        if any(k.split(":")[0] in gone or k in gone for k in keys):
            for p in cache.groups.glob(meta.stem + ".*"):
                p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------- pair cache


def _shared_bulk(cache, info, keys, involve):
    """Shared review ids of every pair of collections `keys` with at least one in `involve`, by review-id ranges
    (all ids of a range sorted together; equal ids = shared): {(ckey_a, ckey_b): shared}. Same counts as
    donor_inventory.count_shared pair by pair, without its cost (0.3 ms per pair, 25 minutes for 3,000 files)."""
    keys = [k for k in keys if info[k]["n"]]
    owner_new = np.array([k in involve for k in keys], bool)
    paths = [cache.path(info[k]["fkey"], info[k]["k"], "ids") for k in keys]
    sizes = [info[k]["n"] for k in keys]
    total = sum(sizes)
    sample = np.concatenate([npy_sample(p, n) for p, n in zip(paths, sizes)] or [np.zeros(0, np.int64)])
    edges = _bounds(np.sort(sample), math.ceil(total / CHUNK_REVIEWS), np.int64)
    cuts = [npy_bounds(p, n, edges) for p, n in zip(paths, sizes)]
    n = len(keys)
    acc_k, acc_c = [], []
    for p in range(edges.size + 1):
        ids = np.concatenate([npy_read(a, c[p], c[p + 1]) for a, c in zip(paths, cuts)])
        own = np.concatenate([np.full(c[p + 1] - c[p], i, np.int32) for i, c in enumerate(cuts)])
        o = np.argsort(ids, kind="stable")
        ids, own = ids[o], own[o]
        del o
        eq = ids[1:] == ids[:-1]
        if not eq.any():
            continue
        st = np.flatnonzero(np.r_[True, ~eq])
        ln = np.diff(np.r_[st, ids.size])
        pa, pb = [], []
        for L in np.unique(ln[ln > 1]):
            s0 = st[ln == L]
            ia, ib = np.triu_indices(int(L), 1)
            pa.append(own[(s0[:, None] + ia[None, :]).ravel()])
            pb.append(own[(s0[:, None] + ib[None, :]).ravel()])
        pa, pb = np.concatenate(pa).astype(np.int64), np.concatenate(pb).astype(np.int64)
        lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
        keep = owner_new[lo] | owner_new[hi]
        u, cnt = np.unique(lo[keep] * n + hi[keep], return_counts=True)
        acc_k.append(u)
        acc_c.append(cnt)
        del ids, own, eq, st, ln, pa, pb, lo, hi
    if not acc_k:
        return {}
    u, inv_ = np.unique(np.concatenate(acc_k), return_inverse=True)
    cnt = np.bincount(inv_.reshape(-1), weights=np.concatenate(acc_c)).astype(np.int64)
    out = {}
    for key, c in zip(u.tolist(), cnt.tolist()):
        x, y = keys[key // n], keys[key % n]
        out[(min(x, y), max(x, y))] = c
    return out


def update_pairs(cache, cols, bulk=3):
    """Shared review ids of every pair of the processed collections; computes only the pairs of collections not
    compared yet. Returns {(ckey_a, ckey_b): shared} for the pairs that share ids (ckey_a < ckey_b); every other pair
    shares nothing. As in group_donors, a pair whose many shared ids are reviews of other cards shares nothing."""
    path = cache.root / "pairs.npz"
    universe, pairs = [], {}
    if path.exists():
        with np.load(path, allow_pickle=False) as z:  # closed at once (Windows cannot replace an open file)
            universe = [str(x) for x in z["universe"]]
            checked = "cards_checked" in z.files  # older caches also hold ids equal by accident
            cols_ = (z["ia"].tolist(), z["ib"].tolist(), z["sh"].tolist())
        for a, b, sh in zip(*cols_):
            pairs[(universe[a], universe[b])] = sh
    else:
        checked = True
    info = {c["ckey"]: c for c in cache_cols(cache)}
    universe = [u for u in universe if u in info]
    seen = set(universe)
    new = [c["ckey"] for c in cols if c["ckey"] not in seen]

    def copies(items):
        """Only the pairs that share reviews: a big share of ids must be reviews of the same cards."""
        ev = lambda c: cache.arr(c["fkey"], c["k"], "ev", c["n"])  # noqa: E731
        out = {}
        for (x, y), sh in items:
            a, b = info[x], info[y]
            if sh >= inv.CARD_CHECK_SHARE * min(a["n"], b["n"]):
                ea, eb = ev(a), ev(b)
                if not inv.same_cards(ea["id"], ea["cid"], eb["id"], eb["cid"]):
                    continue
            if sh:
                out[(x, y)] = int(sh)
        return out

    if new or not checked:
        t0 = time.time()
        if not checked:
            pairs = copies((k, v) for k, v in pairs.items() if k[0] in seen and k[1] in seen)
        if len(new) > bulk:
            shared = _shared_bulk(cache, info, universe + new, set(new))
        else:
            shared = {}
            for x in new:
                cx = info[x]
                if not cx["n"]:
                    continue
                a = np.asarray(cache.arr(cx["fkey"], cx["k"], "ids", cx["n"]))
                for y in universe + new:
                    cy = info[y]
                    if y == x or not cy["n"] or cx["hi"] < cy["lo"] or cy["hi"] < cx["lo"]:
                        continue
                    sh = inv.count_shared(a, cache.arr(cy["fkey"], cy["k"], "ids", cy["n"]))
                    if sh:
                        shared[(min(x, y), max(x, y))] = sh
        t1 = time.time()
        pairs.update(copies(shared.items()))
        universe = universe + new
        log(f"pairs: {len(new)} new collections vs {len(universe)}: shared ids {t1 - t0:.1f} s, "
            f"cards {time.time() - t1:.1f} s")
        pos = {u: i for i, u in enumerate(universe)}
        keep = [(k, v) for k, v in pairs.items() if k[0] in pos and k[1] in pos]
        tmp = cache.root / f"pairs.tmp{os.getpid()}.npz"
        np.savez(tmp, universe=np.array(universe, dtype=str),
                 ia=np.array([pos[k[0]] for k, _ in keep], np.int32),
                 ib=np.array([pos[k[1]] for k, _ in keep], np.int32),
                 sh=np.array([v for _, v in keep], np.int64), cards_checked=np.array(True))
        _replace(tmp, path)
        return dict(keep)
    pos = set(universe)
    return {k: v for k, v in pairs.items() if k[0] in pos and k[1] in pos}


def cache_cols(cache):
    out = []
    for fkey, meta in cache.index["files"].items():
        for k, sub in enumerate(meta["subs"]):
            out.append({"ckey": f"{fkey}:{k}", "fkey": fkey, "k": k, "n": sub["n"], "lo": sub["lo"], "hi": sub["hi"]})
    return out


# ------------------------------------------------------------------------------------------- cross-file steps


def group_cols(cols, pairs, annotate=False):
    """donor_inventory.group_donors on cached pairs: (groups in order of their first member, duplicates, mostly
    contained, rows annotated as the full run's report when annotate)."""
    n = len(cols)
    pos = {c["ckey"]: i for i, c in enumerate(cols)}
    size = [c["n"] for c in cols]
    edges = [(pos[a], pos[b], sh) for (a, b), sh in pairs.items() if a in pos and b in pos]
    edges = [(max(i, j), min(i, j), sh) for i, j, sh in edges]
    rows = [dict(c["row"], label=c["label"], kind=c["kind"], file_sha256=c["sha"], source=c["source"]) for c in cols]
    # exact duplicates: same file, or same set of review ids (an earlier collection)
    dup = [None] * n
    first_sha = {}
    for i, c in enumerate(cols):
        j = first_sha.setdefault(c["sha"], i)
        if j < i:
            dup[i] = j
    for i, j, sh in edges:
        if size[i] and size[i] == size[j] and sh == size[i] and (dup[i] is None or j < dup[i]):
            dup[i] = j
    # mostly contained: best share of this collection's ids found in a bigger collection
    best = [(0.0, None)] * n
    for i, j, sh in edges:
        for a, b in ((i, j), (j, i)):
            if dup[a] is None and size[a] and size[b] > size[a]:
                share = sh / size[a]
                if share > best[a][0] or (share == best[a][0] and best[a][1] is not None and b < best[a][1]):
                    best[a] = (share, b)
    contained = [b if dup[i] is None and s >= 0.5 else None for i, (s, b) in enumerate(best)]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, sh in edges:
        small = min(size[i], size[j])
        if small > 0 and sh >= inv.SAME_SHARE * small:
            parent[find(i)] = find(j)
    first = {}
    for i, c in enumerate(cols):
        if uid := inv.donor_id(c["label"]):
            parent[find(i)] = find(first.setdefault(uid, i))
    first_prefix = {}
    for i, c in enumerate(cols):  # files from one archive were sent by one donor
        p = c["label"].split("::")[0]
        if "::" in c["label"]:
            for j in first_prefix.get(p, []):
                parent[find(i)] = find(j)
        first_prefix.setdefault(p, []).append(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    if annotate:
        for gid, members in enumerate(groups):
            for i in members:
                rows[i]["donor_group"] = gid
        for i in range(n):
            rows[i]["duplicate_of"] = rows[dup[i]]["label"] if dup[i] is not None else None
            rows[i]["contained_in"] = ({"label": rows[contained[i]]["label"], "share": round(best[i][0], 4)}
                                       if contained[i] is not None else None)
        for i, j, sh in sorted(edges, key=lambda e: (e[0], e[1])):
            if sh:
                rows[i].setdefault("shared_review_ids", []).append({"with": rows[j]["label"], "shared": sh})
    return groups, sum(d is not None for d in dup), sum(c is not None for c in contained), rows


def _group_key(tag, cols, members):
    return _sha(tag + "|" + "|".join(cols[i]["ckey"] for i in members))


def merge_groups(cache, cols, groups, used):
    """merge_group of every donor (cached by its collections): [(unique reviews, {category: reviews})]."""
    out = []
    for members in groups:
        key = _group_key("m", cols, members)
        used.add(key)
        path = cache.groups / f"{key}.json"
        hit = None
        if path.exists():
            try:
                hit = json.loads(path.read_text(encoding="utf-8")).get("merge")
            except Exception:  # noqa: BLE001
                hit = None
        if hit is None:
            ids = [cache.read(cols[i]["fkey"], cols[i]["k"], "ids", cols[i]["n"]) for i in members]
            cats = [cache.read(cols[i]["fkey"], cols[i]["k"], "cats", cols[i]["n"]) for i in members]
            count, per = inv.merge_group(ids, cats)
            hit = [count, list(per.items())]
            _atomic_json(path, {"ckeys": [cols[i]["ckey"] for i in members], "merge": hit})
        out.append((int(hit[0]), dict(hit[1])))
    return out


def _bounds(values_sample, parts, dtype):
    if parts <= 1 or not values_sample.size:
        return np.zeros(0, dtype)
    q = np.quantile(values_sample, np.linspace(0, 1, parts + 1)[1:-1], method="lower")
    return np.unique(q.astype(dtype))


def id_ranges(cache, cols, scope=""):
    """Review-id range edges of the range passes (kept in the index while the total stays within 30%, so each file's
    cut positions are computed once) and the cut positions of each collection. scope names a separate set of edges
    and cuts for a subset of the collections (the page's dataset milestones), so a subset run never resets the full
    run's edges."""
    total = sum(c["n"] for c in cols)
    e = cache.index.get("id_edges" + scope)
    if not e or not (0.7 * e["total"] <= total <= 1.3 * e["total"]):
        sample = np.concatenate([npy_sample(cache.path(c["fkey"], c["k"], "ids"), c["n"]) for c in cols if c["n"]]
                                or [np.zeros(0, np.int64)])
        edges = _bounds(np.sort(sample), math.ceil(total / CHUNK_REVIEWS), np.int64)
        e = {"total": total, "edges": edges.tolist(), "v": (e or {}).get("v", 0) + 1}
        cache.index["id_edges" + scope] = e
    edges = np.array(e["edges"], np.int64)
    cuts = []
    for c in cols:
        sub = cache.index["files"][c["fkey"]]["subs"][c["k"]]
        if sub.get("cuts_v" + scope) != e["v"]:
            sub["cuts" + scope] = npy_bounds(cache.path(c["fkey"], c["k"], "ids"), c["n"], edges).tolist()
            sub["cuts_v" + scope] = e["v"]
        cuts.append(sub["cuts" + scope])
    return edges, cuts


def copies_and_arrivals(cache, cols, groups, history=True, scope=""):
    """cross_donor_copies over review-id ranges, plus (history) the arrival of every counted review: a review of a
    donor arrives with the earliest of the donor's files (or ghosts of them) holding it, and a review held by several
    donors as the same row with the earliest of those. Returns (copies, {arrival ms: reviews})."""
    edges, cuts = id_ranges(cache, cols, scope)
    # arrival times as codes in time order (bincount per range instead of sorting them)
    times = sorted({c["arrival"] for c in cols} | {g["arrival"] for c in cols for g in c["ghosts"]
                                                   if g.get("arrival") is not None})
    code = {t: k for k, t in enumerate(times)}
    counts = np.zeros(max(1, len(times)), np.int64)

    def part(i, name, p):
        b = cuts[i]
        return npy_read(cache.path(cols[i]["fkey"], cols[i]["k"], name), b[p], b[p + 1])

    ghost_cache = {}

    def ghost_parts(i):
        c = cols[i]
        if c["pid"] not in ghost_cache:
            parts = []
            for g in c["ghosts"]:
                for k, n in enumerate(g["subs"]):
                    if n and g.get("arrival") is not None:
                        a = cache.ghost_path(g["key"], k)
                        parts.append((a, npy_bounds(a, n, edges), code[g["arrival"]]))
            ghost_cache[c["pid"]] = parts
        return ghost_cache[c["pid"]]

    copies = 0
    for p in range(edges.size + 1):
        U, K, A = [], [], []
        for members in groups:
            live = [i for i in members if cols[i]["n"]]
            if not live:
                continue
            gh = [g for i in live for g in ghost_parts(i)] if history else []
            if len(live) == 1 and not gh:
                i = live[0]
                b = cuts[i]
                if b[p + 1] > b[p]:
                    U.append(part(i, "ids", p))
                    K.append(part(i, "keys", p))
                    A.append(np.full(b[p + 1] - b[p], code[cols[i]["arrival"]], np.int32))
                continue
            gi, gk, ga = [], [], []
            for i in live:
                b = cuts[i]
                if b[p + 1] > b[p]:
                    gi.append(part(i, "ids", p))
                    gk.append(part(i, "keys", p))
                    ga.append(np.full(b[p + 1] - b[p], code[cols[i]["arrival"]], np.int32))
            if not gi:
                continue
            gi, gk, ga = np.concatenate(gi), np.concatenate(gk), np.concatenate(ga)
            u, first = np.unique(gi, return_index=True)  # key of the first file holding the id (merge order)
            U.append(u)
            K.append(gk[first])
            o = np.lexsort((ga, gi))
            ua = ga[o][np.flatnonzero(np.r_[True, gi[o][1:] != gi[o][:-1]])]  # earliest file holding each id
            for a, b, arr in gh:
                if b[p + 1] > b[p]:
                    x = npy_read(a, b[p], b[p + 1])
                    j = np.searchsorted(u, x)
                    ok = j < u.size
                    ok[ok] = u[j[ok]] == x[ok]
                    ua[j[ok]] = np.minimum(ua[j[ok]], arr)
            A.append(ua)
        if not U:
            continue
        U, K, A = np.concatenate(U), np.concatenate(K), np.concatenate(A)
        # a review held by several donors as the same row (id and key) counts once: sort by id, then resolve the
        # few repeated ids by (id, key) (the same classes as one lexsort by (id, key) of everything)
        o = np.argsort(U)
        U, K, A = U[o], K[o], A[o]
        del o
        dup_id = U[1:] == U[:-1]
        rep = np.r_[dup_id, False] | np.r_[False, dup_id]
        if history:
            counts += np.bincount(A[~rep], minlength=counts.size)
        idx = np.flatnonzero(rep)
        if idx.size:
            idx = idx[np.lexsort((K[idx], U[idx]))]
            u, k = U[idx], K[idx]
            eq = (u[1:] == u[:-1]) & (k[1:] == k[:-1])
            copies += int(np.count_nonzero(eq))
            if history:
                amin = np.minimum.reduceat(A[idx], np.flatnonzero(np.r_[True, ~eq]))
                counts += np.bincount(amin, minlength=counts.size)
        del U, K, A, dup_id, rep, idx
    cache.save()  # cut positions of new files
    arrivals = {times[k]: int(v) for k, v in enumerate(counts) if v} if history else {}
    return copies, arrivals


class _Lazy:
    """Per-donor arrays loaded from the cache on access (review_dedup.cross_donor reads a few donors fully)."""

    def __init__(self, paths, sizes, dtype):
        self.paths, self.sizes, self.dtype = paths, sizes, dtype

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, d):
        if not self.sizes[d]:
            return np.zeros(0, self.dtype)
        return np.load(self.paths[d], mmap_mode="r")

    def __iter__(self):
        return (self[d] for d in range(len(self)))


def review_dedup(cache, cols, groups, used, scope=""):
    """donor_inventory.review_dedup_total from the cache: per donor (cached by its collections in priority order)
    the exact-id union minus whole-second copies and near-duplicates, then the cross-donor dedup with candidate pairs
    built over hash ranges. Returns (total, stats) as review_dedup_total."""
    size = [c["n"] for c in cols]
    stats = {"reviews_union": 0, "second_precision_copies": 0, "donors_second_precision": 0,
             "near_duplicates": 0, "donors_near_duplicates": 0}
    paths, sizes, hpaths = [], [], []
    for members in sorted(groups, key=lambda m: m[0]):
        prio = sorted(members, key=lambda i: (-size[i], i))
        key = _group_key("d", cols, prio)
        used.add(key)
        meta_path = cache.groups / f"{key}.json"
        meta = None
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8")).get("dedup")
            except Exception:  # noqa: BLE001
                meta = None
        if meta is None:
            ev, _ = rd.donor_union([cache.read(cols[i]["fkey"], cols[i]["k"], "ev", cols[i]["n"]) for i in prio])
            drop_c, drop_b = rd.within_donor(ev)
            kept = rd.cross_rows(ev[~(drop_c | drop_b)])
            h = rd._hash(rd._identity(kept))
            o = np.argsort(h, kind="stable")
            np.save(cache.groups / f"{key}.cross.npy", kept)
            np.save(cache.groups / f"{key}.h.npy", h[o])
            np.save(cache.groups / f"{key}.hrow.npy", o.astype(np.int64))
            meta = {"union": int(ev.size), "drop_c": int(drop_c.sum()), "drop_b": int(drop_b.sum()),
                    "kept": int(kept.size)}
            _atomic_json(meta_path, {"ckeys": [cols[i]["ckey"] for i in prio], "dedup": meta})
            del ev, drop_c, drop_b, kept, h, o
        stats["reviews_union"] += meta["union"]
        stats["second_precision_copies"] += meta["drop_c"]
        stats["donors_second_precision"] += int(meta["drop_c"] > 0)
        stats["near_duplicates"] += meta["drop_b"]
        stats["donors_near_duplicates"] += int(meta["drop_b"] > 0)
        paths.append(cache.groups / f"{key}.cross.npy")
        hpaths.append(key)
        sizes.append(meta["kept"])
    # candidate pairs over hash ranges (equal hashes fall in one range; joined in range order = one global pass)
    live = [d for d, s in enumerate(sizes) if s]
    candidates = None
    if len(live) >= 2:
        hp = cache.index.get("hash_parts" + scope)
        total = sum(sizes)
        if not hp or not (0.7 * hp["total"] <= total <= 1.3 * hp["total"]):
            hp = {"total": total, "parts": max(1, math.ceil(total / CHUNK_REVIEWS))}
            cache.index["hash_parts" + scope] = hp
        parts = hp["parts"]
        edges = np.array([(k << 64) // parts for k in range(1, parts)], dtype=np.uint64)
        hs = {d: cache.groups / f"{hpaths[d]}.h.npy" for d in live}
        rows = {d: cache.groups / f"{hpaths[d]}.hrow.npy" for d in live}
        cut = {}
        for d in live:
            meta_path = cache.groups / f"{hpaths[d]}.cuts{scope}.json"
            got = None
            if meta_path.exists():
                try:
                    got = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    got = None
            if not got or got.get("parts") != parts:
                got = {"parts": parts, "cuts": npy_bounds(hs[d], sizes[d], edges).tolist()}
                _atomic_json(meta_path, got)
            cut[d] = got["cuts"]

        def by_hash_range():
            for p in range(parts):
                h = np.concatenate([npy_read(hs[d], cut[d][p], cut[d][p + 1]) for d in live])
                donor = np.concatenate([np.full(cut[d][p + 1] - cut[d][p], d, np.int32) for d in live])
                row = np.concatenate([npy_read(rows[d], cut[d][p], cut[d][p + 1]).astype(np.int32) for d in live])
                o = np.argsort(h, kind="stable")
                h, donor, row = h[o], donor[o], row[o]
                del o
                yield rd.orient_pairs(rd.run_pairs(h, donor, row))

        candidates = by_hash_range()
    # strict blocks of donor pairs, keyed by the two donors' contents (reused while neither donor changes)
    spath = cache.root / f"strict-blocks{scope}.json"
    try:
        sc = {tuple(k.split("|")): v for k, v in json.loads(spath.read_text(encoding="utf-8")).items()}
    except Exception:  # noqa: BLE001
        sc = {}
    EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
    for old in EXTRACT_ROOT.glob("pairs-*"):  # left by a run that was killed
        if time.time() - old.stat().st_mtime > 6 * 3600:
            shutil.rmtree(old, ignore_errors=True)
    scratch = tempfile.mkdtemp(prefix="pairs-", dir=EXTRACT_ROOT)
    try:
        drops, cstats = rd.cross_donor(_Lazy(paths, sizes, rd.CROSS_DT), candidates=candidates, strict_cache=sc,
                                       donor_keys=hpaths, scratch=scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    live_keys = set(hpaths)
    _atomic_json(spath, {f"{a}|{b}": v for (a, b), v in sc.items() if a in live_keys and b in live_keys})
    stats.update({f"cross_donor_{k}": v for k, v in cstats.items()})
    stats["donors_losing_reviews"] = int(sum(1 for d in drops if d.any()))
    total = sum(sizes) - cstats["copies_dropped"]
    return total, stats


def gc_groups(cache, used, keep_hours=6):
    """Drop per-donor caches not used by this run nor touched for keep_hours (donors that grew or merged)."""
    limit = time.time() - keep_hours * 3600
    for meta in cache.groups.glob("*.json"):
        if meta.stem in used:
            os.utime(meta)
        elif meta.stat().st_mtime < limit:
            for p in cache.groups.glob(meta.stem + ".*"):
                p.unlink(missing_ok=True)


def aggregate(cols, groups, n_dup, n_contained, merged, copies, dedup_total, dedup_stats, rows=None):
    """The aggregate of donor_inventory.py's full run (same fields, same rules, same dict orders)."""
    n = len(cols)
    size = [c["n"] for c in cols]
    rows = rows or [dict(c["row"], label=c["label"], kind=c["kind"], file_sha256=c["sha"], source=c["source"])
                    for c in cols]
    group_reviews, cat_reviews, cat_donors = {}, {}, {}
    for g, (members, (count, per)) in enumerate(zip(groups, merged)):
        group_reviews[g] = count
        for k, v in per.items():
            cat_reviews[k] = cat_reviews.get(k, 0) + v
        known = {k: v for k, v in per.items() if k not in ("Deleted cards", "Unknown") and v > 0}
        if not known and per.get("Unknown", 0) > 0:
            known = {"Unknown": per["Unknown"]}
        if known:
            main_cat = max(known, key=known.get)
            cat_donors[main_cat] = cat_donors.get(main_cat, 0) + 1
            for i in members:
                rows[i]["donor_main_subject"] = main_cat
    src_reviews, src_donors = {}, {}
    for g, members in enumerate(groups):
        if not group_reviews[g]:
            continue
        weight = {}
        for i in members:
            weight[rows[i]["source"]] = weight.get(rows[i]["source"], 0) + size[i]
        src = max(weight, key=weight.get)
        src_reviews[src] = src_reviews.get(src, 0) + group_reviews[g]
        src_donors[src] = src_donors.get(src, 0) + 1
    ok = [r for r in rows if "error" not in r]
    return {
        "generated": datetime.now().isoformat(timespec="minutes"),
        "files": len({r["file_sha256"] for r in rows}),
        "collections": n,
        "errors": n - len(ok),
        "exact_duplicates": n_dup,
        "mostly_contained": n_contained,
        "donors_estimated": len(groups),
        "reviews_raw_sum": sum(r.get("reviews", 0) for r in ok),
        "reviews_unique": sum(group_reviews.values()) - copies,
        "reviews_copied_across_donors": copies,
        "reviews_after_review_dedup": dedup_total,
        "review_dedup": dedup_stats,
        "donors_with_reviews": sum(1 for c in group_reviews.values() if c > 0),
        "collections_without_review_history": sum(1 for r in ok if r.get("reviews", 0) == 0),
        "donors_10k_plus_reviews": sum(1 for c in group_reviews.values() if c >= 10_000),
        "first_review": min((r["first_review"] for r in ok if r.get("first_review")), default=None),
        "last_review": max((r["last_review"] for r in ok if r.get("last_review")), default=None),
        "reviews_by_source": src_reviews,
        "donors_by_source": src_donors,
        # donor sizes for the page's histogram: donors per half-decade bin (publish_donations_page merges sparse
        # bins and rounds the median before anything is published)
        "donors_by_reviews_log": log_bin_counts(group_reviews.values()),
        "reviews_per_donor_median": median_positive(group_reviews.values()),
    }


LOG_BINS_PER_DECADE = 2  # half-decade bins: edges 1, 3, 10, 32, 100, 316, 1,000, 3,162, 10,000, 31,623, ...


def log_edge(k, per_decade=LOG_BINS_PER_DECADE):
    """Lower edge of log bin k in reviews: round(10 ** (k / per_decade)), so bins are exact on integers."""
    return round(10 ** (k / per_decade))


def log_bin_index(c, per_decade=LOG_BINS_PER_DECADE):
    """The bin k with log_edge(k) <= c < log_edge(k + 1), for c >= 1."""
    k = max(0, int(math.floor(math.log10(c) * per_decade)))
    while k > 0 and c < log_edge(k, per_decade):
        k -= 1
    while c >= log_edge(k + 1, per_decade):
        k += 1
    return k


def log_bin_counts(sizes, per_decade=LOG_BINS_PER_DECADE):
    """Donors (sizes > 0) per log bin: a list indexed by k, up to the last non-empty bin."""
    counts = []
    for c in sizes:
        if c > 0:
            k = log_bin_index(c, per_decade)
            counts += [0] * (k + 1 - len(counts))
            counts[k] += 1
    return counts


def median_positive(sizes):
    s = sorted(c for c in sizes if c > 0)
    if not s:
        return None
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 else (s[m - 1] + s[m]) / 2


def donor_arrivals(cols, groups):
    """Arrival of each donor with reviews: its earliest file (or earlier version of one) holding reviews."""
    out = []
    for members in groups:
        times = []
        for i in members:
            c = cols[i]
            if c["n"]:
                times.append(c["arrival"])
            times += [g["arrival"] for g in c["ghosts"] if g.get("arrival") is not None and any(g["subs"])]
        if any(cols[i]["n"] for i in members):
            out.append(min(times))
    return out


def compute(cache, cols, history=True, annotate=False, pairs=None, scope="", gc=True):
    """Everything the page needs for these collections: the aggregate (as a full run) and the arrival data.
    For a subset of the collections (the page's dataset milestones) pass a scope (its own range edges, cuts and
    strict-block cache, so the full run's stay valid) and gc=False (its per-donor caches are never collected here:
    the full run's would be, when no full compute touched them for hours)."""
    t0 = time.time()
    pairs = update_pairs(cache, cols) if pairs is None else pairs
    groups, n_dup, n_contained, rows = group_cols(cols, pairs, annotate=annotate)
    t1 = time.time()
    used = set()
    merged = merge_groups(cache, cols, groups, used)
    t2 = time.time()
    copies, arrivals = copies_and_arrivals(cache, cols, groups, history=history, scope=scope)
    t3 = time.time()
    dedup_total, dedup_stats = review_dedup(cache, cols, groups, used, scope=scope)
    t4 = time.time()
    if gc:
        gc_groups(cache, used)
    agg = aggregate(cols, groups, n_dup, n_contained, merged, copies, dedup_total, dedup_stats,
                    rows=rows if annotate else None)
    log(f"compute {len(cols)} collections: grouping {t1 - t0:.1f} s, unions {t2 - t1:.1f} s, "
        f"copies/arrivals {t3 - t2:.1f} s, review dedup {t4 - t3:.1f} s; memory {memory_gb()}")
    return {"agg": agg, "rows": rows, "arrivals": arrivals, "donors": donor_arrivals(cols, groups),
            "collections": [c["first_arrival"] for c in cols]}


# ------------------------------------------------------------------------------------------------------- history


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def parse_iso(t):
    return int(datetime.strptime(t, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc).timestamp() * 1000)


def bin_ends(t_first, until):
    """Grid points (multiples of BIN_MS, UTC) after t_first up to until."""
    start = (t_first // BIN_MS + 1) * BIN_MS
    return list(range(start, until + 1, BIN_MS)) if until >= start else []


def walk_points(ends, donors_at, last_donors):
    """Bin ends where the donors counted since the previous point reach MIN_DONORS_PER_POINT (merged forward)."""
    out = []
    for t in ends:
        d = donors_at(t)
        if d - last_donors >= MIN_DONORS_PER_POINT:
            out.append(t)
            last_donors = d
    return out


def series(data):
    """Callables (reviews, donors, collections) arrived strictly before t, from compute()'s arrival data."""
    at = np.array(sorted(data["arrivals"]), np.int64)
    cum = np.cumsum([data["arrivals"][int(t)] for t in at]) if at.size else np.zeros(0, np.int64)
    don = np.sort(np.array(data["donors"], np.int64))
    col = np.sort(np.array(data["collections"], np.int64))

    def reviews(t):
        k = np.searchsorted(at, t, side="left")
        return int(cum[k - 1]) if k else 0

    return reviews, (lambda t: int(np.searchsorted(don, t, side="left"))), \
        (lambda t: int(np.searchsorted(col, t, side="left")))


def plan(cache, cols, pending, t_first, frozen, now=None, margin_s=60):
    """Pass 1 (cheap: grouping only): the bin ends after the last published point where a new point qualifies,
    up to the horizon (now, and before any file not read yet). Returns (point times, horizon, pairs)."""
    now = time.time() if now is None else now
    horizon = int((now - margin_s) * 1000)
    for it in pending:
        horizon = min(horizon, t_first if it["arrival"] is None else it["arrival"])
    pairs = update_pairs(cache, cols)
    groups, _, _, _ = group_cols(cols, pairs)
    don = np.sort(np.array(donor_arrivals(cols, groups), np.int64))
    last_t = parse_iso(frozen[-1]["t"]) if frozen else 0
    last_d = frozen[-1]["donors"] if frozen else 0
    ends = [t for t in bin_ends(t_first, horizon) if t > last_t]
    return walk_points(ends, lambda t: int(np.searchsorted(don, t, side="left")), last_d), horizon, pairs


def history_points(data, t_first, frozen, until):
    """Points after the frozen (published) ones up to `until`, from the arrival data of the files before it."""
    reviews, donors, collections = series(data)
    last_t = parse_iso(frozen[-1]["t"]) if frozen else 0
    last_d = frozen[-1]["donors"] if frozen else 0
    ends = [t for t in bin_ends(t_first, until) if t > last_t]
    return [{"t": iso(t), "donors": donors(t), "reviews": reviews(t), "collections": collections(t)}
            for t in walk_points(ends, donors, last_d)]


def subset_fingerprint(cols):
    items = sorted({(c["folder"], c["name"], c["size"], c["mtime_ns"]) for c in cols})
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------------------ CLI


def full_run(folders, scratch, labels=SOURCES, workers=4, keep=False, snapshot=None, cache_dir=None, settle=0,
             error_after=0):
    """A complete inventory: every file read again into a fresh cache (unless cache_dir is given), then the
    cross-file steps. Returns compute()'s result."""
    scratch = Path(scratch)
    root = Path(cache_dir) if cache_dir else scratch / "cache"
    if not cache_dir:
        shutil.rmtree(root, ignore_errors=True)
    cache = Cache(root)
    try:
        cols, pending, t_first, _ = refresh(folders, cache, labels, settle=settle, error_after=error_after,
                                            workers=workers, snapshot=snapshot)
        if pending:
            log(f"{len(pending)} files not read yet (unsettled or failing)")
        return compute(cache, cols, history=False, annotate=True)
    finally:
        if not cache_dir and not keep:
            shutil.rmtree(root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folder", action="append", help="donation folder (repeatable; default: the four folders)")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--settle", type=int, default=SETTLE_S)
    ap.add_argument("--error-after", type=int, default=ERROR_AFTER_S)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--snapshot", help="JSON list of 'folder/name' to restrict to (equality checks)")
    ap.add_argument("--aggregate", required=True, help="aggregate JSON (as donor_inventory.py --aggregate)")
    args = ap.parse_args()
    from publish_donations_page import DEFAULT_FOLDERS
    folders = [Path(f) for f in (args.folder or DEFAULT_FOLDERS)]
    snap = set(json.loads(Path(args.snapshot).read_text(encoding="utf-8"))) if args.snapshot else None
    t0 = time.time()
    cache = Cache(args.cache)
    cols, pending, _, _ = refresh(folders, cache, settle=args.settle, error_after=args.error_after,
                                  workers=args.workers, snapshot=snap)
    res = compute(cache, cols, history=False)
    Path(args.aggregate).write_text(json.dumps(res["agg"], indent=1), encoding="utf-8")
    log(f"{len(cols)} collections, {len(pending)} pending, {time.time() - t0:.0f} s, memory {memory_gb()}")


if __name__ == "__main__":
    main()

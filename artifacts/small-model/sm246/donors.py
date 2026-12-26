"""SM196 donor users: grouping, review-level dedup, leak check, size-matched sample, build (CPU only).

Everything per donor (groups, file paths, overlap counts, the slot -> donor plan) stays in LOCAL
(%LOCALAPPDATA%/anki-rwkv-donations/sm196/); the built users go to wt/sm196/data/ (gitignored, never committed).
The donation folders (D:/anki-rwkv-revlog-only), the watcher's inventory cache and the pipeline code are only READ:
the cache's index / pairs / strict blocks are copied to LOCAL first, nothing is written under the cache, and the main
repository's scripts (donations_to_dataset, donations_incremental, donor_inventory, review_dedup) are imported as
libraries, unchanged.

  python sm196_donors.py groups     donor groups of the inventory (donor_inventory.group_donors rules, from the
                                    cached pairs) -> LOCAL/donors.json
  python sm196_donors.py cross      DQ06 (a): review_dedup.cross_donor over all donors (cached per-donor rows) ->
                                    LOCAL/cross-drops/<gid>.npy (dropped review ids)
  python sm196_donors.py overlap    leak check: every donor's reviews vs the evaluation users (732 set + decisive)
                                    on (answer ms, rating, duration) -> LOCAL/overlap.json, aggregate overlap.json here
  python sm196_donors.py sample [--n 2500]   size-matched sample of non-overlapping donors, one per arm-A slot, built
                                    with donations_to_dataset's rules -> data/, LOCAL/plan.json, aggregate here
  python sm196_donors.py selftest   synthetic overlap: the leak check flags an injected copy and nothing else
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_n, "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
MAIN = Path("C:/Users/jonat/workspace/anki-rwkv")
sys.path.insert(0, str(MAIN / "scripts"))
import donations_incremental as inc  # noqa: E402
import donations_to_dataset as dtd  # noqa: E402
import donor_inventory as inv  # noqa: E402
import review_dedup as rd  # noqa: E402

LOCAL = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations" / "sm246"
CACHE = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations" / "inventory-cache"
SNAP = LOCAL / "snap"
DATA_SHOW = Path("C:/Users/jonat/workspace/wt/sm246-run/data/sm246-donors")
DATA_ANSWER = Path("C:/Users/jonat/workspace/wt/sm246-run/data/sm246-donors-answer-time")
TEN_K_ID = MAIN / "data" / "anki-revlogs-10k"                  # -id export: review_time = answer ms - duration
TEN_K = MAIN / "data" / "anki-revlogs-10k-original-20261011"   # the training export (answer-time layout)
USERS732 = Path("C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json")
USERSDEC = Path("C:/Users/jonat/workspace/wt/sm196/artifacts/small-model/sm196/users-decisive.json")
TIERS = Path("C:/Users/jonat/workspace/wt/sm196-run/artifacts/accuracy/tiers.json")
USER_BASE = 1_000_000
MAX_REVIEWS = 81920
DAY_MS = 86_400_000
SEED = 2025


def log(msg):
    print(f"[sm196 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def peak_gb():
    return inc.memory_gb()


# --------------------------------------------------------------------------------------------- groups
class SnapCache(inc.Cache):
    """The watcher's cache, read only: the index comes from LOCAL's snapshot, no directory is created."""

    def __init__(self):  # noqa: D401 - no super().__init__ (it creates directories)
        self.root = CACHE
        self.files = CACHE / "files"
        self.ghost_dir = CACHE / "ghosts"
        self.groups = CACHE / "groups"
        self.index_path = SNAP / "index.json"
        self.index = json.loads(self.index_path.read_text(encoding="utf-8"))


def snapshot():
    SNAP.mkdir(parents=True, exist_ok=True)
    for name in ("index.json", "pairs.npz", "strict-blocks.json"):
        shutil.copy2(CACHE / name, SNAP / name)


def load_cols():
    """refresh()'s collection list in the full run's order, from the snapshot index (no file is read or written)."""
    cache = SnapCache()
    items = inc.scan(dtd.FOLDERS, inc.SOURCES, settle=0)
    idx = cache.index
    cols, pending = [], 0
    for it in items:
        meta = idx["files"].get(it["fkey"])
        if meta is None:
            pending += 1
            continue
        for k, sub in enumerate(meta["subs"]):
            cols.append({"ckey": f"{it['fkey']}:{k}", "fkey": it["fkey"], "k": k, "source": it["source"],
                         "label": sub["label"], "kind": sub["kind"], "sha": sub["sha"], "row": sub["row"],
                         "n": sub["n"], "lo": sub["lo"], "hi": sub["hi"], "path": it["path"]})
    return cache, cols, pending


def load_pairs(cols):
    with np.load(SNAP / "pairs.npz", allow_pickle=False) as z:
        universe = [str(x) for x in z["universe"]]
        ia, ib, sh, win = z["ia"].tolist(), z["ib"].tolist(), z["sh"].tolist(), z["win"].tolist()
    keys = {c["ckey"] for c in cols}
    pairs = {(universe[a], universe[b]): (s, bool(w)) for a, b, s, w in zip(ia, ib, sh, win)
             if universe[a] in keys and universe[b] in keys}
    return pairs, set(universe)


def cmd_groups(args):
    snapshot()
    cache, cols, pending = load_cols()
    pairs, universe = load_pairs(cols)
    missing = [i for i, c in enumerate(cols) if c["n"] and c["ckey"] not in universe]
    if missing:   # collections not compared yet by the watcher: left out (their donors may be incomplete)
        log(f"{len(missing)} collections not in the cached pairs; left out")
        drop = set(missing)
        cols = [c for i, c in enumerate(cols) if i not in drop]
    groups, n_dup, n_cont, _ = inc.group_cols(cols, pairs)
    size = [c["n"] for c in cols]
    donors = []
    for gid, members in enumerate(sorted(groups, key=lambda m: m[0])):
        ids = [cache.read(cols[i]["fkey"], cols[i]["k"], "ids", cols[i]["n"]) for i in members]
        union = int(np.unique(np.concatenate(ids)).size) if ids else 0
        weight = {}
        for i in members:
            weight[cols[i]["source"]] = weight.get(cols[i]["source"], 0) + size[i]
        prio_inv = sorted(members, key=lambda i: (-size[i], i))
        key_d = inc._group_key("d", cols, prio_inv)
        meta = None
        mp = cache.groups / f"{key_d}.json"
        if mp.exists():
            meta = json.loads(mp.read_text(encoding="utf-8")).get("dedup")
        donors.append({"gid": gid, "members": members, "ckeys": [cols[i]["ckey"] for i in members],
                       "paths": [cols[i]["path"] for i in members], "subs": [cols[i]["k"] for i in members],
                       "source": max(weight, key=weight.get), "union": union, "dkey": key_d,
                       "dedup_cached": meta, "kinds": sorted({cols[i]["kind"] for i in members})})
    save_json(LOCAL / "donors.json", {"cols": [{k: c[k] for k in ("ckey", "fkey", "k", "n", "source", "path")}
                                               for c in cols], "donors": donors})
    agg = {"collections": len(cols), "pending_files_left_out": pending, "not_compared_left_out": len(missing),
           "donor_groups": len(donors), "donors_with_reviews": sum(d["union"] > 0 for d in donors),
           "reviews_union": sum(d["union"] for d in donors), "exact_duplicates": n_dup, "mostly_contained": n_cont,
           "dedup_cached_for": sum(d["dedup_cached"] is not None for d in donors)}
    save_json(LOCAL / "groups-agg.json", agg)
    print(json.dumps(agg))


# --------------------------------------------------------------------------------------------- cross-donor dedup
def cmd_cross(args):
    cache, _, _ = load_cols()
    D = json.loads((LOCAL / "donors.json").read_text(encoding="utf-8"))
    cols, donors = D["cols"], D["donors"]
    own = LOCAL / "cross-rows"
    own.mkdir(parents=True, exist_ok=True)
    paths, sizes, hkeys, hfiles, rowfiles = [], [], [], [], []
    computed = 0
    for d in donors:
        meta = d["dedup_cached"]
        base = cache.groups / d["dkey"]
        if meta is not None and Path(f"{base}.cross.npy").exists() and Path(f"{base}.h.npy").exists():
            p, hp, rp, kept = Path(f"{base}.cross.npy"), Path(f"{base}.h.npy"), Path(f"{base}.hrow.npy"), meta["kept"]
        else:   # not cached (a donor changed since the watcher's last run): the same computation, in LOCAL
            computed += 1
            size = {i: c["n"] for i, c in enumerate(cols)}
            prio = sorted(d["members"], key=lambda i: (-size[i], i))
            ev, _ = rd.donor_union([cache.read(cols[i]["fkey"], cols[i]["k"], "ev", cols[i]["n"]) for i in prio])
            drop_c, drop_b = rd.within_donor(ev)
            k_rows = rd.cross_rows(ev[~(drop_c | drop_b)])
            h = rd._hash(rd._identity(k_rows))
            o = np.argsort(h, kind="stable")
            p, hp, rp = own / f"{d['gid']}.cross.npy", own / f"{d['gid']}.h.npy", own / f"{d['gid']}.hrow.npy"
            np.save(p, k_rows)
            np.save(hp, h[o])
            np.save(rp, o.astype(np.int64))
            kept = int(k_rows.size)
        paths.append(p)
        sizes.append(kept)
        hkeys.append(d["dkey"])
        hfiles.append(hp)
        rowfiles.append(rp)
    log(f"per-donor rows: {len(donors) - computed} cached, {computed} computed; memory {peak_gb()}")
    live = [i for i, s in enumerate(sizes) if s]
    total = sum(sizes)
    parts = max(1, -(-total // inc.CHUNK_REVIEWS))
    edges = np.array([(k << 64) // parts for k in range(1, parts)], dtype=np.uint64)
    cut = {d: inc.npy_bounds(hfiles[d], sizes[d], edges) for d in live}
    found = []
    for p in range(parts):
        h = np.concatenate([inc.npy_read(hfiles[d], cut[d][p], cut[d][p + 1]) for d in live])
        donor = np.concatenate([np.full(cut[d][p + 1] - cut[d][p], d, np.int32) for d in live])
        row = np.concatenate([inc.npy_read(rowfiles[d], cut[d][p], cut[d][p + 1]) for d in live])
        o = np.argsort(h, kind="stable")
        found.append(rd.run_pairs(h[o], donor[o], row[o]))
        del h, donor, row, o
    candidates = rd.orient_pairs(*found)
    try:
        sc = {tuple(k.split("|")): v for k, v in
              json.loads((SNAP / "strict-blocks.json").read_text(encoding="utf-8")).items()}
    except Exception:  # noqa: BLE001
        sc = {}
    drops, stats = rd.cross_donor(inc._Lazy(paths, sizes, rd.CROSS_DT), candidates=candidates, strict_cache=sc,
                                  donor_keys=hkeys)
    out = LOCAL / "cross-drops"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    n_donors = 0
    for i, m in enumerate(drops):
        if m.any():
            rows = np.load(paths[i], mmap_mode="r")
            np.save(out / f"{donors[i]['gid']}.npy", np.sort(np.asarray(rows["id"][np.flatnonzero(m)])))
            n_donors += 1
    agg = {"reviews_after_within_donor": int(total), "copies_dropped": int(stats["copies_dropped"]),
           "donors_giving_up_copies": n_donors, "computed_here": computed, "memory": peak_gb()}
    save_json(LOCAL / "cross-agg.json", agg)
    print(json.dumps(agg))


# --------------------------------------------------------------------------------------------- leak check
def mix(x):
    """splitmix64 finaliser (uint64 -> uint64)."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def triple_hash(ids, ease, dur):
    with np.errstate(over="ignore"):
        a = mix(np.asarray(ids, np.int64).view(np.uint64))
        b = mix((np.asarray(dur, np.int64).view(np.uint64) << np.uint64(3)) ^ np.asarray(ease, np.uint64))
        return mix(a ^ (b * np.uint64(0x9E3779B97F4A7C15)))


def eval_users():
    u732 = json.loads(USERS732.read_text())["users"]
    dec = json.loads(USERSDEC.read_text())["users"]
    return sorted(set(u732) | set(dec)), len(u732), len(dec)


def eval_index(users):
    """Sorted triple hashes and answer ids of every evaluation user's reviews, with the user of each (int32)."""
    hs, us, ids = [], [], []
    for u in users:
        f = pd.read_parquet(TEN_K_ID / "revlogs" / f"user_id={u}", columns=["rating", "duration", "review_time"])
        answer = f["review_time"].to_numpy(np.int64) + f["duration"].to_numpy(np.int64)
        hs.append(triple_hash(answer, f["rating"].to_numpy(), f["duration"].to_numpy()))
        ids.append(answer)
        us.append(np.full(len(f), u, np.int16))
    a = np.concatenate(ids)
    del ids
    a.sort()
    h, u = np.concatenate(hs), np.concatenate(us)
    del hs, us
    o = np.argsort(h, kind="stable")
    h = h[o]
    u = u[o]
    del o
    return h, u, a, None


def match_counts(h_eval, u_eval, h):
    """For query hashes h: the evaluation users matched ({user: count}) and the number of matched rows."""
    lo = np.searchsorted(h_eval, h, "left")
    hi = np.searchsorted(h_eval, h, "right")
    hit = hi > lo
    got = {}
    if hit.any():
        for a, b in zip(lo[hit], hi[hit]):
            for u in np.unique(u_eval[a:b]):
                got[int(u)] = got.get(int(u), 0) + 1
    return got, int(hit.sum())


def donor_overlap(ev, E):
    """Leak counts of one donor's unique reviews (EVENT_DT rows): triple matches per evaluation user, the same with
    the ids shifted by +1 day (chance control), and answer-id-only matches."""
    h_eval, hu, a_eval, _ = E
    triple, n_triple = match_counts(h_eval, hu, triple_hash(ev["id"], ev["ease"], ev["time"]))
    _, n_ctl = match_counts(h_eval, hu, triple_hash(ev["id"] + DAY_MS, ev["ease"], ev["time"]))
    lo, hi = np.searchsorted(a_eval, ev["id"], "left"), np.searchsorted(a_eval, ev["id"], "right")
    return {"triple": triple, "n_triple": n_triple, "n_control": n_ctl, "n_id": int((hi > lo).sum())}


def cmd_overlap(args):
    cache, _, _ = load_cols()
    D = json.loads((LOCAL / "donors.json").read_text(encoding="utf-8"))
    cols, donors = D["cols"], D["donors"]
    users, n732, ndec = eval_users()
    E = eval_index(users)
    log(f"evaluation index: {len(users)} users, {E[0].size} reviews; memory {peak_gb()}")
    out = []
    for d in donors:
        if not d["union"]:
            out.append({"gid": d["gid"], "n_triple": 0, "n_control": 0, "n_id": 0, "triple": {}})
            continue
        ev, _ = rd.donor_union([cache.read(cols[i]["fkey"], cols[i]["k"], "ev", cols[i]["n"]) for i in d["members"]])
        r = donor_overlap(ev, E)
        r["gid"] = d["gid"]
        r["triple"] = {str(k): v for k, v in r["triple"].items()}
        out.append(r)
    save_json(LOCAL / "overlap.json", out)
    excluded = [r for r in out if r["n_triple"] > 0]
    agg = {"evaluation_users": len(users), "users_732": n732, "users_decisive": ndec,
           "evaluation_reviews": int(E[0].size),
           "rule": "a donor is excluded when at least one of its reviews has the (answer ms, rating, duration) of a "
                   "review of an evaluation user",
           "donors_checked": sum(1 for d in donors if d["union"]), "donors_excluded": len(excluded),
           "evaluation_users_touched": len({u for r in excluded for u in r["triple"]}),
           "evaluation_users_touched_in_732": len({int(u) for r in excluded for u in r["triple"]}
                                                  & set(json.loads(USERS732.read_text())["users"])),
           "excluded_matches_bins": np.histogram([r["n_triple"] for r in excluded],
                                                 [1, 2, 10, 100, 1000, 10**4, 10**9])[0].tolist(),
           "bins_edges": [1, 2, 10, 100, 1000, 10000],
           "chance_control_donors_with_any_match": sum(1 for r in out if r["n_control"] > 0),
           "chance_control_matches_total": sum(r["n_control"] for r in out),
           "answer_id_only_donors_with_any_match": sum(1 for r in out if r["n_id"] > 0),
           "answer_id_only_matches_total": sum(r["n_id"] for r in out),
           "memory": peak_gb()}
    save_json(HERE / "overlap.json", agg)
    print(json.dumps(agg))


def cmd_selftest(args):
    """Synthetic overlap: 3 fake evaluation users; a donor holding 5 copied reviews of user 2 (one with a rounded
    duration that must NOT match), a donor whose ids are shifted by 1 s, a clean donor."""
    rng = np.random.default_rng(0)
    users = {1: 5000, 2: 3000, 3: 100}
    ids = {u: np.sort(rng.integers(1_600_000_000_000, 1_700_000_000_000, n)) for u, n in users.items()}
    ease = {u: rng.integers(1, 5, len(v)).astype(np.int8) for u, v in ids.items()}
    dur = {u: rng.integers(500, 60000, len(v)) for u, v in ids.items()}
    hs = np.concatenate([triple_hash(ids[u], ease[u], dur[u]) for u in users])
    us = np.concatenate([np.full(len(ids[u]), u, np.int32) for u in users])
    aa = np.concatenate([ids[u] for u in users])
    o, oa = np.argsort(hs), np.argsort(aa)
    E = (hs[o], us[o], aa[oa], None)

    def ev_of(i, e, t):
        ev = np.zeros(len(i), rd.EVENT_DT)
        ev["id"], ev["ease"], ev["time"] = i, e, t
        return ev
    own = rng.integers(1_600_000_000_000, 1_700_000_000_000, 20000)
    pick = rng.choice(len(ids[2]), 5, replace=False)
    copy_ids, copy_e, copy_t = ids[2][pick], ease[2][pick], dur[2][pick].copy()
    copy_t[0] = (copy_t[0] // 1000) * 1000 + (1 if copy_t[0] % 1000 == 0 else 0)   # a different duration
    leak = ev_of(np.r_[own, copy_ids], np.r_[rng.integers(1, 5, own.size).astype(np.int8), copy_e],
                 np.r_[rng.integers(500, 60000, own.size), copy_t])
    shifted = ev_of(ids[1][:2000] + 1000, ease[1][:2000], dur[1][:2000])
    clean = ev_of(own, rng.integers(1, 5, own.size).astype(np.int8), rng.integers(500, 60000, own.size))
    r = {name: donor_overlap(ev, E) for name, ev in (("leak", leak), ("shifted_1s", shifted), ("clean", clean))}
    ok = (r["leak"]["n_triple"] == 4 and r["leak"]["triple"] == {2: 4} and r["leak"]["n_id"] >= 5
          and r["shifted_1s"]["n_triple"] == 0 and r["clean"]["n_triple"] == 0)
    res = {"ok": bool(ok), **{k: {kk: (vv if kk != "triple" else {str(a): b for a, b in vv.items()})
                                  for kk, vv in v.items()} for k, v in r.items()}}
    print(json.dumps(res))
    return res


# --------------------------------------------------------------------------------------------- sample + build
def gate_slots(n):
    """Arm A: the first n gate training users in SM189's seeded order, with the reviews the trainer takes."""
    import pyarrow.parquet as pq
    users = list(json.loads(TIERS.read_text())["tiers"]["gate"]["train_users"])
    random.Random(SEED).shuffle(users)
    out = []
    for u in users[:n]:
        rows = sum(pq.ParquetFile(f).metadata.num_rows for f in (TEN_K / "revlogs" / f"user_id={u}").glob("*.parquet"))
        out.append({"slot": u, "rows": rows, "cap": min(rows, MAX_REVIEWS)})
    return out


def remap(values, universe):
    """Monotone dense ranks (the 10k training export's ids are order-preserving small integers)."""
    u = np.unique(universe)
    return np.searchsorted(u, values).astype(np.int64)


def build_donor(job):
    """One donor -> (show-time and answer-time frames written), as donations_to_dataset's pass 2 for this donor."""
    d, user, scratch_root = job
    scratch = Path(scratch_root) / f"b{user}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        parts, answered, days = [], [], []
        for path, k in zip(d["paths"], d["subs"]):
            got = None
            for kk, (_, sqlite_path, _, _) in enumerate(inv.entry_sources(path, scratch, f"x{k}")):
                try:
                    if kk == k:
                        got = dtd.extract_arrays(sqlite_path)
                finally:
                    if Path(sqlite_path).parent == scratch:
                        Path(sqlite_path).unlink(missing_ok=True)
            if got is None:
                return {"user": user, "gid": d["gid"], "error": "collection missing"}
            rev, cards, decks, day = got
            parts.append((rev, cards, decks))
            answered.append(int(rev.size))
            days.append(day)
        prio = sorted(range(len(parts)), key=lambda i: (-answered[i], d["members"][i]))
        rev, cards, decks = dtd.merge_donor([parts[i] for i in prio])
        union = int(rev.size)
        drop_c, drop_b = rd.within_donor(rev)
        rev = rev[~(drop_c | drop_b)]
        cross_file = LOCAL / "cross-drops" / f"{d['gid']}.npy"
        n_cross = 0
        if cross_file.exists():
            cross_ids = np.load(cross_file)
            m = np.isin(rev["id"], cross_ids)
            n_cross = int(m.sum())
            rev = rev[~m]
        bad = rev["id"] < dtd.MIN_REVIEW_MS
        n_bad = int(bad.sum())
        rev = rev[~bad]
        all_cids = rev["cid"].copy()
        day_cfg = next((days[i] for i in prio if days[i]), {})
        nda, day_info = dtd.next_day_at(day_cfg, int(rev["id"].max())) if rev.size else (0, {})
        show = dtd.build_revlogs(rev, nda, show_time=True) if rev.size else None
        if show is None:
            return {"user": user, "gid": d["gid"], "rows": 0, "union": union}
        answer = dtd.build_revlogs(rev, nda, show_time=False)
        # ids as the 10k training export: order-preserving small integers (the loader's float64 note placeholder
        # for deleted cards, ID_PLACEHOLDER + card id, then rounds the same way as for the 10k users)
        card_u = np.r_[cards["id"], all_cids]
        deck_u = np.r_[decks["id"], cards["did"]]
        for fr in (show, answer):
            fr["card_id"] = remap(fr["card_id"].to_numpy(), card_u)
        cards_df = pd.DataFrame({"card_id": remap(cards["id"], card_u), "note_id": remap(cards["nid"], cards["nid"]),
                                 "deck_id": remap(cards["did"], deck_u)})
        parent = decks["parent"]
        decks_df = pd.DataFrame({"deck_id": remap(decks["id"], deck_u),
                                 "parent_id": np.where(np.isin(parent, deck_u), remap(parent, deck_u), -1),
                                 "preset_id": remap(decks["preset"], decks["preset"])})
        dtd.write_user(DATA_SHOW, user, show, cards_df, decks_df)
        dtd.write_user(DATA_ANSWER, user, answer, cards_df, decks_df)
        dur = show["duration"].to_numpy()
        return {"user": user, "gid": d["gid"], "rows": int(len(show)), "union": union,
                "within_c": int(drop_c.sum()), "within_b": int(drop_b.sum()), "cross": n_cross, "bad_time": n_bad,
                "deleted_rows": int((~show["card_id"].isin(cards_df["card_id"])).sum()),
                "day_rule": day_info.get("rule"), "offset_source": day_info.get("offset_source"),
                "rollover_source": day_info.get("rollover_source"),
                "dur0": int((dur == 0).sum()), "dur60": int((dur >= 60000).sum()), "source": d["source"],
                "kinds": d["kinds"]}
    except Exception as exc:  # noqa: BLE001
        return {"user": user, "gid": d["gid"], "error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def cmd_sample(args):
    D = json.loads((LOCAL / "donors.json").read_text(encoding="utf-8"))
    donors = {d["gid"]: d for d in D["donors"]}
    overlap = {r["gid"]: r for r in json.loads((LOCAL / "overlap.json").read_text(encoding="utf-8"))}
    cross_n = {int(p.stem): int(np.load(p, mmap_mode="r").size) for p in (LOCAL / "cross-drops").glob("*.npy")}
    slots = gate_slots(args.n)
    # estimated size: after the within-donor dedup (cached) and the cross-donor drops; the builder rules only remove
    est = {}
    for g, d in donors.items():
        if not d["union"] or overlap[g]["n_triple"] > 0:
            continue
        kept = d["dedup_cached"]["kept"] if d["dedup_cached"] else d["union"]
        est[g] = kept - cross_n.get(g, 0)
    log(f"eligible donors {len(est)}; slots {len(slots)}, reviews {sum(s['cap'] for s in slots)}")
    rng = np.random.default_rng(0)
    built = {}       # gid -> rows actually built (known after a build)
    results = {}     # gid -> build result
    user_of = {}     # gid -> donor user id (assigned at first build, in build order)
    plan = {}        # slot -> gid
    order = sorted(slots, key=lambda s: (-s["cap"], -s["rows"], s["slot"]))
    scratch_root = Path(tempfile.mkdtemp(prefix="sm196-build-"))
    for p in (DATA_SHOW, DATA_ANSWER):
        if p.exists() and any(p.iterdir()) and not args.resume:
            raise SystemExit(f"{p} is not empty (use --resume)")
    if args.resume and (LOCAL / "build-results.json").exists():
        for r in json.loads((LOCAL / "build-results.json").read_text(encoding="utf-8")):
            results[r["gid"]] = r
            user_of[r["gid"]] = r["user"]
            built[r["gid"]] = r.get("rows", 0) if "error" not in r else 0
    next_user = max(user_of.values(), default=USER_BASE) + 1
    rounds = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            rounds += 1
            used = set(plan.values())
            todo = []
            for s in order:
                if s["slot"] in plan:
                    continue
                size_of = lambda g: built.get(g, est[g])   # noqa: E731
                pool_g = [g for g in est if g not in used and size_of(g) >= s["cap"]]
                if not pool_g:
                    raise SystemExit(f"no donor left for a slot of {s['cap']} reviews")
                # size matching: donors whose size is within a factor f of the slot user's own size (uncapped),
                # widened until one exists
                target = s["rows"]
                for f in (1.25, 1.5, 2.0, 3.0, 5.0, 1e9):
                    near = [g for g in pool_g if target / f <= size_of(g) <= target * f]
                    if near:
                        break
                g = int(near[rng.integers(len(near))])
                plan[s["slot"]] = g
                used.add(g)
                if g not in results:
                    todo.append(g)
            if not todo:
                break
            jobs = []
            for g in todo:
                user_of[g] = next_user
                next_user += 1
                jobs.append((donors[g], user_of[g], str(scratch_root)))
            log(f"round {rounds}: building {len(jobs)} donors")
            for k, r in enumerate(pool.map(build_donor, jobs, chunksize=1), 1):
                results[r["gid"]] = r
                built[r["gid"]] = r.get("rows", 0) if "error" not in r else 0
                if k % 100 == 0:
                    log(f"  {k}/{len(jobs)} built; memory {peak_gb()}")
            save_json(LOCAL / "build-results.json", list(results.values()))
            # slots whose donor came out smaller than the slot (builder rules) are drawn again
            for s in order:
                g = plan.get(s["slot"])
                if g is not None and built.get(g, 0) < s["cap"]:
                    del plan[s["slot"]]
    shutil.rmtree(scratch_root, ignore_errors=True)
    errors = [r for r in results.values() if "error" in r]
    slot_rows = {s["slot"]: s for s in slots}
    plan_rows = {str(s): [user_of[g], slot_rows[s]["cap"]] for s, g in plan.items()}
    plan_doc = {"slots": plan_rows, "data": str(DATA_ANSWER), "time_data": str(DATA_SHOW)}
    save_json(LOCAL / "plan.json", plan_doc)
    save_json(LOCAL / "plan-gids.json", {str(s): g for s, g in plan.items()})
    used_r = [results[g] for g in plan.values()]
    n_reviews_a = sum(s["cap"] for s in slots)
    n_reviews_d = sum(v[1] for v in plan_rows.values())
    trunc = [min(1.0, slot_rows[s]["cap"] / results[g]["rows"]) for s, g in plan.items()]
    srcs = {}
    for r in used_r:
        srcs[r["source"]] = srcs.get(r["source"], 0) + 1
    dur_rows = sum(r["rows"] for r in used_r)
    agg = {"slots": len(slots), "phase_a_slots": len(slots) // 10, "reviews_arm_a": n_reviews_a,
           "reviews_arm_d": n_reviews_d, "totals_equal": n_reviews_a == n_reviews_d,
           "eligible_donors": len(est), "donors_built": len(results), "build_errors": len(errors),
           "build_rounds": rounds, "donors_used": len(plan), "donors_used_by_source": srcs,
           "donor_rows_built_total": dur_rows,
           "share_of_built_rows_used": round(n_reviews_d / max(dur_rows, 1), 4),
           "slot_rows_quantiles": np.quantile([s["rows"] for s in slots], [0.1, 0.5, 0.9]).round().tolist(),
           "donor_rows_quantiles": np.quantile([r["rows"] for r in used_r], [0.1, 0.5, 0.9]).round().tolist(),
           "kept_share_quantiles": np.quantile(trunc, [0.1, 0.5, 0.9]).round(4).tolist(),
           "deleted_card_review_share": round(sum(r["deleted_rows"] for r in used_r) / max(dur_rows, 1), 4),
           "day_rule": pd.Series([r["day_rule"] for r in used_r]).value_counts().to_dict(),
           "offset_source": pd.Series([r["offset_source"] for r in used_r]).value_counts().to_dict(),
           "duration_zero_share": round(sum(r["dur0"] for r in used_r) / max(dur_rows, 1), 5),
           "duration_60s_plus_share": round(sum(r["dur60"] for r in used_r) / max(dur_rows, 1), 5),
           "dedup_rows_dropped": {k: sum(r[k] for r in used_r) for k in ("within_c", "within_b", "cross", "bad_time")},
           "research_export_donors": sum(1 for r in used_r if "revlog" in r["kinds"]),
           "plan_sha256": sha_text(json.dumps(plan_doc, sort_keys=True)), "seed": 0, "memory": peak_gb()}
    save_json(HERE / "sample.json", agg)
    print(json.dumps(agg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("groups", "cross", "overlap", "sample", "selftest"))
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    {"groups": cmd_groups, "cross": cmd_cross, "overlap": cmd_overlap, "sample": cmd_sample,
     "selftest": cmd_selftest}[args.cmd](args)
    log(f"{args.cmd} done in {time.time() - t0:.0f} s; memory {peak_gb()}")


if __name__ == "__main__":
    main()

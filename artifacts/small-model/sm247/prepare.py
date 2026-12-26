"""SM247: from the built donors to the training, stopping and test groups (design.md). CPU only; per-donor files stay in LOCAL, stdout is aggregate only.
  screen    one line of statistics per donor -> LOCAL/screen.jsonl
  split     drop odd histories, draw candidates, find shared reviews, write LOCAL/groups.json
  windows   batches without a usable review (scripts/sm72_label_windows.py's scan): cut the history before it, or leave the donor out (0) -> LOCAL/trims.json"""
import json, os, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import mit_data as M
S, L = M.S, M.L; ANS, SHOW = S.DATA_ANSWER, S.DATA_SHOW; J = M.J; MIN_MATCH = 10


def stat(u):
    r = pd.read_parquet(ANS / f"revlogs/user_id={u}/data.parquet"); n = len(r); c = r["card_id"].to_numpy(); last = np.zeros(n, bool); last[n - 1 - np.unique(c[::-1], return_index=True)[1]] = True
    g = r["rating"].to_numpy(); d = r["day_offset"].to_numpy(); q = g[(r["elapsed_days"] > 0).to_numpy()]
    return dict(user=int(u), rows=n, labelled=int((~last).sum()), recall=float((q > 1).mean()) if len(q) else None, long=len(q), top=float(np.bincount(g, minlength=5)[1:].max() / n), dur0=float((r["duration"] == 0).mean()), days=int(len(np.unique(d))), busiest=int(np.bincount(d).max()), bad=bool((np.diff(d) < 0).any() or r["duration"].min() < 0 or g.min() < 1 or g.max() > 4))


def screen():
    us = sorted(r["user"] for r in map(json.loads, open(L / "build.jsonl")) if "error" not in r and r.get("rows")); t = time.time()
    with ProcessPoolExecutor(5) as ex, open(L / "screen.jsonl", "w") as f:
        for r in ex.map(stat, us, chunksize=20): f.write(json.dumps(r) + "\n")
    print(json.dumps(dict(donors=len(us), minutes=round((time.time() - t) / 60, 1))))


def odd(r):
    """Fixed before looking: histories no person produces, or with nothing to learn from."""
    if r["bad"]: return "invalid values"
    if r["rows"] < 100 or r["labelled"] < 50: return "under 100 reviews"
    if r["long"] >= 500 and not .3 <= r["recall"] <= .995: return "recall under 30% or over 99.5%"
    if r["rows"] >= 1000 and r["dur0"] > .5: return "over half without answer times"
    if r["busiest"] > 20000: return "over 20,000 reviews in one day"
    return None


def hashes(root, u):
    f = pd.read_parquet(Path(root) / f"revlogs/user_id={u}/data.parquet", columns=["review_time", "duration", "rating"]); return np.unique(S.triple_hash((f["review_time"] + f["duration"]).to_numpy(), f["rating"].to_numpy(), f["duration"].to_numpy()))


def match(job):
    root, us = job; h, v = np.load(L / "idx-h.npy", mmap_mode="r"), np.load(L / "idx-u.npy", mmap_mode="r"); out = []
    for u in us:
        x = hashes(root, u); a = np.searchsorted(h, x)
        for k in range(3):                       # the index can hold the same review for several users
            b = np.minimum(a + k, h.size - 1); ok = (h[b] == x) & (a + k < h.size); out += [(int(u), int(e), n) for e, n in Counter(v[b[ok]].tolist()).items() if e != u]
    return out


def split():
    R = [json.loads(l) for l in open(L / "screen.jsonl")]; why = {r["user"]: odd(r) for r in R}; rows = {r["user"]: r["rows"] for r in R}; good = [u for u in sorted(rows) if not why[u]]
    apart = {p["user"] for p in J(L / "pick.json") if p.get("split")}; pool = [u for u in good if u not in apart and 200 <= rows[u] <= 200_000]; cand = np.random.default_rng(247).permutation(pool)[:1600].tolist()
    pub = J(S.USERS732); pub = pub if isinstance(pub, list) else pub["users"]; dec = J(S.USERSDEC); dec = dec if isinstance(dec, list) else dec["users"]; ev = sorted(set(pub) | set(dec))
    H = [(u, hashes(SHOW, u)) for u in cand] + [(u, hashes(S.TEN_K_ID, u)) for u in ev]; h = np.concatenate([x for _, x in H]); v = np.repeat(np.array([u for u, _ in H], np.int32), [x.size for _, x in H]); o = np.argsort(h, kind="stable"); np.save(L / "idx-h.npy", h[o]); np.save(L / "idx-u.npy", v[o]); del H, h, v, o
    train8k = J(S.TIERS)["tiers"]["final"]["train_users"]; E, link = set(ev), {}
    with ProcessPoolExecutor(5) as ex:
        for name, root, us in (("donor", SHOW, good), ("public", S.TEN_K_ID, train8k)):
            tot = Counter()
            for y in ex.map(match, [(str(root), us[i:i + 50]) for i in range(0, len(us), 50)]):
                for u, e, n in y: tot[u, e] += n
            link[name] = [(u, e) for (u, e), n in tot.items() if n >= MIN_MATCH]
    leak = {u for u, e in link["donor"] if e in E}                                              # training donors that are public evaluation users
    shared = {e for u, e in link["donor"] if e not in E} | {e for u, e in link["public"] if e not in E}   # candidates that share reviews with another donor or a public training user
    clean = [u for u in cand if u not in shared and u not in leak]; test = clean[:700]; stop = [u for u in clean[700:] if rows[u] <= 120_000][:300]; assert len(test) == 700 and len(stop) == 300
    train = [u for u in good if u not in leak and u not in set(test) | set(stop)]; S.save_json(L / "groups.json", dict(train=train, stop=stop, test=test, rows={str(u): rows[u] for u in train + stop + test}))
    print(json.dumps(dict(odd=Counter(w for w in why.values() if w), odd_reviews=sum(rows[u] for u in rows if why[u]), candidates=len(cand), candidates_sharing=len(shared & set(cand)), dropped_public_evaluation_users=len(leak), train=len(train), train_reviews=sum(rows[u] for u in train), stop=len(stop), stop_reviews=sum(rows[u] for u in stop), test=len(test), test_reviews=sum(rows[u] for u in test))))


def window(job):
    sys.path.insert(0, str(RUN)); from scripts.sm72_label_windows import scan
    u, n = job; end = n
    for _ in range(4):
        if end <= 0: break
        r = scan((u, n, 0, end, str(ANS), 2048, 16))
        if r.get("errors"): return u, 0, r["errors"][0][:40]
        if "trim_to" not in r: return u, end, None
        end = r["trim_to"]
    return u, 0, "nothing left"


def windows():
    g = J(L / "groups.json")
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(window, [(u, g["rows"][str(u)]) for u in g["train"]], chunksize=16))
    S.save_json(L / "trims.json", {str(u): e for u, e, _ in R if e != g["rows"][str(u)]}); out = [(w, g["rows"][str(u)]) for u, e, w in R if e == 0]
    print(json.dumps(dict(donors=len(R), cut=sum(0 < e < g["rows"][str(u)] for u, e, _ in R), reviews_cut=sum(g["rows"][str(u)] - e for u, e, _ in R if e), left_out=len(out), reviews_left_out=sum(n for _, n in out), reasons=Counter(w for w, _ in out), training_reviews=sum(e for _, e, _ in R))))


RUN = Path("C:/Users/jonat/workspace/wt/sm174-run")
if __name__ == "__main__": {"windows": windows, "screen": screen, "split": split}[sys.argv[1]]()

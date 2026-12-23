"""Which nearby-cards input could a model be given? (NEARBY, input design). Neighbours = the closest-created cards already
reviewed, two on each side, so nothing about later cards is used. Three versions of "how that review went":
the model's error (needs the model's own prediction), pass minus the user's recent pass rate, and plain pass or fail."""
import json, os, time
os.environ.update(OMP_NUM_THREADS="6")
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); D = ROOT / "artifacts/factory-page/codex/approved/SM238-SCORE"
A, B = ROOT / "data/anki-revlogs-10k-original-20261011", ROOT / "data/anki-revlogs-10k"
USERS = json.load(open(D / "members.json"))["users"]
AGE = [10 / 1440, 1 / 24, 1]                       # under 10 minutes, 10-60 minutes, 1-24 h


def user(i):
    u = USERS[i]; z = np.load(D / f"{i:04d}-SM238-NONE.npz"); k = z["allkeys"] - 1
    a = pd.read_parquet(A / f"revlogs/user_id={u}", columns=["card_id", "rating"]); t = pd.read_parquet(B / f"revlogs/user_id={u}", columns=["review_time"]).reindex(a.index).review_time.to_numpy() / 86400000.0
    n = len(a); g = a.rating.to_numpy(); p = np.clip(z["all_live"], 1e-5, 1 - 1e-5); y = (g > 1).astype(float); err = np.full(n, np.nan); err[k] = y[k] - p
    rate = pd.Series(y).ewm(alpha=1 / 200).mean().shift(1).fillna(.85).to_numpy(); val = np.column_stack([err, y - rate, 2 * y - 1])
    ids = []; last = []; who = np.full((n, 4), -1, np.int64)   # last[j] = row of the last review of card ids[j]
    for r, c in enumerate(a.card_id.tolist()):
        j = bisect_left(ids, c); m = len(ids); own = j < m and ids[j] == c; hi = j + own
        if j: who[r, 1] = last[j - 1]
        if j > 1: who[r, 0] = last[j - 2]
        if hi < m: who[r, 2] = last[hi]
        if hi + 1 < m: who[r, 3] = last[hi + 1]
        if own: last[j] = r
        else: ids.insert(j, c); last.insert(j, r)
    w = who[k]; ok = w >= 0; age = np.where(ok, t[k][:, None] - t[w], 9e9); b = np.digitize(age, AGE)
    F = [np.ones(len(k)), np.log(p / (1 - p))]
    for v in range(3):
        x = np.where(ok, val[w, v], np.nan); x = np.nan_to_num(x)
        for q in range(3):
            for s in ((1, 2), (0, 3)): F.append((x[:, s] * (b[:, s] == q)).sum(1))      # closest pair, second pair
    for q in range(3):
        for s in ((1, 2), (0, 3)): F.append((b[:, s] == q).sum(1))                       # how many such neighbours
    return np.column_stack(F).astype(np.float32), y[k].astype(np.float32), np.full(len(k), i, np.int16)


def main():
    t0 = time.time()
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(user, range(len(USERS)), chunksize=4))
    X, Y, U = (np.concatenate([r[j] for r in R]) for j in range(3)); del R; nu = len(USERS); print(len(Y), f"answers, {time.time() - t0:.0f} s", flush=True)
    tr = (np.random.default_rng(1).permutation(nu) < nu // 2)[U]; off = X[:, 1].copy(); chunks = [slice(s, s + 1_000_000) for s in range(0, len(Y), 1_000_000)]; pool = ThreadPoolExecutor(6)
    def loss(cols):
        out = np.empty(len(Y), np.float32)
        for T in (tr, ~tr):
            w = np.zeros(len(cols))
            def part(s):
                q = T[s]; Z = X[s][q][:, cols]; v = 1 / (1 + np.exp(-(off[s][q] + Z @ w.astype(np.float32)))); return Z.T @ (Y[s][q] - v), (Z * (v * (1 - v))[:, None]).T @ Z
            for _ in range(5):
                P = list(pool.map(part, chunks)); w = w + np.linalg.solve(sum(b.astype(float) for _, b in P) + 10 * np.eye(len(cols)), sum(a.astype(float) for a, _ in P) - 10 * w)
            v = off[~T] + X[~T][:, cols] @ w.astype(np.float32); out[~T] = np.logaddexp(0, v) - Y[~T] * v
        return np.bincount(U, out, nu), w
    idx = np.random.default_rng(0).integers(0, nu, (5000, nu)); base, _ = loss([0, 1])
    for name, cols in (("model error", range(2, 8)), ("pass minus recent pass rate", range(8, 14)), ("plain pass or fail", range(14, 20)), ("neighbour counts only", range(20, 26)),
                       ("pass minus rate + counts", range(8, 14)), ("pass or fail + counts", range(14, 20)), ("everything", range(2, 26))):
        cols = [0, 1, *cols] + (list(range(20, 26)) if "+ counts" in name else [])
        l, w = loss(cols); d = 100 * (l[idx].sum(1) / base[idx].sum(1) - 1)
        print(f"{name:30} {100 * (l.sum() / base.sum() - 1):+.4f}% [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] better {(l < base).sum()}/{nu}  weights {np.round(w[2:8], 3)}", flush=True)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__": main()

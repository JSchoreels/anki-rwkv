"""Size of the nearby-cards signal (NEARBY): errors on the 20 cards created just before and after, by distance and age.
Linear correction of the logit, fitted on half the users, judged on the other half, against offset and slope alone."""
import json, os, sys, time
os.environ.update(OMP_NUM_THREADS="6")
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); D = ROOT / "artifacts/factory-page/codex/approved/SM238-SCORE"
A, B = ROOT / "data/anki-revlogs-10k-original-20261011", ROOT / "data/anki-revlogs-10k"
USERS = json.load(open(D / "members.json"))["users"]
DIST = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20)]; AGE = [0, 1 / 24, 1, 7, 1e9]


def user(i):
    u = USERS[i]; z = np.load(D / f"{i:04d}-SM238-NONE.npz"); k = z["allkeys"] - 1
    a = pd.read_parquet(A / f"revlogs/user_id={u}", columns=["card_id", "rating"]); b = pd.read_parquet(B / f"revlogs/user_id={u}", columns=["review_time"]).reindex(a.index)
    cf = A / f"cards/user_id={u}"; c = pd.read_parquet(cf).set_index("card_id").note_id if cf.exists() else pd.Series(dtype=float)
    n = len(a); g = a.rating.to_numpy(); p = np.clip(z["all_live"], 1e-5, 1 - 1e-5); y = (g[k] > 1).astype(np.float32); e = y - p
    t = b.review_time.to_numpy().astype(float) / 86400000; card, uniq = pd.factorize(a.card_id, sort=True); card = card.astype(np.int64)
    note = pd.Series(uniq).map(c).to_numpy(float); note = np.where(np.isfinite(note), note, -1 - np.arange(len(uniq)))
    key = card[k] * n + k; o = np.argsort(key); sk, se, st, sc = key[o], e[o], t[k][o], card[k][o]
    S = np.zeros((len(k), len(DIST), len(AGE) - 1), np.float32); N = S.copy(); same = np.zeros((len(k), 2), np.float32)
    for band, (lo, hi) in enumerate(DIST):
        for d in [s * x for x in range(lo, hi + 1) for s in (-1, 1)]:
            c2 = card[k] + d; j = np.searchsorted(sk, c2 * n + k) - 1; ok = j >= 0; ok[ok] = sc[j[ok]] == c2[ok]
            r = np.flatnonzero(ok); jj = j[r]; ag = np.digitize(t[k][r] - st[jj], AGE) - 1; ag = np.clip(ag, 0, len(AGE) - 2)
            sib = note[c2[r]] == note[card[k][r]]; same[r[sib], 0] += se[jj[sib]]; same[r[sib], 1] += 1
            r, jj, ag = r[~sib], jj[~sib], ag[~sib]                       # other cards of the same note are kept apart
            S[r, band, ag] += se[jj]; N[r, band, ag] += 1
    m = S / (N + 2); x = np.log(p / (1 - p))
    F = np.column_stack([np.ones(len(k)), x, m.reshape(len(k), -1), same[:, 0] / (same[:, 1] + 1)]).astype(np.float32)
    return F, y, np.full(len(k), i, np.int16), int((N.sum((1, 2)) > 0).sum())


def main():
    t0 = time.time()
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(user, range(len(USERS)), chunksize=4))
    X, Y, U = (np.concatenate([r[j] for r in R]) for j in range(3)); has = sum(r[3] for r in R); del R; nu = len(USERS)
    print(len(Y), f"answers, {100 * has / len(Y):.1f}% have a nearby card with a known error, {time.time() - t0:.0f} s", flush=True)
    half = np.random.default_rng(1).permutation(nu) < nu // 2; tr = half[U]; off = X[:, 1].copy()
    chunks = [slice(s, s + 1_000_000) for s in range(0, len(Y), 1_000_000)]; pool = ThreadPoolExecutor(6)
    def loss(cols, show=False):
        out = np.empty(len(Y), np.float32)
        for T in (tr, ~tr):
            w = np.zeros(len(cols))
            def part(s):
                q = T[s]; Z = X[s][q][:, cols]; v = 1 / (1 + np.exp(-(off[s][q] + Z @ w.astype(np.float32)))); return Z.T @ (Y[s][q] - v), (Z * (v * (1 - v))[:, None]).T @ Z
            for _ in range(5):
                P = list(pool.map(part, chunks)); w = w + np.linalg.solve(sum(b.astype(float) for _, b in P) + 10 * np.eye(len(cols)), sum(a.astype(float) for a, _ in P) - 10 * w)
            v = off[~T] + X[~T][:, cols] @ w.astype(np.float32); out[~T] = np.logaddexp(0, v) - Y[~T] * v
        if show: print("weights, distance bands 1, 2, 3-5, 6-10, 11-20 (rows) by age <1 h, 1-24 h, 1-7 d, older:\n", np.round(w[2:22].reshape(5, 4), 3), " same note:", round(w[-1], 3) if len(cols) == 23 else "")
        return np.bincount(U, out, nu)
    idx = np.random.default_rng(0).integers(0, nu, (5000, nu)); base = loss([0, 1])
    def cmp(name, cols, show=False):
        l = loss(cols, show); d = 100 * (l[idx].sum(1) / base[idx].sum(1) - 1); eq = np.bincount(U, minlength=nu)
        print(f"{name:34} {100 * (l.sum() / base.sum() - 1):+.4f}% [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] equal-user {100 * ((l / eq).mean() / (base / eq).mean() - 1):+.4f}% better {(l < base).sum()}/{nu}", flush=True)
        return l
    every = list(range(2, 22)); l = cmp("all nearby cards", [0, 1, *every], True)
    cmp("nearby cards + same note", [0, 1, *every, 22]); cmp("same note only", [0, 1, 22])
    for a, n in enumerate(("under 1 h", "1-24 h", "1-7 days", "older")): cmp(f"  nearby, {n}", [0, 1, *[2 + 4 * b + a for b in range(5)]])
    print(f"nearby cards, top tenth of users by gain: {100 * np.sort(l / base - 1)[72]:+.3f}% or better | {time.time() - t0:.0f} s")


if __name__ == "__main__": main()

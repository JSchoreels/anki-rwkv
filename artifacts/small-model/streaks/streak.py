import json, os, sys
os.environ.update(OMP_NUM_THREADS="6")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
D = Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/factory-page/codex/approved/SM238-SCORE")
W = (5, 20, 100, 500)


def user(i):
    z = np.load(D / f"{i:04d}-SM238-NONE.npz")
    k, y, p = z["allkeys"], (z["allgrades"] > 1).astype(float), np.clip(z["all_live"], 1e-5, 1 - 1e-5)
    assert (np.diff(k) > 0).all()
    r = y - p; F = []
    for w in W:                                   # exponential mean of errors over about w answers, strictly before this one
        a = 1 / w; e = lfilter([a], [1, a - 1], r); F.append(np.r_[0, e[:-1]])
    last = np.r_[0, r[:-1]]
    x = np.log(p / (1 - p))
    return np.column_stack([np.ones_like(x), x, last, *F]).astype(np.float32), y.astype(np.float32), np.full(len(y), i)


with ThreadPoolExecutor(6) as ex: R = list(ex.map(user, range(723)))
X, Y, U = (np.concatenate([r[j] for r in R]) for j in range(3)); del R
off = X[:, 1].astype(np.float32); half = np.random.default_rng(1).permutation(723) < 361
print("answers", len(Y), "users", 723)
nll = lambda m, y: np.logaddexp(0, m) - y * m


def fit(A, y, o):                                 # Newton logistic on top of the model's own logit
    w = np.zeros(A.shape[1])
    for _ in range(8):
        q = 1 / (1 + np.exp(-(o + A @ w))); g = A.T @ (q - y); H = (A * (q * (1 - q))[:, None]).T @ A
        w -= np.linalg.solve(H.astype(float) + 1e-3 * np.eye(len(w)), g.astype(float))
    return w


def cross(cols):
    out = np.empty(len(Y))
    for tr in (half, ~half):
        a, b = tr[U], ~tr[U]
        w = fit(X[a][:, cols], Y[a], off[a]); out[b] = nll(off[b] + X[b][:, cols] @ w, Y[b])
        names = ["offset", "slope", "last", *[f"ewma{v}" for v in W]]
        print("   weights", {names[c]: round(float(v), 4) for c, v in zip(cols, w)})
    return np.bincount(U, out, 723)


def compare(name, a, b):
    idx = np.random.default_rng(0).integers(0, 723, (10000, 723)); d = 100 * (a[idx].sum(1) / b[idx].sum(1) - 1)
    print(f"{name}: {100 * (a.sum() / b.sum() - 1):+.4f}% [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] better {(a < b).sum()}/723")


raw = np.bincount(U, nll(off, Y), 723); base = cross([0, 1]); compare("plain recalibration vs model", base, raw)
lin = cross([0, 1, 2, 3, 4, 5, 6]); compare("STREAK linear vs plain recalibration", lin, base)
for j, w in enumerate(W): compare(f"  only ~{w} answers", cross([0, 1, 3 + j]), base)
# How far off is the model right after a sudden change? Sorted by short average minus long average.
s = X[:, 3 + 1] - X[:, 3 + 3]; q = np.quantile(s[::20], [0, .001, .01, .05, .25, .75, .95, .99, .999, 1]); p = 1 / (1 + np.exp(-off))
for a, b in zip(q[:-1], q[1:]):
    m = (s >= a) & (s < b); print(f"  shift {a:+.3f}..{b:+.3f}: {m.sum():9d} answers, recalled {Y[m].mean():.4f}, predicted {p[m].mean():.4f}, gap {100 * (Y[m].mean() - p[m].mean()):+.2f}%")
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    # second check: trees on the residual-correcting logit step, 4M answers from the training half
    out = np.empty(len(Y)); Z = np.column_stack([X[:, 1:], X[:, 4] - X[:, 6], X[:, 3] - X[:, 5]]); rng = np.random.default_rng(2)
    for tr in (half, ~half):
        a = np.flatnonzero(tr[U]); a = rng.choice(a, min(2_000_000, len(a)), False); b = np.flatnonzero(~tr[U]); m = off.copy()
        for _ in range(3):
            pr = 1 / (1 + np.exp(-m[a])); h = np.maximum(pr * (1 - pr), 1e-3)
            g = HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=16, min_samples_leaf=5000, learning_rate=.15, l2_regularization=10).fit(Z[a], (Y[a] - pr) / h, sample_weight=h)
            m = m + g.predict(Z).astype(np.float32)
        out[b] = nll(m[b], Y[b])
    compare("STREAK trees vs plain recalibration", np.bincount(U, out, 723), base)
except ImportError as e: print("no trees", e)

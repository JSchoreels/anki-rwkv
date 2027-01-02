"""Daily recall gap: |mean predicted recall - actual recall| per user and day, next to RMSE(bins), from saved predictions. CPU only; prints aggregates only.
  luck  = the average gap a model would still show if every probability were exactly right (binomial noise, normal approximation)
  real  = sqrt(mean(gap^2 - noise variance)): the size of the daily error that luck does not explain
  --first counts only the first review of a card on a day, new cards excluded (what Anki calls true retention)
  RMSE(bins) uses the benchmark's formula (interval x review number x lapses), here on every labelled review, per user, review-weighted."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
W = Path("C:/Users/jonat/workspace/wt"); EV = W / "sm246-run/work/mit-eval"; DON = "C:/Users/jonat/workspace/anki-rwkv/data/mit-donors-20261226-answer-time"; MIN = 50; FIRST = "--first" in sys.argv
SETS = {"test": ["anki-tiny", "mit-tiny-e15-cool", "anki-small", "mit-small-e6-cool", "anki-big"], "public": ["anki-tiny", "mit-tiny-e15-cool", "anki-small", "mit-small-e6-cool", "anki-big"], "stop": ["mit-tiny-e2", "mit-small-e2", "mit-big-e1", "mit-big-e2", "mit-tiny-e3", "mit-small-e3", "mit-big-e3", "mit-tiny-e4", "mit-small-e4", "mit-big-e4", "mit-tiny-e5", "mit-small-e5", "mit-big-e5", "mit-tiny-e6", "mit-small-e6", "mit-big-e6", "mit-tiny-e7", "mit-small-e7", "mit-big-e7", "mit-tiny-e8", "mit-small-e8", "mit-big-e8", "mit-small-e6-cool", "anki-big"]}
IO = {"anki-tiny": "anki-tiny-io", "anki-small": "anki-small-io", "anki-big": "anki-big-io", "mit-tiny-e15-cool": "mit-tiny-io-cool", "mit-small-e6-cool": "mit-small-io-cool"}


def geo(x, a, b): x = np.maximum(x, 1).astype(float); return a * b ** np.floor(np.log(x) / np.log(b))


def one(job):
    g, u, root, first = job; out = {}
    d = pd.read_parquet(f"{root}/revlogs/user_id={u}", columns=["card_id", "day_offset", "rating", "elapsed_days"]); z0 = np.load(EV / g / SETS[g][0] / f"{u}.npz"); r = z0["th"] - 1; y = z0["y"].astype(float)
    if not len(r): return u, None
    rat = d.rating.to_numpy(); assert ((rat[r] > 1) == (y > 0)).all(), "rows do not line up"
    day = d.day_offset.to_numpy(); fail = (rat == 1).astype(int); gr = d.groupby("card_id", sort=False); i = gr.cumcount().to_numpy() + 1; laps = pd.Series(fail).groupby(d.card_id.to_numpy(), sort=False).cumsum().to_numpy() - fail; el = d.elapsed_days.to_numpy()
    b = np.stack([np.where(el[r] < 1, 0, geo(el[r], 2.48, 3.62)).round(2), geo(i[r], 1.99, 1.89).round(0), np.where(laps[r] < 1, 0, geo(laps[r], 1.65, 1.73)).round(0)], 1); _, kb = np.unique(b, axis=0, return_inverse=True); kb = kb.reshape(-1); nb = np.bincount(kb); yb = np.bincount(kb, y) / nb
    keep = el[r] >= 1 if first else np.ones(len(r), bool)
    if not keep.any(): return u, None
    r, y = r[keep], y[keep]; _, kb = np.unique(b[keep], axis=0, return_inverse=True); kb = kb.reshape(-1); nb = np.bincount(kb); yb = np.bincount(kb, y) / nb
    _, kd = np.unique(day[r], return_inverse=True); n = np.bincount(kd); yd = np.bincount(kd, y) / n; ok = n >= MIN; prior = (np.r_[0, np.cumsum(y)[:-1]] + 9) / (np.arange(len(y)) + 10); P = {"always the user's average so far": prior}
    for t in SETS[g]:
        with np.load(EV / g / t / f"{u}.npz") as z: assert np.array_equal(z["th"], z0["th"]); P[t + " curve"], P[t + " instant"] = z["curve"].astype(float)[keep], z["instant"].astype(float)[keep]
        if t in IO:
            with np.load(EV / g / IO[t] / f"{u}.npz") as z: assert np.array_equal(z["th"], z0["th"]); P[t + " instant-only"] = z["instant"].astype(float)[keep]
    for k, p in P.items():
        gap = np.bincount(kd, p) / n - yd; var = np.bincount(kd, p * (1 - p)) / n ** 2; a = np.abs(gap); q = np.clip(p, 1e-5, 1 - 1e-5); ll = -np.where(y > 0, np.log(q), np.log1p(-q)).sum(); rb = np.sqrt((nb * (np.bincount(kb, p) / nb - yb) ** 2).sum() / len(y))
        out[k] = [ok.sum(), a[ok].sum(), np.sqrt(2 / np.pi * var[ok]).sum(), (gap[ok] ** 2).sum(), var[ok].sum(), (a[ok] > .05).sum(), gap[ok].sum(), len(y), ll, rb * len(y), n[ok].sum()]
    return u, out


def main():
    g = sys.argv[1]
    if g == "public": sys.path[:0] = [str(W / "sm246-run"), str(W / "sm234-read/artifacts/small-model/sm246")]; os.chdir(W / "sm246-run"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; from evaluate import users; root = {x[1]: x[2] for x in users() if x[0] == "public"}
    us = [int(p.stem) for p in sorted((EV / g / SETS[g][0]).glob("[0-9]*.npz"))]; jobs = [(g, u, root[u] if g == "public" else DON, FIRST) for u in us]
    with ProcessPoolExecutor(5) as ex: R = [o for _, o in ex.map(one, jobs, chunksize=8) if o]
    B = np.random.default_rng(0).integers(0, len(R), (3000, len(R))); res = {}
    f = lambda A: dict(gap=100 * A[..., 1] / A[..., 0], luck=100 * A[..., 2] / A[..., 0], real=100 * np.sqrt(np.maximum(A[..., 3] - A[..., 4], 0) / A[..., 0]), over5=100 * A[..., 5] / A[..., 0], bias=100 * A[..., 6] / A[..., 0], logloss=A[..., 8] / A[..., 7], rmse_bins=100 * A[..., 9] / A[..., 7])
    X = {k: np.array([o[k] for o in R], float) for k in R[0]}; boot = {k: f(A[B].sum(1)) for k, A in X.items()}
    for k, A in X.items(): res[k] = {m: round(float(v), 4) for m, v in f(A.sum(0)).items()}
    T = next(iter(X.values())).sum(0); print(f"== {g}{' first review of the day' if FIRST else ''}: {len(R)} users, {int(T[7]):,} reviews; {int(T[0]):,} days with {MIN}+ reviews (average {T[10] / T[0]:.0f})")
    for k, v in res.items(): print(f"{k:34s}", " ".join(f"{m} {x:7.3f}" if m != "logloss" else f"{m} {x:.4f}" for m, x in v.items()))
    pairs = [(a, b, h) for a, b in (("mit-tiny-e15-cool", "anki-tiny"), ("mit-small-e6-cool", "anki-small"), ("anki-big", "anki-small"), ("anki-small", "anki-tiny"), ("mit-big-e2", "mit-small-e2"), ("mit-big-e2", "anki-big"), ("mit-big-e3", "mit-small-e3"), ("mit-big-e3", "mit-tiny-e3"), ("mit-big-e3", "mit-big-e2"), ("mit-big-e3", "mit-small-e6-cool"), ("mit-big-e3", "anki-big"), ("mit-big-e4", "mit-small-e4"), ("mit-big-e4", "mit-tiny-e4"), ("mit-big-e4", "mit-big-e3"), ("mit-big-e4", "mit-small-e6-cool"), ("mit-big-e4", "anki-big"), ("mit-big-e5", "mit-small-e5"), ("mit-big-e5", "mit-tiny-e5"), ("mit-big-e5", "mit-big-e4"), ("mit-big-e5", "mit-big-e3"), ("mit-big-e5", "mit-small-e6-cool"), ("mit-big-e5", "anki-big"), ("mit-small-e5", "mit-small-e4"), ("mit-tiny-e5", "mit-tiny-e4"), ("mit-big-e6", "mit-small-e6"), ("mit-big-e6", "mit-tiny-e6"), ("mit-big-e6", "mit-big-e5"), ("mit-big-e6", "mit-big-e4"), ("mit-big-e6", "mit-small-e6-cool"), ("mit-big-e6", "anki-big"), ("mit-big-e7", "mit-small-e7"), ("mit-big-e7", "mit-tiny-e7"), ("mit-big-e7", "mit-big-e6"), ("mit-big-e7", "mit-small-e6-cool"), ("mit-big-e7", "anki-big"), ("mit-big-e8", "mit-small-e8"), ("mit-big-e8", "mit-tiny-e8"), ("mit-big-e8", "mit-big-e7"), ("mit-big-e8", "mit-big-e6"), ("mit-big-e8", "mit-small-e6-cool"), ("mit-big-e8", "anki-big")) for h in ("curve", "instant", "instant-only") if f"{a} {h}" in X and f"{b} {h}" in X]; cmp = {}
    for a, b, h in pairs:
        p, q = f"{a} {h}", f"{b} {h}"; c = cmp[f"{a} vs {b}, {h}"] = {m: [round(float(100 * (res[p][m] / res[q][m] - 1)), 2), *np.percentile(100 * (boot[p][m] / boot[q][m] - 1), [2.5, 97.5]).round(2).tolist()] for m in ("logloss", "gap", "rmse_bins")}; print(f"{a} vs {b}, {h}:", " | ".join(f"{m} {x[0]:+.2f}% [{x[1]:+.2f}, {x[2]:+.2f}]" for m, x in c.items()))
    (Path(__file__).resolve().parent / f"result-{g}{'-first' if FIRST else ''}.json").write_text(json.dumps(dict(users=len(R), reviews=int(T[7]), days=int(T[0]), min_reviews=MIN, models=res, changes=cmp), indent=1))


if __name__ == "__main__": main()

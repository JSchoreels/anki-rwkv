"""SM247 read-out (design.md): report.py tiny|small [model tag, default the short run]. Paired bootstrap over users; aggregates only -> gpu/report-<size>.json"""
import json, sys
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; EV = Path("C:/Users/jonat/workspace/wt/sm246-run/work/mit-eval"); SC = Path("C:/Users/jonat/workspace/wt/sm246-run/data/sm247-sched"); size = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else f"mit-{size}"; NEW, OLD = TAG, f"anki-{size}"; DAY = 86_400_000
def ll(p, y): p = np.clip(p.astype(float), 1e-5, 1 - 1e-5); return -np.where(y > 0, np.log(p), np.log1p(-p))
rows = {}
for g in ("test", "public"):
    for f in sorted((EV / g / NEW).glob("*.npz")):
        if not (EV / g / OLD / f.name).exists(): continue
        with np.load(f) as a, np.load(EV / g / OLD / f.name) as b:
            assert np.array_equal(a["th"], b["th"]) and np.array_equal(a["y"], b["y"]); th, y = a["th"], a["y"]; P = {(m, h): z[h] for m, z in ((NEW, a), (OLD, b)) for h in ("curve", "instant")}
        if not len(th): continue
        cuts = {"test donors" if g == "test" else "public users": np.ones(len(th), bool)}
        if g == "test" and (SC / f"{f.stem}-rwkv.npz").exists():
            with np.load(SC / f.name) as z: ids, fac, card, rat = z["id"], z["factor"], z["card"], z["rating"]
            with np.load(SC / f"{f.stem}-rwkv.npz") as z: on = z["instant"] | z["curve"]
            r = th - 1; assert ((rat[r] > 1) == (y > 0)).all(); o = np.lexsort((np.arange(len(card)), card)); prev = np.full(len(card), -1); s = card[o][1:] == card[o][:-1]; prev[o[1:][s]] = o[:-1][s]; q = fac[prev[r]]; fs = (q >= 100) & (q <= 1100); late = fs & (ids[r] > ids[-1] - 30 * DAY)
            cuts.update({"test donors, FSRS": fs, "test donors, SM-2": q >= 1300, "last 30 days, RWKV on": late & on[r], "last 30 days, RWKV off": late & ~on[r]})
        for c, m in cuts.items():
            if m.any(): rows.setdefault(c, []).append([m.sum(), y[m].sum()] + [v for k in ((NEW, "curve"), (OLD, "curve"), (NEW, "instant"), (OLD, "instant")) for v in (ll(P[k], y)[m].sum(), P[k][m].astype(float).sum())])
res = {}
for c, R in rows.items():
    if len(R) < 10: continue
    A = np.array(R, float); i = np.random.default_rng(0).integers(0, len(A), (5000, len(A))); t = A.sum(0); res[c] = dict(users=len(A), reviews=int(t[0]), recall=round(t[1] / t[0], 4))
    for h, k in (("curve", 2), ("instant", 6)): d = 100 * (A[i, k].sum(1) / A[i, k + 2].sum(1) - 1); res[c][h] = dict(mit=round(t[k] / t[0], 5), anki=round(t[k + 2] / t[0], 5), change=round(100 * (t[k] / t[k + 2] - 1), 3), ci=np.percentile(d, [2.5, 97.5]).round(3).tolist(), better=int((A[:, k] < A[:, k + 2]).sum()), bias_mit=round((t[k + 1] - t[1]) / t[0], 4), bias_anki=round((t[k + 3] - t[1]) / t[0], 4))
(S / f"gpu/report-{TAG.removeprefix("mit-")}.json").write_text(json.dumps(res, indent=1)); [print(c, json.dumps(v)) for c, v in res.items()]

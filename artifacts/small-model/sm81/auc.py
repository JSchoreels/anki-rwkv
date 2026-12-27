"""SM81 follow-up (Jonathan, 2026-12-27): AUC of the same saved predictions on the same common reviews as sm81_table.py. CPU only.
Within user: AUC of one user's reviews (mean over users; and weighted by reviews). Within day: chance that, of two cards one user reviewed on the same day, the forgotten one had the lower prediction (all such pairs pooled per user, then weighted by reviews / mean over users). Ties count half. Paired user bootstrap, 5,000."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
G = Path(__file__).resolve().parent / "gpu"; D = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011/revlogs")
L = dict(small="s-w64kd-final-sc-lanes-leakfree-dec25-1ep32k-muon_w8+s8", big="big-leakfree-1ep_w8+s8"); T = ("sched", "sod", "review")
COL = [("fsrs7_fit", "all")] + [(m, t) for m in ("fsrs7_instant", "small", "big") for t in T]


def auc(g, p, y):
    o = np.lexsort((p, g)); g, p, y = g[o], p[o], y[o]; n = len(g); i = np.arange(n); new = np.r_[True, (g[1:] != g[:-1]) | (p[1:] != p[:-1])]; s = np.flatnonzero(new); e = np.r_[s[1:], n]; r = np.repeat((s + e + 1) / 2, e - s)
    gs = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); base = np.repeat(gs, np.diff(np.r_[gs, n])); r = r - base; pos = np.add.reduceat(y, gs); neg = np.add.reduceat(1 - y, gs); u = np.add.reduceat(r * y, gs) - pos * (pos + 1) / 2; q = (pos * neg).sum(); return (u.sum() / q if q else np.nan)


def one(u):
    f = np.load(G / f"fsrs/{u}.npz"); d = {k: np.load(G / f"dump/{u}_{v}.npz") for k, v in L.items()}; th = d["small"]["review_th"].astype(np.int64); c, i, j = np.intersect1d(f["review_th"], th, return_indices=True); y = f["y"][i].astype(float); assert np.array_equal(y, d["small"]["y"][j]) and np.array_equal(d["big"]["review_th"], d["small"]["review_th"])
    P = [f["p_fsrs7_fit"][i], f["p_fi_sched"][i], f["p_fi_sod"][i], f["p_fi_instant"][i]] + [d[k][n][j] for k in L for n in ("p_curve", "p_sod", "p_instant")]; P = [p.astype(float) for p in P]; assert all(np.isfinite(p).all() for p in P)
    day = pd.read_parquet(D / f"user_id={u}", columns=["day_offset"])["day_offset"].to_numpy()[c - 1]; z = np.zeros(len(c))
    ll = [-(np.where(y > 0, np.log(q), np.log1p(-q))).sum() for q in (np.clip(p, 1e-15, 1 - 1e-15) for p in P)]
    return [len(c)] + [auc(z, p, y) for p in P] + [auc(day, p, y) for p in P] + ll


def main():
    a = np.array([[0, .2, 1], [0, .2, 0], [0, .9, 1], [1, .5, 0], [1, .4, 1]]); assert auc(a[:, 0], a[:, 1], a[:, 2]) == (0.5 + 1 + 0) / 3
    users = sorted(int(p.stem) for p in (G / "fsrs").glob("[0-9]*.npz") if all((G / f"dump/{p.stem}_{v}.npz").exists() for v in L.values()))
    with ProcessPoolExecutor(6) as x: R = np.array(list(x.map(one, users, chunksize=8)), float)
    k = len(COL); N = R[:, 0]; res = dict(users=len(R), reviews=int(N.sum()), models={}); rng = np.random.default_rng(0)
    for n, (m, t) in enumerate(COL): res["models"][f"{m}/{t}"] = dict(logloss=round(R[:, 1 + 2 * k + n].sum() / N.sum(), 4))
    for name, o in (("within_user", 1), ("within_day", 1 + k)):
        A = R[:, o:o + k]; ok = np.isfinite(A).all(1); A, w = A[ok], N[ok]; idx = rng.integers(0, len(A), (5000, len(A))); res[name + "_users"] = int(ok.sum())
        W = w[idx].sum(1); B = np.stack([(A[:, n] * w)[idx].sum(1) / W for n in range(k)], 1)
        for n, (m, t) in enumerate(COL):
            last = 0 if m == "fsrs7_fit" else COL.index((m, "review")); dv, df = B[:, n] - B[:, last], B[:, n] - B[:, 0]
            res["models"][f"{m}/{t}"][name] = dict(weighted=round((A[:, n] * w).sum() / w.sum(), 4), per_user=round(A[:, n].mean(), 4), minus_own_review_ci=np.percentile(dv, [2.5, 97.5]).round(4).tolist(), minus_fsrs7_ci=np.percentile(df, [2.5, 97.5]).round(4).tolist())
        s, b = COL.index(("small", "review")), COL.index(("big", "review")); res[name + "_big_minus_small_review_ci"] = np.percentile(B[:, b] - B[:, s], [2.5, 97.5]).round(4).tolist()
    (G.parent / "auc-result.json").write_text(json.dumps(res, indent=1)); print({a: b for a, b in res.items() if a != "models"}); [print(a, json.dumps(b)) for a, b in res["models"].items()]


if __name__ == "__main__": main()

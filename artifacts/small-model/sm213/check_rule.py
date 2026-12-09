"""Big app curve rule (SM213 step 1), CPU check on SM211's 30-user dump of the shipped show-time big model (SM91s2)
(curves.npz from artifacts/diagnostics/sm211/dump_curves.py on branch sm211: mixture weights, ahead logits, elapsed
time, label, user for 220,486 labelled update rows of 30 732-set users with at most 15,000 reviews; dataset-derived,
never committed). Aggregate output only.

  1. LogLoss over all curve labels, paired user bootstrap (2,000 draws, seed 0) against the app's base-only curve:
     base (app today), full (residual curve as scored), SM211's "runmin_1d" (its ll.py code, copied unchanged: the
     review's -0.111%), and the app rule of release/package/big/reference/app_curve.py (the rule shipped in the fork).
  2. The app rule is non-increasing from 1 day: dense grid (40 points per knot interval from 1 day to the top knot,
     the grid points themselves, then up to 100 years) on a random sample of rows: number of rises above 1e-12 logits
     (expected 0; this analysis form of the base logit, log(m) - log(1 - m) in float64, is monotone only up to
     rounding, about 1e-15; the fork's float32 form is checked for exact non-increase by its Rust tests);
     the same count for SM211's rule; app(t) = z(t) for t <= 1 day; app(t) <= z(t).
usage: check_rule.py CURVES.npz [SAMPLE_ROWS]   (peak memory about 1.5 GB)"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "release" / "package" / "big" / "reference"))
import app_curve as ac  # noqa: E402

d = np.load(sys.argv[1])
sample = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
W = d["w"].astype(np.float64); A = d["ahead"].astype(np.float64); T = d["t"].astype(np.float64)
Y = d["y"].astype(np.float64); U = d["user"]
t = np.maximum(T, 1.0)
DAY = ac.DAY_SECONDS
G, K0 = ac.app_grid()
G64 = G.astype(np.float64)

# ---- SM211 ll.py, runmin_1d, unchanged (float64 knots)
x = np.linspace(0, 18.5, 128)
s_space = 0.1 + (np.exp(x) - 1) * np.e ** (22 - 18.5)
knots64 = 0.5 + (np.exp(x) - 1) * np.e ** (21 - 18.5)


def base_logit_at(w, tt, shared=False):
    e = (tt[None, :, None] if shared else tt[:, None]) / s_space * np.log(0.9)
    if e.ndim == 2:
        m = 1e-5 + (1 - 2e-5) * (w * np.exp(e)).sum(-1)
        om = 1e-5 + (1 - 2e-5) * (w * -np.expm1(e)).sum(-1)
    else:
        m = 1e-5 + (1 - 2e-5) * np.einsum("nk,tk->nt", w, np.exp(e[0]))
        om = 1e-5 + (1 - 2e-5) * np.einsum("nk,tk->nt", w, -np.expm1(e[0]))
    return np.log(m) - np.log(om)


def resid_at(a, tt):
    right = np.clip(np.searchsorted(knots64, tt), 1, 127); left = right - 1
    frac = (tt - knots64[left]) / (knots64[right] - knots64[left])
    rows = np.arange(len(a))
    return 1e-5 + (1 - 2e-5) * (a[rows, left] + (a[rows, right] - a[rows, left]) * frac)


def sm211_runmin_1d(w, a, tt):
    k1d = int(np.searchsorted(knots64, DAY))
    zf = base_logit_at(w, tt) + resid_at(a, tt)
    zk = base_logit_at(w, np.maximum(knots64, 1.0), shared=True) + 1e-5 + (1 - 2e-5) * a
    right = np.clip(np.searchsorted(knots64, tt), 1, 127); left = right - 1
    rows = np.arange(len(w))
    cm1 = np.minimum.accumulate(zk[:, k1d:], axis=1)
    idx1 = left - k1d
    return np.where(idx1 >= 0, np.minimum(zf, cm1[rows, np.clip(idx1, 0, None)]), zf)


# ---- the app rule (app_curve.py), float64 base logit (expm1 form) like ll.py
def app(w, a, tt):
    lt = ac.base_logit_mixture(w, tt)
    rt = ac.residual_logit(a, tt)
    lg = ac.base_logit_mixture(w, G64, shared=True)
    return ac.app_logit(tt, lt, rt, a, lg), lt + rt, lt


def ll(z, y):
    return np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)


out = {k: [] for k in ("base", "full", "sm211_runmin_1d", "app")}
CH = 10000
max_full_gap = 0.0
for i in range(0, len(W), CH):
    w, a, tt, y = W[i:i + CH], A[i:i + CH], t[i:i + CH], Y[i:i + CH]
    za, zf, zb = app(w, a, tt)
    max_full_gap = max(max_full_gap, float(np.abs(zf - (base_logit_at(w, tt) + resid_at(a, tt))).max()))
    out["base"].append(ll(zb, y)); out["full"].append(ll(zf, y))
    out["sm211_runmin_1d"].append(ll(sm211_runmin_1d(w, a, tt), y)); out["app"].append(ll(za, y))
L = {k: np.concatenate(v) for k, v in out.items()}
users = np.unique(U); inv = np.searchsorted(users, U)
S = {k: np.bincount(inv, weights=v, minlength=len(users)) for k, v in L.items()}
rng = np.random.default_rng(0)
draws = [rng.integers(0, len(users), len(users)) for _ in range(2000)]
res = {"users": int(len(users)), "curve_labels": int(len(W)), "rows_above_1_day": int((t > DAY).sum()),
       "full_curve_check_max_abs_logit_diff_vs_sm211_code": max_full_gap, "logloss": {}, "vs": {}}
print(f"{len(users)} users, {len(W):,} curve labels ({res['rows_above_1_day']:,} above 1 day); "
      f"full curve vs SM211's code: max |logit diff| {max_full_gap:.2e} (float32 vs float64 knots)")
for ref in ("base", "sm211_runmin_1d"):
    for k in S:
        if k == ref:
            continue
        rel = (S[k].sum() / S[ref].sum() - 1) * 100
        bs = np.array([(S[k][ix].sum() / S[ref][ix].sum() - 1) * 100 for ix in draws])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res["vs"][f"{k} vs {ref}"] = {"pct": round(rel, 4), "ci": [round(lo, 4), round(hi, 4)]}
        print(f"{k:16s} vs {ref:16s} {rel:+.3f}% [{lo:+.3f}, {hi:+.3f}]")
for k in S:
    res["logloss"][k] = S[k].sum() / len(L[k])
    print(f"{k:16s} LogLoss {res['logloss'][k]:.6f}")

# ---- monotonicity from 1 day, dense grid
idx = np.random.default_rng(1).choice(len(W), min(sample, len(W)), replace=False)
p32 = ac.knots().astype(np.float64)
dense = [DAY]
for k in range(127):
    lo, hi = max(p32[k], DAY), p32[k + 1]
    if hi > DAY:
        dense.extend(np.linspace(lo, hi, 41)[1:])
dense.extend(np.geomspace(p32[-1], 100 * 365.25 * DAY, 60)[1:])
dense = np.unique(np.concatenate([np.array(dense), G64]))
below = np.geomspace(1.0, DAY, 200)
rises_app = rises_sm211 = 0
max_rise_app = max_rise_sm211 = -np.inf
max_below_diff = 0.0
max_above_full = -np.inf
for i in range(0, len(idx), 40):   # 40 rows x ~2,800 times per step (memory)
    rows = idx[i:i + 40]
    w, a = W[rows], A[rows]
    n = len(rows)
    tt = np.tile(dense, n); ww = np.repeat(w, len(dense), axis=0); aa = np.repeat(a, len(dense), axis=0)
    za, zf, _ = app(ww, aa, tt)
    za = za.reshape(n, -1); zf = zf.reshape(n, -1)
    dz = np.diff(za, axis=1)
    rises_app += int((dz > 1e-12).any(1).sum()); max_rise_app = max(max_rise_app, float(dz.max()))  # rounding-level steps only
    max_above_full = max(max_above_full, float((za - zf).max()))
    zs = sm211_runmin_1d(ww, aa, np.minimum(tt, knots64[-1])).reshape(n, -1)
    ds = np.diff(zs, axis=1)
    rises_sm211 += int((ds > 1e-12).any(1).sum()); max_rise_sm211 = max(max_rise_sm211, float(ds.max()))
    tb = np.tile(below, n); wb = np.repeat(w, len(below), axis=0); ab = np.repeat(a, len(below), axis=0)
    zab, zfb, _ = app(wb, ab, tb)
    max_below_diff = max(max_below_diff, float(np.abs(zab - zfb).max()))
res["monotone"] = {"rows": int(len(idx)), "grid_points": int(len(dense)), "from": "1 day", "to": "100 years",
                   "app_rows_with_a_rise": rises_app, "app_max_step": max_rise_app,
                   "sm211_rule_rows_with_a_rise": rises_sm211, "sm211_rule_max_rise": max_rise_sm211,
                   "app_minus_full_max": max_above_full, "below_1_day_max_abs_diff_app_vs_full": max_below_diff}
print(f"monotone check: {len(idx):,} rows x {len(dense):,} times (1 day to 100 years): app rule rows with a rise "
      f"{rises_app} (largest step {max_rise_app:+.3e} logits); SM211 rule rows with a rise {rises_sm211} "
      f"({rises_sm211 / len(idx):.1%}, largest {max_rise_sm211:.3e} logits); app - full max {max_above_full:+.2e}; "
      f"below 1 day max |app - full| {max_below_diff:.1e}")
res["ok"] = bool(rises_app == 0 and max_below_diff == 0.0 and max_above_full <= 0.0)
(HERE / "check-rule.json").write_text(json.dumps(res, indent=1))
print("ALL OK" if res["ok"] else "FAILED")

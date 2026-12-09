"""Test vectors of the Big app curve for the fork (rslib/src/rwkv/testdata/big-app-curve-vectors.json.gz), made with
release/package/big/reference/app_curve.py in float32 the way the fork computes (mixture summed in order, logit
log(m / (1 - m))). SYNTHETIC curves only (seeded random mixture weights and ahead logits shaped to make the residual
rise, fall and oscillate around and after 1 day); no dataset row, no model output on real data.

Per curve: ahead [128], weights [128] (softmax outputs, what ReviewCurve holds), and at every time of `times`:
  base   the mixture alone (the Big app curve before 2026-12-09)
  scored the residual curve without the rule (the scorer's p_curve)
  app    the app curve (the rule, app_curve.app_logit)
usage: make_app_curve_vectors.py OUT.json.gz"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "release" / "package" / "big" / "reference"))
import app_curve as ac  # noqa: E402

f32 = np.float32
rng = np.random.default_rng(213)
idx = np.arange(128, dtype=f32)
# the fork's ReviewCurve::new basis scales, float32 in its operation order
scales = f32(0.1) + (np.exp(f32(18.5) * idx / f32(127)) - f32(1)) * np.exp(f32(22.0) - f32(18.5))


def softmax(x):
    e = np.exp(x - x.max())
    return (e / e.sum()).astype(f32)


def base_logit(weights, t):
    """float32, terms summed in index order (cumsum), like the fork's basis_mixture."""
    terms = weights[None, :] * np.power(f32(0.9), (t[:, None] / scales[None, :]).astype(f32)).astype(f32)
    m = f32(1e-5) + f32(1 - 2e-5) * np.cumsum(terms, axis=1, dtype=f32)[:, -1]
    return np.log(m / (f32(1) - m)).astype(f32), m


def sigmoid(z):
    return (1.0 / (1.0 + np.exp(-z.astype(np.float64)))).astype(f32)


curves = []
for i in range(40):
    centre = rng.uniform(30, 110)
    logits = rng.normal(0, 1.0, 128) - ((np.arange(128) - centre) / rng.uniform(4, 25)) ** 2
    weights = softmax(logits.astype(np.float64))
    kind = i % 5
    k = np.arange(128)
    if kind == 0:     # smooth random walk
        ahead = np.cumsum(rng.normal(0, 0.08, 128))
    elif kind == 1:   # rises after 1 day (base too pessimistic at long intervals)
        ahead = np.where(k > 55, (k - 55) * rng.uniform(0.01, 0.05), 0) + rng.normal(0, 0.03, 128)
    elif kind == 2:   # dip then rise around 1 day and a month
        ahead = 0.6 * np.sin((k - rng.uniform(40, 80)) / rng.uniform(2, 8)) + rng.normal(0, 0.02, 128)
    elif kind == 3:   # knot-to-knot oscillation (rises inside cells)
        ahead = rng.uniform(0.1, 0.8) * (-1.0) ** k + rng.normal(0, 0.05, 128)
    else:             # falls after 1 day
        ahead = -np.where(k > 50, (k - 50) * rng.uniform(0.01, 0.04), 0) + rng.normal(0, 0.03, 128)
    curves.append((ahead.astype(f32), weights))
curves.append((np.zeros(128, f32), softmax(-((np.arange(128) - 70.0) / 10) ** 2)))   # untrained residual

g, k0 = ac.app_grid()
p = ac.knots()
day = f32(ac.DAY_SECONDS)
times = np.concatenate([
    np.geomspace(1, 100 * 365.25 * 86400, 600), g, g * f32(1.003), g * f32(0.997), p,
    [86399.0, 86400.0, 86401.0, 86400.5, p[-1] * 2, 0.5, 1.0],
]).astype(f32)
times = np.unique(np.maximum(times, f32(1)))
out = {"description": __doc__.split("\n\n")[0], "times": times.tolist(), "grid": g.tolist(),
       "first_knot": k0, "curves": []}
lg_times = None
for ahead, weights in curves:
    lt, m = base_logit(weights, times)
    lg, _ = base_logit(weights, g)
    a = np.repeat(ahead[None, :], len(times), axis=0)
    rt = ac.residual_logit(a, times).astype(f32)
    za = ac.app_logit(times, lt, rt, a, np.repeat(lg[None, :], len(times), axis=0)).astype(f32)
    out["curves"].append({"ahead": ahead.tolist(), "weights": weights.tolist(), "base": m.astype(f32).tolist(),
                          "scored": sigmoid((lt + rt).astype(f32)).tolist(), "app": sigmoid(za).tolist()})
    za64 = za.astype(np.float64)
    above = times > day
    assert np.all(np.diff(za64[above]) <= 0), "app rule rises above 1 day"
    assert np.array_equal(za[~above], (lt + rt)[~above])
with gzip.open(sys.argv[1], "wt", encoding="utf-8") as fh:
    json.dump(out, fh)
print(f"{len(curves)} synthetic curves x {len(times)} times -> {sys.argv[1]}; first knot above 1 day {k0} "
      f"({p[k0]:.1f} s); grid {len(g)} points")

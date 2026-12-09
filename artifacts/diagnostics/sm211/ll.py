"""Curve LogLoss on labelled update rows (curves.npz: w, ahead, t, y, user) of the shipped Big two-head (SM91s2), CPU,
fp32 weights, float state, show-time inputs, all curve labels (not only the benchmark subset), no retraining:
  base     : the fork's app curve (base mixture only)
  full     : the training code's scored curve (base logit + residual interpolated linearly in t)
  runmin   : min over u <= t of full(u) on the knots + t itself (what a first-crossing interval search schedules on)
  issue_t  : the issue's knot transform applied post hoc: z_k = base_logit(knot_k) + res_k, z - cumsum(relu(diff z)),
             cummin, interpolated linearly in ln(t) (their step 2-3, but on our unconstrained model)
Paired user bootstrap of the relative change vs base, 2,000 draws."""
import sys
import numpy as np

d = np.load(sys.argv[1])
W = d["w"].astype(np.float64); A = d["ahead"].astype(np.float64); T = d["t"].astype(np.float64)
Y = d["y"].astype(np.float64); U = d["user"]
x = np.linspace(0, 18.5, 128)
s_space = 0.1 + (np.exp(x) - 1) * np.e ** (22 - 18.5)
knots = 0.5 + (np.exp(x) - 1) * np.e ** (21 - 18.5)
t = np.maximum(T, 1.0)

def base_logit_at(w, tt, shared=False):          # tt [N] per row, or [K] shared
    e = (tt[None, :, None] if shared else tt[:, None]) / s_space * np.log(0.9)
    if e.ndim == 2:
        m = 1e-5 + (1 - 2e-5) * (w * np.exp(e)).sum(-1)
        om = 1e-5 + (1 - 2e-5) * (w * -np.expm1(e)).sum(-1)
    else:
        m = 1e-5 + (1 - 2e-5) * np.einsum("nk,tk->nt", w, np.exp(e[0]))
        om = 1e-5 + (1 - 2e-5) * np.einsum("nk,tk->nt", w, -np.expm1(e[0]))
    return np.log(m) - np.log(om)

def resid_at(a, tt):
    right = np.clip(np.searchsorted(knots, tt), 1, 127); left = right - 1
    frac = (tt - knots[left]) / (knots[right] - knots[left])
    rows = np.arange(len(a))
    return 1e-5 + (1 - 2e-5) * (a[rows, left] + (a[rows, right] - a[rows, left]) * frac)

def ll(z, y):
    return np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)

out = {k: [] for k in ("base", "full", "runmin", "runmin_1d", "issue_t")}
rise_t, rise_mag, rise_p = [], [], []
DAY = 86400.0
k1d = int(np.searchsorted(knots, DAY))
up_rows = 0
CH = 5000
for i in range(0, len(W), CH):
    w, a, tt, y = W[i:i + CH], A[i:i + CH], t[i:i + CH], Y[i:i + CH]
    zb = base_logit_at(w, tt)
    zf = zb + resid_at(a, tt)
    zk = base_logit_at(w, np.maximum(knots, 1.0), shared=True) + 1e-5 + (1 - 2e-5) * a      # [n, 128]
    up_rows += int((np.diff(zk, axis=1) > 1e-9).any(axis=1).sum())
    # running min over knots strictly below t, and the value at t
    cm = np.minimum.accumulate(zk, axis=1)
    right = np.clip(np.searchsorted(knots, tt), 1, 127); left = right - 1
    rows = np.arange(len(w))
    zr = np.minimum(zf, cm[rows, left])
    cm1 = np.minimum.accumulate(zk[:, k1d:], axis=1)
    idx1 = left - k1d
    zr1 = np.where(idx1 >= 0, np.minimum(zf, cm1[rows, np.clip(idx1, 0, None)]), zf)
    dz = np.diff(zk, axis=1)
    r, c = np.nonzero(dz > 1e-9)
    rise_t.append(knots[c + 1]); rise_mag.append(dz[r, c]); rise_p.append(1 / (1 + np.exp(-zk[r, c + 1])))
    # issue transform
    zm = zk - np.concatenate([np.zeros((len(w), 1)), np.cumsum(np.maximum(np.diff(zk, axis=1), 0), axis=1)], axis=1)
    zm = np.minimum.accumulate(zm, axis=1)
    lk = np.log(np.maximum(knots, 1.0))
    tc = np.clip(tt, max(knots[0], 1.0), knots[-1])
    r2 = np.clip(np.searchsorted(lk, np.log(tc)), 1, 127); l2 = r2 - 1
    fr = (np.log(tc) - lk[l2]) / (lk[r2] - lk[l2])
    zi = zm[rows, l2] + (zm[rows, r2] - zm[rows, l2]) * fr
    for k, z in (("base", zb), ("full", zf), ("runmin", zr), ("runmin_1d", zr1), ("issue_t", zi)):
        out[k].append(ll(z, y))
L = {k: np.concatenate(v) for k, v in out.items()}
users = np.unique(U)
inv = np.searchsorted(users, U)
S = {k: np.bincount(inv, weights=v, minlength=len(users)) for k, v in L.items()}
N = np.bincount(inv, minlength=len(users)).astype(float)
print(f"{len(users)} users, {len(W):,} curve labels; rows whose full curve rises somewhere on the knots: "
      f"{up_rows:,} ({up_rows / len(W):.1%})")
rng = np.random.default_rng(0)
draws = [rng.integers(0, len(users), len(users)) for _ in range(2000)]
for k in ("base", "full", "runmin", "runmin_1d", "issue_t"):
    v = S[k].sum() / N.sum()
    rel = (S[k].sum() / S["base"].sum() - 1) * 100
    bs = [(S[k][ix].sum() / S["base"][ix].sum() - 1) * 100 for ix in draws]
    print(f"{k:8s} LogLoss {v:.6f}  vs base {rel:+.3f}% [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")

rt = np.concatenate(rise_t); rm = np.concatenate(rise_mag); rp = np.concatenate(rise_p)
print(f"upward knot steps: {len(rt):,}; median rise {np.median(rm):.4f} logits, 99th {np.percentile(rm, 99):.3f}, max {rm.max():.3f}")
for lo, hi, name in ((0, 600, "<10 min"), (600, DAY, "10 min-1 d"), (DAY, 30 * DAY, "1-30 d"), (30 * DAY, 365 * DAY, "30 d-1 y"),
                     (365 * DAY, 10 * 365 * DAY, "1-10 y"), (10 * 365 * DAY, 1e12, ">10 y")):
    m = (rt >= lo) & (rt < hi)
    big = m & (rm > 0.01)
    print(f"   {name:11s}: steps {int(m.sum()):,}, of which > 0.01 logits {int(big.sum()):,}; median p there {np.median(rp[m]) if m.any() else float('nan'):.3f}")

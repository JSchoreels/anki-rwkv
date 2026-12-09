"""Float32 kink study on real Big two-head (SM91s2) curve-head outputs (curves.npz from dump_curves.py).

Grids: the 128 ahead knots of the training code (t = 0.5 + (e^x - 1) e^2.5, clamped to >= 1 s), and the fork's search
grid (sub-day points + every day up to 36,500). Formulas:
  cur   : m = 1e-5 + (1-2e-5) sum w 0.9^(t/s) in float32 (training code), logit = log(m / (1 - m))
  expm1 : 1-m = 1e-5 + (1-2e-5) sum w (-expm1(t/s ln 0.9)) in float32, logit = log(m) - log(1-m)
  f64   : the same in float64 (reference)
  fork  : the fork's predict_curve for the Big model: m itself in float32 (no logit), 0.9f32.powf(t/s)
Also: the full curve (base + ahead residual) as the training code scores it, its upward bends, and the interval
(smallest grid day with p <= target) with and without the residual."""
import sys
import numpy as np
import torch

d = np.load(sys.argv[1])
W = d["w"]; A = d["ahead"]; U = d["user"]
n = len(W)
print(f"rows {n:,}, users {len(set(U.tolist()))}")

x = np.linspace(0, 18.5, 128)
s_space = 0.1 + (np.exp(x) - 1) * np.e ** (22 - 18.5)
knots = 0.5 + (np.exp(x) - 1) * np.e ** (21 - 18.5)
t_knots = np.maximum(knots, 1.0)

def base_cur32(w, t):
    w = torch.from_numpy(w).float(); tt = torch.from_numpy(t).float()
    s = torch.from_numpy(s_space).float()
    pw = 0.9 ** (tt[None, :, None] / s[None, None, :])            # [1, T, 128]
    m = 1e-5 + (1 - 2 * 1e-5) * torch.einsum("nk,tk->nt", w, pw[0])
    return m

def chunks(fn, *args, size=4000):
    return np.concatenate([fn(*(a[i:i + size] for a in args)) for i in range(0, len(args[0]), size)])

def logit_cur32(w, t):
    m = base_cur32(w, t)
    return torch.log(m / (1 - m)).numpy()

def logit_expm1_32(w, t):
    wt = torch.from_numpy(w).float(); tt = torch.from_numpy(t).float(); s = torch.from_numpy(s_space).float()
    e = tt[:, None] / s[None, :] * np.float32(np.log(0.9))
    one_minus_pw = -torch.expm1(e)                                  # [T, 128]
    pw = torch.exp(e)
    m = 1e-5 + (1 - 2 * 1e-5) * (wt @ pw.T)
    om = 1e-5 + (1 - 2 * 1e-5) * (wt @ one_minus_pw.T)
    return (torch.log(m) - torch.log(om)).numpy()

def logit_64(w, t):
    w = w.astype(np.float64)
    e = t[:, None] / s_space[None, :] * np.log(0.9)
    m = 1e-5 + (1 - 2e-5) * (w @ np.exp(e).T)
    om = 1e-5 + (1 - 2e-5) * (w @ (-np.expm1(e)).T)
    return np.log(m) - np.log(om)

def fork32(w, t):
    # Rust: raw += weight * 0.9_f32.powf(elapsed / s_space) in f32, sequential sum; numpy f32 pairwise sum is close
    w = w.astype(np.float32)
    pw = np.float32(0.9) ** (t.astype(np.float32)[:, None] / s_space.astype(np.float32)[None, :])
    return np.float32(1e-5) + np.float32(1 - 2e-5) * (w @ pw.T).astype(np.float32)

def kinks(z):
    dz = np.diff(z, axis=1)
    up = dz > 0
    return int(up.any(axis=1).sum()), int(up.sum()), float(dz.max(initial=0.0))

res = {}
for name, fn in (("cur32", logit_cur32), ("expm1_32", logit_expm1_32), ("f64", logit_64)):
    z = chunks(lambda w: fn(w, t_knots), W)
    res[name] = z
    rows, steps, mx = kinks(z)
    print(f"[knots] {name:9s}: rows with an upward step {rows:,} ({rows / n:.3%}), upward steps {steps:,}, "
          f"largest rise {mx:.4f} logits")
zc = res["cur32"]; z64 = res["f64"]
bad = np.diff(zc, axis=1) > 0
if bad.any():
    i, j = np.nonzero(bad)
    p = 1 / (1 + np.exp(-z64[i, j]))
    print(f"   cur32 kinks happen at base recall p in [{p.min():.6f}, {p.max():.6f}], median {np.median(p):.6f}; "
          f"knot times median {np.median(t_knots[j]):.0f} s, max {t_knots[j].max():.0f} s")
    print(f"   |cur32 - f64| logit error max {np.abs(zc - z64).max():.4f}; in probability "
          f"{np.abs(1 / (1 + np.exp(-zc)) - 1 / (1 + np.exp(-z64))).max():.2e}")

# fork search grid: sub-day points + days 1..36500 (every day; the fork searches a subset, this is a superset)
sub = np.array([1 / 86400, 1 / 1440, 5 / 1440, 10 / 1440, 20 / 1440, 30 / 1440, 1 / 24, 2 / 24, 3 / 24, 4 / 24,
                6 / 24, 8 / 24, 12 / 24, 16 / 24, 20 / 24])
days = np.concatenate([sub, np.arange(1, 36501, dtype=np.float64)])
t_days = days * 86400.0
SUB = 3000
idx = np.random.default_rng(0).choice(n, size=min(SUB, n), replace=False)
pf = chunks(lambda w: fork32(w, t_days), W[idx], size=200)
rows, steps, mx = kinks(pf)
print(f"[fork grid, {len(idx):,} rows] fork f32 p: rows with an upward step {rows:,}, steps {steps:,}, largest rise {mx:.2e}")
e64 = t_days[:, None] / s_space[None, :] * np.log(0.9)
p64 = 1e-5 + (1 - 2e-5) * (W[idx].astype(np.float64) @ np.exp(e64).T)

def first_cross(p, target):
    hit = p <= target
    any_ = hit.any(axis=1)
    return np.where(any_, days[np.argmax(hit, axis=1)], np.inf)

for target in (0.7, 0.8, 0.85, 0.9, 0.95, 0.97):
    a = first_cross(pf, target); b = first_cross(p64, target)
    print(f"   target {target}: intervals differing f32 fork vs f64 {int((a != b).sum())} / {len(idx)}")

# full curve (training code: base logit + residual linearly interpolated in t between knots), upward bends
def full_logit_dense(w, a, t):
    zb = logit_64(w, t)
    right = np.searchsorted(knots, t); right = np.clip(right, 1, 127); left = right - 1
    frac = (t - knots[left]) / (knots[right] - knots[left])
    res_ = 1e-5 + (1 - 2e-5) * (a[:, left] + (a[:, right] - a[:, left]) * frac[None, :])
    return zb + res_, zb

tdense = np.unique(np.concatenate([np.geomspace(1, 36500 * 86400, 1500), t_knots[t_knots <= 36500 * 86400]]))
zf, zb = full_logit_dense(W[idx].astype(np.float64), A[idx].astype(np.float64), tdense)
up = np.diff(zf, axis=1) > 1e-9
print(f"[full curve, dense grid 1 s .. 100 y, {len(idx):,} rows] rows that bend upward {int(up.any(axis=1).sum()):,} "
      f"({up.any(axis=1).mean():.1%}); largest rise {np.diff(zf, axis=1).max():.3f} logits")
pfull = 1 / (1 + np.exp(-zf)); pbase = 1 / (1 + np.exp(-zb))
for target in (0.8, 0.9):
    cross = ((pfull[:, :-1] > target) & (pfull[:, 1:] <= target)).sum(axis=1)
    multi = int((cross > 1).sum())
    def first(p):
        hit = p <= target
        return np.where(hit.any(axis=1), tdense[np.argmax(hit, axis=1)], np.nan)
    fb, ff = first(pbase), first(pfull)
    ok = np.isfinite(fb) & np.isfinite(ff)
    ratio = ff[ok] / fb[ok]
    print(f"   target {target}: rows crossing it more than once (ambiguous interval) {multi} ({multi / len(idx):.1%}); "
          f"interval full / base-only: median {np.median(ratio):.3f}, 10th {np.percentile(ratio, 10):.3f}, "
          f"90th {np.percentile(ratio, 90):.3f}")
print("residual (ahead logits) RMS", float(np.sqrt((A ** 2).mean())), "max |a|", float(np.abs(A).max()))

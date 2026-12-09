"""Big app curve: the recall curve the Anki fork schedules on for models whose architecture.json says
"ahead_residual": true (the Big two-head models). User decision 2026-12-09: use the trained ahead residual in the app,
with a monotone rule from 1 day. This file is the one definition of that rule; the fork's Rust `predict_curve`
(rslib/src/rwkv/engine.rs) implements the same steps and is tested against vectors made with it.

Notation (all logits; p = sigmoid(logit)); t = elapsed seconds, clamped to >= 1 s:
  L(t)  base logit = log(m / (1 - m)), m = 1e-5 + (1 - 2e-5) * sum_j w_j 0.9 ** (t / s_j) (the 128-curve mixture)
  r(t)  ahead residual = 1e-5 + (1 - 2e-5) * lerp(ahead, t): linear in t between the 128 knots
        P_k = 0.5 + (exp(18.5 k / 127) - 1) e^2.5 (k = 0..127), t clamped at the top knot P_127 (~41.8 years), exactly
        the training code's interp() (rwkv/model/srs_model.py, PR #4 clamp)
  z(t)  = L(t) + r(t): the curve the scorer reports (published Big curve LogLoss)

The rule ("running minimum from 1 day, residual held inside a knot interval"):
  grid  g_0 = 1 day (86,400 s), g_1.. = the knots above 1 day (P_61 .. P_127, 67 points), 68 points in all
  cell  i = the grid interval (g_i, g_{i+1}]; the last cell (i = 67) is everything above the top knot
  rl_i  the residual at the left end of cell i, from the knot interval the cell lies in: r(1 day) for cell 0,
        1e-5 + (1 - 2e-5) * ahead[k] for the cell that starts at knot P_k
  V_0   = z(1 day);  V_{i+1} = min(V_i, L(g_{i+1}) + min(rl_i, r(g_{i+1})))    (running minimum over the grid)
  app(t) = z(t)                                   for t <= 1 day (unchanged: the residual curve as scored)
         = min(V_i, L(t) + min(rl_i, r(t)))       for t in cell i (t > 1 day)

Why this form: SM211's check (artifacts/diagnostics/sm211/ll.py, "runmin_1d") took min(z(t), running minimum of z
over the knots from the first knot >= 1 day). That rule is not exactly non-increasing: inside a knot interval the
linear residual can rise faster than the base falls, so z dips below the knot minimum and comes back up (on the SM211
30-user dump, 24% of curves rise somewhere between 1 day and 41.8 years, by up to 1.1e-3 logits). Here, inside a cell
the residual is held at its left-end value when it rises (min(rl_i, r(t))), so with L non-increasing every piece is
non-increasing and the pieces meet exactly at the grid points: app(t) is non-increasing for t >= 1 day in exact AND in
float arithmetic (a fixed-order float sum of non-increasing terms, log, division, min and sigmoid are all monotone),
and it is continuous at 1 day. Same LogLoss as SM211's rule (artifacts/small-model/sm213/check-rule.out).

The functions take numpy arrays or torch tensors (the scorer's patch, artifacts/small-model/sm213/sm213_score.py,
runs them on GPU tensors); numpy only is needed for numpy input. Shapes: t, base_logit_t [N]; ahead [N, 128];
base_logit_grid [N, 68] = L at app_grid().
"""
import numpy as np

DAY_SECONDS = 86400.0
EPS = 1e-5            # architecture.json constants.prob_clamp
NUM_POINTS = 128      # num_points
POINT_SPREAD = 18.5   # point_spread
MAX_E = 21.0          # max_e
POINT_MIN = 0.5       # point_min


def _torch(x):
    return type(x).__module__.split(".")[0] == "torch"


def knots(dtype=np.float32):
    """The 128 residual knots P_k (seconds), computed like the training code (float32 linspace and exp)."""
    raw = np.exp(np.linspace(0, POINT_SPREAD, NUM_POINTS, dtype=np.float32))
    return (np.float32(POINT_MIN) + (raw - 1) * np.float32(np.e ** (MAX_E - POINT_SPREAD))).astype(dtype)


def app_grid(dtype=np.float32):
    """(grid [68]: 1 day then the knots above 1 day, index of the first knot above 1 day (61))."""
    p = knots(dtype)
    k0 = int(np.searchsorted(p, DAY_SECONDS, side="right"))
    return np.concatenate([np.array([DAY_SECONDS], dtype=dtype), p[k0:]]), k0


def _as(x, ref):
    """numpy array x as the array type, dtype and device of ref."""
    if _torch(ref):
        import torch
        return torch.as_tensor(np.asarray(x), dtype=ref.dtype, device=ref.device)
    return np.asarray(x, dtype=ref.dtype)


def residual_logit(ahead, t, shared=False):
    """r(t): ahead [N, 128]; t [N] (one time per row, >= 1 s) -> [N], or with shared=True t [G] (the same times for
    every row) -> [N, G]. interp() of the training code: searchsorted(left) on the knots, right index clamped to 127,
    t clamped at the top knot."""
    p = _as(knots(), t)
    if _torch(t):
        import torch
        tq = torch.minimum(t, p[-1])
        right = torch.clamp(torch.searchsorted(p, tq.contiguous()), 1, NUM_POINTS - 1)
        left = right - 1
        if shared:
            yl, yr = ahead[:, left], ahead[:, right]
        else:
            yl = torch.gather(ahead, -1, left[:, None])[:, 0]
            yr = torch.gather(ahead, -1, right[:, None])[:, 0]
    else:
        tq = np.minimum(t, p[-1])
        right = np.clip(np.searchsorted(p, tq, side="left"), 1, NUM_POINTS - 1)
        left = right - 1
        if shared:
            yl, yr = ahead[:, left], ahead[:, right]
        else:
            rows = np.arange(len(ahead))
            yl, yr = ahead[rows, left], ahead[rows, right]
    # the training code's operation order: yl + (yr - yl) * (t - xl) / (xr - xl)
    return EPS + (1 - 2 * EPS) * (yl + (yr - yl) * (tq - p[left]) / (p[right] - p[left]))


def residual_logit_grid(ahead):
    """r at the 68 grid points [N, 68] (each from the knot interval to its left, as residual_logit) and rl [N, 68],
    the residual at the left end of each cell."""
    g, k0 = app_grid()
    if _torch(ahead):
        import torch
        gt = _as(g, ahead)
        r_grid = residual_logit(ahead, gt, shared=True)
        rl = torch.cat([r_grid[:, :1], EPS + (1 - 2 * EPS) * ahead[:, k0:]], dim=1)
    else:
        gt = g.astype(ahead.dtype)
        r_grid = residual_logit(ahead, gt, shared=True)
        rl = np.concatenate([r_grid[:, :1], EPS + (1 - 2 * EPS) * ahead[:, k0:]], axis=1)
    return r_grid, rl


def running_floor(base_logit_grid, r_grid, rl):
    """V [N, 68]: V_0 = z(1 day), V_{i+1} = min(V_i, L(g_{i+1}) + min(rl_i, r(g_{i+1})))."""
    if _torch(base_logit_grid):
        import torch
        cand = base_logit_grid[:, 1:] + torch.minimum(rl[:, :-1], r_grid[:, 1:])
        return torch.cummin(torch.cat([base_logit_grid[:, :1] + r_grid[:, :1], cand], dim=1), dim=1).values
    cand = base_logit_grid[:, 1:] + np.minimum(rl[:, :-1], r_grid[:, 1:])
    return np.minimum.accumulate(np.concatenate([base_logit_grid[:, :1] + r_grid[:, :1], cand], axis=1), axis=1)


def app_logit(t, base_logit_t, residual_t, ahead, base_logit_grid):
    """The app curve's logit app(t) per row. t [N] seconds (clamped to >= 1 s here), base_logit_t = L(t) [N],
    residual_t = r(t) [N] (residual_logit), ahead [N, 128], base_logit_grid = L at app_grid() [N, 68]."""
    g, _ = app_grid()
    r_grid, rl = residual_logit_grid(ahead)
    v = running_floor(base_logit_grid, r_grid, rl)
    if _torch(t):
        import torch
        t = torch.clamp(t, min=1.0)
        cell = torch.clamp(torch.searchsorted(_as(g, t), t.contiguous()) - 1, min=0)
        vi = torch.gather(v, 1, cell[:, None])[:, 0]
        rli = torch.gather(rl, 1, cell[:, None])[:, 0]
        app = torch.minimum(vi, base_logit_t + torch.minimum(rli, residual_t))
        return torch.where(t > DAY_SECONDS, app, base_logit_t + residual_t)
    t = np.maximum(t, 1.0)
    cell = np.maximum(np.searchsorted(g.astype(t.dtype), t, side="left") - 1, 0)
    rows = np.arange(len(t))
    app = np.minimum(v[rows, cell], base_logit_t + np.minimum(rl[rows, cell], residual_t))
    return np.where(t > DAY_SECONDS, app, base_logit_t + residual_t)


def base_logit_mixture(weights, t, shared=False):
    """L(t) for the softmax mixture in float64, expm1 form (no cancellation), for analyses (runtimes use their own
    float32 form): weights [N, 128] (softmax outputs); t [N] -> [N], or with shared=True t [G] -> [N, G]."""
    x = np.linspace(0, 18.5, 128)
    s = 0.1 + (np.exp(x) - 1) * np.e ** (22 - 18.5)
    w = np.asarray(weights, dtype=np.float64)
    tt = np.maximum(np.asarray(t, dtype=np.float64), 1.0)
    e = tt[:, None] / s * np.log(0.9)
    if shared:
        m = EPS + (1 - 2 * EPS) * w @ np.exp(e).T
        om = EPS + (1 - 2 * EPS) * w @ (-np.expm1(e)).T
    else:
        m = EPS + (1 - 2 * EPS) * (w * np.exp(e)).sum(-1)
        om = EPS + (1 - 2 * EPS) * (w * -np.expm1(e)).sum(-1)
    return np.log(m) - np.log(om)

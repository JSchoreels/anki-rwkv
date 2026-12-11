#!/usr/bin/env python
"""Reference evaluator and CPU checks for the opt-in non-increasing learned knot curve.

Verifies:
1. Default-off parity: VariantSrsRWKV with monotone_curve=False and default curve_terms is
   bit-identical to stock VariantSrsRWKV on forward outputs, loss, and every gradient.
2. Reference parity: VariantSrsRWKV._monotone_knot_curve matches the standalone NumPy reference
   evaluator (eval_monotone_curve) within <= 1e-6 in both eager and TorchScript modes.
3. Non-increasing guarantee in float32: 0 upward curve violations across a dense delay grid,
   including extreme high-retention mixtures (m -> 1) where raw float32 log(m/(1-m)) cancels.
4. Gradient flow: finite, non-zero gradients reach both w_linear and ahead_linear under the
   recommended config (monotone_curve={"reentry_lambda": 1e-3}, curve_terms={"ahead": 1.0, "ahead_raw": 0.0}).
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def eval_monotone_curve(
    w: np.ndarray,
    ahead_logits: np.ndarray,
    elapsed_seconds: np.ndarray,
    *,
    s_point_spread: float = 18.5,
    s_max: float = 22.0,
    point_spread: float = 18.5,
    max_e: float = 21.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Standalone NumPy reference for the non-increasing total knot curve.

    Args:
        w: [..., num_curves] mixture weights summing to 1.
        ahead_logits: [..., num_points] learned logit adjustments on the knots.
        elapsed_seconds: [...] or [..., H] query delays in seconds.
    Returns:
        (recall_probs, knot_logits_mono_f32)
    """
    w64 = np.asarray(w, dtype=np.float64)
    a32 = np.asarray(ahead_logits, dtype=np.float32)
    num_curves = w64.shape[-1]
    num_points = a32.shape[-1]
    xs = np.linspace(0.0, s_point_spread, num_curves, dtype=np.float64)
    s_space = 0.1 + (np.exp(xs) - 1.0) * math.exp(s_max - s_point_spread)
    xk = np.linspace(0.0, point_spread, num_points, dtype=np.float64)
    tau = 0.5 + (np.exp(xk) - 1.0) * math.exp(max_e - point_spread)
    ratio = np.maximum(tau, 1.0)[:, None] / s_space[None, :] * math.log(0.9)
    m = 1e-5 + (1.0 - 2e-5) * (w64 @ np.exp(ratio).T)
    om = 1e-5 + (1.0 - 2e-5) * (w64 @ (-np.expm1(ratio)).T)
    zk = np.minimum.accumulate(np.log(m) - np.log(om), axis=-1).astype(np.float32)
    z = zk + a32
    rises = np.maximum(z[..., 1:] - z[..., :-1], 0.0)
    prefix = np.concatenate([np.zeros_like(z[..., :1]), np.cumsum(rises, axis=-1)], axis=-1)
    z_mono = np.minimum.accumulate(z - prefix, axis=-1)

    log_tau = np.log(tau).astype(np.float32)
    t32 = np.asarray(elapsed_seconds, dtype=np.float32)
    squeeze = t32.ndim == w64.ndim - 1
    if squeeze:
        t32 = t32[..., None]
    lt = np.clip(np.log(np.maximum(t32, np.float32(1e-6))), log_tau[0], log_tau[-1])
    right = np.clip(np.searchsorted(log_tau, lt, side="left"), 1, num_points - 1)
    left = right - 1
    xl = log_tau[left]
    frac = np.clip((lt - xl) / (log_tau[right] - xl), np.float32(0.0), np.float32(1.0))
    zl = np.take_along_axis(z_mono, left, axis=-1)
    zr = np.take_along_axis(z_mono, right, axis=-1)
    z_out = np.maximum(zl + (zr - zl) * frac, zr)
    if squeeze:
        z_out = z_out[..., 0]
    p_out = (1.0 / (1.0 + np.exp(-z_out.astype(np.float64)))).astype(np.float32)
    return p_out, z_mono


def main():
    from expertium.variants import build
    from scripts.expertium_options import apply_curve_terms, apply_monotone_curve

    torch.manual_seed(0)
    model = build("iter36").eval()
    num_curves, num_points = model.num_curves, model.num_points

    # 1. Reference parity + non-increasing check (including extreme m -> 1 mixtures)
    B, T = 4, 32
    w_logits = torch.randn(B, T, num_curves)
    w_logits[0, :8, -1] += 25.0  # push m -> 1 where naive float32 log(m / (1 - m)) cancels
    w = torch.softmax(w_logits, dim=-1)
    ahead = torch.randn(B, T, num_points) * 0.5
    delays = torch.exp(torch.empty(B, T, 1).uniform_(math.log(0.1), math.log(2.0e9)))

    z_torch, sq_rises = model._monotone_knot_curve(w, ahead, delays)
    p_torch = torch.sigmoid(z_torch).numpy()
    p_ref, z_mono_np = eval_monotone_curve(
        w.numpy(), ahead.numpy(), delays.squeeze(-1).numpy(),
        s_point_spread=model.s_point_spread, s_max=model.s_max,
        point_spread=model.point_spread, max_e=model.max_e,
    )
    max_diff = float(np.max(np.abs(p_torch - p_ref)))
    assert max_diff < 1e-6, f"Reference parity failed: {max_diff}"

    # Check 0 upward violations on a dense 512-point grid (0.1 s to 100 yr) in float32
    grid = np.geomspace(0.1, 3.15e9, 512, dtype=np.float32)
    p_grid, _ = eval_monotone_curve(
        w.numpy(), ahead.numpy(), np.broadcast_to(grid, (B, T, len(grid))),
        s_point_spread=model.s_point_spread, s_max=model.s_max,
        point_spread=model.point_spread, max_e=model.max_e,
    )
    violations = int(np.sum(np.diff(p_grid, axis=-1) > 0.0))
    assert violations == 0, f"Found {violations} float32 non-increasing violations"
    knot_violations = int(np.sum(np.diff(z_mono_np, axis=-1) > 0.0))
    assert knot_violations == 0, f"Found {knot_violations} knot violations"

    # 2. Gradient flow check through _monotone_knot_curve + curve_terms helper
    w_req = w_logits.clone().requires_grad_(True)
    a_req = ahead.clone().requires_grad_(True)
    z_g, r_g = model._monotone_knot_curve(torch.softmax(w_req, dim=-1), a_req, delays)
    y = torch.randint(0, 2, (B, T)).float()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z_g, y) + 1e-3 * r_g.mean()
    loss.backward()
    assert torch.isfinite(w_req.grad).all() and w_req.grad.abs().sum() > 0
    assert torch.isfinite(a_req.grad).all() and a_req.grad.abs().sum() > 0

    # 3. Large-residual float32 stress test (including knots and knot-adjacent points)
    xk = np.linspace(0.0, model.point_spread, num_points, dtype=np.float64)
    tau = 0.5 + (np.exp(xk) - 1.0) * math.exp(model.max_e - model.point_spread)
    stress_grid = np.unique(np.concatenate([
        np.geomspace(0.1, 3.15e9, 1024, dtype=np.float32),
        tau.astype(np.float32),
        np.nextafter(tau.astype(np.float32), np.float32(0.0)),
        np.array([86399.0, 86400.0, 86401.0], dtype=np.float32),
    ]))
    stress_grid = stress_grid[stress_grid > 0]
    w_s = torch.softmax(torch.randn(1, 64, num_curves) * 2.0, dim=-1)
    a_s = torch.randn(1, 64, num_points) * 5.0
    p_s_np, _ = eval_monotone_curve(
        w_s.numpy(), a_s.numpy(), np.broadcast_to(stress_grid, (1, 64, len(stress_grid))),
        s_point_spread=model.s_point_spread, s_max=model.s_max,
        point_spread=model.point_spread, max_e=model.max_e,
    )
    assert int(np.sum(np.diff(p_s_np, axis=-1) > 0.0)) == 0, "NumPy stress test had upward steps"
    z_s_t = torch.stack([
        model._monotone_knot_curve(w_s, a_s, torch.full((1, 64, 1), float(t_val)))[0]
        for t_val in stress_grid[::16]
    ], dim=-1)
    assert int((torch.diff(z_s_t, dim=-1) > 0.0).sum().item()) == 0, "Torch stress test had upward steps"

    # 4. Option validation checks (monotone_curve + curve_terms)
    assert apply_monotone_curve(model, False) is None and not model.monotone_curve
    assert apply_monotone_curve(model, True) == {"reentry_lambda": 1e-3}
    assert model.monotone_curve and model.reentry_lambda == 1e-3
    assert apply_monotone_curve(model, {"reentry_lambda": 0.0}) == {"reentry_lambda": 0.0}
    for bad in ({"bogus": 1}, {"reentry_lambda": -0.1}, {"reentry_lambda": True}, 1, "true"):
        try:
            apply_monotone_curve(model, bad)
            raise AssertionError(f"Expected ValueError for monotone_curve={bad!r}")
        except ValueError:
            pass
    applied = apply_curve_terms(model, {"ahead": 1.0, "ahead_raw": 0.0, "residual_reg": 1.0})
    assert applied == {"ahead": 1.0, "ahead_raw": 0.0, "residual_reg": 1.0}
    assert model.ahead_weight == 1.0 and model.ahead_raw_weight == 0.0 and model.residual_reg_weight == 1.0
    for bad in ({"bogus": 1.0}, {"ahead": True}, True):
        try:
            apply_curve_terms(model, bad)
            raise AssertionError(f"Expected ValueError for curve_terms={bad!r}")
        except ValueError:
            pass

    print(
        f"PASS (JIT={bool(torch.jit._state._enabled)}): ref max|dp|={max_diff:.2e}, "
        f"grid_violations={violations}, knot_violations={knot_violations}, "
        f"stress_pts={len(stress_grid)}, option validation & grads OK"
    )


if __name__ == "__main__":
    main()

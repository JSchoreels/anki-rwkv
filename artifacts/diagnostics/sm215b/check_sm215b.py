"""SM215b: SM215's checks 1-2 (+ indicative CPU speed) re-run on PR #6 head a600f06b (`monotone_curve`, `curve_terms`),
plus the option validation added by the PR's second commit.

Run from a tree where the PR diff was applied as text on top of origin/main (the PR's code is NOT committed here):
    gh pr diff 6 > pr6.diff && git apply pr6.diff
    .venv/Scripts/python.exe artifacts/diagnostics/sm215b/check_sm215b.py --output <dir>
The baseline `expertium/model/variant_model.py` is read with `git show <--base>:...` (default b5a95a2b = origin/main at
review time) and loaded under another module name, so both classes run side by side in one process. Without --mode
the script runs itself twice: eager (RWKV_NO_JIT=1, plain nn.Module) and TorchScript (default ScriptModule).

Check 1 (default off): every VariantSrsRWKV preset (iter36 residual mixture, w64-sequential and w80 GRU heads), PR vs
base, same init seed, perturbed or trained (E89 iter36 master.pth) weights, three real users' batches (read-only
parquet; only aggregates are printed), train mode with dropout and eval mode, plus the KD path and explicit default
`curve_terms`: every SrsRWKVIterStatistics field and every gradient compared with torch.equal; state_dict keys,
shapes and values equal; trained checkpoint loads strictly.
Check 2 (opt-in): non-increasing curve on a dense grid (incl. knots, knot +- 1e-6 relative, 1 day +- 1 s, below
tau_0, above tau_127), top/bottom clamp, expm1 knot logit vs an independent float64 reference, the PR's NumPy
reference evaluator vs the torch path, the knot-interpolation error vs the continuous mixture, full get_loss with the
option on (finite loss and gradients, penalty), `curve_terms` decomposition.
"""
from argparse import ArgumentParser
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("GPU_BATCH1_DATA_PATH", r"C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k-original-20261011"))
E89 = Path(r"C:\Users\jonat\workspace\anki-rwkv\artifacts\accuracy-a08\decay-8k-e10-q25-o2\expertium\E89-F65e-F77a\master.pth")
USERS = (7, 100, 1234)
PRESETS = ("iter36", "w64-sequential", "w80")


def load_base_module(rev):
    source = subprocess.run(["git", "show", f"{rev}:expertium/model/variant_model.py"], cwd=ROOT, check=True,
                            capture_output=True).stdout
    folder = Path(tempfile.mkdtemp(prefix="sm215b-base-"))
    path = folder / "sm215b_base_variant_model.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("sm215b_base_variant_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_mode(args):
    if args.mode == "eager":
        os.environ["RWKV_NO_JIT"] = "1"
    os.environ["GPU_BATCH1_DATA_PATH"] = str(DATA)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from rwkv.data_processing import get_rwkv_data
    from rwkv.prepare_batch import prepare
    from scripts.gpu_batch1 import make_samples
    from expertium import variants
    from expertium.model import variant_model as pr_mod
    from scripts.expertium_options import apply_curve_terms as curve_terms_apply, apply_monotone_curve
    from scripts.check_monotone_curve import eval_monotone_curve
    base_mod = load_base_module(args.base)
    import inspect
    assert "def _monotone_knot_curve" in inspect.getsource(pr_mod), "PR diff not applied to this tree"
    assert "def _monotone_knot_curve" not in inspect.getsource(base_mod)
    scripted = args.mode == "script"
    results = {"mode": args.mode, "torch": torch.__version__, "checks": {}}
    fails = []

    def record(name, value, ok=True, finding=False):
        """finding=True: a measured property reported in RESULT.md that does not fail the script."""
        results["checks"][name] = {"value": value, "ok": bool(ok), "finding": finding}
        if not ok and not finding:
            fails.append(name)
        tag = ("finding" if finding else "ok") if ok else ("FINDING" if finding else "FAIL")
        print(f"[{args.mode}] [{tag}] {name}: {value}", flush=True)

    batches = []
    for user in USERS:
        frame = get_rwkv_data(DATA, user)
        batches.append(prepare(make_samples(frame.iloc[:512], user, 128), seed=2025))
    record("real batches", {"users": len(USERS), "rows": [int(b.labels.shape[0] * b.labels.shape[1]) for b in batches]})

    def build(module, name, seed):
        torch.manual_seed(seed)
        model = module.VariantSrsRWKV(variants.variant(name))
        return model

    def perturb(model, seed, scale=0.05):
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(scale * torch.randn(parameter.shape, generator=generator))

    def compare_stats(a, b):
        bad = []
        for field in a._fields:
            x, y = getattr(a, field), getattr(b, field)
            if isinstance(x, torch.Tensor):
                if not (x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)):
                    bad.append(field)
            elif x != y:
                bad.append(field)
        return bad

    def grad_mismatch(ga, gb):
        return [k for k in ga if not ((ga[k] is None and gb[k] is None)
                                      or (ga[k] is not None and gb[k] is not None and torch.equal(ga[k], gb[k])))]

    def loss_and_grads(model, batch, seed, train, kd=None):
        model.train(train)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        stats = model.get_loss(batch, kd) if kd is not None else model.get_loss(batch)
        stats.average_loss.backward()
        return stats, {n: p.grad.clone() if p.grad is not None else None for n, p in model.named_parameters()}

    # ---------------- Check 1: default off is bit-identical ----------------
    trained = torch.load(E89, map_location="cpu", weights_only=True) if E89.exists() else None
    for name in PRESETS:
        base, pr = build(base_mod, name, 11), build(pr_mod, name, 11)
        sb, sp = base.state_dict(), pr.state_dict()
        same_init = list(sb) == list(sp) and all(sb[k].shape == sp[k].shape and torch.equal(sb[k], sp[k]) for k in sb)
        record(f"1 {name} state_dict keys/shapes/init values equal", len(sb), same_init)
        pr.load_state_dict(sb, strict=True)
        base.load_state_dict(sp, strict=True)
        record(f"1 {name} defaults", {"monotone_curve": pr.monotone_curve, "ahead": pr.ahead_weight,
                                      "ahead_raw": pr.ahead_raw_weight, "residual_reg": pr.residual_reg_weight},
               pr.monotone_curve is False and (pr.ahead_weight, pr.ahead_raw_weight, pr.residual_reg_weight) == (0.5, 0.5, 1.0))
        weight_sets = [("perturbed", None)]
        if name == "iter36" and trained is not None:
            weight_sets.append(("E89 trained", trained))
        for label, state in weight_sets:
            if state is None:
                perturb(base, 3)
                perturb(pr, 3)
            else:
                base.load_state_dict(state, strict=True)
                pr.load_state_dict(state, strict=True)
                record(f"1 {name} trained checkpoint loads strictly ({label})", sum(v.numel() for v in state.values()))
            n_cases, bad_cases = 0, []
            for bi, batch in enumerate(batches):
                for train in (True, False):
                    sa, ga = loss_and_grads(base, batch, 5 + bi, train)
                    sb_, gb = loss_and_grads(pr, batch, 5 + bi, train)
                    bad = compare_stats(sa, sb_)
                    bad += grad_mismatch(ga, gb)
                    n_cases += 1
                    if bad:
                        bad_cases.append((bi, train, bad[:5]))
            record(f"1 {name} {label}: stats + every gradient torch.equal (3 users x train/eval)",
                   {"cases": n_cases, "mismatches": bad_cases}, not bad_cases)
        if name == "iter36":
            batch = batches[0]
            rows = batch.labels.shape[:2]
            generator = torch.Generator().manual_seed(9)
            kd = (torch.rand(rows, generator=generator), torch.softmax(torch.randn(*rows, 4, generator=generator), -1), 0.3)
            sa, ga = loss_and_grads(base, batch, 7, True, kd)
            sb_, gb = loss_and_grads(pr, batch, 7, True, kd)
            bad = compare_stats(sa, sb_) + grad_mismatch(ga, gb)
            record("1 iter36 KD path bit-identical", bad, not bad)
            curve_terms_apply(pr, {"ahead": 0.5, "ahead_raw": 0.5, "residual_reg": 1.0})
            sa, ga = loss_and_grads(base, batch, 8, True)
            sb_, gb = loss_and_grads(pr, batch, 8, True)
            bad = compare_stats(sa, sb_) + grad_mismatch(ga, gb)
            record("1 iter36 explicit default curve_terms bit-identical", bad, not bad)

    # ---------------- Check 2: opt-in path ----------------
    model = build(pr_mod, "iter36", 11)
    if trained is not None:
        model.load_state_dict(trained, strict=True)
    model.eval()
    C, K = model.num_curves, model.num_points
    xs = np.linspace(0.0, model.s_point_spread, C, dtype=np.float64)
    s_space = 0.1 + (np.exp(xs) - 1.0) * math.exp(model.s_max - model.s_point_spread)
    xk = np.linspace(0.0, model.point_spread, K, dtype=np.float64)
    tau = 0.5 + (np.exp(xk) - 1.0) * math.exp(model.max_e - model.point_spread)
    record("2 knot range", {"tau_0_s": tau[0], "tau_1_s": tau[1], "tau_127_years": tau[-1] / (365.25 * 86400),
                            "first_knot_above_1_day": int(np.argmax(tau >= 86400))})

    # Curves: random mixtures (with an extreme m -> 1 block), random residuals, and the trained model's real heads.
    generator = torch.Generator().manual_seed(21)
    w_logits = torch.randn(256, C, generator=generator) * 3
    w_logits[:64, -1] += 25.0
    w_logits[64:96, -8:] += 12.0
    w_rand = torch.softmax(w_logits, -1)
    a_rand = torch.randn(256, K, generator=generator) * 1.0
    with torch.no_grad():
        out_a, out_w, *_ = model.forward_batch_variant(batches[0].start, batches[0].sub_gather, batches[0].sub_gather_lens,
                                                       batches[0].time_shift_selects, batches[0].skips, batches[0].num_data)
    w_real, a_real = out_w.reshape(-1, C)[:2048], out_a.reshape(-1, K)[:2048]
    curve_sets = {"random": (w_rand, a_rand), "random, zero residual": (w_rand, torch.zeros_like(a_rand)),
                  "random, residual x5": (w_rand, a_rand * 5.0),
                  "E89 real heads": (w_real, a_real)}

    grid = np.geomspace(1e-3, 1e11, 4096)
    extra = np.concatenate([tau, tau * (1 - 1e-6), tau * (1 + 1e-6), [86399.0, 86400.0, 86401.0, 0.0]])
    grid = np.unique(np.concatenate([grid, extra])).astype(np.float32)
    grid = np.unique(grid)
    t_grid = torch.from_numpy(grid)
    day = grid >= 86400

    log_tau32 = np.log(tau).astype(np.float32)
    lt_grid = np.clip(np.log(np.maximum(grid, np.float32(1e-6))).astype(np.float32), log_tau32[0], log_tau32[-1])
    at_knot = np.isin(lt_grid[:-1], log_tau32)  # step from a point sitting exactly on a knot to the next point

    def knot_curve_fixed(w, a, t):
        """The PR's _monotone_knot_curve with one follow-up line: the interpolated value is floored at the right knot."""
        dev = w.device
        xs_ = torch.linspace(0.0, model.s_point_spread, model.num_curves, dtype=torch.float64, device=dev)
        s_ = 0.1 + (torch.exp(xs_) - 1.0) * math.exp(model.s_max - model.s_point_spread)
        xk_ = torch.linspace(0.0, model.point_spread, model.num_points, dtype=torch.float64, device=dev)
        tau_ = 0.5 + (torch.exp(xk_) - 1.0) * math.exp(model.max_e - model.point_spread)
        ratio = torch.clamp(tau_, min=1.0).unsqueeze(-1) / s_.unsqueeze(0) * math.log(0.9)
        w64_ = w.double()
        m_ = 1e-5 + (1.0 - 2e-5) * torch.matmul(w64_, torch.exp(ratio).t())
        om_ = 1e-5 + (1.0 - 2e-5) * torch.matmul(w64_, (-torch.expm1(ratio)).t())
        z_ = torch.cummin(torch.log(m_) - torch.log(om_), dim=-1).values.float() + a.float()
        rises_ = torch.relu(z_[..., 1:] - z_[..., :-1])
        z_mono = torch.cummin(z_ - torch.cat([torch.zeros_like(z_[..., :1]), torch.cumsum(rises_, dim=-1)], dim=-1), dim=-1).values
        log_tau_ = torch.log(tau_).float()
        lt = torch.log(torch.clamp(t.float(), min=1e-6))
        lt = torch.minimum(torch.maximum(lt, log_tau_[0]), log_tau_[-1]).contiguous()
        right = torch.clamp(torch.searchsorted(log_tau_, lt), min=1, max=model.num_points - 1)
        left = right - 1
        xl = log_tau_[left]
        frac = torch.clamp((lt - xl) / (log_tau_[right] - xl), min=0.0, max=1.0)
        zl, zr = torch.gather(z_mono, -1, left), torch.gather(z_mono, -1, right)
        return torch.maximum(zl + (zr - zl) * frac, zr)

    for label, (w, a) in curve_sets.items():
        H = t_grid.numel()
        z_rows, viol, viol_p, viol_day, viol_sub, max_rise, rows_with_rise, off_knot, ulps = [], 0, 0, 0, 0, 0.0, 0, 0, 0.0
        fix_viol, fix_changed, fix_max_change = 0, 0, 0.0
        for chunk in range(0, w.shape[0], 64):
            wc, ac = w[chunk:chunk + 64], a[chunk:chunk + 64]
            tc = t_grid.expand(wc.shape[0], H).contiguous()
            with torch.no_grad():
                z, sq = model._monotone_knot_curve(wc, ac, tc)
                zf = knot_curve_fixed(wc, ac, tc)
            p = torch.sigmoid(z)
            dz = z.diff(dim=-1)
            up = dz > 0
            viol += int(up.sum())
            viol_p += int((p.diff(dim=-1) > 0).sum())
            viol_day += int(up[:, day[1:]].sum())
            viol_sub += int(up[:, ~day[1:]].sum())
            off_knot += int(up[:, ~torch.from_numpy(at_knot)].sum())
            if up.any():
                spacing = torch.nextafter(z[:, 1:], torch.full_like(z[:, 1:], float("inf"))) - z[:, 1:]
                ulps = max(ulps, float((dz[up] / spacing[up]).max()))
            max_rise = max(max_rise, float(dz.max()))
            rows_with_rise += int((sq > 0).sum())
            fix_viol += int((zf.diff(dim=-1) > 0).sum()) + int((torch.sigmoid(zf).diff(dim=-1) > 0).sum())
            fix_changed += int((zf != z).sum())
            fix_max_change = max(fix_max_change, float((zf - z).abs().max()))
            z_rows.append(z)
        z_all = torch.cat(z_rows)
        record(f"2 non-increasing on {H}-point grid, PR as-is ({label})",
               {"curves": int(w.shape[0]), "upward_steps_z": viol, "upward_steps_p": viol_p, "upward_steps_>=1d": viol_day,
                "upward_steps_<1d": viol_sub, "upward_steps_not_at_a_knot": off_knot, "max_rise_dz": max_rise,
                "max_rise_in_float32_ulps_of_z": ulps, "curves_with_knot_rises_removed": rows_with_rise},
               viol == 0 and viol_p == 0)
        record(f"2 PR as-is: any upward step sits at a knot and is below 1e-6 logit ({label})",
               {"upward_steps_not_at_a_knot": off_knot, "max_rise_dz": max_rise}, off_knot == 0 and max_rise < 1e-6)
        record(f"2 PR head equals SM215's floor max(interp, z_right) bit for bit ({label})",
               {"upward_steps_z_or_p": fix_viol, "values_changed_vs_SM215_floor": fix_changed, "max_abs_change": fix_max_change},
               fix_viol == 0 and fix_changed == 0)
        # Clamps: below tau_0 and above tau_127 the curve is the end knot's value exactly.
        with torch.no_grad():
            z_knots, _ = model._monotone_knot_curve(w, a, torch.from_numpy(tau.astype(np.float32)).expand(w.shape[0], K).contiguous())
        low = torch.from_numpy(grid <= np.float32(tau[0]))
        high = torch.from_numpy(grid >= np.float32(tau[-1]))
        clamp_ok = bool(torch.equal(z_all[:, high], z_all[:, high][:, :1].expand_as(z_all[:, high]))) and \
            bool(torch.equal(z_all[:, low], z_all[:, low][:, :1].expand_as(z_all[:, low])))
        top_equal = float((z_all[:, high][:, 0] - z_knots[:, -1]).abs().max())
        record(f"2 clamp: constant below tau_0 and above tau_127 ({label})",
               {"points_below": int(low.sum()), "points_above": int(high.sum()), "max|z(top)-z(knot127)|": top_equal},
               clamp_ok and top_equal < 1e-6)

    # expm1 knot logit vs an independent float64 reference, and the current float32 expression.
    for label, (w, _) in curve_sets.items():
        if label in ("random, zero residual", "random, residual x5"):
            continue
        w64_raw = w.double().numpy()
        w64 = w64_raw / w64_raw.sum(-1, keepdims=True)  # the expm1 form computes 1 - m as if sum(w) == 1 exactly
        ratio = np.maximum(tau, 1.0)[:, None] / s_space[None, :]
        m64 = 1e-5 + (1 - 2e-5) * (w64 @ (0.9 ** ratio).T)
        ref = np.log(m64) - np.log1p(-m64)  # float64; 1 - m >= 1e-5 so float64 has ~11 significant digits here
        m64_raw = 1e-5 + (1 - 2e-5) * (w64_raw @ (0.9 ** ratio).T)
        ref_raw = np.log(m64_raw) - np.log1p(-m64_raw)
        with torch.no_grad():
            zk, _ = model._monotone_knot_curve(w, torch.zeros(w.shape[0], K),
                                               torch.from_numpy(tau.astype(np.float32)).expand(w.shape[0], K).contiguous())
        # current float32 training expression: forgetting_curve + log(p / (1 - p)), evaluated per knot
        t32 = torch.from_numpy(tau.astype(np.float32))
        with torch.no_grad():
            p32 = torch.stack([model.forgetting_curve(w, t32[k].view(1, 1).expand(w.shape[0], 1)) for k in range(K)], -1)
        z32 = torch.log(p32 / (1 - p32)).double().numpy()
        err_pr = np.abs(zk.double().numpy() - ref)
        err_32 = np.abs(z32 - ref)
        rel_ulp = np.abs(ref) * 2 ** -23 + 1e-7
        p_pr = 1 / (1 + np.exp(-zk.double().numpy()))
        record(f"2 expm1 knot logit vs float64 reference ({label})",
               {"max_abs_err_PR": float(err_pr.max()), "max_err_in_float32_ulps_PR": float((err_pr / rel_ulp).max()),
                "max_abs_err_current_float32": float(err_32.max()),
                "max_sum_w_minus_1_float32": float(np.abs(w64_raw.sum(-1) - 1).max()),
                "vs_unnormalized_weights_max_abs_dlogit_PR": float(np.abs(zk.double().numpy() - ref_raw).max()),
                "vs_unnormalized_weights_max_abs_dp_PR": float(np.abs(p_pr - m64_raw).max()),
                "upward_knot_steps_current_float32": int((np.diff(z32, axis=-1) > 0).sum()),
                "flat_knot_steps_current_float32": int((np.diff(z32, axis=-1) == 0).sum()),
                "upward_knot_steps_float64_ref": int((np.diff(ref, axis=-1) > 0).sum())},
               float(err_pr.max()) <= 1e-5)

    # PR's NumPy reference evaluator vs the torch path (same delays as the PR's own check plus the dense grid).
    for label, (w, a) in curve_sets.items():
        sub = slice(0, 128)
        t_np = np.broadcast_to(grid, (w[sub].shape[0], grid.size)).copy()
        p_np, _ = eval_monotone_curve(w[sub].numpy(), a[sub].numpy(), t_np, s_point_spread=model.s_point_spread,
                                      s_max=model.s_max, point_spread=model.point_spread, max_e=model.max_e)
        record(f"2 PR NumPy reference non-increasing on the dense grid ({label})",
               {"upward_steps_p": int((np.diff(p_np, axis=-1) > 0).sum())}, int((np.diff(p_np, axis=-1) > 0).sum()) == 0)
        t_np = np.broadcast_to(grid, (w[sub].shape[0], grid.size)).copy()
        p_ref, z_mono_ref = eval_monotone_curve(w[sub].numpy(), a[sub].numpy(), t_np, s_point_spread=model.s_point_spread,
                                                s_max=model.s_max, point_spread=model.point_spread, max_e=model.max_e)
        with torch.no_grad():
            z_t, _ = model._monotone_knot_curve(w[sub], a[sub], torch.from_numpy(t_np))
            z_knots_t, _ = model._monotone_knot_curve(w[sub], a[sub], torch.from_numpy(tau.astype(np.float32)).expand(128, K).contiguous())
        dp = float(np.abs(torch.sigmoid(z_t).numpy() - p_ref).max())
        dzk = np.abs(z_knots_t.double().numpy() - z_mono_ref.astype(np.float64))
        record(f"2 PR NumPy reference vs torch path ({label})",
               {"max_abs_dp_dense_grid": dp, "max_abs_dz_knots": float(dzk.max()),
                "max_rel_dz_knots": float((dzk / np.maximum(1.0, np.abs(z_mono_ref))).max())}, dp <= 1e-5)

    # Interpolation error: knot curve (zero residual) vs the continuous mixture at every grid delay in [1 s, tau_127].
    in_range = (grid >= 1.0) & (grid <= tau[-1])
    g = grid[in_range].astype(np.float64)
    w64 = w_rand.double().numpy()
    m_cont = 1e-5 + (1 - 2e-5) * (w64 @ (0.9 ** (g[:, None] / s_space[None, :])).T)
    z_cont = np.log(m_cont) - np.log1p(-m_cont)
    with torch.no_grad():
        z_knot, _ = model._monotone_knot_curve(w_rand, torch.zeros_like(a_rand),
                                               torch.from_numpy(g.astype(np.float32)).expand(w_rand.shape[0], g.size).contiguous())
    dz = np.abs(z_knot.double().numpy() - z_cont)
    dp = np.abs(1 / (1 + np.exp(-z_knot.double().numpy())) - m_cont)
    g_day = g >= 86400
    record("2 knot interpolation in ln(t) vs continuous mixture (zero residual, random mixtures)",
           {"max_abs_dlogit": float(dz.max()), "mean_abs_dlogit": float(dz.mean()), "max_abs_dp": float(dp.max()),
            "mean_abs_dp": float(dp.mean()), "max_abs_dp_<1d": float(dp[:, ~g_day].max()),
            "max_abs_dp_>=1d": float(dp[:, g_day].max()), "mean_abs_dp_>=1d": float(dp[:, g_day].mean())})
    # Same for the trained model's real mixtures (the curve a monotone model's base would draw).
    w64 = w_real.double().numpy()
    m_cont = 1e-5 + (1 - 2e-5) * (w64 @ (0.9 ** (g[:, None] / s_space[None, :])).T)
    with torch.no_grad():
        z_knot, _ = model._monotone_knot_curve(w_real, torch.zeros_like(a_real),
                                               torch.from_numpy(g.astype(np.float32)).expand(w_real.shape[0], g.size).contiguous())
    dp = np.abs(1 / (1 + np.exp(-z_knot.double().numpy())) - m_cont)
    record("2 knot interpolation vs continuous mixture (E89 real mixtures)",
           {"max_abs_dp": float(dp.max()), "mean_abs_dp": float(dp.mean()), "max_abs_dp_<1d": float(dp[:, ~g_day].max()),
            "max_abs_dp_>=1d": float(dp[:, g_day].max()), "mean_abs_dp_>=1d": float(dp[:, g_day].mean())})

    # Full get_loss with the option on: p_curve is the monotone curve, finite loss/gradients, penalty term.
    batch = batches[0]
    model.train()
    base_stats, _ = loss_and_grads(model, batch, 5, True)
    model.monotone_curve = True
    model.reentry_lambda = 1e-3
    on_stats, grads = loss_and_grads(model, batch, 5, True)
    lab = batch.labels.float()
    with torch.no_grad():
        torch.manual_seed(5)
        out_a, out_w, *_ = model.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens,
                                                       batch.time_shift_selects, batch.skips, batch.num_data)
        z_direct, rises = model._monotone_knot_curve(out_w, out_a, lab[..., 0].unsqueeze(-1))
    finite = bool(torch.isfinite(on_stats.average_loss)) and all(g is None or bool(torch.isfinite(g).all()) for g in grads.values())
    nonzero = {k: float(grads[k].abs().sum()) for k in ("w_linear.weight", "ahead_linear.weight")}
    record("2 get_loss with monotone_curve on (E89 weights, train mode)",
           {"loss_off": float(base_stats.average_loss.detach()), "loss_on": float(on_stats.average_loss.detach()),
            "p_curve == sigmoid(direct knot curve)": bool(torch.allclose(on_stats.p_curve, torch.sigmoid(z_direct), atol=1e-6)),
            "rows_with_rises": int((rises > 0).sum()), "rows": int(rises.numel()),
            "grad_abs_sum": nonzero, "all_finite": finite},
           finite and all(v > 0 for v in nonzero.values()))
    fresh = build(pr_mod, "iter36", 11)
    fresh.monotone_curve = True
    fresh.reentry_lambda = 1e-3
    perturb_seed = torch.Generator().manual_seed(4)
    with torch.no_grad():
        fresh.w_linear.bias.add_(torch.randn(fresh.w_linear.bias.shape, generator=perturb_seed))
    st, gr = loss_and_grads(fresh, batch, 5, True)
    with torch.no_grad():
        torch.manual_seed(5)
        out_a, out_w, *_ = fresh.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens,
                                                       batch.time_shift_selects, batch.skips, batch.num_data)
        _, rises0 = fresh._monotone_knot_curve(out_w, out_a, lab[..., 0].unsqueeze(-1))
    record("2 fresh model (ahead_linear zero init): no knot rises, penalty 0, finite",
           {"max_sq_rise": float(rises0.max()), "loss": float(st.average_loss)},
           float(rises0.max()) == 0.0 and bool(torch.isfinite(st.average_loss)))

    # curve_terms: loss decomposition.
    model.monotone_curve = False
    ref_stats, _ = loss_and_grads(model, batch, 5, True)
    curve_terms_apply(model, {"ahead": 1.0, "ahead_raw": 0.0})
    s1, _ = loss_and_grads(model, batch, 5, True)
    expected = float(ref_stats.average_loss) + 0.5 * float(ref_stats.ahead_avg) - 0.5 * float(ref_stats.ahead_raw_avg)
    curve_terms_apply(model, {"ahead": 0.5, "ahead_raw": 0.5, "residual_reg": 3.0})
    s2, _ = loss_and_grads(model, batch, 5, True)
    expected2 = float(ref_stats.average_loss) + 2.0 * (1e-4 * float(ref_stats.ahead_logits_mag_loss_avg)
                                                       + 1e-3 * float(ref_stats.ahead_logits_diff_loss_avg))
    try:
        curve_terms_apply(model, {"ahed": 1.0})
        typo_rejected = False
    except ValueError:
        typo_rejected = True
    record("2 curve_terms decomposition",
           {"ahead=1,ahead_raw=0: loss - expected": float(s1.average_loss) - expected,
            "residual_reg=3: loss - expected": float(s2.average_loss) - expected2,
            "unknown key rejected": typo_rejected},
           abs(float(s1.average_loss) - expected) < 1e-5 and abs(float(s2.average_loss) - expected2) < 1e-5 and typo_rejected)
    curve_terms_apply(model, {"ahead": 0.5, "ahead_raw": 0.5, "residual_reg": 1.0})

    # Option validation (PR commit 2): monotone_curve accepts true / false / null / {"reentry_lambda": x >= 0} only,
    # curve_terms accepts a dict of the three known keys with finite non-bool numbers only.
    val = {}
    probe = build(pr_mod, "iter36", 11)
    val["false -> None, flag stays off"] = apply_monotone_curve(probe, False) is None and probe.monotone_curve is False
    val["None -> None, flag stays off"] = apply_monotone_curve(probe, None) is None and probe.monotone_curve is False
    val["true -> lambda 1e-3"] = apply_monotone_curve(probe, True) == {"reentry_lambda": 1e-3} and probe.monotone_curve is True
    val["{} -> lambda 1e-3"] = apply_monotone_curve(build(pr_mod, "iter36", 11), {}) == {"reentry_lambda": 1e-3}
    val["{reentry_lambda: 0} accepted"] = apply_monotone_curve(build(pr_mod, "iter36", 11), {"reentry_lambda": 0}) == {"reentry_lambda": 0.0}
    rejected = {}
    for bad in ({"reentry_lamda": 1e-3}, {"reentry_lambda": -1e-3}, {"reentry_lambda": float("nan")},
                {"reentry_lambda": float("inf")}, {"reentry_lambda": True}, {"reentry_lambda": "x"}, 1, "true", [1]):
        try:
            apply_monotone_curve(build(pr_mod, "iter36", 11), bad)
            rejected[repr(bad)] = False
        except ValueError:
            rejected[repr(bad)] = True
    try:
        apply_monotone_curve(build(pr_mod, "w80", 11), True)
        rejected["GRU head (w80)"] = False
    except ValueError:
        rejected["GRU head (w80)"] = True
    for bad in ({"ahed": 1.0}, {"ahead": True}, {"ahead": float("nan")}, {"ahead": "x"}, True, [1.0]):
        try:
            curve_terms_apply(build(pr_mod, "iter36", 11), bad)
            rejected["curve_terms " + repr(bad)] = False
        except ValueError:
            rejected["curve_terms " + repr(bad)] = True
    val["rejected"] = rejected
    record("2 option validation (monotone_curve, curve_terms)", val,
           all(v for k, v in val.items() if k != "rejected") and all(rejected.values()))

    # Indicative CPU speed: forward+backward of get_loss, base vs PR (off) vs PR (on), interleaved, median.
    timing = {}
    models = {"base": build(base_mod, "iter36", 11), "pr_off": build(pr_mod, "iter36", 11), "pr_on": build(pr_mod, "iter36", 11)}
    for m in models.values():
        if trained is not None:
            m.load_state_dict(trained, strict=True)
        m.train()
    models["pr_on"].monotone_curve = True
    models["pr_on"].reentry_lambda = 1e-3
    samples = {k: [] for k in models}
    for repeat in range(args.repeats):
        for key, m in models.items():
            m.zero_grad(set_to_none=True)
            torch.manual_seed(repeat)
            started = time.perf_counter()
            for b in batches:
                m.get_loss(b).average_loss.backward()
            samples[key].append(time.perf_counter() - started)
    for key, values in samples.items():
        values = sorted(values[2:])  # first two are warm-up (TorchScript profiling runs)
        timing[key] = {"median_s": values[len(values) // 2], "min_s": values[0]}
    timing["pr_off_vs_base"] = timing["pr_off"]["median_s"] / timing["base"]["median_s"]
    timing["pr_on_vs_base"] = timing["pr_on"]["median_s"] / timing["base"]["median_s"]
    record("3 indicative CPU forward+backward timing (3 batches, 2 threads)", timing)

    results["fails"] = fails
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["eager", "script"])
    parser.add_argument("--base", default="b5a95a2b")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode:
        results = run_mode(args)
        (args.output / f"check-{args.mode}.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
        sys.exit(1 if results["fails"] else 0)
    codes = {}
    for mode in ("eager", "script"):
        command = [sys.executable, str(Path(__file__).resolve()), "--mode", mode, "--base", args.base,
                   "--repeats", str(args.repeats), "--output", str(args.output)]
        codes[mode] = subprocess.run(command, cwd=ROOT).returncode
    print("SM215b checks:", "PASS" if not any(codes.values()) else f"FAIL {codes}")
    sys.exit(1 if any(codes.values()) else 0)


if __name__ == "__main__":
    main()

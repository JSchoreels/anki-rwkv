"""SM218b: re-review checks for the updated outside PR #8 (head 67ad894c), adapted from SM218's check_sm218.py.

Run from a tree where the PR diff was applied as text on top of origin/main (the PR's code is NOT committed here):
    gh pr diff 8 > pr8.diff && git apply pr8.diff
    .venv/Scripts/python.exe artifacts/diagnostics/sm218b/check_sm218b.py --output <dir>
The baseline `expertium/model/variant_model.py` is read with `git show <--base>:...` (default 3ab2cb5f = origin/main at
review time) and loaded under another module name, so both classes run side by side in one process (the SM215 harness).
The first PR version's `variant_model.py` (d19844ed, reviewed in SM218) is loaded the same way (`--old-pr`) to show the
penalty's loss and every gradient are unchanged by the rework.

New in SM218b (check 5, the four requests of SM218): no records or active flags left after a bare forward (train and
eval mode) or after get_loss; copy.deepcopy isolation (flags, records, losses); `contractive` false / null / scale 0
after true really switches the penalty off (no recompute call, stats and every gradient equal to main's class);
evaluation mode makes no recompute call and changes no statistic; what is left behind if a forward raises mid-get_loss.
Without --mode the script runs itself twice (eager with RWKV_NO_JIT=1, then TorchScript), then once more with
--mode tree inside the Big training tree (read-only, no bytecode written) for the forward parity of a trained Big.

Check 1 (default off): every VariantSrsRWKV preset main can build (iter36, w64-sequential, w80) plus the PR's two new
presets (`fork`, `fork-interleaved`, built through main's class from the PR's config), PR class vs main class, same
seed, perturbed weights and trained weights (E89 iter36; SM99 Big, 92 inputs), three real users' batches, train mode
with dropout and eval mode: every SrsRWKVIterStatistics field and every gradient torch.equal; state_dict keys, shapes
and values equal; `contractive` false / {"scale": 0} also identical.
Check 2 (presets vs our Big): parameter count, state_dict keys and shapes vs SM99 and SM187 (Big with session
inputs, 98 inputs), strict loads, forward outputs of SM99 in the PR's `fork` vs our Big training tree's `fork` class
on the same batches; `fork-interleaved` vs the training tree's fork with interleave on.
Check 3 (opt-in penalty): the recomputed (w, a, k_deformed) equal the time mixer's own WKV inputs, the bound is a true
upper bound of the spectral norm of M_t = diag(w) - kd (a * kd)^T, NumPy float64 parity, how many real transitions
of a trained Big exceed norm 1, loss delta = scale * penalty, gradients, eager vs TorchScript, side effects.
Check 4: indicative CPU timing, main vs PR off vs PR on (fork-interleaved), and fork vs fork-interleaved.
"""
from argparse import ArgumentParser
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
DATA = Path(os.environ.get("GPU_BATCH1_DATA_PATH", r"C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k-original-20261011"))
E89 = Path(r"C:\Users\jonat\workspace\anki-rwkv\artifacts\accuracy-a08\decay-8k-e10-q25-o2\expertium\E89-F65e-F77a\master.pth")
SM99 = Path(r"C:\Users\jonat\workspace\wt\big-package\artifacts\models\sm99\master.pth")
SM187 = Path(r"C:\Users\jonat\workspace\wt\sm179-run\artifacts\small-model\sm187-big-ses\expertium\big-showtime\master.pth")
RUN_TREE = Path(r"C:\Users\jonat\workspace\wt\sm179-run")   # SM187's training tree (read-only)
USERS = (7, 100, 1234)
PRESETS = ("iter36", "w64-sequential", "w80", "fork", "fork-interleaved")


SM218_LOSS_OFF = 0.21764659881591797   # SM218, eager and TorchScript, train mode, seed 5, user 1234, SM99 weights
SM218_LOSS_ON = 0.2220735102891922
SM218_EXCESS = 93.6324462890625


def load_base_module(rev, tag="base"):
    source = subprocess.run(["git", "show", f"{rev}:expertium/model/variant_model.py"], cwd=ROOT, check=True,
                            capture_output=True).stdout
    folder = Path(tempfile.mkdtemp(prefix=f"sm218b-{tag}-"))
    path = folder / f"sm218b_{tag}_variant_model.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(f"sm218b_{tag}_variant_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_batches(torch):
    from rwkv.data_processing import get_rwkv_data
    from rwkv.prepare_batch import prepare
    from scripts.gpu_batch1 import make_samples
    batches = []
    for user in USERS:
        frame = get_rwkv_data(DATA, user)
        batches.append(prepare(make_samples(frame.iloc[:512], user, 128), seed=2025))
    return batches


def eval_stats(model, batch, torch):
    """get_loss statistics in evaluation mode (no dropout): the values the scorer and the loss see."""
    model.eval()
    torch.manual_seed(1)
    with torch.no_grad():
        stats = model.get_loss(batch)
    return {f: getattr(stats, f).clone() for f in stats._fields if isinstance(getattr(stats, f), torch.Tensor)}


def forward_outputs(model, batch, torch):
    model.eval()
    with torch.no_grad():
        outs = model.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects,
                                           batch.skips, batch.num_data)
    return [o.clone() for o in outs]


def run_tree(args):
    """Forward outputs of SM99 in the Big training tree's `fork` class (stream-major) and with interleave on."""
    sys.path.insert(0, str(args.tree))
    os.environ["RWKV_NO_JIT"] = "1"
    import torch
    torch.set_num_threads(args.threads)
    from expertium import variants
    from expertium.model.variant_model import VariantSrsRWKV
    batches = torch.load(args.batches, weights_only=False)
    state = torch.load(SM99, map_location="cpu", weights_only=True)
    out = {}
    for label, spec in (("fork", "fork"), ("fork+interleave", {"base": "fork", "interleave": True, "stream_major": False})):
        torch.manual_seed(0)
        model = VariantSrsRWKV(variants.variant(spec))
        model.load_state_dict(state, strict=True)
        out[label] = [forward_outputs(model, b, torch) for b in batches]
        out[label + " stats"] = [eval_stats(model, b, torch) for b in batches]
        out[label + " layer_steps"] = [list(s) for s in model.layer_steps]
    torch.save(out, args.result)


def run_mode(args):
    if args.mode == "eager":
        os.environ["RWKV_NO_JIT"] = "1"
    os.environ["GPU_BATCH1_DATA_PATH"] = str(DATA)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    torch.set_num_threads(args.threads)
    from expertium import variants
    from expertium.model import variant_model as pr_mod
    from expertium.model import rwkv_model
    from scripts.expertium_options import apply_contractive_penalty
    base_mod = load_base_module(args.base)
    old_mod = load_base_module(args.old_pr, "oldpr")
    import inspect
    assert "_contractive_active" in inspect.getsource(pr_mod), "updated PR diff not applied to this tree"
    assert "def contractive_excess" not in inspect.getsource(base_mod)
    assert "_CONTRACTIVE_PARTS" in inspect.getsource(old_mod)
    results = {"mode": args.mode, "torch": torch.__version__, "checks": {}}
    fails = []

    def record(name, value, ok=True, finding=False):
        results["checks"][name] = {"value": value, "ok": bool(ok), "finding": finding}
        if not ok and not finding:
            fails.append(name)
        tag = ("finding" if finding else "ok") if ok else ("FINDING" if finding else "FAIL")
        print(f"[{args.mode}] [{tag}] {name}: {value}", flush=True)

    batches = make_batches(torch)
    record("real batches", {"users": len(USERS), "rows": [int(b.labels.shape[0] * b.labels.shape[1]) for b in batches]})

    def build(module, name, seed):
        torch.manual_seed(seed)
        return module.VariantSrsRWKV(variants.variant(name))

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

    def blocks(model):
        return [(i, layer, getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))) for i, layer in model.layer_steps]

    # ---------------- Check 1: default off is bit-identical ----------------
    trained = {"iter36": E89, "fork": SM99, "fork-interleaved": SM99}
    for name in PRESETS:
        base, pr = build(base_mod, name, 11), build(pr_mod, name, 11)
        sb, sp = base.state_dict(), pr.state_dict()
        same_init = list(sb) == list(sp) and all(sb[k].shape == sp[k].shape and torch.equal(sb[k], sp[k]) for k in sb)
        record(f"1 {name} state_dict keys/shapes/init values equal (PR vs main class)",
               {"tensors": len(sb), "parameters": sum(v.numel() for k, v in pr.named_parameters())}, same_init)
        record(f"1 {name} defaults", {"contractive_scale": pr.contractive_scale,
                                      "layers_with_contractive_on": sum(b.contractive_on for _, _, b in blocks(pr))},
               pr.contractive_scale == 0.0 and not any(b.contractive_on for _, _, b in blocks(pr)))
        weight_sets = [("perturbed", None)]
        if name in trained and trained[name].exists():
            weight_sets.append((trained[name].parent.name if name != "iter36" else "E89 trained",
                                torch.load(trained[name], map_location="cpu", weights_only=True)))
        for label, state in weight_sets:
            if state is None:
                perturb(base, 3)
                perturb(pr, 3)
            else:
                base.load_state_dict(state, strict=True)
                pr.load_state_dict(state, strict=True)
            n_cases, bad_cases = 0, []
            for bi, batch in enumerate(batches):
                for train in (True, False):
                    sa, ga = loss_and_grads(base, batch, 5 + bi, train)
                    sb_, gb = loss_and_grads(pr, batch, 5 + bi, train)
                    bad = compare_stats(sa, sb_) + grad_mismatch(ga, gb)
                    n_cases += 1
                    if bad:
                        bad_cases.append((bi, train, bad[:5]))
            record(f"1 {name} {label}: stats + every gradient torch.equal (3 users x train/eval)",
                   {"cases": n_cases, "mismatches": bad_cases}, not bad_cases)
        # explicit "off" option values must leave the PR model identical to main
        for spec in (False, None, {"scale": 0.0}):
            applied = apply_contractive_penalty(pr, spec)
            sa, ga = loss_and_grads(base, batches[0], 8, True)
            sb_, gb = loss_and_grads(pr, batches[0], 8, True)
            bad = compare_stats(sa, sb_) + grad_mismatch(ga, gb)
            record(f"1 {name} contractive={spec!r} bit-identical", {"applied": applied, "mismatches": bad[:5]}, not bad)
        if name == "iter36":
            rows = batches[0].labels.shape[:2]
            generator = torch.Generator().manual_seed(9)
            kd = (torch.rand(rows, generator=generator), torch.softmax(torch.randn(*rows, 4, generator=generator), -1), 0.3)
            sa, ga = loss_and_grads(base, batches[0], 7, True, kd)
            sb_, gb = loss_and_grads(pr, batches[0], 7, True, kd)
            bad = compare_stats(sa, sb_) + grad_mismatch(ga, gb)
            record("1 iter36 KD path bit-identical", bad, not bad)
        del base, pr

    # ---------------- Check 2: presets vs our Big ----------------
    from rwkv import architecture as fork_arch
    seq, inter = build(pr_mod, "fork", 0), build(pr_mod, "fork-interleaved", 0)
    record("2 presets: parameters, layer steps",
           {"fork": sum(p.numel() for p in seq.parameters()), "fork-interleaved": sum(p.numel() for p in inter.parameters()),
            "fork layer_steps": [list(s) for s in seq.layer_steps], "fork-interleaved layer_steps": [list(s) for s in inter.layer_steps],
            "fork interleave_on": seq.interleave_on, "fork-interleaved interleave_on": inter.interleave_on,
            "stream depths": seq.stream_depths, "d_model": fork_arch.DEFAULT_ANKI_RWKV_CONFIG.d_model},
           sum(p.numel() for p in seq.parameters()) == sum(p.numel() for p in inter.parameters()) == 2_762_884)
    rnn = {}
    for name in ("fork", "fork-interleaved"):
        try:
            rnn[name] = sum(p.numel() for p in variants.build(name, rnn=True).parameters())
        except Exception as error:  # the recurrent (inference) class is not part of the PR; report what happens
            rnn[name] = f"{type(error).__name__}: {error}"[:200]
    record("2 recurrent class builds for the new presets (variants.build(..., rnn=True))", rnn, finding=True)
    for label, path in (("SM99 (Big, 92 inputs)", SM99), ("SM187 (Big with session inputs, 98 inputs)", SM187)):
        if not path.exists():
            record(f"2 {label} checkpoint", "missing", finding=True)
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        for preset_name, model in (("fork", seq), ("fork-interleaved", inter)):
            own = model.state_dict()
            missing, extra = sorted(set(own) - set(state)), sorted(set(state) - set(own))
            shape_diff = {k: [list(own[k].shape), list(state[k].shape)] for k in own if k in state and own[k].shape != state[k].shape}
            try:
                copy.deepcopy(model).load_state_dict(state, strict=True)
                strict = True
            except RuntimeError:
                strict = False
            record(f"2 {preset_name} vs {label}: keys and shapes",
                   {"keys": len(own), "missing_in_ckpt": missing, "extra_in_ckpt": extra, "shape_differences": shape_diff,
                    "loads_strictly": strict},
                   not missing and not extra and (strict or list(shape_diff) == ["features2card.0.weight"]))

    if args.mode == "eager":
        # Forward parity of a trained Big: PR `fork` vs the training tree's `fork` (stream-major), and
        # PR `fork-interleaved` vs the training tree's fork with interleave on (subprocess, read-only tree).
        tmp = Path(tempfile.mkdtemp(prefix="sm218b-tree-"))
        torch.save(batches, tmp / "batches.pt")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        code = subprocess.run([sys.executable, "-B", str(HERE), "--mode", "tree", "--tree", str(args.tree),
                               "--batches", str(tmp / "batches.pt"), "--result", str(tmp / "tree.pt"),
                               "--threads", str(args.threads)], cwd=str(args.tree), env=env).returncode
        if code == 0:
            tree = torch.load(tmp / "tree.pt", weights_only=False)
            state = torch.load(SM99, map_location="cpu", weights_only=True)
            seq.load_state_dict(state, strict=True)
            inter.load_state_dict(state, strict=True)
            for label, model, key in (("fork vs training tree fork (stream-major)", seq, "fork"),
                                      ("fork-interleaved vs training tree fork + interleave", inter, "fork+interleave")):
                diffs, labelled_equal, loss_equal, rows = [], True, True, 0
                for bi, batch in enumerate(batches):
                    mine = forward_outputs(model, batch, torch)
                    for a, b in zip(mine, tree[key][bi]):
                        diffs.append(float((a - b).abs().max()))
                    sa, sb = eval_stats(model, batch, torch), tree[key + " stats"][bi]
                    mask = sa["has_label"].bool()
                    rows += int(mask.sum())
                    loss_equal &= bool(torch.equal(sa["average_loss"], sb["average_loss"]))
                    for field in ("p_imm", "p_curve", "loss_tensor"):
                        labelled_equal &= bool(torch.equal(sa[field][mask], sb[field][mask]))
                record(f"2 SM99: {label}",
                       {"average_loss_bit_identical": loss_equal, "labelled_rows": rows,
                        "p_imm_p_curve_row_loss_bit_identical_on_labelled_rows": labelled_equal,
                        "max_abs_diff_raw_outputs_incl_padding_rows": max(diffs)},
                       loss_equal and labelled_equal)
            # How different is the interleaved function from the sequential one on the same (sequentially trained) weights?
            sa, sb = eval_stats(seq, batches[0], torch), eval_stats(inter, batches[0], torch)
            mask = sa["has_label"].bool()
            record("2 SM99 weights: fork vs fork-interleaved (a different function, so it needs its own training)",
                   {"max_abs_diff_p_imm_labelled": float((sa["p_imm"] - sb["p_imm"]).abs()[mask].max()),
                    "max_abs_diff_p_curve_labelled": float((sa["p_curve"] - sb["p_curve"]).abs()[mask].max()),
                    "average_loss_fork": float(sa["average_loss"]), "average_loss_fork_interleaved": float(sb["average_loss"])},
                   finding=True)
        else:
            record("2 training tree forward", f"subprocess exit {code}", False)

    # ---------------- Check 3: the opt-in contractive penalty ----------------
    model = build(pr_mod, "fork-interleaved", 0)
    if SM99.exists():
        model.load_state_dict(torch.load(SM99, map_location="cpu", weights_only=True), strict=True)
    batch = batches[2]
    applied = apply_contractive_penalty(model, True)
    record("3 contractive=true", {"applied": applied,
                                  "penalised layers": [(i, l) for i, l, b in blocks(model) if b.contractive_on]},
           applied == {"scale": 0.1, "streams": ["deck_id", "preset_id", "user_id"]})

    if args.mode == "eager":
        # (a) the recomputed (w, a, kd) are the time mixer's own WKV inputs, (b) the bound holds, (c) real-transition norms
        events, current = [], {"step": None}
        orig_ref = rwkv_model.reference_rwkv7
        orig_excess = pr_mod.contractive_excess

        def spy_ref(r, k, v, w, a, kdef, skip):
            events.append(("wkv", current["step"], (w.detach().clone(), a.detach().clone(), kdef.detach().clone(), skip.clone())))
            return orig_ref(r, k, v, w, a, kdef, skip)

        def spy_excess(w, a, kd, skip):
            events.append(("rec", current["step"], (w.detach().clone(), a.detach().clone(), kd.detach().clone(), skip.clone())))
            return orig_excess(w, a, kd, skip)

        hooks = []
        for i, layer, blk in blocks(model):
            hooks.append(blk.time_mixer.register_forward_pre_hook(
                lambda mod, inp, step=(i, layer): current.__setitem__("step", step)))
        rwkv_model.reference_rwkv7, pr_mod.contractive_excess = spy_ref, spy_excess
        try:
            # The updated PR records only in training mode: train mode with every Dropout switched off, which is the
            # same forward as SM218's evaluation-mode pass (so the numbers below are comparable to SM218).
            model.train()
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.eval()
            torch.manual_seed(5)
            with torch.no_grad():
                model.get_loss(batch)
            model.train()
        finally:
            rwkv_model.reference_rwkv7, pr_mod.contractive_excess = orig_ref, orig_excess
            for h in hooks:
                h.remove()
        on_steps = {(i, layer) for i, layer, b in blocks(model) if b.contractive_on}
        recs = [(n, e) for n, e in enumerate(events) if e[0] == "rec"]
        same, max_d, paired = True, 0.0, 0
        rec_steps = set()
        for n, (_, _, rec) in recs:
            kind, step2, wkv = events[n + 1]   # the recompute runs right before its own layer's time mixer
            if kind != "wkv":
                same = False
                continue
            paired += 1
            rec_steps.add(step2)
            for x, y in zip(rec[:3], wkv[:3]):
                same &= bool(torch.equal(x, y.float()))
                max_d = max(max_d, float((x - y.float()).abs().max()))
        record("3 recomputed (w, a, kd) equal the time mixer's own WKV inputs (SM99 weights, eager)",
               {"recompute_calls": len(recs), "paired_with_their_wkv_call": paired,
                "wkv_calls": sum(e[0] == "wkv" for e in events), "penalised_steps": sorted(rec_steps),
                "bit_identical": same, "max_abs_diff": max_d},
               paired == len(recs) > 0 and rec_steps == on_steps and same)
        # bound vs true spectral norm on every active real transition of all 16 layers
        per_stream = {}
        bound_ok, worst_gap = True, 0.0
        for kind, (i, layer), (w, a, kd, skip) in events:
            if kind != "wkv":
                continue
            active = ~skip
            w64, a64, kd64 = w.double()[active], a.double()[active], kd.double()[active]
            M = torch.diag_embed(w64) - kd64.unsqueeze(-1) * (a64 * kd64).unsqueeze(-2)
            norm = torch.linalg.matrix_norm(M, ord=2)
            a_bar = a64.mean(-1, keepdim=True)
            bound = torch.maximum(w64.amax(-1), a_bar.squeeze(-1) * kd64.square().sum(-1) - w64.amin(-1)) + \
                torch.linalg.vector_norm(kd64, dim=-1) * torch.linalg.vector_norm((a64 - a_bar) * kd64, dim=-1)
            bound_ok &= bool((bound >= norm - 1e-12).all())
            worst_gap = max(worst_gap, float((norm - bound).max()) if norm.numel() else 0.0)
            entry = per_stream.setdefault(f"{variants.BATCH_STREAMS[i]}", {"transitions": 0, "norm>1": 0, "bound>1": 0,
                                                                         "max_norm": 0.0, "max_bound": 0.0})
            entry["transitions"] += int(norm.numel())
            entry["norm>1"] += int((norm > 1).sum())
            entry["bound>1"] += int((bound > 1).sum())
            if norm.numel():
                entry["max_norm"] = max(entry["max_norm"], float(norm.max()))
                entry["max_bound"] = max(entry["max_bound"], float(bound.max()))
        record("3 bound >= true spectral norm of M_t on every active real transition (SM99, all 16 layers)",
               {"holds": bound_ok, "max(norm - bound)": worst_gap}, bound_ok)
        record("3 SM99 real transitions (one user, 1,024 rows, all heads): spectral norm and bound vs 1, per stream",
               per_stream, finding=True)
        captured_rec = [e[2] for _, e in recs]
        # (d) NumPy float64 reference for the excess
        w, a, kd, skip = captured_rec[0]
        sq_t, n_t = orig_excess(w, a, kd, skip)
        w64, a64, kd64 = w.double().numpy(), a.double().numpy(), kd.double().numpy()
        a_bar = a64.mean(-1, keepdims=True)
        e = np.linalg.norm(kd64, axis=-1) * np.linalg.norm((a64 - a_bar) * kd64, axis=-1)
        rho = np.maximum(w64.max(-1), a_bar[..., 0] * (kd64 ** 2).sum(-1) - w64.min(-1))
        exc = np.maximum(rho + e - 1.0, 0.0)
        act = np.broadcast_to(~skip.numpy()[..., None], exc.shape)
        sq_np = float(np.where(act, exc ** 2, 0.0).sum())
        record("3 contractive_excess vs float64 NumPy (first penalised layer)",
               {"torch": float(sq_t), "numpy": sq_np, "active": int(n_t), "numpy_active": int(act.sum()),
                "SM218 torch value": SM218_EXCESS, "equal_to_SM218": float(sq_t) == SM218_EXCESS},
               abs(float(sq_t) - sq_np) <= 1e-6 * max(1.0, sq_np) and int(n_t) == int(act.sum())
               and float(sq_t) == SM218_EXCESS)
        # uniform a -> zero excess even with w -> 1
        sq_u, _ = orig_excess(torch.full_like(w, 0.99999), torch.full_like(a, 0.4), kd, skip)
        record("3 uniform a and w = 0.99999 -> zero excess", float(sq_u), float(sq_u) == 0.0)

    # (e) loss delta = scale * penalty; gradients; eager vs TorchScript value
    off = build(pr_mod, "fork-interleaved", 0)
    off.load_state_dict(model.state_dict(), strict=True)
    s_on, g_on = loss_and_grads(model, batch, 5, True)
    s_off, g_off = loss_and_grads(off, batch, 5, True)
    delta = float(s_on.average_loss.detach() - s_off.average_loss.detach())
    finite = all(g is None or bool(torch.isfinite(g).all()) for g in g_on.values())
    import re
    changed = sorted({(re.match(r"(rwkv_modules\.\d+\.blocks\.\d+)", k) or re.match(r"([^.]+)", k)).group(1)
                      for k in g_on if g_on[k] is not None and not torch.equal(g_on[k], g_off[k])})
    other_fields = [f for f in compare_stats(s_on, s_off) if f != "average_loss"]
    record("3 penalty on (SM99 weights, fork-interleaved, train mode): loss delta and gradients",
           {"loss_off": float(s_off.average_loss.detach()), "loss_on": float(s_on.average_loss.detach()), "delta": delta,
            "delta_relative_%": 100 * delta / float(s_off.average_loss.detach()), "all_grads_finite": finite,
            "modules_with_changed_grads": changed, "other_stat_fields_changed": other_fields},
           finite and delta >= 0.0)
    record("3 penalty never enters the per-row loss or the evaluation statistics",
           {"fields_changed_besides_average_loss": other_fields}, not other_fields)
    record("3 penalty values unchanged vs SM218 (same weights, batch, seed)",
           {"loss_off": float(s_off.average_loss.detach()), "SM218 loss_off": SM218_LOSS_OFF,
            "loss_on": float(s_on.average_loss.detach()), "SM218 loss_on": SM218_LOSS_ON},
           float(s_off.average_loss.detach()) == SM218_LOSS_OFF and float(s_on.average_loss.detach()) == SM218_LOSS_ON)
    # the first PR version (d19844ed, module-global record store) with the same switches: loss + every gradient
    old = build(old_mod, "fork-interleaved", 0)
    old.load_state_dict(model.state_dict(), strict=True)
    old.contractive_scale = 0.1
    for i, layer, blk in blocks(old):
        blk.contractive_on = i in (1, 3, 4)
    if args.mode == "script":
        # TorchScript's profiling executor gives a class's first calls slightly different gradients (1e-8, main's class
        # too; probe_script_mode.py) and its state is shared per class: the PR class is already warm here, so warm the
        # first version's class the same way before comparing.
        for _ in range(3):
            loss_and_grads(old, batch, 5, True)
            old_mod._CONTRACTIVE_PARTS.clear()
    s_old, g_old = loss_and_grads(old, batch, 5, True)
    bad = compare_stats(s_old, s_on) + grad_mismatch(g_old, g_on)
    record("3 penalty on: updated PR vs first PR version (d19844ed): every statistic and every gradient torch.equal",
           {"loss_first_version": float(s_old.average_loss.detach()), "loss_updated": float(s_on.average_loss.detach()),
            "mismatches": bad[:5], "gradients_compared": len(g_on)}, not bad)
    old_mod._CONTRACTIVE_PARTS.clear()
    del old
    # random-init (perturbed) model: does the penalty fire at all from scratch?
    fresh = build(pr_mod, "fork-interleaved", 0)
    fresh_off = build(pr_mod, "fork-interleaved", 0)
    apply_contractive_penalty(fresh, True)
    sf_on, _ = loss_and_grads(fresh, batch, 5, True)
    sf_off, _ = loss_and_grads(fresh_off, batch, 5, True)
    record("3 penalty at random init (fork-interleaved, seed 0)",
           {"delta": float(sf_on.average_loss.detach() - sf_off.average_loss.detach())}, finding=True)

    # ---------------- Check 5: the four requests of SM218 ----------------
    class Spy:
        """Counts calls of the module-level contractive_excess (the recompute's only entry point); can inject a failure."""
        def __init__(self, fail=False):
            self.calls, self.fail = 0, fail

        def __enter__(self):
            self.orig = pr_mod.contractive_excess
            pr_mod.contractive_excess = self
            return self

        def __call__(self, *inputs):
            self.calls += 1
            if self.fail:
                raise RuntimeError("SM218b injected failure inside the recompute")
            return self.orig(*inputs)

        def __exit__(self, *exc):
            pr_mod.contractive_excess = self.orig
            return False

    def state_of(m):
        bl = blocks(m)
        return {"sq_records": sum(len(b._contractive_sq) for _, _, b in bl),
                "n_records": sum(len(b._contractive_n) for _, _, b in bl),
                "active_flags": sum(bool(b._contractive_active) for _, _, b in bl),
                "layers_on": sum(bool(b.contractive_on) for _, _, b in bl), "scale": float(m.contractive_scale)}

    def clean(st):
        return st["sq_records"] == 0 and st["n_records"] == 0 and st["active_flags"] == 0

    def bare_forward(m):
        with torch.no_grad():
            m.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects,
                                    batch.skips, batch.num_data)

    n_on = state_of(model)["layers_on"]
    base_ref = build(base_mod, "fork-interleaved", 0)
    base_ref.load_state_dict(model.state_dict(), strict=True)

    # 5a (request 2): nothing left behind by get_loss or by a forward outside get_loss
    out = {"after get_loss (train, penalty on)": state_of(model)}
    for train in (True, False):
        model.train(train)
        with Spy() as spy:
            bare_forward(model)
        out[f"bare forward_batch_variant ({'train' if train else 'eval'} mode)"] = dict(state_of(model), recompute_calls=spy.calls)
    with Spy() as spy:
        s_again, _ = loss_and_grads(model, batch, 5, True)
    out["get_loss (train) recompute calls"] = spy.calls
    out["get_loss (train) loss"] = float(s_again.average_loss.detach())
    out["after that get_loss"] = state_of(model)
    ok = (all(clean(v) for v in out.values() if isinstance(v, dict))
          and all(v.get("recompute_calls", 0) == 0 for v in out.values() if isinstance(v, dict))
          and out["get_loss (train) recompute calls"] >= n_on and out["get_loss (train) loss"] == SM218_LOSS_ON)
    record("5a request 2: no records or active flags left after get_loss or a bare forward; bare forwards never recompute",
           out, ok)

    # 5b (request 2): copy.deepcopy isolation
    if args.mode == "script":
        # copy.deepcopy of a TorchScript model returns a RecursiveScriptModule without the Python methods (get_loss),
        # for main's class too, so the isolation test only applies in eager mode (where training copies are made).
        probe = copy.deepcopy(base_ref)
        record("5b request 2: copy.deepcopy isolation (TorchScript: not applicable)",
               {"deepcopy of main's class": type(probe).__name__, "main copy has get_loss": hasattr(probe, "get_loss")},
               not hasattr(probe, "get_loss"), finding=True)
        del probe
    try:
        if args.mode == "script":
            raise StopIteration
        twin = copy.deepcopy(model)
        dc = {"distinct record lists (eager identity)": all(b1._contractive_sq is not b2._contractive_sq
                                                            for (_, _, b1), (_, _, b2) in zip(blocks(model), blocks(twin)))}
        apply_contractive_penalty(twin, False)
        dc["original after the copy is switched off"] = state_of(model)
        dc["copy after switch-off"] = state_of(twin)
        apply_contractive_penalty(twin, True)
        model.train()
        twin.train()
        model._reset_contractive_parts()          # the original is "inside" a get_loss (active flags on)
        with Spy() as spy:
            bare_forward(twin)
        dc["copy: bare train forward while the original is active"] = dict(state_of(twin), recompute_calls=spy.calls)
        bare_forward(model)
        dc["original: its own forward while active"] = state_of(model)
        dc["copy after the original's forward"] = state_of(twin)
        model._collect_contractive_penalty(torch.device("cpu"))
        dc["original after collect"] = state_of(model)
        s_twin, g_twin = loss_and_grads(twin, batch, 5, True)
        s_orig, g_orig = loss_and_grads(model, batch, 5, True)
        apply_contractive_penalty(twin, False)
        s_twin_off, g_twin_off = loss_and_grads(twin, batch, 5, True)
        s_orig2, _ = loss_and_grads(model, batch, 5, True)
        dc["losses"] = {"copy on": float(s_twin.average_loss.detach()), "original on": float(s_orig.average_loss.detach()),
                        "copy off": float(s_twin_off.average_loss.detach()),
                        "original on after copy off": float(s_orig2.average_loss.detach())}
        bad = (compare_stats(s_twin, s_orig) + grad_mismatch(g_twin, g_orig)
               + compare_stats(s_twin_off, s_off) + grad_mismatch(g_twin_off, g_off))
        dc["mismatches"] = bad[:5]
        ok = (dc["original after the copy is switched off"]["scale"] == 0.1
              and dc["original after the copy is switched off"]["layers_on"] == n_on
              and dc["copy after switch-off"]["layers_on"] == 0
              and clean(dc["copy: bare train forward while the original is active"])
              and dc["copy: bare train forward while the original is active"]["recompute_calls"] == 0
              and dc["original: its own forward while active"]["sq_records"] >= n_on
              and clean(dc["copy after the original's forward"]) and clean(dc["original after collect"])
              and float(s_orig2.average_loss.detach()) == SM218_LOSS_ON and not bad)
        record("5b request 2: copy.deepcopy keeps flags, records and losses isolated (copy on/off vs original)", dc, ok)
        del twin
    except StopIteration:
        pass
    except Exception as error:  # report rather than abort
        record("5b request 2: copy.deepcopy isolation", f"{type(error).__name__}: {error}"[:300], False)

    # 5c (request 3): false / null / scale 0 after true switches the penalty off
    sym = {}
    ok = True
    for spec in (False, None, {"scale": 0.0}):
        apply_contractive_penalty(model, True)
        applied = apply_contractive_penalty(model, spec)
        st = state_of(model)
        with Spy() as spy:
            s_pr, g_pr = loss_and_grads(model, batch, 5, True)
            e_pr, ge_pr = loss_and_grads(model, batch, 6, False)
        s_b, g_b = loss_and_grads(base_ref, batch, 5, True)
        e_b, ge_b = loss_and_grads(base_ref, batch, 6, False)
        bad = compare_stats(s_pr, s_b) + grad_mismatch(g_pr, g_b) + compare_stats(e_pr, e_b) + grad_mismatch(ge_pr, ge_b)
        sym[repr(spec)] = dict(st, returned=applied, recompute_calls=spy.calls, mismatches_vs_main_train_and_eval=bad[:5],
                               after=state_of(model))
        ok &= st["scale"] == 0.0 and st["layers_on"] == 0 and spy.calls == 0 and not bad and clean(st) and clean(state_of(model))
    apply_contractive_penalty(model, True)
    narrowed = apply_contractive_penalty(model, {"streams": ["user_id"]})
    sym["true then {'streams': ['user_id']}"] = {"returned": narrowed, "layers_on": [(i, l) for i, l, b in blocks(model) if b.contractive_on]}
    ok &= all(i == 4 for i, _ in sym["true then {'streams': ['user_id']}"]["layers_on"]) and len(sym["true then {'streams': ['user_id']}"]["layers_on"]) == 4
    record("5c request 3: true then false / null / {scale: 0} is fully off (no recompute; stats + every gradient = main, train and eval)",
           sym, ok)

    # 5d (request 4): evaluation mode makes no recompute call and changes no statistic
    apply_contractive_penalty(model, True)
    with Spy() as spy:
        e_on = eval_stats(model, batch, torch)
        e_on_g, ge_on = loss_and_grads(model, batch, 6, False)
    e_main = eval_stats(base_ref, batch, torch)
    e_main_g, ge_main = loss_and_grads(base_ref, batch, 6, False)
    bad = [f for f in e_on if not torch.equal(e_on[f], e_main[f])] + compare_stats(e_on_g, e_main_g) + grad_mismatch(ge_on, ge_main)
    st = state_of(model)
    record("5d request 4: eval mode with the penalty on: no recompute, every statistic (and gradient) = main's class",
           {"recompute_calls": spy.calls, "fields_compared": len(e_on), "mismatches": bad[:5], "state_after": st},
           spy.calls == 0 and not bad and clean(st) and st["layers_on"] == n_on)

    # 5e: what is left behind if the forward raises inside get_loss (not one of the requests; a robustness probe)
    model.train()
    with Spy(fail=True):
        try:
            model.get_loss(batch)
            raised = None
        except Exception as error:
            raised = type(error).__name__
    after_raise = state_of(model)
    with Spy() as spy:
        bare_forward(model)
    after_bare = dict(state_of(model), recompute_calls=spy.calls)
    s_next, _ = loss_and_grads(model, batch, 5, True)
    record("5e probe: an exception inside get_loss's forward, then a bare train forward, then a normal get_loss",
           {"raised": raised, "state_after_exception": after_raise, "after_bare_train_forward": after_bare,
            "next_get_loss_loss": float(s_next.average_loss.detach()), "next_equals_SM218": float(s_next.average_loss.detach()) == SM218_LOSS_ON,
            "state_after_next_get_loss": state_of(model)}, finding=True)
    apply_contractive_penalty(model, False)
    del base_ref

    # ---------------- Check 4: indicative CPU timing ----------------
    timing = {}
    state = torch.load(SM99, map_location="cpu", weights_only=True) if SM99.exists() else None
    models = {"main fork": build(base_mod, "fork", 0), "PR fork (off)": build(pr_mod, "fork", 0),
              "main fork-interleaved": build(base_mod, "fork-interleaved", 0),
              "PR fork-interleaved (off)": build(pr_mod, "fork-interleaved", 0),
              "PR fork-interleaved (contractive on)": build(pr_mod, "fork-interleaved", 0)}
    for m in models.values():
        if state is not None:
            m.load_state_dict(state, strict=True)
        m.train()
    apply_contractive_penalty(models["PR fork-interleaved (contractive on)"], True)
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
        values = sorted(values[2:])
        timing[key] = {"median_s": values[len(values) // 2], "min_s": values[0]}
    timing["PR fork off / main fork"] = timing["PR fork (off)"]["median_s"] / timing["main fork"]["median_s"]
    timing["PR fork-interleaved off / main"] = timing["PR fork-interleaved (off)"]["median_s"] / timing["main fork-interleaved"]["median_s"]
    timing["contractive on / off"] = timing["PR fork-interleaved (contractive on)"]["median_s"] / timing["PR fork-interleaved (off)"]["median_s"]
    timing["fork-interleaved / fork (main)"] = timing["main fork-interleaved"]["median_s"] / timing["main fork"]["median_s"]
    record(f"4 indicative CPU forward+backward timing (3 batches, {args.threads} threads, {args.repeats - 2} timed repeats)", timing)

    results["fails"] = fails
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["eager", "script", "tree"])
    parser.add_argument("--base", default="3ab2cb5f")
    parser.add_argument("--old-pr", default="d19844ed")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tree", type=Path, default=RUN_TREE)
    parser.add_argument("--batches", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--output", type=Path, default=HERE.parent)
    args = parser.parse_args()
    if args.mode == "tree":
        run_tree(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode:
        results = run_mode(args)
        (args.output / f"check-{args.mode}.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
        sys.exit(1 if results["fails"] else 0)
    codes = {}
    for mode in ("eager", "script"):
        command = [sys.executable, str(HERE), "--mode", mode, "--base", args.base, "--old-pr", args.old_pr, "--repeats", str(args.repeats),
                   "--threads", str(args.threads), "--tree", str(args.tree), "--output", str(args.output)]
        codes[mode] = subprocess.run(command, cwd=ROOT).returncode
    print("SM218b checks:", "PASS" if not any(codes.values()) else f"FAIL {codes}")
    sys.exit(1 if any(codes.values()) else 0)


if __name__ == "__main__":
    main()

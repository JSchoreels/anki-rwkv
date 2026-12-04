"""SM195: continued training of a Small model (w64, 13 layer steps) with or without the top-down writers (SM189's).

scripts/sm189_train.py (SM189, Logic's EXP-010 recipe, idea suggested by Logic, Anki RWKV Discord; ported from
Logiquo/anki-rwkv@e3ea08ff7afd0cabafe8e0a4bd0d563a9b31e9a0) generalised in three ways, everything else verbatim
(artifacts/small-model/sm195/design.md on branch sm195):

  --arch     the architecture (default w64 = Small; w64-c1-d2p1u1 = SM189's six-layer Tiny)
  --loss     instant = SM189's objective (the instant head's 4-class cross-entropy on query rows; Instant-Only models);
             both    = the stock two-head training loss VariantSrsRWKV.get_loss (curve + raw curve + instant + the curve
                       head's regularisers, hard labels, no teacher), with the Picard write-back routed through the
                       model's _interleaved_streams (the scorer hook's route) when the writers are on
  --source   the writers' h_sup layer step (default user_id:2 on w64: the step before the last, as Logic's
             "n_steps - 2" on six-layer Tiny = user_id:0)

With --arch w64-c1-d2p1u1 --loss instant --source user_id:0 this script trains exactly as scripts/sm189_train.py (the
CPU proof K1 compares both bit for bit). The "head" optimizer group (trained in phase A with the trunk frozen) is the
instant head for --loss instant (SM189) and every parameter outside the streams and the input encoder for --loss both
(the instant head and the curve head).

  python scripts/sm195_train.py --arm ctl|wb --base <master.pth> --out <folder> [--loss both] [--smoke N]

SM201 (grade order in training, artifacts/small-model/sm201/design.md on branch sm201): --grade-order JSON
{"weight": W, "density": D, "horizons_days": [...], "margin": M, "seed": S} adds SM33's what-if grade probe rows
(scripts/sm201_probes.py, before a seeded share D of each user's committed rows; skip, no label) and SM33's hinge
W x mean relu(logit R_g(t) - logit R_{g+1}(t) + M) over adjacent probe pairs and the horizons
(expertium.model.variant_model.grade_order_penalty) to the stock two-head loss (--loss both only). Absent (default) =
nothing of it runs: the trainer is SM195's bit for bit.
"""
import argparse
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import types

os.environ.setdefault("RWKV_NO_JIT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

INSTANT_HEAD_PREFIXES = ("prehead_norm.", "head_p.", "p_linear.")
TRUNK_PREFIXES = ("rwkv_modules.", "features2card.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_user(job):
    """Worker (SM189's, verbatim): (user, prepared batch on CPU, raw reviews) with the scorer's e2s-query / neighbour
    inputs, truncated to the user's first max_reviews reviews (None for users with fewer than 8 reviews)."""
    user, max_reviews, seed = job[:3]
    grade_order = job[3] if len(job) > 3 else None   # SM201 (None = SM195's worker bit for bit)
    torch.set_num_threads(1)
    from scripts import compress_common as cc
    from scripts import sm31_inputs, sm71_leak
    from rwkv.prepare_batch import prepare
    data = cc.data_path()
    frame = sm31_inputs.load_frame(data, user, "e2s-query")
    frame, _ = sm71_leak.neutralise(frame, "neighbour", data, user)
    frame = sm31_inputs.apply_frame(frame, "e2s-query")
    if max_reviews > 0 and len(frame) > max_reviews:
        frame = frame.iloc[:max_reviews].copy()
    if len(frame) < 8:
        return user, None, len(frame)
    if not grade_order:
        with sm31_inputs.query_patch("e2s-query"):
            samples = cc.make_samples(frame, user, len(frame))
        return user, prepare(samples, seed=seed + user), len(frame)
    from scripts import sm201_probes
    from scripts.gpu_r01_samples import fix_leading_shift
    with sm31_inputs.query_patch("e2s-query"), sm201_probes.probes(grade_order, user):
        samples = cc.make_samples(frame, user, len(frame))
    batch = prepare(samples, seed=seed + user)
    fix_leading_shift(batch)
    return user, batch, len(frame)


def prefetch(pool, items, depth):
    queue, it = deque(), iter(items)
    for _ in range(depth):
        try:
            queue.append(pool.submit(load_user, next(it)))
        except StopIteration:
            break
    while queue:
        result = queue.popleft().result()
        try:
            queue.append(pool.submit(load_user, next(it)))
        except StopIteration:
            pass
        yield result


def is_head(name, loss):
    if loss == "instant":
        return name.startswith(INSTANT_HEAD_PREFIXES)
    return not name.startswith(TRUNK_PREFIXES)


def build(base, arm, device, arch):
    from expertium import variants
    from expertium.model.sm189_writeback import Writers
    sd = torch.load(base, map_location="cpu", weights_only=True)
    master = variants.build(arch)
    if master.card_features_dim != sd["features2card.0.weight"].shape[1]:
        raise SystemExit(f"input width {sd['features2card.0.weight'].shape[1]} != model {master.card_features_dim} "
                         "(set SM179_INPUTS=session for a session model)")
    master.load_state_dict(sd, strict=True)
    master = master.to(device)
    model = variants.build(arch).to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    writers = Writers().to(device) if arm == "wb" else None
    return master, model, writers


def logits_of(model, writers, batch, picard, unroll, zero_gate=False, source=None):
    """SM189's instant path: (instant logits [B, T, 4], Picard stats)."""
    from expertium.model.sm189_writeback import H_SOURCE_DEFAULT, Picard, instant_logits
    start = batch.start.to(model.features2card[0].weight.dtype)
    if model.zero_features_on:
        start = start.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long, device=start.device), 0.0)
    x0 = model.features2card(start)
    if writers is None:
        x = model._interleaved_streams(x0, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects,
                                       batch.skips)
        stats = {}
    else:
        pc = Picard(model, writers, k=picard, unroll=unroll, zero_gate=zero_gate, source=source or H_SOURCE_DEFAULT)
        x = pc.streams(x0, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects, batch.skips)
        stats = pc.stats
    return instant_logits(model, x.view(batch.num_data, -1, model.d_model)), stats


class Routed:
    """The stock get_loss / forward_batch_variant with the Picard write-back routed through _interleaved_streams (the
    scorer hook's route, expertium/model/sm189_writeback.install_scorer). Writers None = the stock model untouched."""

    def __init__(self, model, writers, picard, source, zero_gate=False):
        self.model, self.stats, self.pc = model, {}, None
        if writers is None:
            return
        from expertium.model.sm189_writeback import Picard
        self.pc = Picard(model, writers, k=picard, unroll=1, source=source, zero_gate=zero_gate)
        routed = self

        def _streams(this, x, g, lens, sel, skips):
            out = routed.pc.streams(x, g, lens, sel, skips)
            routed.stats = dict(routed.pc.stats)
            return out
        model._interleaved_streams = types.MethodType(_streams, model)

    def set_unroll(self, unroll):
        if self.pc is not None:
            self.pc.unroll = unroll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("ctl", "wb"))
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="w64")
    ap.add_argument("--loss", default="instant", choices=("instant", "both"))
    ap.add_argument("--source", default="user_id:2")
    ap.add_argument("--phase-a-users", type=int, default=500)
    ap.add_argument("--phase-b-users", type=int, default=5000)
    ap.add_argument("--max-reviews", type=int, default=163840)
    ap.add_argument("--accum-users", type=int, default=2)
    ap.add_argument("--lr-new", type=float, default=1.5e-3)
    ap.add_argument("--lr-head", type=float, default=2.5e-4)
    ap.add_argument("--lr-trunk", type=float, default=1.4e-4)
    ap.add_argument("--picard", type=int, default=3)
    ap.add_argument("--unroll", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--memory-fraction", type=float, default=0.8)
    ap.add_argument("--smoke", type=int, default=0, help="train only this many users per phase (smoke; scratch out)")
    ap.add_argument("--users", default="", help="smoke only: comma-separated users (phase A and B)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--grade-order", default="", help="SM201: JSON {weight, density, horizons_days, margin, seed}")
    args = ap.parse_args()
    grade_order = json.loads(args.grade_order) if args.grade_order else None
    if grade_order is not None and (args.loss != "both" or args.arm != "ctl"):
        raise SystemExit("--grade-order: the two-head loss (--loss both) without writers (--arm ctl) only")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        from rwkv.model import nvrtc   # the WKV operators of expertium.model.rwkv_ops.RWKV7_WKV (NVRTC backend)
        nvrtc.register()
        nvrtc.set_max_timesteps(1 << 22)   # whole-history batches: a user stream holds every row (checked on the GPU smoke)
    torch.manual_seed(args.seed)
    provenance = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "rwkv", "scripts",
                                                         "expertium"], cwd=ROOT, text=True).strip()),
                  "base": str(args.base), "base_sha256": sha256(args.base),
                  "sm179_inputs": os.environ.get("SM179_INPUTS", ""), "argv": sys.argv[1:]}
    master, model, writers = build(args.base, args.arm, device, args.arch)
    if writers is not None:
        from expertium.model.sm189_writeback import parse_source
        parse_source(model, args.source)   # fail early on a source that is not a layer step
    routed = Routed(model, writers, args.picard, args.source) if args.loss == "both" else None
    if grade_order is not None:   # SM201: SM33's hinge on the compute copy's loss (variant_model.grade_order_penalty)
        model.grade_order_weight = float(grade_order["weight"])
        model.grade_order_horizons = [float(day) * 86400.0 for day in grade_order["horizons_days"]]
        model.grade_order_margin = float(grade_order.get("margin", 0.0))
        grade_order = {"weight": model.grade_order_weight, "density": float(grade_order["density"]),
                       "horizons_days": [float(d) for d in grade_order["horizons_days"]],
                       "margin": model.grade_order_margin, "seed": int(grade_order.get("seed", 201))}
        from expertium.model.variant_model import GRADE_ORDER_LAST
        go_sum, go_n = 0.0, 0
    tiers = json.loads((ROOT / "artifacts" / "accuracy" / "tiers.json").read_text())
    pool_users = list(tiers["tiers"]["gate"]["train_users"])
    rng = random.Random(args.seed)
    rng.shuffle(pool_users)
    phase_a = pool_users[:args.phase_a_users]
    phase_b = list(pool_users[:args.phase_b_users])
    rng.shuffle(phase_b)
    if args.users:
        phase_a = phase_b = [int(u) for u in args.users.split(",")]
    if args.smoke:
        phase_a, phase_b = phase_a[:args.smoke], phase_b[:args.smoke]
    head, trunk = [], []
    for name, p in master.named_parameters():
        (head if is_head(name, args.loss) else trunk).append(p)
    groups = [{"name": "new", "params": list(writers.parameters()) if writers is not None else [], "lr": args.lr_new,
               "weight_decay": 1e-4},
              {"name": "head", "params": head, "lr": args.lr_head, "weight_decay": 1e-4},
              {"name": "trunk", "params": trunk, "lr": 0.0, "weight_decay": 1e-4}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.99), eps=1e-8)
    steps_a = max(1, math.ceil(len(phase_a) / args.accum_users))
    steps_b = max(1, math.ceil(len(phase_b) / args.accum_users))

    def schedule(in_b, step):
        if not in_b:
            warm = min(1.0, (step + 1) / max(1, int(0.1 * steps_a)))
            cos = 0.5 + 0.5 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps_a)))
            return args.lr_new * warm * cos, args.lr_head * warm * cos, 0.0
        warm = min(1.0, (step + 1) / max(1, min(50, int(0.08 * steps_b))))
        cos = 0.5 * (1.0 + math.cos(math.pi * min(step / max(1, steps_b), 1.0)))
        return args.lr_new * 0.5 * cos, args.lr_head * 0.75 * cos, args.lr_trunk * warm * cos

    def set_trunk(on):
        for p in trunk:
            p.requires_grad_(on)
        for name, p in model.named_parameters():
            p.requires_grad_(True if is_head(name, args.loss) else on)

    def step_opt(in_b, step):
        lr_n, lr_h, lr_t = schedule(in_b, step)
        for g in opt.param_groups:
            g["lr"] = {"new": lr_n, "head": lr_h, "trunk": lr_t}[g["name"]]
        ps = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        if ps:
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.copy_downcast_(master, dtype=torch.bfloat16)

    t0 = time.perf_counter()
    reviews = users_done = steps = 0
    log_ce, log_curve, log_n, peak = 0.0, 0.0, 0, 0
    ctx = mp.get_context("spawn")
    from expertium.model.sm189_writeback import instant_losses
    for phase, users, in_b in (("A", phase_a, False), ("B", phase_b, True)):
        set_trunk(in_b)
        unroll = args.unroll if in_b else 1
        if routed is not None:
            routed.set_unroll(unroll)
        model.train()
        if writers is not None:
            writers.train()
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        acc = step_in = 0
        jobs = [(u, args.max_reviews, args.seed + (10000 if in_b else 0)) for u in users]
        if grade_order is not None:
            jobs = [job + (grade_order,) for job in jobs]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for user, batch, n_raw in prefetch(pool, jobs, args.workers):
                if batch is None:
                    continue
                batch = batch.to(device)
                if args.loss == "instant":
                    logits, stats = logits_of(model, writers, batch, args.picard, unroll, source=args.source)
                    ce, _, n_imm = instant_losses(logits, batch.labels)
                    loss, curve = ce, None
                    del logits
                else:
                    # the input encoder's dtype, as logits_of (the trainer's BF16 compute copy)
                    batch = dataclasses.replace(batch, start=batch.start.to(model.features2card[0].weight.dtype))
                    st = model.get_loss(batch)
                    stats = routed.stats
                    if st is None:   # the stock NaN guard (sync_free_loss off): the user adds no gradient
                        loss, ce, curve, n_imm = None, None, None, 0
                    else:
                        loss, ce, curve, n_imm = st.average_loss, st.imm_avg, st.ahead_avg, st.imm_n
                    del st
                del batch
                if n_imm > 0 and loss.requires_grad:
                    (loss / args.accum_users).backward()
                    for pm, pc in zip(master.parameters(), model.parameters()):   # Logic's copy_grads_to_master
                        if pm.requires_grad and pc.grad is not None:
                            g = pc.grad.float()
                            pm.grad = g if pm.grad is None else pm.grad.add_(g)
                            pc.grad = None
                    log_ce += float(ce.detach())
                    if grade_order is not None and GRADE_ORDER_LAST[0] is not None:
                        go_sum += float(GRADE_ORDER_LAST[0])
                        go_n += 1
                    log_curve += float(curve.detach()) if curve is not None else 0.0
                    log_n += 1
                reviews += n_raw
                users_done += 1
                acc += 1
                if device.type == "cuda":
                    peak = max(peak, torch.cuda.max_memory_allocated())
                    if n_raw > 40000:
                        torch.cuda.empty_cache()
                if acc >= args.accum_users:
                    step_opt(in_b, step_in)
                    steps += 1
                    step_in += 1
                    acc = 0
                if users_done % args.log_every == 0 or users_done == len(phase_a) + len(phase_b):
                    dt = time.perf_counter() - t0
                    line = {"phase": phase, "users": users_done, "steps": steps,
                            "reviews_per_second": round(reviews / dt), "ce": round(log_ce / max(log_n, 1), 5)}
                    if args.loss == "both":
                        line["curve"] = round(log_curve / max(log_n, 1), 5)
                    if grade_order is not None:
                        line["grade_order_penalty"] = round(go_sum / max(go_n, 1), 6)
                        go_sum, go_n = 0.0, 0
                    print(json.dumps({**line, "peak_allocated_mib": round(peak / 2**20), "lr": schedule(in_b, step_in),
                                      **{k: round(v, 5) for k, v in stats.items() if k.startswith("a_mean")}}),
                          flush=True)
                    log_ce, log_curve, log_n = 0.0, 0.0, 0
        if acc > 0:
            step_opt(in_b, step_in)
            steps += 1
    seconds = time.perf_counter() - t0
    torch.save({k: v.detach().cpu() for k, v in master.state_dict().items()}, out / "master.pth")
    if writers is not None:
        torch.save({k: v.detach().cpu() for k, v in writers.state_dict().items()}, out / "writers.pth")
    result = {"status": "complete" if not args.smoke and not args.users else "smoke", "arm": args.arm,
              "arch": args.arch, "loss": args.loss, "source": args.source,
              "users": users_done, "steps": steps, "reviews": reviews, "training_seconds": round(seconds, 1),
              "reviews_per_second": round(reviews / max(seconds, 1e-9)), "peak_allocated_mib": round(peak / 2**20),
              "phase_a_users": len(phase_a), "phase_b_users": len(phase_b), "args": vars(args), **provenance,
              "trunk_parameters": sum(p.numel() for p in master.parameters()),
              "writer_parameters": sum(p.numel() for p in writers.parameters()) if writers is not None else 0,
              "master_sha256": sha256(out / "master.pth"),
              "ported_from": "Logiquo/anki-rwkv@e3ea08ff7afd0cabafe8e0a4bd0d563a9b31e9a0",
              **({"grade_order": grade_order} if grade_order is not None else {})}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("status", "users", "steps", "reviews", "training_seconds",
                                             "reviews_per_second", "peak_allocated_mib")}), flush=True)


if __name__ == "__main__":
    main()

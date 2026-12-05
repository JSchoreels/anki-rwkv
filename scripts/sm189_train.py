"""SM189: continued training of a six-layer Tiny Instant-Only model with or without the top-down writers.

The recipe is Logic's EXP-010 recipe (Logiquo/anki-rwkv@e3ea08ff7afd0cabafe8e0a4bd0d563a9b31e9a0,
scripts/exp009_self_replace_lab.py main(), arm1_v2_card_and_note / arm0_ctl), ported after review; differences are
listed in artifacts/small-model/sm189/design.md (branch sm189): our scorer's inputs for the training batches
(scripts/sm31_inputs e2s-query, deleted cards "neighbour", the 8k run's dataset), a GPU memory cap, CUDA kernels.

  python scripts/sm189_train.py --arm ctl|wb --base <master.pth> --out <folder> [--smoke N]

Recipe: users = tiers.json gate train users (5,000), random.Random(seed) shuffle; phase A = the first 500 (trunk frozen:
writers lr 1.5e-3, instant head lr 2.5e-4, warm-up 10% then half-cosine to 0.5); phase B = the first 5,000 reshuffled
(trunk lr 1.4e-4 with a min(50, 8%) step warm-up, writers 0.5 x 1.5e-3, head 0.75 x 2.5e-4, all cosine to 0); one
AdamW step (betas 0.9 / 0.99, eps 1e-8, weight decay 1e-4, gradient clip 1.0 over all parameters) per 2 users; each
user's first max_reviews reviews from a zero state as one batch; BF16 compute copy of an FP32 master (writers FP32);
loss = the instant head's 4-class cross-entropy on query rows; Picard K = 3, unrolled gradient over the last two passes
in phase B (one in phase A); batch seed = seed + user (+ 10,000 in phase B). Writes `master.pth` (trunk, loadable by the
scorer as expertium:w64-c1-d2p1u1), `writers.pth` (wb), `result.json`, `train.log` lines on stdout.

SM202 (opt-in, `--lora-rank R`, R > 4): the card:0 and note:0 a / d / g adapters get R - 4 new ranks
(expertium/model/sm202_lora.py, split layout: the stock rank-4 term unchanged plus a new term whose output side starts
at zero, so step 0 is the base model bit for bit; the CPU random state is restored after the new modules are built).
The new parameters train in the "new" group (`--lora-lr-group new`, default: lr_new, also in phase A, as the writers)
or with the trunk (`trunk`). master.pth is saved in the merged layout (standard keys at rank R), loadable by the scorer
as expertium:w64-c1-d2p1u1-r{R}cn. Without the flag (default 0) nothing of this runs: the stock recipe bit for bit.
"""
import argparse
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

os.environ.setdefault("RWKV_NO_JIT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

ARCH = "w64-c1-d2p1u1"
HEAD_PREFIXES = ("prehead_norm.", "head_p.", "p_linear.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_user(job):
    """Worker: (user, prepared batch on CPU, raw reviews) with the scorer's e2s-query / neighbour inputs, truncated to
    the user's first max_reviews reviews (None for users with fewer than 8 reviews, as Logic's loader)."""
    user, max_reviews, seed = job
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
    with sm31_inputs.query_patch("e2s-query"):
        samples = cc.make_samples(frame, user, len(frame))
    return user, prepare(samples, seed=seed + user), len(frame)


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


def build(base, arm, device, lora_rank=0, seed=2025):
    from expertium import variants
    from expertium.model.sm189_writeback import Writers
    sd = torch.load(base, map_location="cpu", weights_only=True)
    master = variants.build(ARCH)
    if master.card_features_dim != sd["features2card.0.weight"].shape[1]:
        raise SystemExit(f"input width {sd['features2card.0.weight'].shape[1]} != model {master.card_features_dim} "
                         "(set SM179_INPUTS=session for a session model)")
    if lora_rank:   # SM202: split adapters; the CPU random state ends as in the stock path (two builds, nothing else)
        from expertium.model import sm202_lora
        model = variants.build(ARCH)
        rng_state = torch.get_rng_state()
        sm202_lora.install_split(master, lora_rank)
        sm202_lora.install_split(model, lora_rank)
        torch.set_rng_state(rng_state)
        sd = sm202_lora.expand_base(sd, lora_rank, seed)
    master.load_state_dict(sd, strict=True)
    master = master.to(device)
    model = (model if lora_rank else variants.build(ARCH)).to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    writers = Writers().to(device) if arm == "wb" else None
    return master, model, writers


def logits_of(model, writers, batch, picard, unroll, zero_gate=False):
    from expertium.model.sm189_writeback import Picard, instant_logits
    start = batch.start.to(model.features2card[0].weight.dtype)
    if model.zero_features_on:
        start = start.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long, device=start.device), 0.0)
    x0 = model.features2card(start)
    if writers is None:
        x = model._interleaved_streams(x0, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects,
                                       batch.skips)
        stats = {}
    else:
        pc = Picard(model, writers, k=picard, unroll=unroll, zero_gate=zero_gate)
        x = pc.streams(x0, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects, batch.skips)
        stats = pc.stats
    return instant_logits(model, x.view(batch.num_data, -1, model.d_model)), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("ctl", "wb"))
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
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
    ap.add_argument("--lora-rank", type=int, default=0, help="SM202: card:0 / note:0 a/d/g adapter rank (0 = stock 4)")
    ap.add_argument("--lora-lr-group", default="new", choices=("new", "trunk"), help="SM202: group of the new ranks")
    args = ap.parse_args()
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
    master, model, writers = build(args.base, args.arm, device, args.lora_rank, args.seed)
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
    head, trunk, new_lora = [], [], []
    new_lora_names = set()
    if args.lora_rank:
        from expertium.model import sm202_lora
    if args.lora_rank and args.lora_lr_group == "new":
        new_lora_names = {n for n, _ in master.named_parameters() if sm202_lora.is_new(n)}
    for name, p in master.named_parameters():
        (head if name.startswith(HEAD_PREFIXES) else new_lora if name in new_lora_names else trunk).append(p)
    groups = [{"name": "new", "params": (list(writers.parameters()) if writers is not None else []) + new_lora,
               "lr": args.lr_new, "weight_decay": 1e-4},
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
            p.requires_grad_(True if name.startswith(HEAD_PREFIXES) or name in new_lora_names else on)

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
    log_ce, log_n, peak = 0.0, 0, 0
    ctx = mp.get_context("spawn")
    for phase, users, in_b in (("A", phase_a, False), ("B", phase_b, True)):
        set_trunk(in_b)
        unroll = args.unroll if in_b else 1
        model.train()
        if writers is not None:
            writers.train()
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        acc = step_in = 0
        jobs = [(u, args.max_reviews, args.seed + (10000 if in_b else 0)) for u in users]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for user, batch, n_raw in prefetch(pool, jobs, args.workers):
                if batch is None:
                    continue
                batch = batch.to(device)
                logits, stats = logits_of(model, writers, batch, args.picard, unroll)
                from expertium.model.sm189_writeback import instant_losses
                ce, _, n_imm = instant_losses(logits, batch.labels)
                del logits, batch
                if n_imm > 0 and ce.requires_grad:
                    (ce / args.accum_users).backward()
                    for pm, pc in zip(master.parameters(), model.parameters()):   # Logic's copy_grads_to_master
                        if pm.requires_grad and pc.grad is not None:
                            g = pc.grad.float()
                            pm.grad = g if pm.grad is None else pm.grad.add_(g)
                            pc.grad = None
                    log_ce += float(ce.detach())
                    log_n += 1
                reviews += n_raw
                users_done += 1
                acc += 1
                if device.type == "cuda":
                    peak = max(peak, torch.cuda.max_memory_allocated())
                    if n_raw > 80000:
                        torch.cuda.empty_cache()
                if acc >= args.accum_users:
                    step_opt(in_b, step_in)
                    steps += 1
                    step_in += 1
                    acc = 0
                if users_done % args.log_every == 0 or users_done == len(phase_a) + len(phase_b):
                    dt = time.perf_counter() - t0
                    print(json.dumps({"phase": phase, "users": users_done, "steps": steps,
                                      "reviews_per_second": round(reviews / dt), "ce": round(log_ce / max(log_n, 1), 5),
                                      "peak_allocated_mib": round(peak / 2**20), "lr": schedule(in_b, step_in),
                                      **{k: round(v, 5) for k, v in stats.items() if k.startswith("a_mean")},
                                      **({"lora_norms": sm202_lora.extra_norms(master)} if args.lora_rank else {})}),
                          flush=True)
                    log_ce, log_n = 0.0, 0
        if acc > 0:
            step_opt(in_b, step_in)
            steps += 1
    seconds = time.perf_counter() - t0
    saved = {k: v.detach().cpu() for k, v in master.state_dict().items()}
    if args.lora_rank:   # SM202: the merged layout (standard keys at the larger rank), scorer arch <ARCH>-r{R}cn
        provenance["lora"] = {"rank": args.lora_rank, "lr_group": args.lora_lr_group,
                              "scorer_arch": f"{ARCH}-r{args.lora_rank}cn", "norms": sm202_lora.extra_norms(saved),
                              "new_parameters": sum(saved[k].numel() for k in saved if sm202_lora.is_new(k))}
        saved = sm202_lora.merged_state_dict(saved)
    torch.save(saved, out / "master.pth")
    if writers is not None:
        torch.save({k: v.detach().cpu() for k, v in writers.state_dict().items()}, out / "writers.pth")
    result = {"status": "complete" if not args.smoke and not args.users else "smoke", "arm": args.arm,
              "users": users_done, "steps": steps, "reviews": reviews, "training_seconds": round(seconds, 1),
              "reviews_per_second": round(reviews / max(seconds, 1e-9)), "peak_allocated_mib": round(peak / 2**20),
              "phase_a_users": len(phase_a), "phase_b_users": len(phase_b), "args": vars(args), **provenance,
              "trunk_parameters": sum(p.numel() for p in master.parameters()),
              "writer_parameters": sum(p.numel() for p in writers.parameters()) if writers is not None else 0,
              "master_sha256": sha256(out / "master.pth"),
              "ported_from": "Logiquo/anki-rwkv@e3ea08ff7afd0cabafe8e0a4bd0d563a9b31e9a0"}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("status", "users", "steps", "reviews", "training_seconds",
                                             "reviews_per_second", "peak_allocated_mib")}), flush=True)


if __name__ == "__main__":
    main()

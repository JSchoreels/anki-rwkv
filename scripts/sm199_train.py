"""SM199: from-scratch training of a Tiny Instant-Only model with or without the shared-bottleneck write-back.

Option B of artifacts/small-model/sm199/design.md (branch sm199): the matched from-scratch screen. Idea, arms and recipe
suggested by Logic (Anki RWKV Discord); recipe ported by hand (nothing copied, imported or run) from
Logiquo/anki-rwkv@08fc4c59c9d9f5f77ebe38ee16da482904cf547c, scripts/exp011_five_layer_lab.py (--init-mode scratch:
build_5l_arm, _build_scratch_optimizers, _wsd_mult, the scratch training loop; EXP-013A / EXP-013D: accum_users 1).
The writer and its Picard passes are expertium/model/sm189_writeback.py (SharedBottleneckWriters, PicardShared).

  python scripts/sm199_train.py --arch w64-c1-d1p1u1 --writer shared24 --seed 2025 --out <folder> [--smoke N]

Recipe (every arm identical but --arch / --writer):
  * init: torch.manual_seed(seed); the FP32 master = variants.build(arch) (random init, session-input width when
    SM179_INPUTS=session), then the writer (if any), then the BF16 compute copy (copy_downcast_ of the master);
  * users: tiers.json gate train users (5,000), random.Random(seed) shuffle, the first --users; one pass; each user's
    first --max-reviews reviews as one whole-history batch from a zero state, the scorer's inputs (e2s-query, deleted
    cards neighbour; scripts/sm195_train.load_user, SM189's loader); batch seed = seed + user;
  * loss: the instant head's 4-class cross-entropy on query rows with a label (hard labels, SM189's instant_losses);
  * optimizer (Logic's scratch optimizer): Muon (lr 2.5e-3, momentum 0.95, weight decay 0.01, adjust_lr_fn
    "original") for every 2-D ".weight" with min(shape) >= 2 whose name has neither "scale" nor "W_g"; AdamW (lr 7e-4,
    betas 0.9 / 0.99, eps 1e-8) for the rest: weight decay 0.01 for other tensors with >= 2 dims, 0 otherwise (names with
    "scale" / "W_g" always without decay); trunk and writer alike;
  * one optimizer step per --accum-users users (1); gradient clip 1.0 over all parameters; schedule = linear warm-up 20
    steps, constant to 70% of the steps, then one_minus_sin to 0 (steps = users / accum);
  * write-back: Picard K = 3, gradient through the last 2 passes, h_sup after user:0, writes into card:0, deck:0, note:0.
Writes master.pth (loadable by the scorer as expertium:<arch>), writers.pth (writer arms), result.json; log lines on
stdout. No snapshots: an interrupted training restarts from scratch.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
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

from scripts.sm195_train import load_user, prefetch  # noqa: E402  (SM189's loader, verbatim)

PORTED_FROM = "Logiquo/anki-rwkv@08fc4c59c9d9f5f77ebe38ee16da482904cf547c (scripts/exp011_five_layer_lab.py)"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(arch, writer, streams, seed, device):
    from expertium import variants
    from expertium.model.sm189_writeback import SharedBottleneckWriters
    torch.manual_seed(seed)
    master = variants.build(arch).float()
    writers = None
    if writer == "shared24":
        writers = SharedBottleneckWriters(streams, bottleneck=24)
    master = master.to(device)
    writers = writers.to(device) if writers is not None else None
    model = variants.build(arch).to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    return master, model, writers


def optimizer_groups(master, writers):
    """Logic's _build_scratch_optimizers rule: (muon, adamw with decay, adamw without decay) as [(name, param)]."""
    muon, decay, nodecay = [], [], []
    for prefix, mod in (("trunk.", master), ("writer.", writers)):
        if mod is None:
            continue
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            is_scale = ("scale" in name) or ("W_g" in name)
            if p.dim() == 2 and name.endswith(".weight") and not is_scale and min(p.shape) >= 2:
                muon.append((prefix + name, p))
            elif p.dim() >= 2 and not is_scale:
                decay.append((prefix + name, p))
            else:
                nodecay.append((prefix + name, p))
    return muon, decay, nodecay


def wsd_mult(step, total, warmup, decay_start):
    """Linear warm-up -> constant -> one_minus_sin to 0 (Logic's _wsd_mult)."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = step / max(1, total)
    if prog <= decay_start:
        return 1.0
    u = min(1.0, (prog - decay_start) / max(1e-6, 1.0 - decay_start))
    return max(0.0, 1.0 - math.sin(0.5 * math.pi * u))


def instant_logits_of(model, writers, batch, picard, unroll, source, zero_gate=False):
    """(instant logits [B, T, 4], Picard stats): writers None = the stock interleaved streams."""
    from expertium.model.sm189_writeback import PicardShared, instant_logits
    start = batch.start.to(model.features2card[0].weight.dtype)
    if model.zero_features_on:
        start = start.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long, device=start.device), 0.0)
    x0 = model.features2card(start)
    if writers is None:
        x = model._interleaved_streams(x0, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects,
                                       batch.skips)
        stats = {}
    else:
        pc = PicardShared(model, writers, k=picard, unroll=unroll, source=source, zero_gate=zero_gate)
        x = pc.streams(x0, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects, batch.skips)
        stats = pc.stats
    return instant_logits(model, x.view(batch.num_data, -1, model.d_model)), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--writer", default="none", choices=("none", "shared24"))
    ap.add_argument("--streams", default="card,deck,note")
    ap.add_argument("--source", default="user_id:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--users", type=int, default=5000)
    ap.add_argument("--max-reviews", type=int, default=81920)
    ap.add_argument("--accum-users", type=int, default=1)
    ap.add_argument("--muon-lr", type=float, default=2.5e-3)
    ap.add_argument("--adamw-lr", type=float, default=7e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--decay-start", type=float, default=0.70)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--picard", type=int, default=3)
    ap.add_argument("--unroll", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--memory-fraction", type=float, default=0.8)
    ap.add_argument("--smoke", type=int, default=0, help="train only this many users (smoke; scratch out)")
    ap.add_argument("--user-list", default="", help="smoke only: comma-separated users")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--plan", default="", help="SM246: SM196's plan.json; trains on its slots, cut at the slot's review count")
    ap.add_argument("--donors", action="store_true", help="SM246: replace every slot by its donor (needs --plan)")
    ap.add_argument("--passes", type=int, default=1, help="SM246: passes over the users, reshuffled each time; resumable per pass")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        from rwkv.model import nvrtc   # the WKV operators of expertium.model.rwkv_ops.RWKV7_WKV (NVRTC backend)
        nvrtc.register()
        nvrtc.set_max_timesteps(1 << 22)
    streams = tuple(s for s in args.streams.split(",") if s)
    provenance = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "rwkv", "scripts",
                                                         "expertium"], cwd=ROOT, text=True).strip()),
                  "sm179_inputs": os.environ.get("SM179_INPUTS", ""), "argv": sys.argv[1:]}
    master, model, writers = build(args.arch, args.writer, streams, args.seed, device)
    if writers is not None:
        from expertium.model.sm189_writeback import PicardShared
        PicardShared(model, writers, source=args.source)   # fail early on a source / stream order problem
    tiers = json.loads((ROOT / "artifacts" / "accuracy" / "tiers.json").read_text())
    users = list(tiers["tiers"]["gate"]["train_users"])
    rng = random.Random(args.seed)
    rng.shuffle(users)
    users = users[:args.users]
    if args.user_list:
        users = [int(u) for u in args.user_list.split(",")]
    plan = None
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        provenance["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        users = sorted(int(u) for u in plan["slots"])
        random.Random(args.seed).shuffle(users)
    assert plan is not None or not args.donors
    if args.smoke:
        users = users[:args.smoke]
    muon, decay, nodecay = optimizer_groups(master, writers)
    opt_muon = torch.optim.Muon([p for _, p in muon], lr=args.muon_lr, momentum=0.95, weight_decay=0.01,
                                adjust_lr_fn="original")
    adamw_groups = [g for g in ({"params": [p for _, p in decay], "lr": args.adamw_lr, "weight_decay": 0.01},
                                {"params": [p for _, p in nodecay], "lr": args.adamw_lr, "weight_decay": 0.0})
                    if g["params"]]
    opt_adamw = torch.optim.AdamW(adamw_groups, betas=(0.9, 0.99), eps=1e-8)
    all_params = list(master.parameters()) + (list(writers.parameters()) if writers is not None else [])
    total_steps = max(1, len(users) * args.passes // args.accum_users)
    groups_info = {"muon": [len(muon), sum(p.numel() for _, p in muon)],
                   "adamw_decay": [len(decay), sum(p.numel() for _, p in decay)],
                   "adamw_nodecay": [len(nodecay), sum(p.numel() for _, p in nodecay)]}
    print(json.dumps({"start": True, "arch": args.arch, "writer": args.writer, "users": len(users),
                      "total_steps": total_steps, "optimizer_groups": groups_info,
                      "trunk_parameters": sum(p.numel() for p in master.parameters()),
                      "writer_parameters": sum(p.numel() for p in writers.parameters()) if writers else 0}),
          flush=True)
    from expertium.model.sm189_writeback import instant_losses

    def step_opt(step):
        for pm, pc in zip(master.parameters(), model.parameters()):   # Logic's copy to the FP32 master
            if pc.grad is not None:
                pm.grad = pc.grad.float() if pm.grad is None else pm.grad.add_(pc.grad.float())
                pc.grad = None
        torch.nn.utils.clip_grad_norm_(all_params, args.clip)
        mult = wsd_mult(step, total_steps, args.warmup, args.decay_start)
        for g in opt_muon.param_groups:
            g["lr"] = args.muon_lr * mult
        for g in opt_adamw.param_groups:
            g["lr"] = args.adamw_lr * mult
        opt_muon.step()
        opt_adamw.step()
        opt_muon.zero_grad(set_to_none=True)
        opt_adamw.zero_grad(set_to_none=True)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        return mult

    t0 = time.perf_counter()
    reviews = users_done = steps = acc = 0
    log_ce, log_n, peak, mult = 0.0, 0, 0, 0.0
    gate_sum, gate_n, last_gates = {}, 0, {}
    nonfinite = 0
    ctx = mp.get_context("spawn")
    model.train()
    if writers is not None:
        writers.train()
    jobs = []
    for n in range(args.passes):   # SM246: pass 0 is the original order and batch seeds
        order = list(users)
        if n:
            random.Random(args.seed + 10007 * n).shuffle(order)
        for u in order:
            cap = min(args.max_reviews, plan["slots"][str(u)][1]) if plan else args.max_reviews
            jobs.append((u, cap, args.seed + 1000003 * n) + ((plan["slots"][str(u)][0], plan["data"]) if args.donors else ()))
    snap, snap_every = out / "snapshot.pth", len(users)
    if args.passes > 1:
        assert args.accum_users == 1 and writers is None
        if snap.exists():
            s = torch.load(snap, map_location=device, weights_only=False)
            assert s["args"] == vars(args) and s["commit"] == provenance["commit"], "snapshot of another run"
            master.load_state_dict(s["master"])
            opt_muon.load_state_dict(s["muon"])
            opt_adamw.load_state_dict(s["adamw"])
            model.copy_downcast_(master, dtype=torch.bfloat16)
            torch.set_rng_state(s["rng"].cpu())   # dropout
            if s["cuda_rng"] is not None:
                torch.cuda.set_rng_state(s["cuda_rng"].cpu())
            reviews, users_done, steps, nonfinite = s["reviews"], s["users_done"], s["steps"], s["nonfinite"]
            t0 -= s["seconds"]
            jobs = jobs[users_done:]
            print(json.dumps({"resumed_at_users": users_done}), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for user, batch, n_raw in prefetch(pool, jobs, args.workers):
            users_done += 1
            if batch is None:
                continue
            batch = batch.to(device)
            logits, stats = instant_logits_of(model, writers, batch, args.picard, args.unroll, args.source)
            ce, _, n_imm = instant_losses(logits, batch.labels)
            del logits, batch
            if n_imm > 0 and math.isfinite(float(ce.detach())):
                (ce / args.accum_users).backward()
                log_ce += float(ce.detach())
                log_n += 1
            elif n_imm > 0:
                nonfinite += 1
                model.zero_grad(set_to_none=True)
            for k, v in stats.items():
                if k.startswith("a_mean"):
                    gate_sum[k] = gate_sum.get(k, 0.0) + v
            gate_n += 1 if any(k.startswith("a_mean") for k in stats) else 0
            reviews += n_raw
            acc += 1
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated())
                if n_raw > 40000:
                    torch.cuda.empty_cache()
            if acc >= args.accum_users:
                mult = step_opt(steps)
                steps += 1
                acc = 0
            if args.passes > 1 and users_done % snap_every == 0:
                torch.save({"args": vars(args), "commit": provenance["commit"], "master": master.state_dict(),
                            "muon": opt_muon.state_dict(), "adamw": opt_adamw.state_dict(), "reviews": reviews,
                            "users_done": users_done, "steps": steps, "nonfinite": nonfinite,
                            "seconds": time.perf_counter() - t0, "rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}, out / "snapshot.tmp")
                os.replace(out / "snapshot.tmp", snap)
            if users_done % args.log_every == 0 or users_done == len(users) * args.passes:
                dt = time.perf_counter() - t0
                if gate_n:
                    last_gates = {k: round(v / gate_n, 6) for k, v in gate_sum.items()}
                print(json.dumps({"users": users_done, "steps": steps, "reviews_per_second": round(reviews / dt),
                                  "ce": round(log_ce / max(log_n, 1), 5), "lr_mult": round(mult, 4),
                                  "peak_allocated_mib": round(peak / 2**20), **last_gates}), flush=True)
                log_ce, log_n, gate_sum, gate_n = 0.0, 0, {}, 0
    if acc > 0:
        step_opt(steps)
        steps += 1
    seconds = time.perf_counter() - t0
    torch.save({k: v.detach().cpu() for k, v in master.state_dict().items()}, out / "master.pth")
    if writers is not None:
        torch.save({k: v.detach().cpu() for k, v in writers.state_dict().items()}, out / "writers.pth")
    smoke = bool(args.smoke or args.user_list)
    result = {"status": "smoke" if smoke else ("complete" if nonfinite == 0 else "nonfinite"),
              "arch": args.arch, "writer": args.writer, "streams": list(streams) if writers is not None else [],
              "source": args.source, "seed": args.seed, "users": users_done, "steps": steps, "reviews": reviews,
              "nonfinite_users": nonfinite, "training_seconds": round(seconds, 1),
              "reviews_per_second": round(reviews / max(seconds, 1e-9)), "peak_allocated_mib": round(peak / 2**20),
              "writer_gate_means_last_window": last_gates, "optimizer_groups": groups_info, "args": vars(args),
              **provenance,
              "trunk_parameters": sum(p.numel() for p in master.parameters()),
              "writer_parameters": sum(p.numel() for p in writers.parameters()) if writers is not None else 0,
              "master_sha256": sha256(out / "master.pth"),
              "writers_sha256": sha256(out / "writers.pth") if writers is not None else None,
              "ported_from": PORTED_FROM}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("status", "users", "steps", "reviews", "training_seconds",
                                             "reviews_per_second", "peak_allocated_mib")}), flush=True)


if __name__ == "__main__":
    main()

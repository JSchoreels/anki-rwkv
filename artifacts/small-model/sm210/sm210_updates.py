#!/usr/bin/env python
"""A Small two-head with the session-aware teacher (SM210): a few real training updates on the CPU (SM207's sm207_updates.py, itself SM204's sm204_updates.py, without the
curve-only switch) with the options of a prepared folder (--folder: its decay.json options, protocol rows and start)
and the code of a run tree (--tree, wt/sm179-run), for the CPU proofs of sm210_check.py. The real trainer path of the
cool-down (CatchUp: strided-lane carry, show-time inputs, the folder's distillation block (replay targets), fresh
Muon), with the learning-rate schedule decaying from the first update as in the real cool-down (decay_start 0.0), so
the teacher uses its decay_alpha, as in SM185's run.

  SM179_INPUTS=session python sm210_updates.py --tree <code tree> --folder <prepared folder> --out <json>

Per update: the loss (float hex) and its terms (curve, raw curve, instant, curve-weight KL), whether a teacher is
loaded and the alpha it mixed in, the sha256 of the batch's model input, of the teacher targets the trainer read
(curve, rating probabilities) and of every gradient. For every update it also recomputes, on the same batch and
weights: plain = model.get_loss(batch) (hard labels), alpha0 = the teacher targets mixed with alpha 0, and both = the
teacher targets mixed with the trainer's alpha (the default teacher path written out).
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--tree", required=True)
p.add_argument("--folder", required=True)
p.add_argument("--users", default="4745,2308")
p.add_argument("--chunk", type=int, default=256)
p.add_argument("--steps", type=int, default=3)
p.add_argument("--lr", type=float, default=7e-5)
p.add_argument("--out", required=True)
p.add_argument("--arch", default="w64")
args = p.parse_args()

TREE = Path(args.tree).resolve()
sys.path.insert(0, str(TREE))
os.chdir(TREE)
os.environ["GPU_BATCH1_DATA_PATH"] = r"C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k-original-20261011"
import torch  # noqa: E402

torch.set_num_threads(4)


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


def terms(stats):
    return {k: float(getattr(stats, k)) for k in ("average_loss", "ahead_avg", "ahead_raw_avg", "imm_avg", "w_loss_avg")}


def main():
    from concurrent.futures import ThreadPoolExecutor
    from expertium.variants import build
    from scripts.expertium_options import CatchUp
    from scripts.gpu_r01_prefetch import training_batches
    from rwkv.train_rwkv import CLIP
    from rwkv import extra_inputs
    folder = Path(args.folder)
    protocol = json.loads((folder / "protocol.json").read_text())
    options = json.loads((folder / "decay.json").read_text())["options"]
    options = {k: v for k, v in options.items() if k not in ("packed_ipc",)}
    options["chunk_reviews"] = args.chunk
    os.environ["GPU_BATCH1_DATA_PATH"] = protocol["dataset_path"]
    users = [int(u) for u in args.users.split(",")]
    rows = [next(r for r in protocol["rows"] if r["user_id"] == u) for u in users]
    with ThreadPoolExecutor(max_workers=1) as pool:
        items = list(training_batches(rows, args.chunk, options["training_seed"], pool, options, None, 2))
    model = build(args.arch).float()
    master = protocol["full_run"]["init_master"]
    model.load_state_dict(torch.load(master, map_location="cpu", weights_only=True), strict=True)
    for k in ("instant_loss_weight", "curve_loss_weight"):   # as scripts/gpu_r01_training.py sets them (SM26 / SM57)
        if options.get(k) is not None:
            setattr(model, k, float(options[k]))
    catch_up = CatchUp(options, {"lr_schedule": {"peak": args.lr, "warmup_updates": 1, "decay_start": 0.0,
                                                "decay_end": 1.0, "shape": "one_minus_sin", "final": 0.0}}, rows)
    catch_up.load_teacher(torch.device("cpu"), torch.float32)
    optimizer = catch_up.optimizer(model)
    names = [n for n, _ in model.named_parameters()]
    steps, per_user, done = [], {}, 0
    for row, item in items:
        u = row["user_id"]
        per_user[u] = per_user.get(u, 0) + 1
        if per_user[u] > args.steps:
            continue
        batch = item.batch.to(torch.device("cpu"))
        key = (u, item.offset, item.reviews, item.seed)
        model.train()
        model.zero_grad(set_to_none=True)
        catch_up.carry.attach(item, batch, u)   # a new user's first update resets the carry table here
        saved = copy.deepcopy(catch_up.carry.table)   # the forward commits carried state: every call below starts here
        alpha = None
        if catch_up.teacher is not None:
            decaying = catch_up.schedule.decaying(done + catch_up.reviews_offset)
            alpha = catch_up.teacher.targets(batch, decaying, key, batch.labels)[2]
        side = {}

        def again(kd_mix=None):
            catch_up.carry.table = copy.deepcopy(saved)
            catch_up.carry.attach(item, batch, u)
            torch.manual_seed(item.seed)
            with catch_up.carry.active(model):
                return terms(model.get_loss(batch) if kd_mix is None else model.get_loss(batch, kd_mix=kd_mix))
        side["plain"] = again()
        if catch_up.teacher is not None:
            c, pr, _ = catch_up.teacher.targets(batch, True, key, batch.labels)
            side["alpha0"] = again((c, pr, 0.0))
            side["both"] = again((c, pr, alpha))
            finite = torch.isfinite(c)
            side["targets"] = {"curve_sha256": sha(torch.nan_to_num(c, nan=-1.0)), "rating_sha256": sha(torch.nan_to_num(pr, nan=-1.0)),
                               "curve_rows": int(finite.sum()), "curve_mean": float(c[finite].mean()) if finite.any() else None}
        model.zero_grad(set_to_none=True)
        catch_up.carry.table = copy.deepcopy(saved)   # the trainer's own call (last; its gradients step)
        catch_up.carry.attach(item, batch, u)
        torch.manual_seed(item.seed)
        t0 = time.perf_counter()
        stats = catch_up.loss(model, batch, done, key, batch.labels)
        stats.average_loss.backward()
        params = dict(model.named_parameters())
        h = hashlib.sha256()
        for n in names:
            if params[n].grad is not None:
                h.update(params[n].grad.detach().contiguous().numpy().tobytes())
        start = batch.start
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        optimizer.step()
        done += item.reviews
        t = terms(stats)
        steps.append({"user": u, "offset": item.offset, "reviews": item.reviews, "seed": item.seed,
                      "teacher_loaded": catch_up.teacher is not None, "kd_alpha": alpha,
                      "teacher_heads": getattr(catch_up.teacher, "heads", "both") if catch_up.teacher is not None else None,
                      "loss": t["average_loss"], "loss_hex": t["average_loss"].hex(), "terms": t, **side,
                      "start_width": int(start.shape[-1]), "start_sha256": sha(start), "grad_sha256": h.hexdigest()[:16],
                      "grad_norm": float(norm),
                      "weights_finite": all(bool(torch.isfinite(q).all()) for q in model.parameters()),
                      "seconds": round(time.perf_counter() - t0, 2)})
    out = {"tree": str(TREE), "folder": str(folder), "inputs": extra_inputs.MODE or "(unset)", "master": master,
           "loss_weights": {"instant": float(model.instant_loss_weight), "curve": float(model.curve_loss_weight)},
           "teacher": catch_up.teacher.describe() if catch_up.teacher is not None else None,
           "users": users, "chunk": args.chunk, "steps": steps}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"folder": folder.name, "teacher": out["teacher"] is not None, "steps": len(steps),
                      "first_loss": steps[0]["loss"] if steps else None}))


if __name__ == "__main__":
    main()

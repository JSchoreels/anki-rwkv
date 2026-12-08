#!/usr/bin/env python
"""Big cool-down without the review type (SM208): a few real training updates of one prepared folder on the CPU, for
the CPU proofs of sm208_check.py. SM187's sm187_updates.py, with the model, options, rows, start and learning-rate
schedule all taken from the folder (decay.json options incl. "architecture", protocol.json rows and full_run), and a
forward pre-hook on features2card that records exactly what the model reads on every row.

  SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour python sm208_updates.py --tree <run tree> --folder <folder>
      --users 8632,5625,5984 --chunk 1024 --steps 3 --out <json>

Per update: the batch (user, offset, reviews, seed), loss (float hex), sha256 of the batch's raw model input
(batch.start), of the labels, of what features2card received (every call), and of the raw input with column 22 set
to 0; column 22 of what features2card received (largest absolute value) and of the raw input (non-zero rows); the
sha256 of every gradient; the gradient on features2card.0.weight[:, 22] and on the other columns; the learning rate of
the folder's schedule; the teacher (none expected).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--tree", required=True)
p.add_argument("--folder", required=True)
p.add_argument("--users", default="8632,5625,5984")
p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--steps", type=int, default=3)
p.add_argument("--out", required=True)
p.add_argument("--input", choices=("plain", "zero22", "noise22"), default="plain")
args = p.parse_args()

TREE = Path(args.tree).resolve()
sys.path.insert(0, str(TREE))
os.chdir(TREE)
os.environ["GPU_BATCH1_DATA_PATH"] = r"C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k-original-20261011"
import torch  # noqa: E402

torch.set_num_threads(4)
COL = 22


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


def main():
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    from expertium.variants import build, variant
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
    spec = options["architecture"]
    model = build(spec).float()
    master = protocol["full_run"]["init_master"]
    model.load_state_dict(torch.load(master, map_location="cpu", weights_only=True), strict=True)
    catch_up = CatchUp(options, protocol["full_run"], protocol["rows"])
    catch_up.load_teacher(torch.device("cpu"), torch.float32)
    optimizer = catch_up.optimizer(model)
    names = [n for n, _ in model.named_parameters()]
    steps, per_user, reviews_done, updates_done = [], {}, 0, 0
    for row, item in items:
        u = row["user_id"]
        per_user[u] = per_user.get(u, 0) + 1
        if per_user[u] > args.steps:
            continue
        batch = item.batch.to(torch.device("cpu"))
        model.train()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(item.seed)
        catch_up.carry.attach(item, batch, u)
        raw = batch.start.detach().clone()
        if args.input == "zero22":
            batch.start = batch.start.clone()
            batch.start[..., COL] = 0
        elif args.input == "noise22":
            g = torch.Generator().manual_seed(int(item.seed) + 1)
            batch.start = batch.start.clone()
            batch.start[..., COL] = torch.randn(batch.start[..., COL].shape, generator=g, dtype=batch.start.dtype)
        fed = batch.start.detach().clone()
        labels = batch.labels
        t0 = time.perf_counter()
        stats = catch_up.loss(model, batch, reviews_done, (u, item.offset, item.reviews, item.seed), labels)
        stats.average_loss.backward()
        params = dict(model.named_parameters())
        h = hashlib.sha256()
        for n in names:
            if params[n].grad is not None:
                h.update(params[n].grad.detach().contiguous().numpy().tobytes())
        gw = params["features2card.0.weight"].grad
        masked = raw.clone()
        masked[..., COL] = 0
        lr = catch_up.learning_rate(updates_done, 0, reviews_done)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        reviews_done += item.reviews
        updates_done += 1
        lab = labels if torch.is_tensor(labels) else getattr(batch, "labels", None)
        steps.append({
            "user": u, "offset": item.offset, "reviews": item.reviews, "seed": item.seed,
            "loss": float(stats.average_loss.detach()), "loss_hex": float(stats.average_loss.detach()).hex(),
            "lr": lr, "start_width": int(raw.shape[-1]), "start_rows": int(raw.reshape(-1, raw.shape[-1]).shape[0]),
            "start_sha256": sha(raw), "start_col22_zeroed_sha256": sha(masked),
            "start_col22_nonzero_rows": int((raw[..., COL] != 0).sum()),
            "labels_sha256": sha(lab) if torch.is_tensor(lab) else None,
            "input_mode": args.input, "fed_sha256": sha(fed),
            "fed_other_cols_equal_start": bool(torch.equal(torch.cat([fed[..., :COL], fed[..., COL + 1:]], -1),
                                                           torch.cat([raw[..., :COL], raw[..., COL + 1:]], -1))),
            "fed_col22_abs_max": float(fed[..., COL].abs().max()),
            "grad_sha256": h.hexdigest()[:16], "grad_norm": float(norm),
            "grad_w_col22_abs_sum": float(gw[:, COL].abs().sum()),
            "grad_w_other_cols_abs_sum": float(gw.abs().sum() - gw[:, COL].abs().sum()),
            "weights_finite": all(bool(torch.isfinite(q).all()) for q in model.parameters()),
            "seconds": round(time.perf_counter() - t0, 2)})
    v = variant(spec)
    out = {"tree": str(TREE), "folder": str(folder), "inputs": extra_inputs.MODE or "(unset)", "dims": extra_inputs.DIMS,
           "architecture": spec, "variant": {k: (list(x) if isinstance(x, tuple) else x) for k, x in asdict(v).items()
                                             if k not in ("base", "extra")},
           "variant_base_equal_fork": asdict(v)["base"] == asdict(variant("fork"))["base"],
           "state_dict": {k: list(t.shape) for k, t in model.state_dict().items()},
           "model_zero_features": list(model.zero_features) if model.zero_features_on else [],
           "input_mode": args.input, "teacher": None if catch_up.teacher is None else catch_up.teacher.describe(),
           "describe": catch_up.describe(model), "master": master, "users": users, "chunk": args.chunk, "steps": steps}
    Path(args.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"folder": folder.name, "steps": len(steps), "first_loss": steps[0]["loss"] if steps else None}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Mixed-weight cool-down (SM223): a few real training updates on the CPU (SM204's sm204_updates.py, reduced to the
labels-only Instant-Only path and extended for the switch) with the options of a prepared folder (--folder: its
decay.json options, protocol rows and start) and the code of a run tree (--tree), for the CPU proofs of sm223_check.py.
The real trainer path of the cool-down (CatchUp: strided-lane carry, show-time inputs, no teacher, fresh Muon), with
the cool-down schedule configured. These short proof steps hold the learning rate at --lr.

  SM179_INPUTS=session python sm223_updates.py --tree <code tree> --folder <prepared folder> --out <json>

The loss weights are set on the model as scripts/gpu_r01_training.py sets them: instant_loss_weight and
curve_loss_weight (SM26 / SM57) and, when the run tree's model has the attribute and the folder sets the option,
instant_recall_kappa (SM221; the same checks as the trainer). Per update: the trainer's loss (float hex) and terms, the
sha256 of the batch's model input and of every gradient. When the run tree has the switch, on the same batch and
weights it also records:
  k1   = the loss with instant_recall_kappa = 1.0 (the stock instant term),
  k0   = with 0.0, k03 = with 0.3, and k02 = with the SM223 cool-down setting 0.2,
  ind  = an independent recomputation from the returned probabilities (stats.p_imm_all, float64) and the batch labels
         on the labelled query rows: the mean 4-class CE (CE4), the mean binary recall LogLoss of p = 1 - P(Again)
         clipped to [1e-5, 1 - 1e-5] (BCE), and the mean grade-given-pass part (CE4 - BCE),
so the proof can show the instant term at K is K x CE4 + (1 - K) x BCE. Before clipping, compare the trainer's
gradients to a direct K = 0.2 backward pass and to the weighted sum of the K = 0 and K = 1 gradients.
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
p.add_argument("--arch", default="w64-c1-d2p1u1")
p.add_argument("--side", type=int, default=1,
               help="1: record k1 / k0 / k03 / k02 / ind before the trainer's call (only with the switch); 0: the trainer's call only "
                    "(TorchScript's profiling executor re-optimises after repeated calls, so bitwise comparisons between trees "
                    "need the same call sequence)")
p.add_argument("--stock-replay", action="store_true", help="Use the candidate seed but replay the default objective for the P2 comparison")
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


def gradients(model):
    """Keep the original pre-clip gradients when zero_grad(set_to_none=True) clears the parameter references."""
    return {n: p.grad.detach() for n, p in model.named_parameters() if p.grad is not None}


def grad_hash(grads):
    h = hashlib.sha256()
    for name, g in grads.items():
        h.update(name.encode() + b"\0")
        h.update(g.contiguous().numpy().tobytes())
    return h.hexdigest()


def compare_gradients(actual, g0, g1, g02):
    same = bool(actual) and actual.keys() == g0.keys() == g1.keys() == g02.keys()
    result = {"matching_parameters": same, "count": len(actual), "k02_grad_sha256": grad_hash(g02)}
    if same:
        def flatten(gs):
            return torch.cat([gs[n].reshape(-1) for n in actual]).double()

        mix = 0.8 * flatten(g0) + 0.2 * flatten(g1)
        error = torch.linalg.vector_norm(flatten(actual) - mix)
        result.update(mix_grad_rel_l2=float(error / torch.linalg.vector_norm(mix).clamp_min(1e-30)),
                      distinct_from_endpoints=grad_hash(g02) not in (grad_hash(g0), grad_hash(g1)))
    return result


def independent(stats, labels):
    """CE4, BCE and CE4 - BCE means on the labelled query rows, from the returned probabilities (float64)."""
    pr = stats.p_imm_all.double().reshape(-1, 4)
    lab = labels.double().reshape(-1, labels.shape[-1])
    m = (lab[:, 6] > 0.5) & (lab[:, 4] > 0.5)
    y, rating = lab[m, 2], torch.clamp(lab[m, 3] - 1, min=0).long()
    pm = pr[m]
    ce4 = -torch.log(pm.gather(1, rating[:, None])[:, 0])
    pb = torch.clamp(1.0 - pm[:, 0], min=1e-5, max=1.0 - 1e-5)
    bce = -(y * torch.log(pb) + (1 - y) * torch.log(1 - pb))
    passed = y > 0.5
    return {"rows": int(m.sum()), "ce4": float(ce4.mean()), "bce": float(bce.mean()),
            "grade_given_pass": float((ce4 - bce).mean()),
            "fail_rows_ce4_equals_bce_max_abs": float((ce4 - bce)[~passed].abs().max()) if (~passed).any() else 0.0,
            "pass_rows_y_is_rating_gt_1": bool(torch.equal(passed, rating > 0))}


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
    if args.stock_replay:
        assert options["training_seed"] == 2026 and options["instant_recall_kappa"] == 0.2
        del options["instant_recall_kappa"]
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
    switch = hasattr(model, "instant_recall_kappa")
    if options.get("instant_recall_kappa") is not None:   # as scripts/gpu_r01_training.py sets it (SM221)
        if not switch:
            raise SystemExit("the folder sets instant_recall_kappa but this run tree's model has no such switch")
        if options.get("distillation"):
            raise SystemExit("instant_recall_kappa with distillation")
        model.instant_recall_kappa = float(options["instant_recall_kappa"])
    kappa = float(model.instant_recall_kappa) if switch else None
    catch_up = CatchUp(options, {"lr_schedule": {"peak": args.lr, "warmup_updates": 1, "decay_start": 0.0,
                                                "decay_end": 1.0, "shape": "one_minus_sin", "final": 0.0}}, rows)
    catch_up.load_teacher(torch.device("cpu"), torch.float32)
    if catch_up.teacher is not None:
        raise SystemExit("SM223 folders train without a teacher")
    optimizer = catch_up.optimizer(model)
    steps, per_user, done = [], {}, 0
    for row, item in items:
        u = row["user_id"]
        per_user[u] = per_user.get(u, 0) + 1
        if per_user[u] > args.steps:
            continue
        batch = item.batch.to(torch.device("cpu"))
        model.train()
        model.zero_grad(set_to_none=True)
        catch_up.carry.attach(item, batch, u)   # a new user's first update resets the carry table here
        saved = copy.deepcopy(catch_up.carry.table)   # the forward commits carried state: every call below starts here
        side = {}

        def again(k):
            catch_up.carry.table = copy.deepcopy(saved)
            catch_up.carry.attach(item, batch, u)
            torch.manual_seed(item.seed)
            old = model.instant_recall_kappa
            model.instant_recall_kappa = k
            try:
                with catch_up.carry.active(model):
                    st = model.get_loss(batch)
            finally:
                model.instant_recall_kappa = old
            return st

        def backward(st):
            model.zero_grad(set_to_none=True)
            st.average_loss.backward()
            return gradients(model)

        if switch and args.side:
            s1 = again(1.0)
            side["k1"] = terms(s1)
            side["k1_loss_hex"] = side["k1"]["average_loss"].hex()
            side["ind"] = independent(s1, batch.labels)
            g1 = backward(s1)
            s0 = again(0.0)
            side["k0"] = terms(s0)
            g0 = backward(s0)
            side["k03"] = terms(again(0.3))
            s02 = again(0.2)
            side["k02"] = terms(s02)
            g02 = backward(s02)
        model.zero_grad(set_to_none=True)
        catch_up.carry.table = copy.deepcopy(saved)   # the trainer's own call (last; its gradients step)
        catch_up.carry.attach(item, batch, u)
        torch.manual_seed(item.seed)
        t0 = time.perf_counter()
        key = (u, item.offset, item.reviews, item.seed)
        stats = catch_up.loss(model, batch, done, key, batch.labels)
        stats.average_loss.backward()
        actual = gradients(model)
        digest = grad_hash(actual)
        if switch and args.side:
            side["gradients"] = compare_gradients(actual, g0, g1, g02)
        start = batch.start
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        optimizer.step()
        done += item.reviews
        t = terms(stats)
        steps.append({"user": u, "offset": item.offset, "reviews": item.reviews, "seed": item.seed,
                      "loss": t["average_loss"], "loss_hex": t["average_loss"].hex(), "terms": t, **side,
                      "start_width": int(start.shape[-1]), "start_sha256": sha(start), "grad_sha256": digest,
                      "grad_norm": float(norm),
                      "weights_finite": all(bool(torch.isfinite(q).all()) for q in model.parameters()),
                      "seconds": round(time.perf_counter() - t0, 2)})
    out = {"tree": str(TREE), "folder": str(folder), "inputs": extra_inputs.MODE or "(unset)", "master": master,
           "loss_weights": {"instant": float(model.instant_loss_weight), "curve": float(model.curve_loss_weight),
                            "instant_recall_kappa": kappa},
           "switch_in_tree": switch, "side_calls": bool(switch and args.side), "users": users, "chunk": args.chunk, "steps": steps}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"folder": folder.name, "tree": TREE.name, "kappa": kappa, "steps": len(steps),
                      "first_loss": steps[0]["loss"] if steps else None}))


if __name__ == "__main__":
    main()

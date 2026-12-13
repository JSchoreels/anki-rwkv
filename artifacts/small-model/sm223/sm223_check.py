#!/usr/bin/env python
"""Mixed-weight cool-down for the Tiny Instant-Only (SM223): the proofs (design.md "Proofs").

  python sm223_check.py cpu [--out check-cpu-sm223.json]      CPU, 4 threads
  python sm223_check.py ctl [--out gpu/check-ctl-sm223.json]  after the GPU control-check ticket (G1)

P0 trees, models and folders: wt/sm179-run (SM204 arm I's tree, cd220759), wt/sm195-run (extra pass + scorer,
   7b7a86c7) and wt/sm221-run (5bacb654) are at their commits and clean; wt/sm221-run differs from cd220759 only in
   the four files of the opt-in switch; SM204 arm I's two passes were not resumed; the prepared folders equal SM204's
   folder of the same pass except the arm's change (sm223_prepare.py pair); sm216_train.py is byte-identical to SM217's
   committed copy; the shipped / reference checkpoints have their recorded sha256.
P1 the switch's default path is bit-identical: on SM204 arm I's own options (sm223-ctlcheck: no "instant_recall_kappa"
   key), the real trainer path run with the code of wt/sm179-run and of wt/sm221-run (same call sequence: the trainer's
   call only) gives the same loss (float hex), the same terms, the same batches and the same gradients (sha256 of every
   gradient) on every update.
P2 the K = 0.2 arm (sm223-rk2-p1, wt/sm221-run): (a) the trainer's loss and pre-clip gradients match a direct
   K = 0.2 call bit for bit on every update. The loss is the instant term alone (curve weight 0). (b) The instant
   term at K = 0 equals the independent binary recall LogLoss (relative 1e-6), at K = 1 the independent 4-class CE,
   at K = 0.2 and 0.3 the corresponding weighted mixtures. (c) The split CE4 = BCE + 1[pass] x CE(grade | pass)
   holds row by row (fail rows: CE4 = BCE;
   pass = rating > 1); (d) same batches as the control check and, at K = 1, the first update's loss equals the
   control check's (the stock path, trainer's call only) bit for bit (both are the first call of the run);
   (e) the first mixed loss falls between the endpoint losses and the gradients differ from both endpoints.
   All weights stay finite. (f) Check the weighted sum of the two endpoint gradients before clipping.
   The separate rk2x extra pass uses the unchanged SM216 wrapper at K = 0.
P3 user lists vs artifacts/accuracy/tiers.json: the cool-down users are the 8,000 final-tier training users; no overlap
   with the 732 set, the decisive users or the sealed final-test users; the extra pass's 5,000 gate users (SM197's
   recipe) are training users too (checked in SM216/SM217; the recipe is unchanged).
P4 the report's statistic (sm223_report.py selftest): SM217's committed rows and dumps give SM217's numbers.
G1 (GPU, `ctl`): sm223-ctlcheck (wt/sm221-run, the switch's default path), SM204 arm I's pass 1 unchanged, trained to
   its first 400-user snapshot, must equal SM204 arm I's own pass 1 at that snapshot bit for bit: every master.pth and
   optimizer.pth tensor, the snapshot counters and done users, and the per-update log.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = Path("C:/Users/jonat/workspace/anki-rwkv")
R1, R1_COMMIT = W / "sm179-run", "cd220759"
R2, R2_COMMIT = W / "sm195-run", "7b7a86c7"
R5, R5_COMMIT = W / "sm221-run", "5bacb654"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
TRACK = "E89-F65e-F77a"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = HERE.parents[2] / "work" / "sm223-check"
PROOF_USERS = {4745, 2308}
SMOKE_USERS = {2388, 4676, 1712, 6810}
SWITCH_FILES = ["expertium/model/variant_model.py", "scripts/expertium_options.py", "scripts/gpu_r01_prefetch.py",
                "scripts/gpu_r01_training.py"]
CHECKPOINTS = {   # path -> sha256 (recorded in SM204 / SM217 / SM219)
    "sm204tio": (R1 / f"artifacts/small-model/sm204-io-lo-p2/expertium/{TRACK}/master.pth",
                 "2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080"),
    "sm217tio": (W / "sm217/work/sm217-train/sm217-tk0b/master.pth",
                 "fb453127053689ce4dce00df5c7fcb1ab14ea84f2848b1746377eebe8e2d8beb"),
    "sm217tth": (W / "sm217/work/sm217-train/sm217-thk2b/master.pth",
                 "33f946e2c2b4982826d941223ca5706f7577de57f5550e8b11ffff780343c4d6"),
}
UPDATE_KEYS = ("step", "user_id", "offset", "reviews", "seed", "loss", "gradient_norm", "curve_labels", "instant_labels", "lr")


def sm(tree):
    return tree / "artifacts" / "small-model"


def git(tree, *a):
    return subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True).stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                          "SM11_INPUTS", "RWKV_NO_JIT")}
    e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8", RWKV_DELETED_CARDS="neighbour",
             SM179_INPUTS="session")
    return e


def p0():
    trees = {}
    for tree, want in ((R1, R1_COMMIT), (R2, R2_COMMIT), (R5, R5_COMMIT)):
        trees[tree.name] = {"head": git(tree, "rev-parse", "--short=8", "HEAD"),
                            "dirty": git(tree, "status", "--porcelain", "rwkv", "scripts", "expertium"), "want": want}
    changed = sorted(git(R5, "diff", "--name-only", R1_COMMIT, "HEAD").splitlines())
    resumed = {f"sm204-io-lo-p{p}": (sm(R1) / f"sm204-io-lo-p{p}" / "attempts").exists()
               or (sm(R1) / f"sm204-io-lo-p{p}" / "protocol.prepared.json").exists() for p in (1, 2)}
    pr = subprocess.run([PY, "-X", "utf8", str(HERE / "sm223_prepare.py"), "pair"], capture_output=True, text=True)
    pair = json.loads(pr.stdout.strip().splitlines()[-1])
    committed = subprocess.run(["git", "-C", str(REPO), "show", "origin/sm217:artifacts/small-model/sm217/sm216_train.py"],
                               capture_output=True, check=True).stdout
    wrapper_same = (HERE / "sm216_train.py").read_bytes() == committed
    ck = {k: {"path": str(p), "sha256_ok": p.exists() and sha256(p) == s} for k, (p, s) in CHECKPOINTS.items()}
    res = {"trees": trees, "sm221_run_changed_files": changed, "sm204_arm_i_passes_resumed": resumed, "pair": pair,
           "sm216_train_byte_identical_to_sm217": wrapper_same, "checkpoints": ck}
    res["ok"] = (all(t["head"] == t["want"] and not t["dirty"] for t in trees.values())
                 and changed == sorted(SWITCH_FILES) and not any(resumed.values()) and pair["ok"]
                 and {"sm223-rk2-p1", "sm223-ctlcheck"} <= set(pair["folders"]) and wrapper_same
                 and all(v["sha256_ok"] for v in ck.values()))
    return res["ok"], res


_runs = {}


def updates(tree, folder, side=0):
    """side 0: the trainer's call only (bitwise comparisons between trees: TorchScript's profiling executor
    re-optimises after repeated calls, so both runs need the same call sequence); side 1: k1 / k0 / k03 / k02 / ind first."""
    key = (tree.name, folder, side)
    if key in _runs:
        return _runs[key]
    f = sm(R5) / folder
    out = WORK / f"updates-{folder}-{tree.name}-side{side}.json"
    cmd = [PY, "-X", "utf8", str(HERE / "sm223_updates.py"), "--tree", str(tree), "--folder", str(f),
           "--users", ",".join(map(str, sorted(PROOF_USERS, reverse=True))), "--side", str(side), "--out", str(out)]
    if folder == "sm223-rk2-p1" and side == 0:
        cmd.append("--stock-replay")
    r = subprocess.run(cmd, env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"updates-{folder}-{tree.name}-side{side}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"{folder} on {tree.name}: exit {r.returncode}: {r.stderr[-2000:]}")
    _runs[key] = json.loads(out.read_text())
    return _runs[key]


SAME = ("user", "offset", "reviews", "seed", "start_sha256", "loss_hex", "terms", "grad_sha256")


def p1():
    a, b = updates(R1, "sm223-ctlcheck"), updates(R5, "sm223-ctlcheck")
    sa, sb = a["steps"], b["steps"]
    diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if any(x.get(k) != y.get(k) for k in SAME)]
    res = {"updates": [len(sa), len(sb)], "differing_updates": diff, "fields_compared": list(SAME),
           "switch_in_trees": [a["switch_in_tree"], b["switch_in_tree"]], "kappa_new_tree": b["loss_weights"]["instant_recall_kappa"],
           "first_loss_hex": sa[0]["loss_hex"] if sa else None,
           "grad_sha256_first": [sa[0]["grad_sha256"], sb[0]["grad_sha256"]] if sa and sb else None}
    res["ok"] = (len(sa) == len(sb) >= 6 and not diff and res["switch_in_trees"] == [False, True]
                 and res["kappa_new_tree"] == 1.0)
    return res["ok"], res


def rel(a, b):
    return abs(a / b - 1)


def p2():
    # Use identical 2026 batches for the mixture and K=1 comparison.
    # The independent control snapshot and cross-tree proof retain the old 2025 seed.
    run, ctl = updates(R5, "sm223-rk2-p1", side=1), updates(R5, "sm223-rk2-p1", side=0)
    steps, sc = run["steps"], ctl["steps"]
    if ctl["loss_weights"]["instant_recall_kappa"] != 1.0 or any(
            x["seed"] != 2026 + x["user"] + x["offset"] for x in steps):
        return False, {"error": "same-seed stock replay or chunk seed mismatch"}
    if not steps:
        return False, {"error": "No rk2 proof updates"}
    a = {"kappa": run["loss_weights"]["instant_recall_kappa"], "curve_weight": run["loss_weights"]["curve"],
         "instant_weight": run["loss_weights"]["instant"],
         "trainer_loss_equals_k02_bitwise": all(s["loss_hex"] == s["k02"]["average_loss"].hex() for s in steps),
         "trainer_grad_equals_k02_bitwise": all(s["grad_sha256"] == s["gradients"]["k02_grad_sha256"] for s in steps),
         "max_abs_loss_minus_instant_term": max(abs(s["terms"]["average_loss"] - s["terms"]["imm_avg"]) for s in steps),
         "updates": len(steps)}
    a["ok"] = (a["kappa"] == 0.2 and a["curve_weight"] == 0.0 and a["instant_weight"] == 1.0
               and a["trainer_loss_equals_k02_bitwise"] and a["trainer_grad_equals_k02_bitwise"]
               and a["max_abs_loss_minus_instant_term"] <= 1e-6 and a["updates"] >= 6)
    b = {"k0_vs_bce_rel_max": max(rel(s["k0"]["imm_avg"], s["ind"]["bce"]) for s in steps),
         "k1_vs_ce4_rel_max": max(rel(s["k1"]["imm_avg"], s["ind"]["ce4"]) for s in steps),
         "k02_vs_mix_rel_max": max(rel(s["loss"], 0.2 * s["ind"]["ce4"] + 0.8 * s["ind"]["bce"]) for s in steps),
         "k03_vs_mix_rel_max": max(rel(s["k03"]["imm_avg"], 0.3 * s["ind"]["ce4"] + 0.7 * s["ind"]["bce"]) for s in steps),
         "grade_given_pass_share_of_ce4": [round(s["ind"]["grade_given_pass"] / s["ind"]["ce4"], 3) for s in steps]}
    b["ok"] = (b["k0_vs_bce_rel_max"] <= 1e-6 and b["k1_vs_ce4_rel_max"] <= 1e-6
               and b["k02_vs_mix_rel_max"] <= 1e-6 and b["k03_vs_mix_rel_max"] <= 1e-6)
    c = {"fail_rows_ce4_minus_bce_max_abs": max(s["ind"]["fail_rows_ce4_equals_bce_max_abs"] for s in steps),
         "pass_is_rating_above_again": all(s["ind"]["pass_rows_y_is_rating_gt_1"] for s in steps),
         "labelled_query_rows": [s["ind"]["rows"] for s in steps]}
    c["ok"] = c["fail_rows_ce4_minus_bce_max_abs"] <= 1e-9 and c["pass_is_rating_above_again"]
    d = {"same_batches": len(steps) == len(sc) and all(
             (x["user"], x["offset"], x["reviews"], x["seed"], x["start_sha256"]) ==
             (y["user"], y["offset"], y["reviews"], y["seed"], y["start_sha256"]) for x, y in zip(steps, sc)),
         "first_update_k1_equals_control_bitwise": bool(steps and sc and steps[0]["k1_loss_hex"] == sc[0]["loss_hex"])}
    d["ok"] = d["same_batches"] and d["first_update_k1_equals_control_bitwise"]
    first = steps[0]
    e = {"first_update_k0_minus_k1": first["k0"]["average_loss"] - first["k1"]["average_loss"],
         "first_loss_between_endpoints": first["k0"]["average_loss"] < first["loss"] < first["k1"]["average_loss"],
         "first_grad_differs_from_endpoints": first["gradients"].get("distinct_from_endpoints", False),
         "finite": all(s["weights_finite"] for s in steps + sc),
         "trainer_losses": [round(s["loss"], 6) for s in steps], "control_losses": [round(s["loss"], 6) for s in sc]}
    e["ok"] = (abs(e["first_update_k0_minus_k1"]) > 1e-3 and e["first_loss_between_endpoints"]
               and e["first_grad_differs_from_endpoints"] and e["finite"])
    # Separate FP32 backward passes round differently from a single backward through the mixed objective.
    f = {"matching_parameters": all(s["gradients"]["matching_parameters"] for s in steps),
         "relative_l2_vs_0.8_g0_plus_0.2_g1": [s["gradients"].get("mix_grad_rel_l2") for s in steps],
         "relative_l2_limit": 1e-5}
    f["ok"] = f["matching_parameters"] and all(
        err <= f["relative_l2_limit"] for err in f["relative_l2_vs_0.8_g0_plus_0.2_g1"])
    ok = a["ok"] and b["ok"] and c["ok"] and d["ok"] and e["ok"] and f["ok"]
    return ok, {"a_trainer_is_k02": a, "b_terms": b, "c_split": c, "d_same_batches_stock_at_k1": d,
                "e_acts": e, "f_gradient_mix": f}


def p3():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    final_train = set(tiers["final"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    res = {"set_732": len(s732), "decisive": len(sdec), "sealed": len(sealed),
           "decisive_sha256": hashlib.sha256(USERSDEC.read_bytes()).hexdigest()}
    zero = ["732_and_sealed", "decisive_and_sealed", "proof_smoke_users_and_sealed"]
    res["732_and_sealed"], res["decisive_and_sealed"] = len(s732 & sealed), len(sdec & sealed)
    res["proof_smoke_users_and_sealed"] = len((PROOF_USERS | SMOKE_USERS) & sealed)
    res["proof_users_in_final_train"] = PROOF_USERS <= final_train
    cool = {r["user_id"] for r in json.loads((sm(R5) / "sm223-rk2-p1" / "protocol.json").read_text())["rows"]}
    res["sm223-rk2-p1"] = {"users": len(cool), "equals_final_train": cool == final_train, "and_732": len(cool & s732),
                           "and_decisive": len(cool & sdec), "and_sealed": len(cool & sealed)}
    f = res["sm223-rk2-p1"]
    res["ok"] = (all(res[k] == 0 for k in zero) and res["proof_users_in_final_train"] and f["equals_final_train"]
                 and f["and_732"] == f["and_decisive"] == f["and_sealed"] == 0)
    return res["ok"], res


def p4():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm223_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        out = {"ok": False, "stderr": p.stderr[-2000:]}
    return p.returncode == 0 and out["ok"], out


def cpu(args):
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report, oks = {"checks": {}}, {}
    for name, fn in (("P0", p0), ("P1", p1), ("P2", p2), ("P3", p3), ("P4", p4)):
        t1 = time.time()
        oks[name], info = fn()
        report["checks"][name] = dict(info, ok=oks[name], seconds=round(time.time() - t1))
        print(json.dumps({name: oks[name], "seconds": round(time.time() - t1)}), flush=True)
    report["all_ok"] = all(oks.values())
    report["seconds"] = round(time.time() - t0)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({**oks, "all_ok": report["all_ok"], "seconds": report["seconds"]}))
    return 0 if report["all_ok"] else 1


def ctl(args):
    """G1: SM204's G1 code, other folders."""
    import torch
    snap = "snapshots/users-00400"
    f = sm(R5) / "sm223-ctlcheck"
    places = [f / "expertium" / TRACK] + sorted(x / "expertium" / TRACK for x in (f / "attempts").glob("attempt-*"))
    a = next((x for x in places if (x / snap / "snapshot.json").exists()), places[0])
    b = sm(R1) / "sm204-io-lo-p1" / "expertium" / TRACK
    problems, info = [], {}
    if not (a / snap / "snapshot.json").exists():
        problems.append(f"{a / snap} missing (the check ticket did not reach 400 users)")
    else:
        sa, sb = (json.loads((x / snap / "snapshot.json").read_text()) for x in (a, b))
        for k in ("progress_users", "updates", "update_offset_end", "review_presentations", "done_users"):
            if sa.get(k) != sb.get(k):
                problems.append(f"snapshot {k} differs")
        info["snapshot"] = {k: sb.get(k) for k in ("progress_users", "updates", "update_offset_end", "review_presentations")}
        ma, mb = (torch.load(x / snap / "master.pth", map_location="cpu", weights_only=True) for x in (a, b))
        bad = [k for k in mb if k not in ma or not torch.equal(ma[k], mb[k])] + [k for k in ma if k not in mb]
        info["master_tensors"] = len(mb)
        if bad:
            problems.append(f"master.pth differs in {len(bad)} tensors (first {bad[:3]})")
        oa, ob = (torch.load(x / snap / "optimizer.pth", map_location="cpu", weights_only=False) for x in (a, b))
        n, badopt = 0, []

        def walk(x, y, path):
            nonlocal n
            if torch.is_tensor(y):
                n += 1
                if not (torch.is_tensor(x) and x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)):
                    badopt.append(path)
            elif isinstance(y, dict):
                if not isinstance(x, dict) or set(x) != set(y):
                    badopt.append(path + " (keys)")
                    return
                for k in y:
                    walk(x[k], y[k], f"{path}/{k}")
            elif isinstance(y, (list, tuple)):
                if not isinstance(x, (list, tuple)) or len(x) != len(y):
                    badopt.append(path + " (length)")
                    return
                for i, (p, q) in enumerate(zip(x, y)):
                    walk(p, q, f"{path}[{i}]")
            elif x != y:
                badopt.append(path)
        walk(oa, ob, "optimizer")
        info["optimizer_tensors"] = n
        if badopt:
            problems.append(f"optimizer.pth differs at {len(badopt)} places (first {badopt[:3]})")
        k = int(sb["updates"])
        ua, ub = ([json.loads(line) for _, line in zip(range(k), open(x / "updates.jsonl", encoding="utf-8"))] for x in (a, b))
        diff = [i for i, (x, y) in enumerate(zip(ua, ub)) if any(x.get(fld) != y.get(fld) for fld in UPDATE_KEYS)]
        info["updates_compared"] = min(len(ua), len(ub))
        if len(ua) != k or len(ub) != k:
            problems.append(f"update logs hold {len(ua)} / {len(ub)} of {k} updates")
        if diff:
            problems.append(f"{len(diff)} updates differ (first step {ua[diff[0]].get('step')})")
    info["compared_folder"] = str(a)
    out = {"what": "G1: sm223-ctlcheck (wt/sm221-run 5bacb654, the switch's default path, labels only, session inputs) "
                   "vs SM204 arm I's pass 1 (sm204-io-lo-p1, wt/sm179-run) at its 400-user snapshot",
           "ok": not problems, "problems": problems, **info, "update_fields": list(UPDATE_KEYS)}
    path = Path(args.out or HERE / "gpu" / "check-ctl-sm223.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"g1_ok": out["ok"], "problems": problems[:3]}))
    return 0 if out["ok"] else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cpu")
    s.add_argument("--out", default=str(HERE / "check-cpu-sm223.json"))
    s = sub.add_parser("ctl")
    s.add_argument("--out", default=None)
    args = p.parse_args()
    return {"cpu": cpu, "ctl": ctl}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

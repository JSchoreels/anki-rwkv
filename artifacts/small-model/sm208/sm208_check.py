#!/usr/bin/env python
"""Big cool-down without the review type (SM208): the proofs (design.md "Proofs").

  python sm208_check.py cpu [--out check-cpu-sm208.json]      CPU, 4 threads, < 3 GB, a few minutes
  python sm208_check.py ctl [--out gpu/check-ctl-sm208.json]   after the GPU control reproduction ticket (G1)

P0 trees and folders: wt/sm179-run (training, cd220759) and wt/sm206-run (scorer, b4522fe9) are at their commits and
   clean in rwkv/ scripts/ expertium/; SM187's epoch folder was trained in one go (no attempts/, resume.json or
   protocol.prepared.json) and its start / final masters are the committed ones; every prepared folder passes
   sm208_prepare.py pair; SM206's committed CPU proofs of the scorer switch are ALL OK.
P1 the switch off = SM187: (a) the control-check folder's decay.json and protocol.json equal SM187's except the
   folder's own control_dir and a byte copy of the same start (pair); (b) with the code of wt/sm179-run, SM187's own
   folder and the control-check folder give, on every update (users 8632, 5625, 5984, 3 updates each, 1,024-review
   windows, 2 strided lanes with carried state, the folders' own schedule and fresh AdamW), the same batch (user,
   offset, reviews, seed, input sha256, label sha256), loss (float hex), learning rate and gradients (sha256 of all).
P2 the switch on = only column 22 zeroed, on every row, in training: (a) the arm's loss and every gradient equal, bit
   for bit and on every update (the optimizer steps included), those of the control model (architecture "fork")
   fed the same batches with column 22 set to 0 by hand on every row; (b) the arm with column 22 replaced by random
   values gives the same loss and gradients bit for bit (the column is not read at all); (c) the arm's gradient on
   features2card.0.weight[:, 22] is exactly 0 on every update, the other columns' is not; (d) the raw batches are
   SM187's (same input and label sha256), column 22 is non-zero on many rows of them, and the arm's loss differs from
   SM187's (the change bites).
P3 everything else unchanged: the arm folder differs from SM187's in options.architecture only (pair); the arm's
   variant equals "fork" in every field but zero_features (and its name); same state-dict keys and shapes (a
   strict load of SM187's start), same parameter count; no teacher in either (no distillation option, Teacher not
   loaded); same learning-rate schedule (per update) and same labels.
P4 data separation: the training users are SM187's 5,001 users (ids 5000-10000); the 732 set and the Big decisive
   users (users-decisive-big.json, SM187's copy) are all < 5000, disjoint from them and from each other; no evaluation,
   proof or smoke user is a sealed final-test user (artifacts/accuracy/tiers.json); the Big training users that are
   sealed are reported (inherited from the fork's training range; nothing is evaluated on them).
P5 report selftest (sm208_report.py selftest): the statistic on committed rows reproduces SM187's result (both sets)
   and SM206's evaluation-only zeroing of SM187.
G1 (GPU, `ctl`): sm208-big-ctlcheck (SM187's epoch unchanged, wt/sm179-run) trained to its 400-user snapshot must equal
   SM187's own epoch at that snapshot bit for bit: every master.pth and optimizer.pth tensor, the snapshot counters and
   done users, and the per-update log (step, user, offset, reviews, seed, loss, gradient norm, labels, learning rate).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = Path("C:/Users/jonat/workspace/anki-rwkv")
R1, R1_COMMIT = W / "sm179-run", "cd220759"
R2, R2_COMMIT = W / "sm206-run", "b4522fe9"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
RS = R1 / "artifacts/small-model"
SRC = RS / "sm187-big-ses"
TRACK = "big-showtime"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive-big.json"
USERSDEC_SHA = "d57b43f166ed95bd5337dbabf32e68f2780085dbd90ff377530d1dce483beca8"
WORK = W / "sm208/work/sm208-check"
PROOF_USERS = [8632, 5625, 5984]
SMOKE_USERS = {2388, 4676, 1712}
SNAP = "snapshots/users-00400"
STEP_KEYS = ("user", "offset", "reviews", "seed", "start_sha256", "labels_sha256", "loss_hex", "lr", "grad_sha256")


def git(tree, *a):
    return subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True).stdout.strip()


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                          "SM11_INPUTS", "RWKV_NO_JIT", "PYTORCH_JIT", "SM206_ZERO_INPUTS")}
    e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8", RWKV_DELETED_CARDS="neighbour",
             SM179_INPUTS="session", CUDA_VISIBLE_DEVICES="")
    return e


def users_of(path):
    d = json.loads(Path(path).read_text())
    return [int(u) for u in (d["users"] if isinstance(d, dict) else d)]


def updates(folder, mode, name):
    out = WORK / f"updates-{name}.json"
    cmd = [PY, "-X", "utf8", str(HERE / "sm208_updates.py"), "--tree", str(R1), "--folder", str(folder),
           "--users", ",".join(map(str, PROOF_USERS)), "--chunk", "1024", "--steps", "3", "--input", mode, "--out", str(out)]
    r = subprocess.run(cmd, env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"updates-{name}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"{name}: exit {r.returncode}: {r.stderr[-2000:]}")
    return json.loads(out.read_text())


def same(a, b, keys):
    return len(a) == len(b) >= 6 and all(x[k] == y[k] for x, y in zip(a, b) for k in keys)


def pair():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm208_prepare.py"), "pair"], capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def p0():
    import hashlib

    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    trees = {}
    for tree, want in ((R1, R1_COMMIT), (R2, R2_COMMIT)):
        trees[tree.name] = {"head": git(tree, "rev-parse", "--short=8", "HEAD"), "want": want,
                            "dirty": git(tree, "status", "--porcelain", "rwkv", "scripts", "expertium")}
    resumed = [f for f in ("attempts", "resume.json", "protocol.prepared.json") if (SRC / f).exists()]
    shas = {"start": sha(SRC / "start/master.pth"), "final": sha(SRC / "expertium" / TRACK / "master.pth"),
            "users_decisive_big": sha(USERSDEC)}
    want = {"start": "90b0fe838da046d3e174a9b8d023f700b090a80058847300ed4db4f6555b3009",
            "final": "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e", "users_decisive_big": USERSDEC_SHA}
    sm206 = json.loads(subprocess.run(["git", "-C", str(REPO), "show", "origin/sm206:artifacts/small-model/sm206/check-cpu-sm206.json"],
                                      capture_output=True, text=True, check=True).stdout)
    pr = pair()
    res = {"trees": trees, "sm187_resumed_markers": resumed, "sha256": shas, "sha256_want": want, "pair": pr,
           "sm206_cpu_proofs_all_ok": sm206.get("all_ok"),
           "sm187_result_status": json.loads((SRC / "expertium" / TRACK / "result.json").read_text()).get("status")}
    res["ok"] = (all(t["head"] == t["want"] and not t["dirty"] for t in trees.values()) and not resumed and shas == want
                 and pr["pair_ok"] and {"sm208-big-ctlcheck", "sm208-big-z22"} <= set(pr["folders"])
                 and sm206.get("all_ok") is True and res["sm187_result_status"] == "complete")
    return res["ok"], res


def p123():
    src = updates(SRC, "plain", "sm187")
    ctl = updates(RS / "sm208-big-ctlcheck", "plain", "ctlcheck")
    arm = updates(RS / "sm208-big-z22", "plain", "z22")
    ctlz = updates(RS / "sm208-big-ctlcheck", "zero22", "ctlcheck-zero22")
    armn = updates(RS / "sm208-big-z22", "noise22", "z22-noise22")
    S, C, A, CZ, AN = (x["steps"] for x in (src, ctl, arm, ctlz, armn))
    res = {}
    pr = pair()["folders"]
    a1 = pr["sm208-big-ctlcheck"]["ok"] and pr["sm208-big-ctlcheck"]["changed_options"] == [] and pr["sm208-big-ctlcheck"]["rows_order_equal"]
    b1 = same(S, C, STEP_KEYS) and src["architecture"] == ctl["architecture"] == "fork" and src["teacher"] is None and ctl["teacher"] is None
    res["P1"] = {"ok": bool(a1 and b1), "a_pair": pr["sm208-big-ctlcheck"], "b_updates_equal": b1, "updates": len(S),
                 "fields": list(STEP_KEYS), "first_loss_hex": S[0]["loss_hex"], "first_grad_sha256": S[0]["grad_sha256"],
                 "losses": [round(s["loss"], 6) for s in S]}
    fz = ("loss_hex", "grad_sha256", "lr", "user", "offset", "reviews", "seed")
    a2 = same(A, CZ, fz) and all(s["fed_col22_abs_max"] == 0.0 and s["fed_other_cols_equal_start"] for s in CZ)
    b2 = same(A, AN, fz) and all(s["fed_col22_abs_max"] > 0 and s["fed_other_cols_equal_start"] for s in AN)
    c2 = all(s["grad_w_col22_abs_sum"] == 0.0 and s["grad_w_other_cols_abs_sum"] > 0 for s in A) \
        and all(s["grad_w_col22_abs_sum"] > 0 for s in S)
    d2 = (same(A, S, ("user", "offset", "reviews", "seed", "start_sha256", "labels_sha256", "lr"))
          and all(s["start_col22_nonzero_rows"] > 0 for s in S) and any(x["loss_hex"] != y["loss_hex"] for x, y in zip(A, S)))
    res["P2"] = {"ok": bool(a2 and b2 and c2 and d2), "a_arm_equals_control_fed_col22_zero": a2,
                 "b_arm_ignores_col22_values": b2, "c_grad_col22_zero": c2, "d_same_batches_change_bites": d2,
                 "updates": len(A), "arm_losses": [round(s["loss"], 6) for s in A],
                 "sm187_losses": [round(s["loss"], 6) for s in S],
                 "col22_nonzero_rows_per_update": [s["start_col22_nonzero_rows"] for s in S],
                 "rows_per_update": [s["start_rows"] for s in S],
                 "col22_values_max_abs": max(s["fed_col22_abs_max"] for s in S),
                 "arm_grad_col22_abs_sum": [s["grad_w_col22_abs_sum"] for s in A],
                 "sm187_grad_col22_abs_sum": [s["grad_w_col22_abs_sum"] for s in S]}
    za = pr["sm208-big-z22"]
    va, vs = dict(arm["variant"]), dict(src["variant"])
    diff_fields = sorted(k for k in set(va) | set(vs) if va.get(k) != vs.get(k))
    da, ds = dict(arm["describe"]), dict(src["describe"])
    for d in (da, ds):
        d.pop("architecture", None)
        d.get("state_carry", {}).pop("stats", None)
    a3 = (za["ok"] and za["changed_options"] == ["architecture"] and za["rows_order_equal"]
          and diff_fields == ["name", "zero_features"] and arm["variant_base_equal_fork"]
          and arm["state_dict"] == src["state_dict"] and arm["model_zero_features"] == [22] and src["model_zero_features"] == []
          and arm["teacher"] is None and src["teacher"] is None and "distillation" not in da and da == ds
          and all(x["lr"] == y["lr"] and x["labels_sha256"] == y["labels_sha256"] for x, y in zip(A, S)))
    res["P3"] = {"ok": bool(a3), "pair": za, "variant_fields_differing": diff_fields, "arm_variant": va,
                 "state_dict_equal": arm["state_dict"] == src["state_dict"], "teacher": [arm["teacher"], src["teacher"]],
                 "describe_without_architecture_equal": da == ds, "describe_arm": arm["describe"],
                 "parameters": [arm["describe"]["architecture"]["parameters"], src["describe"]["architecture"]["parameters"]]}
    return res


def p4():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    sealed = set(tiers["final"]["final_test_users"])
    train = [r["user_id"] for r in json.loads((SRC / "protocol.json").read_text())["rows"]]
    arm_train = [r["user_id"] for r in json.loads((RS / "sm208-big-z22" / "protocol.json").read_text())["rows"]]
    s732, sdec = set(users_of(USERS732)), set(users_of(USERSDEC))
    t = set(train)
    res = {"training_users": len(t), "training_range": [min(t), max(t)], "arm_training_users_equal": arm_train == train,
           "set_732": len(s732), "decisive_big": len(sdec), "max_eval_id": max(s732 | sdec),
           "train_and_732": len(t & s732), "train_and_decisive": len(t & sdec), "732_and_decisive": len(s732 & sdec),
           "732_and_sealed": len(s732 & sealed), "decisive_and_sealed": len(sdec & sealed),
           "proof_smoke_users_and_sealed": len((set(PROOF_USERS) | SMOKE_USERS) & sealed),
           "report_only_big_training_users_sealed": len(t & sealed)}
    res["ok"] = (len(t) == 5001 and t <= set(range(5000, 10001))
                 and res["arm_training_users_equal"] and len(sdec) == 765 and len(s732) == 723 and res["max_eval_id"] < 5000
                 and res["train_and_732"] == res["train_and_decisive"] == res["732_and_decisive"] == 0
                 and res["732_and_sealed"] == res["decisive_and_sealed"] == res["proof_smoke_users_and_sealed"] == 0)
    return res["ok"], res


def p5():
    r = subprocess.run([PY, "-X", "utf8", str(HERE / "sm208_report.py"), "selftest"], capture_output=True, text=True)
    d = json.loads(r.stdout)
    return d["selftest_ok"] and r.returncode == 0, d


def cpu(args):
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report = {"checks": {}}
    ok0, report["checks"]["P0"] = p0()
    t1 = time.time()
    r = p123()
    for k in ("P1", "P2", "P3"):
        report["checks"][k] = dict(r[k], seconds=round(time.time() - t1))
    ok4, report["checks"]["P4"] = p4()
    ok5, report["checks"]["P5"] = p5()
    report["checks"]["P5"] = {"ok": ok5, **report["checks"]["P5"]}
    oks = {k: bool(v["ok"]) for k, v in report["checks"].items()}
    report["all_ok"] = all(oks.values())
    report["seconds"] = round(time.time() - t0)
    report["summary"] = oks
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({**oks, "all_ok": report["all_ok"], "seconds": report["seconds"]}))
    return 0 if report["all_ok"] else 1


UPDATE_KEYS = ("step", "user_id", "offset", "reviews", "seed", "loss", "gradient_norm", "curve_labels", "instant_labels", "lr")


def ctl(args):
    """G1: the control reproduction check (SM187's sm187_check.ctl at the 400-user snapshot, source = SM187's epoch)."""
    import torch

    def first_with_snapshot(f):
        places = [f / "expertium" / TRACK] + sorted(x / "expertium" / TRACK for x in (f / "attempts").glob("attempt-*"))
        return next((x for x in places if (x / SNAP / "snapshot.json").exists()), places[0])
    a = first_with_snapshot(RS / "sm208-big-ctlcheck")
    b = SRC / "expertium" / TRACK
    problems, info = [], {}
    if not (b / SNAP / "snapshot.json").exists():
        raise SystemExit(f"SM187 has no {SNAP}")
    if not (a / SNAP / "snapshot.json").exists():
        problems.append(f"{a / SNAP} missing (the check ticket did not reach 400 users)")
    else:
        sa, sb = (json.loads((x / SNAP / "snapshot.json").read_text()) for x in (a, b))
        for k in ("progress_users", "updates", "update_offset_end", "review_presentations", "done_users"):
            if sa.get(k) != sb.get(k):
                problems.append(f"snapshot {k} differs")
        info["snapshot"] = {k: sb.get(k) for k in ("progress_users", "updates", "update_offset_end", "review_presentations")}
        ma, mb = (torch.load(x / SNAP / "master.pth", map_location="cpu", weights_only=True) for x in (a, b))
        bad = [k for k in mb if k not in ma or not torch.equal(ma[k], mb[k])] + [k for k in ma if k not in mb]
        info["master_tensors"] = len(mb)
        if bad:
            problems.append(f"master.pth differs in {len(bad)} tensors (first {bad[:3]})")
        oa, ob = (torch.load(x / SNAP / "optimizer.pth", map_location="cpu", weights_only=False) for x in (a, b))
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
        diff = [i for i, (x, y) in enumerate(zip(ua, ub)) if any(x.get(f) != y.get(f) for f in UPDATE_KEYS)]
        info["updates_compared"] = min(len(ua), len(ub))
        if len(ua) != k or len(ub) != k:
            problems.append(f"update logs hold {len(ua)} / {len(ub)} of {k} updates")
        if diff:
            problems.append(f"{len(diff)} updates differ (first step {ua[diff[0]].get('step')})")
    info["compared_folder"] = str(a)
    info["source_folder"] = str(b)
    out = {"what": "G1: sm208-big-ctlcheck (run tree cd220759, session inputs, switch off) vs SM187's epoch "
                   "(sm187-big-ses) at its 400-user snapshot", "ok": not problems, "problems": problems, **info,
           "update_fields": list(UPDATE_KEYS)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"g1_ok": out["ok"], "problems": problems[:3]}))
    return 0 if out["ok"] else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--out", default=str(HERE / "check-cpu-sm208.json"))
    c = sub.add_parser("ctl")
    c.add_argument("--out", default=str(HERE / "gpu" / "check-ctl-sm208.json"))
    args = p.parse_args()
    return cpu(args) if args.cmd == "cpu" else ctl(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Labels-only cool-down (SM203): the proofs (design.md "Proofs").

  python sm203_check.py cpu [--out check-cpu-sm203.json]     CPU, 4 threads, < 4 GB, a few minutes
  python sm203_check.py ctl [--out gpu/check-ctl-sm203.json] after the GPU control reproduction ticket G1 (CPU, seconds)

K0 no code change: the cool-down run tree (wt/sm179-run) is SM183's (cd220759) and clean, the extra-pass / scorer run
   tree (wt/sm195-run) is SM197's (7b7a86c7) and clean; SM183's two passes were not resumed; the prepared folders
   equal SM183's of the same pass except the allowed fields (sm203_prepare.py pair: the labels-only arm differs only by
   the removed distillation block, its own control folder and a byte copy of the same start).
K1 the teacher is off in the labels-only arm, on the real trainer path (CatchUp, the folders' options, the cool-down's
   decaying schedule, session inputs, 256-review windows, users 4745 and 2308, 3 updates each, fresh Muon):
   (a) labels-only: no teacher loaded, every update's loss equals model.get_loss(batch) (hard labels, no kd_mix) bit
       for bit; (b) teacher (SM183's options, the ctlcheck folder): the teacher is loaded and mixes alpha 0.5 (its
       decay_alpha: the cool-down decays from its first update, as in SM183's run), its loss differs from the plain loss,
       and with alpha 0 the same targets give the plain loss (within 1e-6 relative: the teacher term is exactly the
       target mix); (c) both arms see the same batches (model-input sha256 equal per update) and, before any step,
       the same plain loss bit for bit.
K2 user lists vs artifacts/accuracy/tiers.json: the cool-down's 8,000 users are the final-tier training users, the
   extra pass's 5,000 users are the gate training users; no overlap of either with the 732 set, the decisive users or
   the sealed final-test users; no smoke user is sealed.
K3 the report's statistic: SM197's committed rows give SM197's numbers (sm203_report.py selftest).
G1 control reproduction (GPU, `ctl`): sm203-th-ctlcheck (SM183's pass 1 unchanged, teacher on, run tree cd220759)
   trained to its first periodic snapshot (400 users) must equal SM183's own pass 1 at that snapshot bit for bit:
   every master.pth tensor, every optimizer.pth state tensor, the snapshot counters and done users, and the per-update
   log (user, offset, reviews, seed, loss, gradient norm, labels, learning rate) up to it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = Path("C:/Users/jonat/workspace/anki-rwkv")
RUN = W / "sm179-run"
RUN_COMMIT = "cd220759"
PASS = W / "sm195-run"
PASS_COMMIT = "7b7a86c7"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
RS = RUN / "artifacts/small-model"
TRACK = "E89-F65e-F77a"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm203/work/sm203-check"
SMOKE_USERS = {6810, 4745, 2308, 2388, 4676, 1712}


def git(tree, *a):
    return subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True).stdout.strip()


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                          "SM11_INPUTS")}
    e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8", RWKV_DELETED_CARDS="neighbour",
             SM179_INPUTS="session")
    return e


def k0():
    res = {"run_tree": {"head": git(RUN, "rev-parse", "--short=8", "HEAD"),
                        "dirty": git(RUN, "status", "--porcelain", "rwkv", "scripts", "expertium")},
           "pass_tree": {"head": git(PASS, "rev-parse", "--short=8", "HEAD"),
                         "dirty": git(PASS, "status", "--porcelain", "rwkv", "scripts", "expertium")}}
    resumed = {f: (RS / f / "attempts").exists() or (RS / f / "protocol.prepared.json").exists()
               for f in ("sm183-th-ses-p1", "sm183-th-ses-p2")}
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm203_prepare.py"), "pair", "--root", str(RUN)],
                       capture_output=True, text=True)
    res["pair"] = json.loads(p.stdout.strip().splitlines()[-1])
    res["sm183_passes_resumed"] = resumed
    res["ok"] = (res["run_tree"]["head"] == RUN_COMMIT and not res["run_tree"]["dirty"]
                 and res["pass_tree"]["head"] == PASS_COMMIT and not res["pass_tree"]["dirty"]
                 and not any(resumed.values()) and res["pair"]["ok"]
                 and {"sm203-th-lo-p1", "sm203-th-ctlcheck"} <= set(res["pair"]["folders"]))
    return res


def updates(folder, name):
    out = WORK / f"updates-{name}.json"
    cmd = [PY, "-X", "utf8", str(HERE / "sm203_updates.py"), "--tree", str(RUN), "--folder", str(RS / folder),
           "--users", "4745,2308", "--out", str(out)]
    r = subprocess.run(cmd, env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"updates-{name}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"{name}: exit {r.returncode}: {r.stderr[-2000:]}")
    return json.loads(out.read_text())


def k1():
    lo = updates("sm203-th-lo-p1", "labels-only")
    te = updates("sm203-th-ctlcheck", "teacher")
    a_steps, t_steps = lo["steps"], te["steps"]
    a = {"teacher": lo["teacher"],
         "no_teacher_every_update": all(not s["teacher_loaded"] and s["kd_alpha"] is None for s in a_steps),
         "loss_equals_plain_bitwise": all(s["loss_hex"] == s["plain"]["average_loss"].hex() for s in a_steps),
         "terms_equal_plain": all(s["terms"] == s["plain"] for s in a_steps),
         "updates": len(a_steps), "losses": [round(s["loss"], 6) for s in a_steps],
         "terms_first_update": a_steps[0]["terms"] if a_steps else None,
         "finite": all(s["weights_finite"] for s in a_steps)}
    a["ok"] = (a["teacher"] is None and a["no_teacher_every_update"] and a["loss_equals_plain_bitwise"]
               and a["terms_equal_plain"] and a["updates"] >= 6 and a["finite"])
    rel0 = [abs(s["alpha0"]["average_loss"] / s["plain"]["average_loss"] - 1) for s in t_steps]
    diff = [abs(s["loss"] - s["plain"]["average_loss"]) for s in t_steps]
    b = {"teacher": te["teacher"], "teacher_every_update": all(s["teacher_loaded"] for s in t_steps),
         "kd_alpha": sorted({s["kd_alpha"] for s in t_steps}),
         "teacher_loss_minus_plain": [round(s["loss"] - s["plain"]["average_loss"], 6) for s in t_steps],
         "alpha0_vs_plain_rel_max": max(rel0) if rel0 else None,
         "terms_first_update": {"trainer (teacher mix)": t_steps[0]["terms"], "plain (hard labels)": t_steps[0]["plain"],
                                "alpha 0": t_steps[0]["alpha0"]} if t_steps else None,
         "updates": len(t_steps), "finite": all(s["weights_finite"] for s in t_steps)}
    b["ok"] = (b["teacher"] is not None and b["teacher_every_update"] and b["kd_alpha"] == [0.5]
               and min(diff) > 1e-5 and b["alpha0_vs_plain_rel_max"] <= 1e-6 and b["updates"] >= 6 and b["finite"])
    c = {"same_batches": len(a_steps) == len(t_steps) and all(
             (x["user"], x["offset"], x["reviews"], x["seed"], x["start_sha256"]) ==
             (y["user"], y["offset"], y["reviews"], y["seed"], y["start_sha256"]) for x, y in zip(a_steps, t_steps)),
         "first_update_plain_equal_bitwise": bool(a_steps and t_steps and
                                                  a_steps[0]["plain"]["average_loss"].hex() == t_steps[0]["plain"]["average_loss"].hex())}
    c["ok"] = c["same_batches"] and c["first_update_plain_equal_bitwise"]
    return a["ok"] and b["ok"] and c["ok"], {"a_labels_only": a, "b_teacher": b, "c_same_batches": c}


def k2():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    final_train = set(tiers["final"]["train_users"])
    gate_train = set(tiers["gate"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    cool = {r["user_id"] for r in json.loads((RS / "sm203-th-lo-p1" / "protocol.json").read_text())["rows"]}
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    res = {"cooldown_users": len(cool), "cooldown_equals_final_train": cool == final_train,
           "gate_train_in_final_train": gate_train <= final_train, "set_732": len(s732), "decisive": len(sdec),
           "sealed": len(sealed),
           "cooldown_and_732": len(cool & s732), "cooldown_and_decisive": len(cool & sdec),
           "cooldown_and_sealed": len(cool & sealed), "gate_and_732": len(gate_train & s732),
           "gate_and_decisive": len(gate_train & sdec), "gate_and_sealed": len(gate_train & sealed),
           "732_and_sealed": len(s732 & sealed), "decisive_and_sealed": len(sdec & sealed),
           "smoke_users_and_sealed": len(SMOKE_USERS & sealed), "smoke_training_user_6810_in_gate": 6810 in gate_train,
           "decisive_sha256": hashlib.sha256(USERSDEC.read_bytes()).hexdigest()}
    zero = ("cooldown_and_732", "cooldown_and_decisive", "cooldown_and_sealed", "gate_and_732", "gate_and_decisive",
            "gate_and_sealed", "732_and_sealed", "decisive_and_sealed", "smoke_users_and_sealed")
    res["ok"] = (all(res[k] == 0 for k in zero) and res["cooldown_equals_final_train"] and res["gate_train_in_final_train"]
                 and res["smoke_training_user_6810_in_gate"])
    return res["ok"], res


def k3():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm203_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    out = json.loads(p.stdout.strip().splitlines()[-1])
    return p.returncode == 0 and out["ok"], out


def cpu(args):
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report, oks = {"checks": {}}, {}
    for name, fn in (("K0", lambda: (lambda r: (r["ok"], r))(k0())), ("K1", k1), ("K2", k2), ("K3", k3)):
        t1 = time.time()
        oks[name], info = fn()
        report["checks"][name] = dict(info, ok=oks[name], seconds=round(time.time() - t1))
        print(json.dumps({name: oks[name], "seconds": round(time.time() - t1)}), flush=True)
    report["all_ok"] = all(oks.values())
    report["seconds"] = round(time.time() - t0)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({**oks, "all_ok": report["all_ok"], "seconds": report["seconds"]}))
    return 0 if report["all_ok"] else 1


UPDATE_KEYS = ("step", "user_id", "offset", "reviews", "seed", "loss", "gradient_norm", "curve_labels", "instant_labels", "lr")


def ctl(args):
    """G1: the control reproduction check (SM183's G0 code, other folders)."""
    import torch
    snap = "snapshots/users-00400"
    f = RS / "sm203-th-ctlcheck"
    places = [f / "expertium" / TRACK] + sorted(x / "expertium" / TRACK for x in (f / "attempts").glob("attempt-*"))
    a = next((x for x in places if (x / snap / "snapshot.json").exists()), places[0])
    b = RS / "sm183-th-ses-p1" / "expertium" / TRACK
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
    out = {"what": "G1: sm203-th-ctlcheck (run tree cd220759, teacher on, session inputs) vs SM183's pass 1 "
                   "(sm183-th-ses-p1) at its 400-user snapshot",
           "ok": not problems, "problems": problems, **info, "update_fields": list(UPDATE_KEYS)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"g1_ok": out["ok"], "problems": problems[:3]}))
    return 0 if out["ok"] else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--out", default=str(HERE / "check-cpu-sm203.json"))
    c = sub.add_parser("ctl")
    c.add_argument("--out", default=str(HERE / "gpu" / "check-ctl-sm203.json"))
    args = p.parse_args()
    return cpu(args) if args.cmd == "cpu" else ctl(args)


if __name__ == "__main__":
    sys.exit(main())

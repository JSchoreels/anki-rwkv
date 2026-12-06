#!/usr/bin/env python
"""Labels-only cool-down for the Small Instant-Only (SM205): the proofs (design.md "Proofs").

  python sm205_check.py cpu [--out check-cpu-sm205.json]            CPU, 4 threads, < 4 GB, a few minutes
  python sm205_check.py ctl [--out gpu/check-ctl-io-sm205.json]     after the GPU control check ticket (G1)

P0 trees and folders: wt/sm179-run is SM185's run tree (cd220759) and clean in rwkv/ scripts/ expertium/; wt/sm195-run
   (scorer) is SM197's (7b7a86c7) and clean; SM185's two Small Instant-Only cool-down passes with session inputs
   (sm185-io-ses-p1 / -p2) were not resumed; every prepared folder equals SM185's folder of the same pass except the
   arm's change (sm205_prepare.py pair). SM205 changes no code: the arm runs SM185's run tree unchanged.
P1 the default path is bit-identical: the control-check folder (SM185's options as prepared by sm205_prepare.py, teacher
   SM99 on) and SM185's own pass-1 folder give, with the code of wt/sm179-run, the same batches, the same loss (float
   hex), the same loss terms, the same plain / alpha-0 / teacher losses and the same gradients (sha256 of every
   gradient) on every update, and the same teacher description.
P2 the arm, the Small Instant-Only labels-only cool-down: (a) no teacher; every update's loss and terms equal
   model.get_loss(batch) (hard labels) bit for bit; (b) SM185's options: the teacher (SM99 replay) mixes alpha 0.5,
   the loss differs from the plain loss, alpha 0 gives the plain loss (within 1e-6 relative); (c) same batches, same
   plain loss before any step; (d) the curve terms carry weight 0 in this model (curve_loss_weight 0.0): the loss is
   the instant term alone.
P4 user lists vs artifacts/accuracy/tiers.json: the cool-down users are the 8,000 final-tier training users; no overlap
   with the 732 set, the decisive users or the sealed final-test users; no proof or smoke user is sealed.
P5 the report's statistic reproduces committed rows (sm205_report.py selftest): SM197's Small Instant-Only + extra pass
   vs SM185 (-0.186% [-0.224, -0.155] 732 REF, -0.185% [-0.223, -0.154] 732 F6, -0.168% [-0.206, -0.139] decisive REF)
   and SM185's session arm vs its matched control (-0.619% [-0.743, -0.505], 732 REF).
G1 (GPU, `ctl`): sm205-io-ctlcheck (wt/sm179-run), SM185's pass 1 unchanged (teacher on), trained to the first 400-user
   snapshot, must equal SM185's own pass 1 (sm185-io-ses-p1) at that snapshot bit for bit: every master.pth and
   optimizer.pth tensor, the snapshot counters and done users, and the per-update log.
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
R1, R1_COMMIT = W / "sm179-run", "cd220759"
R2, R2_COMMIT = W / "sm195-run", "7b7a86c7"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
TRACK = "E89-F65e-F77a"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm205/work/sm205-check"
PROOF_USERS = {4745, 2308}
SMOKE_USERS = {2388, 4676, 1712}


def sm(tree):
    return tree / "artifacts" / "small-model"


def git(tree, *a):
    return subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True).stdout.strip()


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                          "SM11_INPUTS", "RWKV_NO_JIT")}
    e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8", RWKV_DELETED_CARDS="neighbour",
             SM179_INPUTS="session")
    return e


def p0():
    trees = {}
    for tree, want in ((R1, R1_COMMIT), (R2, R2_COMMIT)):
        trees[tree.name] = {"head": git(tree, "rev-parse", "--short=8", "HEAD"),
                            "dirty": git(tree, "status", "--porcelain", "rwkv", "scripts", "expertium"), "want": want}
    resumed = {f"sm185-io-ses-p{p}": (sm(R1) / f"sm185-io-ses-p{p}" / "attempts").exists()
               or (sm(R1) / f"sm185-io-ses-p{p}" / "protocol.prepared.json").exists()
               or (sm(R1) / f"sm185-io-ses-p{p}" / "resume.json").exists() for p in (1, 2)}
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm205_prepare.py"), "pair"], capture_output=True, text=True)
    pair = json.loads(p.stdout.strip().splitlines()[-1])
    res = {"trees": trees, "sm185_passes_resumed": resumed, "pair": pair}
    res["ok"] = (all(t["head"] == t["want"] and not t["dirty"] for t in trees.values())
                 and not any(resumed.values()) and pair["ok"]
                 and {"sm205-io-lo-p1", "sm205-io-ctlcheck"} <= set(pair["folders"]))
    return res["ok"], res


_runs = {}


def updates(tree, folder):
    key = (tree.name, folder)
    if key in _runs:
        return _runs[key]
    f = sm(R1) / folder
    out = WORK / f"updates-{folder}-{tree.name}.json"
    cmd = [PY, "-X", "utf8", str(HERE / "sm205_updates.py"), "--tree", str(tree), "--folder", str(f),
           "--users", ",".join(map(str, sorted(PROOF_USERS, reverse=True))), "--out", str(out)]
    r = subprocess.run(cmd, env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"updates-{folder}-{tree.name}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"{folder} on {tree.name}: exit {r.returncode}: {r.stderr[-2000:]}")
    _runs[key] = json.loads(out.read_text())
    return _runs[key]


SAME = ("user", "offset", "reviews", "seed", "start_sha256", "loss_hex", "terms", "plain", "alpha0", "both",
        "grad_sha256", "kd_alpha")


def p1():
    a, b = updates(R1, "sm185-io-ses-p1"), updates(R1, "sm205-io-ctlcheck")
    sa, sb = a["steps"], b["steps"]
    diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if any(x.get(k) != y.get(k) for k in SAME)]
    res = {"updates": [len(sa), len(sb)], "differing_updates": diff,
           "teacher_describe_equal": a["teacher"] == b["teacher"], "teacher": b["teacher"],
           "fields_compared": list(SAME), "first_loss_hex": sa[0]["loss_hex"] if sa else None,
           "grad_sha256_first": [sa[0]["grad_sha256"], sb[0]["grad_sha256"]] if sa and sb else None,
           "trainer_loss_equals_teacher_mix_bitwise": all(s["loss_hex"] == s["both"]["average_loss"].hex() for s in sb)}
    res["ok"] = (len(sa) == len(sb) >= 6 and not diff and res["teacher_describe_equal"] and a["teacher"] is not None)
    return res["ok"], res


def same_batches(a_steps, t_steps):
    c = {"same_batches": len(a_steps) == len(t_steps) and all(
             (x["user"], x["offset"], x["reviews"], x["seed"], x["start_sha256"]) ==
             (y["user"], y["offset"], y["reviews"], y["seed"], y["start_sha256"]) for x, y in zip(a_steps, t_steps)),
         "first_update_plain_equal_bitwise": bool(a_steps and t_steps and
                                                  a_steps[0]["plain"]["average_loss"].hex() == t_steps[0]["plain"]["average_loss"].hex())}
    c["ok"] = c["same_batches"] and c["first_update_plain_equal_bitwise"]
    return c


def p2():
    lo, te = updates(R1, "sm205-io-lo-p1"), updates(R1, "sm205-io-ctlcheck")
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
    c = same_batches(a_steps, t_steps)
    # (d) curve weight 0: the loss is the instant term alone (curve terms are computed but multiplied by 0)
    gap = [abs(s["terms"]["average_loss"] - s["terms"]["imm_avg"]) for s in a_steps + t_steps]
    d = {"curve_loss_weight": json.loads((sm(R1) / "sm205-io-lo-p1" / "decay.json").read_text())["options"].get("curve_loss_weight"),
         "max_abs_loss_minus_instant_term": max(gap) if gap else None}
    d["ok"] = d["curve_loss_weight"] == 0.0 and d["max_abs_loss_minus_instant_term"] is not None \
        and d["max_abs_loss_minus_instant_term"] <= 1e-6
    ok = a["ok"] and b["ok"] and c["ok"] and d["ok"]
    return ok, {"a_labels_only": a, "b_teacher": b, "c_same_batches": c, "d_instant_only_loss": d}


def p4():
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
    for tree, folder in ((R1, "sm205-io-lo-p1"),):
        cool = {r["user_id"] for r in json.loads((sm(tree) / folder / "protocol.json").read_text())["rows"]}
        res[folder] = {"users": len(cool), "equals_final_train": cool == final_train, "and_732": len(cool & s732),
                       "and_decisive": len(cool & sdec), "and_sealed": len(cool & sealed)}
    res["ok"] = (all(res[k] == 0 for k in zero) and res["proof_users_in_final_train"]
                 and all(res[f]["equals_final_train"] and res[f]["and_732"] == res[f]["and_decisive"] == res[f]["and_sealed"] == 0
                         for f in ("sm205-io-lo-p1",)))
    return res["ok"], res


def p5():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm205_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    out = json.loads(p.stdout.strip().splitlines()[-1])
    return p.returncode == 0 and out["ok"], out


def cpu(args):
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report, oks = {"checks": {}}, {}
    for name, fn in (("P0", p0), ("P1", p1), ("P2", p2), ("P4", p4), ("P5", p5)):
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
    """G1 (wt/sm179-run): SM203's / SM204's G1 code, SM205's folders."""
    import torch
    snap = "snapshots/users-00400"
    tree = R1
    f = sm(tree) / f"sm205-{args.arm}-ctlcheck"
    places = [f / "expertium" / TRACK] + sorted(x / "expertium" / TRACK for x in (f / "attempts").glob("attempt-*"))
    a = next((x for x in places if (x / snap / "snapshot.json").exists()), places[0])
    b = sm(R1) / f"sm185-{args.arm}-ses-p1" / "expertium" / TRACK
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
    what = ("G1: sm205-io-ctlcheck (wt/sm179-run cd220759, teacher SM99 on, session inputs) vs SM185's Small "
            "Instant-Only pass 1 (sm185-io-ses-p1) at its 400-user snapshot")
    out = {"what": what, "ok": not problems, "problems": problems, **info, "update_fields": list(UPDATE_KEYS)}
    path = Path(args.out or HERE / "gpu" / f"check-ctl-{args.arm}-sm205.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"g1_ok": out["ok"], "arm": args.arm, "problems": problems[:3]}))
    return 0 if out["ok"] else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--out", default=str(HERE / "check-cpu-sm205.json"))
    c = sub.add_parser("ctl")
    c.add_argument("--arm", default="io", choices=("io",))
    c.add_argument("--out", default=None)
    args = p.parse_args()
    return cpu(args) if args.cmd == "cpu" else ctl(args)


if __name__ == "__main__":
    sys.exit(main())

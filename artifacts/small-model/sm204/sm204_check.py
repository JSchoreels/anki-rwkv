#!/usr/bin/env python
"""The teacher only where it helps (SM204): the proofs (design.md "Proofs").

  python sm204_check.py cpu [--out check-cpu-sm204.json]            CPU, 4 threads, < 4 GB, a few minutes
  python sm204_check.py ctl --arm io|th [--out gpu/check-ctl-<arm>-sm204.json]   after a GPU control check ticket

P0 trees and folders: wt/sm179-run is SM183's run tree (cd220759) and clean; wt/sm195-run (scorer) is SM197's
   (7b7a86c7) and clean; wt/sm204-run is at 2c944cef, clean, and differs from cd220759 only in
   scripts/expertium_options.py (the model's loss code expertium/model/variant_model.py is untouched); SM183's four
   cool-down passes were not resumed; every prepared folder equals SM183's folder of the same chain and pass except the
   arm's change (sm204_prepare.py pair).
P1 the default path of wt/sm204-run is bit-identical: on SM183's own options (the control-check folders, teacher on
   both heads, no "heads" key), the real trainer path run with the code of wt/sm179-run and of wt/sm204-run gives the
   same loss (float hex), the same loss terms, the same gradients (sha256 of every gradient) and the same batches on
   every update, for both chains (two-head and Instant-Only).
P2 arm I, the Instant-Only labels-only cool-down (wt/sm179-run): (a) no teacher; every update's loss and terms equal
   model.get_loss(batch) (hard labels) bit for bit; (b) SM183's Instant-Only options: the teacher mixes alpha 0.5, the
   loss differs from the plain loss, alpha 0 gives the plain loss (within 1e-6 relative); (c) same batches, same
   plain loss before any step; (d) the curve terms carry weight 0 in this model (curve_loss_weight 0.0): the loss is
   the instant term alone.
P3 arm C, the teacher on the curve head only (wt/sm204-run): (a) the teacher is loaded with heads "curve" and alpha 0.5
   on every update; the instant target the trainer builds equals F.one_hot(clamp(rating - 1, 0), 4) and the mix
   alpha x it + (1 - alpha) x it equals it bit for bit; (b) the curve terms (curve, raw curve, curve-weight KL) equal
   those of the teacher-on-both-heads loss on the same batch and weights bit for bit, and differ from the hard-label
   curve terms (the teacher still acts on the curve); (c) the instant term equals the hard-label instant term (within
   1e-6 relative: the same target, the soft cross-entropy formula instead of F.cross_entropy) and differs from the
   teacher-mixed instant term; (d) same batches as SM183's options, same plain loss before any step.
P4 user lists vs artifacts/accuracy/tiers.json: both chains' cool-down users are the 8,000 final-tier training users; no
   overlap with the 732 set, the decisive users or the sealed final-test users; no proof or smoke user is sealed.
P5 the report's statistic: SM197's committed rows give SM197's numbers (two heads), SM189's give SM189's arm B
   (instant only) (sm204_report.py selftest).
G1 / G1c (GPU, `ctl`): sm204-io-ctlcheck (wt/sm179-run) / sm204-th-ctlcheck (wt/sm204-run, the default path), SM183's
   pass 1 unchanged, trained to the first 400-user snapshot, must equal SM183's own pass 1 at that snapshot bit for bit:
   every master.pth and optimizer.pth tensor, the snapshot counters and done users, and the per-update log.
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
R4, R4_COMMIT = W / "sm204-run", "2c944cef"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
TRACK = "E89-F65e-F77a"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm204/work/sm204-check"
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
    for tree, want in ((R1, R1_COMMIT), (R2, R2_COMMIT), (R4, R4_COMMIT)):
        trees[tree.name] = {"head": git(tree, "rev-parse", "--short=8", "HEAD"),
                            "dirty": git(tree, "status", "--porcelain", "rwkv", "scripts", "expertium"), "want": want}
    changed = git(R4, "diff", "--name-only", R1_COMMIT, "HEAD").splitlines()
    resumed = {f"sm183-{c}-ses-p{p}": (sm(R1) / f"sm183-{c}-ses-p{p}" / "attempts").exists()
               or (sm(R1) / f"sm183-{c}-ses-p{p}" / "protocol.prepared.json").exists() for c in ("io", "th") for p in (1, 2)}
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm204_prepare.py"), "pair"], capture_output=True, text=True)
    pair = json.loads(p.stdout.strip().splitlines()[-1])
    res = {"trees": trees, "sm204_run_changed_files": changed, "sm183_passes_resumed": resumed, "pair": pair}
    res["ok"] = (all(t["head"] == t["want"] and not t["dirty"] for t in trees.values())
                 and changed == ["scripts/expertium_options.py"] and not any(resumed.values()) and pair["ok"]
                 and {"sm204-io-lo-p1", "sm204-io-ctlcheck", "sm204-th-kc-p1", "sm204-th-ctlcheck"} <= set(pair["folders"]))
    return res["ok"], res


_runs = {}


def updates(tree, folder):
    key = (tree.name, folder)
    if key in _runs:
        return _runs[key]
    f = next(sm(t) / folder for t in (R1, R4) if (sm(t) / folder).exists())
    out = WORK / f"updates-{folder}-{tree.name}.json"
    cmd = [PY, "-X", "utf8", str(HERE / "sm204_updates.py"), "--tree", str(tree), "--folder", str(f),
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
    res = {}
    for folder in ("sm204-th-ctlcheck", "sm204-io-ctlcheck"):
        a, b = updates(R1, folder), updates(R4, folder)
        sa, sb = a["steps"], b["steps"]
        diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if any(x.get(k) != y.get(k) for k in SAME)]
        res[folder] = {"updates": [len(sa), len(sb)], "differing_updates": diff,
                       "teacher_describe_equal": a["teacher"] == b["teacher"],
                       "teacher_heads_key": "heads" in (b["teacher"] or {}),
                       "fields_compared": list(SAME), "first_loss_hex": sa[0]["loss_hex"] if sa else None,
                       "grad_sha256_first": [sa[0]["grad_sha256"], sb[0]["grad_sha256"]] if sa and sb else None}
        res[folder]["ok"] = (len(sa) == len(sb) >= 6 and not diff and res[folder]["teacher_describe_equal"]
                             and not res[folder]["teacher_heads_key"] and a["teacher"] is not None)
    return all(v["ok"] for v in res.values()), res


def same_batches(a_steps, t_steps):
    c = {"same_batches": len(a_steps) == len(t_steps) and all(
             (x["user"], x["offset"], x["reviews"], x["seed"], x["start_sha256"]) ==
             (y["user"], y["offset"], y["reviews"], y["seed"], y["start_sha256"]) for x, y in zip(a_steps, t_steps)),
         "first_update_plain_equal_bitwise": bool(a_steps and t_steps and
                                                  a_steps[0]["plain"]["average_loss"].hex() == t_steps[0]["plain"]["average_loss"].hex())}
    c["ok"] = c["same_batches"] and c["first_update_plain_equal_bitwise"]
    return c


def p2():
    lo, te = updates(R1, "sm204-io-lo-p1"), updates(R1, "sm204-io-ctlcheck")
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
    d = {"curve_loss_weight": json.loads((sm(R1) / "sm204-io-lo-p1" / "decay.json").read_text())["options"].get("curve_loss_weight"),
         "max_abs_loss_minus_instant_term": max(gap) if gap else None}
    d["ok"] = d["curve_loss_weight"] == 0.0 and d["max_abs_loss_minus_instant_term"] is not None \
        and d["max_abs_loss_minus_instant_term"] <= 1e-6
    ok = a["ok"] and b["ok"] and c["ok"] and d["ok"]
    return ok, {"a_labels_only": a, "b_teacher": b, "c_same_batches": c, "d_instant_only_loss": d}


def p3():
    kc, te = updates(R4, "sm204-th-kc-p1"), updates(R4, "sm204-th-ctlcheck")
    k_steps, t_steps = kc["steps"], te["steps"]
    a = {"teacher": kc["teacher"],
         "every_update": all(s["teacher_loaded"] and s["teacher_heads"] == "curve" and s["kd_alpha"] == 0.5
                             for s in k_steps),
         "targets_one_hot": all(s.get("target", {}).get("one_hot_equal") and s["target"].get("mix_is_one_hot")
                                and s["target"].get("curve_unchanged") for s in k_steps),
         "query_rows": [s.get("target", {}).get("query_rows") for s in k_steps]}
    a["ok"] = (a["teacher"] is not None and a["teacher"].get("heads") == "curve" and a["every_update"]
               and a["targets_one_hot"] and len(k_steps) >= 6)
    curve_terms = ("ahead_avg", "ahead_raw_avg", "w_loss_avg")
    b = {"curve_terms_equal_teacher_both_bitwise": all(s["terms"][k] == s["both"][k] for s in k_steps for k in curve_terms),
         "curve_term_minus_plain": [round(s["terms"]["ahead_avg"] - s["plain"]["ahead_avg"], 6) for s in k_steps]}
    b["ok"] = b["curve_terms_equal_teacher_both_bitwise"] and min(abs(x) for x in b["curve_term_minus_plain"]) > 1e-5
    rel = [abs(s["terms"]["imm_avg"] / s["plain"]["imm_avg"] - 1) for s in k_steps]
    c = {"instant_vs_hard_label_rel_max": max(rel), "instant_bitwise_equal_hard_label_updates": sum(r == 0 for r in rel),
         "instant_term_minus_teacher_mixed": [round(s["terms"]["imm_avg"] - s["both"]["imm_avg"], 6) for s in k_steps]}
    c["ok"] = c["instant_vs_hard_label_rel_max"] <= 1e-6 and min(abs(x) for x in c["instant_term_minus_teacher_mixed"]) > 1e-5
    d = same_batches(k_steps, t_steps)
    d["first_update_curve_terms_equal_control_trainer_bitwise"] = bool(
        k_steps and t_steps and all(k_steps[0]["terms"][k] == t_steps[0]["terms"][k] for k in curve_terms))
    d["ok"] = d["ok"] and d["first_update_curve_terms_equal_control_trainer_bitwise"]
    terms = {"arm C trainer": k_steps[0]["terms"], "teacher on both heads (SM183)": k_steps[0]["both"],
             "hard labels (no teacher)": k_steps[0]["plain"]} if k_steps else None
    ok = a["ok"] and b["ok"] and c["ok"] and d["ok"]
    return ok, {"a_switch": a, "b_curve_keeps_teacher": b, "c_instant_hard_labels": c, "d_same_batches": d,
                "terms_first_update": terms}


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
    for tree, folder in ((R1, "sm204-io-lo-p1"), (R4, "sm204-th-kc-p1")):
        cool = {r["user_id"] for r in json.loads((sm(tree) / folder / "protocol.json").read_text())["rows"]}
        res[folder] = {"users": len(cool), "equals_final_train": cool == final_train, "and_732": len(cool & s732),
                       "and_decisive": len(cool & sdec), "and_sealed": len(cool & sealed)}
    res["ok"] = (all(res[k] == 0 for k in zero) and res["proof_users_in_final_train"]
                 and all(res[f]["equals_final_train"] and res[f]["and_732"] == res[f]["and_decisive"] == res[f]["and_sealed"] == 0
                         for f in ("sm204-io-lo-p1", "sm204-th-kc-p1")))
    return res["ok"], res


def p5():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm204_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    out = json.loads(p.stdout.strip().splitlines()[-1])
    return p.returncode == 0 and out["ok"], out


def cpu(args):
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report, oks = {"checks": {}}, {}
    for name, fn in (("P0", p0), ("P1", p1), ("P2", p2), ("P3", p3), ("P4", p4), ("P5", p5)):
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
    """G1 (io, wt/sm179-run) / G1c (th, wt/sm204-run): SM203's G1 code, other folders."""
    import torch
    snap = "snapshots/users-00400"
    tree = R1 if args.arm == "io" else R4
    f = sm(tree) / f"sm204-{args.arm}-ctlcheck"
    places = [f / "expertium" / TRACK] + sorted(x / "expertium" / TRACK for x in (f / "attempts").glob("attempt-*"))
    a = next((x for x in places if (x / snap / "snapshot.json").exists()), places[0])
    b = sm(R1) / f"sm183-{args.arm}-ses-p1" / "expertium" / TRACK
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
    what = {"io": "G1: sm204-io-ctlcheck (wt/sm179-run cd220759, teacher on, session inputs) vs SM183's Instant-Only pass 1 "
                  "(sm183-io-ses-p1) at its 400-user snapshot",
            "th": "G1c: sm204-th-ctlcheck (wt/sm204-run 2c944cef, the switch's default path, teacher on both heads) vs "
                  "SM183's two-head pass 1 (sm183-th-ses-p1) at its 400-user snapshot"}[args.arm]
    out = {"what": what, "ok": not problems, "problems": problems, **info, "update_fields": list(UPDATE_KEYS)}
    path = Path(args.out or HERE / "gpu" / f"check-ctl-{args.arm}-sm204.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"g1_ok": out["ok"], "arm": args.arm, "problems": problems[:3]}))
    return 0 if out["ok"] else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--out", default=str(HERE / "check-cpu-sm204.json"))
    c = sub.add_parser("ctl")
    c.add_argument("--arm", required=True, choices=("io", "th"))
    c.add_argument("--out", default=None)
    args = p.parse_args()
    return cpu(args) if args.cmd == "cpu" else ctl(args)


if __name__ == "__main__":
    sys.exit(main())

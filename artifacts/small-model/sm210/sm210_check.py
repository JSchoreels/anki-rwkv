"""SM210 proofs (design.md "Proofs").

  python sm210_check.py cpu   ->  check-cpu-sm210.json (CPU only, CUDA hidden; ALL OK before launch)
  python sm210_check.py ctl   ->  gpu/check-ctl-sm210.json (G1, after the GPU rerun of SM195 th-ctl's first 1,000
                                  users); prints G1=bitwise|near|fail and exits 0 for bitwise / near, 1 for fail

K0  trees and inputs: wt/sm179-run at cd220759 and wt/sm195-run at 7b7a86c7, clean in rwkv/ scripts/ expertium/;
    the sha256 of SM185's padded two-head start, SM185's pass-2 end, SM195 th-ctl's master (the rule control), the
    teacher Big with session inputs (SM187) and the SM187 replay manifest (SM207's targets, checked by SM207 on all
    8,000 users: targets-t187-ok, status complete); SM185's two passes were not resumed; SM195 th-ctl's log has 55 lines.
K1  the cool-down folders: the staging folders (th-t187, th-ctl) pass `sm210_prepare.py pair` (only the teacher and
    replay folder differ from SM185's pass 1); the arm's options equal SM207 arm T's pass-1 options except
    "architecture" (Small w64 vs six-layer Tiny), and its rows (users, ranges, order) equal SM207 arm T's, so SM207's
    finished passes already read the SM187 target of every row this arm reads.
U1  the arm on the real trainer path (wt/sm179-run, 3 updates each of users 4745 and 2308, Small w64, the real SM187
    targets): the teacher is SM187 (sha256) with alpha 0.5 on every update; the same batches and the same plain loss
    as SM185's own options (staging th-ctl, the SM91s2 targets); the targets differ on every update; the trainer's loss
    equals the teacher mix written out bit for bit; alpha 0 gives the plain loss.
K2  the wrapper (sm210_train.py) on the real extra-pass path, Small two-head, SM185 p2 base, SM195 th-ctl's arguments
    (--arch w64 --loss both --source user_id:2), users 2388 and 4676 x 600 reviews, both phases, CPU:
      a. --curve-weight 1 = the stock trainer bit for bit (every saved tensor and every logged line equal);
      b. --curve-weight 2: runs, every logged loss finite, the master differs from (a), result.json records 2.0;
      c. --stop-after-users 1 (G1's early stop): exactly the stock run's first logged line, partial.json status
         "partial", no master.pth.
K3  what the weight does, on one batch (user 2388, 600 reviews, the trainer's own load_user, FP32 master, w64): the loss
    at weights 0 / 1 / 2 is linear in the weight; the instant and curve terms are the same at every weight.
K4  report selftest (sm210_report.py selftest).
K5  data separation: the extra pass's 5,000 gate users and the cool-down's 8,000 users are final-tier training users
    and overlap neither the 732 set, the 765 decisive users nor the 500 sealed final-test users; no proof user is sealed.
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = Path("C:/Users/jonat/workspace/anki-rwkv")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
PASS, PASS_COMMIT = W / "sm195-run", "7b7a86c7"
COOL, COOL_COMMIT = W / "sm179-run", "cd220759"
TRACK = "E89-F65e-F77a"
RS = COOL / "artifacts/small-model"
CACHE = REPO / "artifacts/cache/kd-replay"
T187 = CACHE / "sm187-big-ses-showtime-final8k-neighbour-e2s"
FILES = {"sm185_start": (RS / "sm185-th-ses-p1/start/master.pth",
                         "22c64f0daa345c55ee627aa70bdf717e8c1f7da58b74d957e589cd5541891796"),
         "sm185_p2": (RS / f"sm185-th-ses-p2/expertium/{TRACK}/master.pth",
                      "9504350c0baba2e72ce837c85ec5e979f71e429c134a9462cd70a2c97be0f656"),
         "sth": (W / "sm195/work/sm195-train/sm195-th-ctl/master.pth",
                 "73eebab2a72a4e862798f2091416ad850513f5381d9b6cac27446ec18dc7557f"),
         "teacher_sm187": (RS / "sm187-big-ses/expertium/big-showtime/master.pth",
                           "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e"),
         "t187_manifest": (T187 / "manifest.json", "0897ddcce1933605e2a9754a7e9f4fbb5faead47f3bf271b792997d325c1ff27")}
SM207_OK = W / "sm207/artifacts/small-model/sm207/gpu/targets-t187-ok"
SM207_P1 = RS / "sm207-th-t187-p1"
SM195_LOG = W / "sm195/artifacts/small-model/sm195/gpu/train-sm195-th-ctl.out"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm210/work/sm210-check"
STAGE = W / "sm210/work/sm210-staging/artifacts/small-model"
G = HERE / "gpu"
ARCH = "w64"
PROOF_USERS = [4745, 2308]
SMOKE_USERS = {2388, 4676, 1712, 6810}
G1_USERS = 1000
G1_TOL_A, G1_TOL_B = 1e-3, 5e-3   # "near": phase-A / phase-B logged losses within these (absolute) of SM195's


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_cpu(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS", "SM189_ZERO_GATE", "SM11_INPUTS")}
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "RWKV_NO_JIT": "1", "OMP_NUM_THREADS": "4",
                "SM179_INPUTS": "session", "PYTHONDONTWRITEBYTECODE": "1"})
    env.update(extra)
    return env


def log_lines(p):
    return [json.loads(line) for line in Path(p).read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith('{"phase"')]


def k0():
    res = {}
    for tree, want in ((PASS, PASS_COMMIT), (COOL, COOL_COMMIT)):
        dirty = subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain", "rwkv", "scripts",
                                         "expertium"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "--short=8", "HEAD"], text=True).strip()
        res[tree.name] = {"head": head, "clean": not dirty, "ok": head == want and not dirty}
    for k, (p, want) in FILES.items():
        got = sha256(p) if p.exists() else None
        res[k] = {"path": str(p), "sha256": got, "ok": got == want}
    st = json.loads((T187 / "status.json").read_text())
    res["t187_targets"] = {"sm207_targets_ok": SM207_OK.exists(), "status_complete": st.get("complete"),
                           "users_files": sum(1 for _ in (T187 / "users").glob("*.npz"))}
    res["t187_targets"]["ok"] = bool(SM207_OK.exists() and st.get("complete") is True
                                     and res["t187_targets"]["users_files"] == 8000)
    resumed = {f"sm185-th-ses-p{p}": (RS / f"sm185-th-ses-p{p}" / "attempts").exists()
               or (RS / f"sm185-th-ses-p{p}" / "protocol.prepared.json").exists()
               or (RS / f"sm185-th-ses-p{p}" / "resume.json").exists() for p in (1, 2)}
    res["sm185_resumed"] = {"passes": resumed, "ok": not any(resumed.values())}
    n = len(log_lines(SM195_LOG))
    res["sm195_log"] = {"lines": n, "ok": n == 55}
    res["ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    return res


def k1():
    def pair(*extra):
        p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm210_prepare.py"), "pair", *extra], capture_output=True,
                           text=True)
        return json.loads(p.stdout.strip().splitlines()[-1])
    staging = pair("--root", str(STAGE))
    real = pair()
    arm = STAGE / "sm210-th-t187-p1"
    o = json.loads((arm / "decay.json").read_text())["options"]
    t = json.loads((SM207_P1 / "decay.json").read_text())["options"]
    differ = sorted(k for k in set(o) | set(t) if o.get(k) != t.get(k))
    rows_equal = json.loads((arm / "protocol.json").read_text())["rows"] == \
        json.loads((SM207_P1 / "protocol.json").read_text())["rows"]
    res = {"staging_pair": {k: staging[k] for k in ("ok", "problems", "warnings")},
           "staging_folders": sorted(staging["folders"]),
           "run_tree_pair": {k: real[k] for k in ("ok", "problems")}, "run_tree_folders": sorted(real["folders"]),
           "options_differing_from_sm207_arm_t": differ, "distillation_equal_to_sm207_arm_t":
               o.get("distillation") == t.get("distillation"), "rows_equal_to_sm207_arm_t": rows_equal,
           "sm207_arm_t_passes_complete": all(json.loads((RS / f"sm207-th-t187-p{p}/expertium/{TRACK}/result.json")
                                                         .read_text()).get("status") == "complete" for p in (1, 2))}
    res["ok"] = bool(staging["ok"] and {"sm210-th-t187-p1", "sm210-th-ctl-p1"} <= set(staging["folders"])
                     and real["ok"] and differ == ["architecture"] and res["distillation_equal_to_sm207_arm_t"]
                     and rows_equal and res["sm207_arm_t_passes_complete"])
    return res


def updates(folder):
    out = WORK / f"updates-{folder}.json"
    env = env_cpu(RWKV_DELETED_CARDS="neighbour", CUDA_VISIBLE_DEVICES="")   # SM207's U1 environment
    env.pop("RWKV_NO_JIT", None)
    env.pop("PYTORCH_JIT", None)
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm210_updates.py"), "--tree", str(COOL), "--folder",
                        str(STAGE / folder), "--users", ",".join(map(str, PROOF_USERS)), "--arch", ARCH,
                        "--out", str(out)], cwd=str(HERE), env=env, capture_output=True, text=True)
    (WORK / f"updates-{folder}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode:
        raise RuntimeError(f"{folder}: exit {p.returncode}: {p.stderr[-2000:]}")
    return json.loads(out.read_text())


def u1():
    a, c = updates("sm210-th-t187-p1"), updates("sm210-th-ctl-p1")
    sa, sc = a["steps"], c["steps"]
    res = {"teacher": a["teacher"], "control_teacher": c["teacher"], "updates": [len(sa), len(sc)],
           "teacher_sha256_ok": (a["teacher"] or {}).get("teacher_sha256") == FILES["teacher_sm187"][1],
           "replay_manifest_sha256": (a["teacher"] or {}).get("replay_manifest_sha256"),
           "alpha_every_update": sorted({s["kd_alpha"] for s in sa}),
           "same_batches": len(sa) == len(sc) and all((x["user"], x["offset"], x["reviews"], x["seed"], x["start_sha256"]) ==
                                                      (y["user"], y["offset"], y["reviews"], y["seed"], y["start_sha256"])
                                                      for x, y in zip(sa, sc)),
           "first_update_plain_equal_bitwise": bool(sa and sc and sa[0]["plain"]["average_loss"].hex() == sc[0]["plain"]["average_loss"].hex()),
           "targets_differ_every_update": all(x["targets"]["curve_sha256"] != y["targets"]["curve_sha256"]
                                              and x["targets"]["rating_sha256"] != y["targets"]["rating_sha256"] for x, y in zip(sa, sc)),
           "first_update_loss_minus_control": round(sa[0]["loss"] - sc[0]["loss"], 6) if sa and sc else None,
           "first_update_terms": {"arm": sa[0]["terms"], "control (SM185's teacher)": sc[0]["terms"], "hard labels": sa[0]["plain"]} if sa else None,
           "trainer_equals_both_bitwise": all(s["loss_hex"] == s["both"]["average_loss"].hex() for s in sa),
           "alpha0_vs_plain_rel_max": max(abs(s["alpha0"]["average_loss"] / s["plain"]["average_loss"] - 1) for s in sa),
           "input_width": sorted({s["start_width"] for s in sa}),
           "finite": all(s["weights_finite"] for s in sa)}
    res["ok"] = bool(len(sa) == len(sc) >= 6 and res["teacher_sha256_ok"] and res["alpha_every_update"] == [0.5]
                     and res["replay_manifest_sha256"] == FILES["t187_manifest"][1]
                     and res["same_batches"] and res["first_update_plain_equal_bitwise"] and res["targets_differ_every_update"]
                     and res["trainer_equals_both_bitwise"] and res["alpha0_vs_plain_rel_max"] <= 1e-6 and res["finite"]
                     and abs(res["first_update_loss_minus_control"]) > 0)
    return res


def train(script, out, extra=()):
    cmd = [PY, "-X", "utf8", str(script)] + list(extra) + [
        "--arm", "ctl", "--arch", ARCH, "--loss", "both", "--source", "user_id:2", "--base", str(FILES["sm185_p2"][0]),
        "--out", str(out), "--users", "2388,4676", "--max-reviews", "600", "--workers", "1", "--log-every", "1"]
    p = subprocess.run(cmd, cwd=PASS, env=env_cpu(), capture_output=True, text=True)
    Path(str(out) + ".log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{"phase"')]
    return p.returncode, lines


def same_tensors(a, b):
    import torch
    x = torch.load(Path(a) / "master.pth", weights_only=True)
    y = torch.load(Path(b) / "master.pth", weights_only=True)
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def k2():
    a, b, c, d = WORK / "k2-stock", WORK / "k2-w1", WORK / "k2-w2", WORK / "k2-stop1"
    ra, la = train(PASS / "scripts" / "sm195_train.py", a)
    rb, lb = train(HERE / "sm210_train.py", b, ["--curve-weight", "1"])
    rc, lc = train(HERE / "sm210_train.py", c, ["--curve-weight", "2"])
    rd, ld = train(HERE / "sm210_train.py", d, ["--curve-weight", "1", "--stop-after-users", "1"])
    strip = lambda ls: [{k: v for k, v in x.items() if k != "reviews_per_second"} for x in ls]  # noqa: E731
    res = {"K2a": {"exits": [ra, rb], "lines": [len(la), len(lb)],
                   "lines_equal": strip(la) == strip(lb) and len(la) == 4,
                   "tensors_equal": ra == rb == 0 and same_tensors(a, b),
                   "result_weight": json.loads((b / "result.json").read_text()).get("curve_loss_weight")
                   if (b / "result.json").exists() else None}}
    res["K2a"]["ok"] = bool(res["K2a"]["lines_equal"] and res["K2a"]["tensors_equal"] and res["K2a"]["result_weight"] == 1.0)
    w2 = json.loads((c / "result.json").read_text()) if (c / "result.json").exists() else {}
    res["K2b"] = {"exit": rc, "lines": strip(lc), "stock_lines": strip(la),
                  "finite": bool(lc) and all(math.isfinite(x["ce"]) and math.isfinite(x["curve"]) for x in lc),
                  "master_differs": rc == 0 and not same_tensors(a, c), "result_weight": w2.get("curve_loss_weight"),
                  "status": w2.get("status")}
    res["K2b"]["ok"] = bool(rc == 0 and res["K2b"]["finite"] and res["K2b"]["master_differs"]
                            and res["K2b"]["result_weight"] == 2.0)
    part = json.loads((d / "partial.json").read_text()) if (d / "partial.json").exists() else {}
    res["K2c"] = {"exit": rd, "lines": strip(ld), "partial_status": part.get("status"),
                  "no_master": not (d / "master.pth").exists(),
                  "equals_stock_first_line": len(ld) == 1 and strip(ld) == strip(la[:1])}
    res["K2c"]["ok"] = bool(rd == 0 and res["K2c"]["partial_status"] == "partial" and res["K2c"]["no_master"]
                            and res["K2c"]["equals_stock_first_line"])
    res["ok"] = res["K2a"]["ok"] and res["K2b"]["ok"] and res["K2c"]["ok"]
    return res


def k3():
    import dataclasses
    import torch
    sys.path.insert(0, str(PASS))
    os.chdir(PASS)
    from scripts import sm195_train as T
    master, _model, _ = T.build(str(FILES["sm185_p2"][0]), "ctl", torch.device("cpu"), ARCH)
    user, batch, n = T.load_user((2388, 600, 2025))
    batch = dataclasses.replace(batch, start=batch.start.to(master.features2card[0].weight.dtype))
    master.eval()
    out = {}
    with torch.no_grad():
        for w in (0.0, 1.0, 2.0):
            master.curve_loss_weight = w
            st = master.get_loss(batch)
            out[w] = {"loss": float(st.average_loss), "imm_avg": float(st.imm_avg), "ahead_avg": float(st.ahead_avg)}
    master.curve_loss_weight = 1.0
    l0, l1, l2 = out[0.0]["loss"], out[1.0]["loss"], out[2.0]["loss"]
    lin = abs((l2 - l1) - (l1 - l0)) / max(abs(l1), 1e-12)
    res = {"user": user, "reviews": n, "by_weight": {str(k): v for k, v in out.items()}, "linearity_rel": lin,
           "curve_share_at_w1": (l1 - l0) / l1, "curve_share_at_w2": (l2 - l0) / l2,
           "imm_same": len({v["imm_avg"] for v in out.values()}) == 1,
           "ahead_same": len({v["ahead_avg"] for v in out.values()}) == 1}
    res["ok"] = bool(lin <= 1e-5 and res["imm_same"] and res["ahead_same"] and l2 > l1 > l0)
    return res


def k4():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm210_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    out = json.loads(p.stdout.strip().splitlines()[-1])
    out["ok"] = p.returncode == 0 and out["ok"]
    return out


def k5():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    gate = set(tiers["gate"]["train_users"])
    final_train = set(tiers["final"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    cool = {r["user_id"] for r in json.loads((STAGE / "sm210-th-t187-p1" / "protocol.json").read_text())["rows"]}
    res = {"gate": len(gate), "cool_down_users": len(cool), "set_732": len(s732), "decisive": len(sdec),
           "sealed": len(sealed), "gate_in_final_train": gate <= final_train, "cool_equals_final_train": cool == final_train,
           "gate_and_732": len(gate & s732), "gate_and_decisive": len(gate & sdec), "gate_and_sealed": len(gate & sealed),
           "cool_and_732": len(cool & s732), "cool_and_decisive": len(cool & sdec), "cool_and_sealed": len(cool & sealed),
           "732_and_sealed": len(s732 & sealed), "decisive_and_sealed": len(sdec & sealed),
           "proof_users_and_sealed": len((SMOKE_USERS | set(PROOF_USERS)) & sealed), "decisive_sha256": sha256(USERSDEC)}
    res["ok"] = (res["gate"] == 5000 and res["gate_in_final_train"] and res["cool_equals_final_train"] and all(
        res[k] == 0 for k in ("gate_and_732", "gate_and_decisive", "gate_and_sealed", "cool_and_732", "cool_and_decisive",
                              "cool_and_sealed", "732_and_sealed", "decisive_and_sealed", "proof_users_and_sealed"))
                 and res["decisive_sha256"] == "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f")
    return res


def part(name):
    WORK.mkdir(parents=True, exist_ok=True)
    out = {"k0": k0, "k1": k1, "u1": u1, "k2": k2, "k3": k3, "k4": k4, "k5": k5}[name]()
    (WORK / f"part-{name}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def cpu():
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for name in ("k0", "k1", "k5", "k4", "k3", "u1", "k2"):
        t1 = time.time()
        p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env_cpu(), capture_output=True,
                           text=True)
        (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        f = WORK / f"part-{name}.json"
        res[name] = json.loads(f.read_text()) if p.returncode == 0 and f.exists() else {"error": (p.stdout + p.stderr)[-2000:]}
        res[name]["seconds"] = round(time.time() - t1)
        f.unlink(missing_ok=True)
        print(json.dumps({name: bool(res[name].get("ok")), "seconds": res[name]["seconds"]}), flush=True)
    res["checks"] = {k.upper(): bool(res[k].get("ok")) for k in ("k0", "k1", "u1", "k2", "k3", "k4", "k5")}
    res["all_ok"] = all(res["checks"].values())
    res["seconds"] = round(time.time() - t0)
    res["wrapper_sha256"] = sha256(HERE / "sm210_train.py")
    (HERE / "check-cpu-sm210.json").write_text(json.dumps(res, indent=1, default=str))
    print(("ALL OK " if res["all_ok"] else "FAIL ") + json.dumps(res["checks"]))
    return 0 if res["all_ok"] else 1


def ctl():
    """G1: SM195 th-ctl's command (same tree, base, seed, arguments) rerun on its first 1,000 users (sm210_train.py
    --curve-weight 1 --stop-after-users 1000 = the stock trainer, K2a / K2c) vs SM195's own logged lines."""
    keys = ("phase", "users", "steps", "ce", "curve", "lr")
    ref = [x for x in log_lines(SM195_LOG) if x["users"] <= G1_USERS]
    part_f = W / "sm210/work/sm210-train/sm210-g1/partial.json"
    got = json.loads(part_f.read_text())["lines"] if part_f.exists() else log_lines(G / "train-sm210-g1.out")
    same = sum(all(a.get(k) == b.get(k) for k in keys) for a, b in zip(got, ref))
    struct = len(got) == len(ref) == G1_USERS // 100 and all(
        a["phase"] == b["phase"] and a["users"] == b["users"] and a["steps"] == b["steps"] and a["lr"] == b["lr"]
        for a, b in zip(got, ref))
    dev = {ph: max((abs(a[k] - b[k]) for a, b in zip(got, ref) if b["phase"] == ph for k in ("ce", "curve")),
                   default=None) for ph in ("A", "B")}
    if struct and same == len(ref):
        v = "bitwise"
    elif struct and dev["A"] is not None and dev["A"] <= G1_TOL_A and dev["B"] is not None and dev["B"] <= G1_TOL_B:
        v = "near"
    else:
        v = "fail"
    res = {"verdict": v, "users_compared": G1_USERS, "log_lines": [len(got), len(ref)], "lines_identical": same,
           "structure_equal": struct, "max_abs_dev": dev, "tolerance": {"A": G1_TOL_A, "B": G1_TOL_B},
           "partial": part_f.exists(), "reference": str(SM195_LOG),
           "first_diff": next(({"got": a, "ref": b} for a, b in zip(got, ref) if any(a.get(k) != b.get(k) for k in keys)),
                              None),
           "control_rows": "sth (SM195 th-ctl committed rows) either way: a partial rerun is not scored"}
    G.mkdir(parents=True, exist_ok=True)
    (G / "check-ctl-sm210.json").write_text(json.dumps(res, indent=1))
    print(f"G1={v} " + json.dumps({k: res[k] for k in ("lines_identical", "log_lines", "max_abs_dev")}))
    return 0 if v in ("bitwise", "near") else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "part":
        print(json.dumps(part(sys.argv[2]), default=str)[:3000])
        sys.exit(0)
    if sys.argv[1:2] == ["cpu"]:
        sys.exit(cpu())
    if sys.argv[1:2] == ["ctl"]:
        sys.exit(ctl())
    raise SystemExit(__doc__)

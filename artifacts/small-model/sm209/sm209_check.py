"""SM209 proofs (design.md "Proofs").

  python sm209_check.py cpu   ->  check-cpu-sm209.json (CPU only, CUDA hidden; ALL OK before launch)
  python sm209_check.py ctl   ->  gpu/check-ctl-sm209.json (G1, after the GPU retrain of the control c1); prints
                                  G1=bitwise|near|fail and exits 0 for bitwise / near, 1 for fail

K0  trees and inputs: wt/sm195-run at 7b7a86c7 and wt/sm179-run at cd220759, both clean in rwkv/ scripts/ expertium/;
    the bases' sha256 (SM183 p2, SM207 arm T p2 seeds 2025 / 2026), SM197 tth's master sha256 and SM207's row files.
K1  the wrapper (sm209_train.py) on the real trainer path, six-layer Tiny two-head, SM207 arm T base, --loss both,
    2 users x 600 reviews, both phases, CPU:
      a. --curve-weight 1 = the stock trainer bit for bit (every saved tensor and every logged line equal);
      b. --curve-weight 2: runs, every logged loss finite, the master differs from (a), result.json records 2.0.
K2  what the weight does, on one batch (user 2388, 600 reviews, the trainer's own load_user, FP32 master): the loss at
    weights 0 / 1 / 2 is linear in the weight (L2 - L1 = L1 - L0, relative 1e-5); the instant term (imm_avg) and the
    curve term (ahead_avg) are the same at every weight, so only the curve terms' share of the loss changes.
K3  report selftest (sm209_report.py selftest).
K4  data separation: the extra pass's 5,000 gate users (tiers.json gate train users) do not overlap the 732 set, the
    765 decisive users or the 500 sealed final-test users; no smoke or proof user is sealed.
"""
import hashlib
import json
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
BASES = {"sm183": (RS / f"sm183-th-ses-p2/expertium/{TRACK}/master.pth",
                   "39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326"),
         "sm207t": (RS / f"sm207-th-t187-p2/expertium/{TRACK}/master.pth",
                    "b3146611b6b7b257d9ebf1018fd933210dbb60f627acf9f5962d9c565b5cc893"),
         "sm207t-s2": (RS / f"sm207-th-t187-s2-p2/expertium/{TRACK}/master.pth",
                       "052c00dca5ab27368fb4517a830d5cb18818a7b2000260660790e418ba30c396"),
         "sm197tth": (W / "sm197/work/sm197-train/sm197-tth-ctl/master.pth",
                      "aac37db7f65039f4acc3e1ac716ce81d86e1e71479db8f850bd350a0214b248f")}
SM207_ROWS = {W / "sm207/artifacts/small-model/sm207/gpu/sm207-rows-732.jsonl":
              "41304fd534989af9076098c67fd4fd536dc3034c9e94f85d422fa66b5868b293",
              W / "sm207/artifacts/small-model/sm207/gpu/sm207-rows-decisive.jsonl":
              "62207de3724ab53b6494d5aa90ee9e9d29517cd7af738fd5456dbbd2b5e9e72d"}
SM197_LOG = W / "sm197/artifacts/small-model/sm197/gpu/train-sm197-tth-ctl.out"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm209/work/sm209-check"
G = HERE / "gpu"
ARCH = "w64-c1-d2p1u1"
SMOKE_USERS = {2388, 4676, 1712, 6810}
G1_TOL = 1e-3   # "near": every logged phase-A line within this (absolute) of SM197's, steps and learning rates equal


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
                "SM179_INPUTS": "session"})
    env.update(extra)
    return env


def k0():
    res = {}
    for tree, want in ((PASS, PASS_COMMIT), (COOL, COOL_COMMIT)):
        dirty = subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain", "rwkv", "scripts",
                                         "expertium"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "--short=8", "HEAD"], text=True).strip()
        res[tree.name] = {"head": head, "clean": not dirty, "ok": head == want and not dirty}
    for k, (p, want) in BASES.items():
        got = sha256(p) if p.exists() else None
        res[k] = {"path": str(p), "sha256": got, "ok": got == want}
    for p, want in SM207_ROWS.items():
        got = sha256(p) if p.exists() else None
        res[p.name] = {"sha256": got, "ok": got == want}
    res["sm197_log_lines"] = sum(1 for line in SM197_LOG.read_text().splitlines() if line.startswith('{"phase"'))
    res["ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict)) and res["sm197_log_lines"] == 55
    return res


def train(script, out, extra=()):
    cmd = [PY, "-X", "utf8", str(script)] + list(extra) + [
        "--arm", "ctl", "--arch", ARCH, "--loss", "both", "--source", "user_id:0", "--base", str(BASES["sm207t"][0]),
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


def k1():
    import math
    a, b, c = WORK / "k1-stock", WORK / "k1-w1", WORK / "k1-w2"
    ra, la = train(PASS / "scripts" / "sm195_train.py", a)
    rb, lb = train(HERE / "sm209_train.py", b, ["--curve-weight", "1"])
    rc, lc = train(HERE / "sm209_train.py", c, ["--curve-weight", "2"])
    strip = lambda ls: [{k: v for k, v in x.items() if k != "reviews_per_second"} for x in ls]  # noqa: E731
    res = {"K1a": {"exits": [ra, rb], "lines": [len(la), len(lb)],
                   "lines_equal": strip(la) == strip(lb) and len(la) == 4,
                   "tensors_equal": ra == rb == 0 and same_tensors(a, b),
                   "result_weight": json.loads((b / "result.json").read_text()).get("curve_loss_weight")
                   if (b / "result.json").exists() else None}}
    res["K1a"]["ok"] = bool(res["K1a"]["lines_equal"] and res["K1a"]["tensors_equal"] and res["K1a"]["result_weight"] == 1.0)
    w2 = json.loads((c / "result.json").read_text()) if (c / "result.json").exists() else {}
    res["K1b"] = {"exit": rc, "lines": strip(lc), "stock_lines": strip(la),
                  "finite": bool(lc) and all(math.isfinite(x["ce"]) and math.isfinite(x["curve"]) for x in lc),
                  "master_differs": rc == 0 and not same_tensors(a, c), "result_weight": w2.get("curve_loss_weight"),
                  "status": w2.get("status")}
    res["K1b"]["ok"] = bool(rc == 0 and res["K1b"]["finite"] and res["K1b"]["master_differs"]
                            and res["K1b"]["result_weight"] == 2.0)
    res["ok"] = res["K1a"]["ok"] and res["K1b"]["ok"]
    return res


def k2():
    import dataclasses
    import torch
    sys.path.insert(0, str(PASS))
    os.chdir(PASS)
    from scripts import sm195_train as T
    master, _model, _ = T.build(str(BASES["sm207t"][0]), "ctl", torch.device("cpu"), ARCH)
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
           "curve_share_at_w1": (l1 - l0) / l1, "imm_same": len({v["imm_avg"] for v in out.values()}) == 1,
           "ahead_same": len({v["ahead_avg"] for v in out.values()}) == 1}
    res["ok"] = bool(lin <= 1e-5 and res["imm_same"] and res["ahead_same"] and l2 > l1 > l0)
    return res


def k3():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm209_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    out = json.loads(p.stdout.strip().splitlines()[-1])
    out["ok"] = p.returncode == 0 and out["ok"]
    return out


def k4():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    gate = set(tiers["gate"]["train_users"])
    final_train = set(tiers["final"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    res = {"gate": len(gate), "set_732": len(s732), "decisive": len(sdec), "sealed": len(sealed),
           "gate_in_final_train": gate <= final_train, "gate_and_732": len(gate & s732),
           "gate_and_decisive": len(gate & sdec), "gate_and_sealed": len(gate & sealed),
           "732_and_sealed": len(s732 & sealed), "decisive_and_sealed": len(sdec & sealed),
           "smoke_and_sealed": len(SMOKE_USERS & sealed), "decisive_sha256": sha256(USERSDEC)}
    res["ok"] = (res["gate"] == 5000 and res["gate_in_final_train"] and all(
        res[k] == 0 for k in ("gate_and_732", "gate_and_decisive", "gate_and_sealed", "732_and_sealed",
                              "decisive_and_sealed", "smoke_and_sealed"))
                 and res["decisive_sha256"] == "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f")
    return res


def part(name):
    WORK.mkdir(parents=True, exist_ok=True)
    out = {"k0": k0, "k1": k1, "k2": k2, "k3": k3, "k4": k4}[name]()
    (WORK / f"part-{name}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def cpu():
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for name in ("k0", "k4", "k3", "k2", "k1"):
        p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env_cpu(), capture_output=True,
                           text=True)
        (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        f = WORK / f"part-{name}.json"
        res[name] = json.loads(f.read_text()) if p.returncode == 0 and f.exists() else {"error": (p.stdout + p.stderr)[-2000:]}
    res["checks"] = {k.upper(): bool(res[k].get("ok")) for k in ("k0", "k1", "k2", "k3", "k4")}
    res["all_ok"] = all(res["checks"].values())
    res["seconds"] = round(time.time() - t0)
    res["wrapper_sha256"] = sha256(HERE / "sm209_train.py")
    (HERE / "check-cpu-sm209.json").write_text(json.dumps(res, indent=1, default=str))
    print(("ALL OK " if res["all_ok"] else "FAIL ") + json.dumps(res["checks"]))
    return 0 if res["all_ok"] else 1


def ctl():
    """G1: the control retrain c1 (SM197 tth's command, same tree, same base, same seed) vs SM197's own run."""
    read = lambda p: [json.loads(line) for line in Path(p).read_text(encoding="utf-8", errors="replace").splitlines()  # noqa: E731
                      if line.startswith('{"phase"')]
    ref = read(SM197_LOG)
    got = read(G / "train-sm209-c1.out")
    r = json.loads((W / "sm209/work/sm209-train/sm209-c1/result.json").read_text())
    keys = ("phase", "users", "steps", "ce", "curve", "lr")
    same = sum(all(a.get(k) == b.get(k) for k in keys) for a, b in zip(got, ref))
    phase_a = [(a, b) for a, b in zip(got, ref) if b["phase"] == "A"]
    dev = max((abs(a[k] - b[k]) for a, b in phase_a for k in ("ce", "curve")), default=None)
    struct = all(a["phase"] == b["phase"] and a["users"] == b["users"] and a["steps"] == b["steps"] and a["lr"] == b["lr"]
                 for a, b in zip(got, ref)) and len(got) == len(ref) == 55
    bitwise = r.get("master_sha256") == BASES["sm197tth"][1]
    if bitwise and same == len(ref):
        v = "bitwise"
    elif struct and dev is not None and dev <= G1_TOL and r.get("status") == "complete" and r.get("users") == 5500:
        v = "near"
    else:
        v = "fail"
    res = {"verdict": v, "master_sha256": r.get("master_sha256"), "sm197tth_sha256": BASES["sm197tth"][1],
           "bitwise": bitwise, "log_lines": [len(got), len(ref)], "lines_identical": same, "structure_equal": struct,
           "phase_a_max_abs_dev": dev, "tolerance": G1_TOL, "result": {k: r.get(k) for k in (
               "status", "users", "steps", "reviews", "training_seconds", "reviews_per_second", "peak_allocated_mib",
               "commit", "dirty", "base_sha256", "sm179_inputs")},
           "first_diff": next(({"got": a, "ref": b} for a, b in zip(got, ref)
                               if any(a.get(k) != b.get(k) for k in keys)), None)}
    G.mkdir(parents=True, exist_ok=True)
    (G / "check-ctl-sm209.json").write_text(json.dumps(res, indent=1))
    print(f"G1={v} " + json.dumps({k: res[k] for k in ("bitwise", "lines_identical", "phase_a_max_abs_dev")}))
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

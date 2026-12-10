"""SM216 proofs (design.md "Proofs").

  python sm216_check.py cpu   ->  check-cpu-sm216.json (CPU only, CUDA hidden; ALL OK before launch)
  python sm216_check.py ctl   ->  gpu/check-ctl-sm216.json (G1, after the GPU run of sm216-g1); prints
                                  G1=bitwise|near|fail and exits 0 for bitwise / near, 1 for fail

K0  trees and inputs: wt/sm195-run at 7b7a86c7 and wt/sm179-run at cd220759, both clean in rwkv/ scripts/ expertium/;
    sha256 of the two shipped Instant-Only models (sm204tio, sm205sio) and of the G1 base (SM185 Instant-Only), SM197's
    Small Instant-Only extra-pass log (55 lines, equal to origin/sm197's copy).
K1  the wrapper (sm216_train.py) on the real trainer path, six-layer Tiny Instant-Only (sm204tio), --loss instant,
    2 users x 600 reviews, both phases, CPU:
      a. --kappa 1 = the stock trainer bit for bit (every saved tensor and every logged line equal), result kappa 1.0;
      b. --kappa 0.2: runs, every logged loss finite, the master differs from (a), result.json records 0.2;
      c. --kappa 1 --stop-after-users 3: the 3 logged lines equal the stock run's first 3, status
         "stopped-after-users", no checkpoint.
K2  what kappa does, on one batch (user 2388, 600 reviews, the trainer's load_user and logits_of, FP32 master): per
    query row CE4 = BCE + 1[pass] * CE(grade | pass) (exact identity, relative 1e-6 on the mean); the trainer's own CE4
    equals the row mean; its BCE equals the row BCE (1e-4, clamping); the grade-given-pass share of CE4; the trained
    loss at kappa 1 / 0.5 / 0.2 is linear in kappa.
K3  report selftest (sm216_report.py selftest).
K4  data separation: the extra pass's 5,000 gate users do not overlap the 732 set, the 765 decisive users or the 500
    sealed final-test users; no smoke or proof user is sealed.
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
BASES = {"sm204tio": (RS / f"sm204-io-lo-p2/expertium/{TRACK}/master.pth",
                      "2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080"),
         "sm205sio": (RS / f"sm205-io-lo-p2/expertium/{TRACK}/master.pth",
                      "27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487"),
         "sm185io": (RS / f"sm185-io-ses-p2/expertium/{TRACK}/master.pth",
                     "aa6e61ce67d07358337c98496d0ab68aa9e40acb11534de4c03242bdef8990b8")}
SM197_LOG = W / "sm197/artifacts/small-model/sm197/gpu/train-sm197-sio-ctl.out"
SM197_LOG_GIT = "origin/sm197:artifacts/small-model/sm197/gpu/train-sm197-sio-ctl.out"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm216/work/sm216-check"
G = HERE / "gpu"
TINY = "w64-c1-d2p1u1"
SMOKE_USERS = {2388, 4676, 1712, 6810}
G1_USERS = 1000
G1_TOL = 1e-3   # "near": every compared line has the same phase, users, steps and learning rates, ce within this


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


def log_lines(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith('{"phase"')]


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
    local = SM197_LOG.read_bytes()
    git = subprocess.run(["git", "-C", str(REPO), "show", SM197_LOG_GIT], capture_output=True).stdout
    loc, org = log_lines(local.decode("utf-8", "replace")), log_lines(git.decode("utf-8", "replace"))
    res["sm197_sio_log"] = {"lines": len(loc), "equals_origin": loc == org}   # logged lines (line endings may differ)
    res["sm197_sio_log"]["ok"] = res["sm197_sio_log"]["lines"] == 55 and res["sm197_sio_log"]["equals_origin"]
    res["ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    return res


def train(script, out, extra=()):
    cmd = [PY, "-X", "utf8", str(script)] + list(extra) + [
        "--arm", "ctl", "--arch", TINY, "--loss", "instant", "--source", "user_id:0",
        "--base", str(BASES["sm204tio"][0]), "--out", str(out), "--users", "2388,4676", "--max-reviews", "600",
        "--workers", "1", "--log-every", "1"]
    p = subprocess.run(cmd, cwd=PASS, env=env_cpu(), capture_output=True, text=True)
    Path(str(out) + ".log").write_text(p.stdout + p.stderr, encoding="utf-8")
    return p.returncode, log_lines(p.stdout)


def same_tensors(a, b):
    import torch
    x = torch.load(Path(a) / "master.pth", weights_only=True)
    y = torch.load(Path(b) / "master.pth", weights_only=True)
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def result_of(d):
    f = Path(d) / "result.json"
    return json.loads(f.read_text()) if f.exists() else {}


def k1():
    import math
    import shutil
    a, b, c, s = WORK / "k1-stock", WORK / "k1-k1", WORK / "k1-k02", WORK / "k1-stop3"
    for d in (a, b, c, s):
        shutil.rmtree(d, ignore_errors=True)
    ra, la = train(PASS / "scripts" / "sm195_train.py", a)
    rb, lb = train(HERE / "sm216_train.py", b, ["--kappa", "1"])
    rc, lc = train(HERE / "sm216_train.py", c, ["--kappa", "0.2"])
    rs, ls = train(HERE / "sm216_train.py", s, ["--kappa", "1", "--stop-after-users", "3"])
    strip = lambda xs: [{k: v for k, v in x.items() if k != "reviews_per_second"} for x in xs]  # noqa: E731
    res = {"K1a": {"exits": [ra, rb], "lines": [len(la), len(lb)],
                   "lines_equal": strip(la) == strip(lb) and len(la) == 4,
                   "tensors_equal": ra == rb == 0 and same_tensors(a, b),
                   "result_kappa": result_of(b).get("kappa"),
                   "ce4_bce_logged": [result_of(b).get("instant_ce4_mean"), result_of(b).get("instant_bce_mean")]}}
    res["K1a"]["ok"] = bool(res["K1a"]["lines_equal"] and res["K1a"]["tensors_equal"]
                            and res["K1a"]["result_kappa"] == 1.0)
    rc_res = result_of(c)
    res["K1b"] = {"exit": rc, "lines": strip(lc), "stock_lines": strip(la),
                  "finite": bool(lc) and all(math.isfinite(x["ce"]) for x in lc),
                  "master_differs": rc == 0 and not same_tensors(a, c), "result_kappa": rc_res.get("kappa"),
                  "status": rc_res.get("status"),
                  "ce4_bce_logged": [rc_res.get("instant_ce4_mean"), rc_res.get("instant_bce_mean")]}
    res["K1b"]["ok"] = bool(rc == 0 and res["K1b"]["finite"] and res["K1b"]["master_differs"]
                            and res["K1b"]["result_kappa"] == 0.2)
    rs_res = result_of(s)
    res["K1c"] = {"exit": rs, "lines": len(ls), "first3_equal": strip(ls) == strip(la)[:3],
                  "status": rs_res.get("status"), "users_trained": rs_res.get("users_trained"),
                  "no_checkpoint": not (s / "master.pth").exists()}
    res["K1c"]["ok"] = bool(rs == 0 and len(ls) == 3 and res["K1c"]["first3_equal"]
                            and res["K1c"]["status"] == "stopped-after-users" and res["K1c"]["users_trained"] == 3
                            and res["K1c"]["no_checkpoint"])
    res["ok"] = res["K1a"]["ok"] and res["K1b"]["ok"] and res["K1c"]["ok"]
    return res


def k2():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(PASS))
    os.chdir(PASS)
    from scripts import sm195_train as T
    from expertium.model.sm189_writeback import instant_losses
    master, _model, _ = T.build(str(BASES["sm204tio"][0]), "ctl", torch.device("cpu"), TINY)
    user, batch, n = T.load_user((2388, 600, 2025))
    master.eval()
    with torch.no_grad():
        logits, _ = T.logits_of(master, None, batch, 3, 1, source="user_id:0")
        ce, bce, n_imm = instant_losses(logits, batch.labels)
        flat_logits = logits.float().reshape(-1, 4)
        flat = batch.labels.float().reshape(-1, batch.labels.shape[-1])
        m = (flat[:, 6] > 0.5) & (flat[:, 4] > 0.5)
        lp = F.log_softmax(flat_logits[m].double(), dim=-1)
        rating = torch.clamp(flat[m, 3] - 1, min=0).long()
        y = flat[m, 2].double()
        ce_row = -lp.gather(1, rating[:, None])[:, 0]
        p_again = lp[:, 0].exp()
        bce_row = -(y * torch.log1p(-p_again) + (1 - y) * lp[:, 0])
        passed = rating > 0
        cond_row = torch.where(passed, -(lp.gather(1, rating[:, None])[:, 0] - torch.log1p(-p_again)),
                               torch.zeros_like(ce_row))
        ident = float((ce_row - bce_row - cond_row).abs().max())
        label_agrees = bool(((y > 0.5) == passed).all())
        loss = {k: float(k * ce + (1 - k) * bce) for k in (1.0, 0.5, 0.2)}
    lin = abs((loss[1.0] - loss[0.5]) / 0.5 - (loss[0.5] - loss[0.2]) / 0.3) / max(abs(loss[1.0]), 1e-12)
    res = {"user": user, "reviews": n, "query_rows": n_imm, "trainer_ce4": float(ce), "trainer_bce": float(bce),
           "row_ce4_mean": float(ce_row.mean()), "row_bce_mean": float(bce_row.mean()),
           "row_cond_mean": float(cond_row.mean()), "identity_max_abs": ident, "label_equals_pass": label_agrees,
           "grade_given_pass_share_of_ce4": float(cond_row.mean() / ce_row.mean()),
           "loss_by_kappa": {str(k): v for k, v in loss.items()}, "linearity_rel": lin}
    res["ok"] = bool(ident <= 1e-9 and label_agrees
                     and abs(res["trainer_ce4"] - res["row_ce4_mean"]) <= 1e-6 * max(1.0, res["row_ce4_mean"])
                     and abs(res["trainer_bce"] - res["row_bce_mean"]) <= 1e-4
                     and lin <= 1e-5 and loss[1.0] > loss[0.5] > loss[0.2] > 0)
    return res


def k3():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm216_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "error": (p.stdout + p.stderr)[-2000:]}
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
    res["wrapper_sha256"] = sha256(HERE / "sm216_train.py")
    (HERE / "check-cpu-sm216.json").write_text(json.dumps(res, indent=1, default=str))
    print(("ALL OK " if res["all_ok"] else "FAIL ") + json.dumps(res["checks"]))
    return 0 if res["all_ok"] else 1


def ctl():
    """G1: SM197's Small Instant-Only extra pass (same tree, base, seed and command, through the wrapper at kappa 1)
    rerun on its first 1,000 users and compared line by line with SM197's own run."""
    ref = log_lines(SM197_LOG.read_text(encoding="utf-8", errors="replace"))[:G1_USERS // 100]
    got = log_lines((G / "train-sm216-g1.out").read_text(encoding="utf-8", errors="replace"))
    r = result_of(W / "sm216/work/sm216-train/sm216-g1")
    keys = ("phase", "users", "steps", "ce", "lr")
    same = sum(all(a.get(k) == b.get(k) for k in keys) for a, b in zip(got, ref))
    struct = len(got) == len(ref) == G1_USERS // 100 and all(
        a["phase"] == b["phase"] and a["users"] == b["users"] and a["steps"] == b["steps"] and a["lr"] == b["lr"]
        for a, b in zip(got, ref))
    dev = max((abs(a["ce"] - b["ce"]) for a, b in zip(got, ref)), default=None)
    complete = r.get("status") == "stopped-after-users" and r.get("users_trained") == G1_USERS \
        and r.get("kappa") == 1.0
    if complete and struct and same == len(ref):
        v = "bitwise"
    elif complete and struct and dev is not None and dev <= G1_TOL:
        v = "near"
    else:
        v = "fail"
    res = {"verdict": v, "compared_lines": [len(got), len(ref)], "lines_identical": same, "structure_equal": struct,
           "max_abs_ce_dev": dev, "tolerance": G1_TOL, "result": r,
           "first_diff": next(({"got": a, "ref": b} for a, b in zip(got, ref)
                               if any(a.get(k) != b.get(k) for k in keys)), None),
           "note": "bitwise = every logged field except reviews/s identical (no checkpoint is written at a partial "
                   "run, so lines are the comparison); near = same structure, ce within the tolerance"}
    G.mkdir(parents=True, exist_ok=True)
    (G / "check-ctl-sm216.json").write_text(json.dumps(res, indent=1))
    print(f"G1={v} " + json.dumps({k: res[k] for k in ("compared_lines", "lines_identical", "max_abs_ce_dev")}))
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

"""SM220 CPU proofs (design.md "Proofs"):  python sm220_check.py cpu  ->  check-cpu-sm220.json (CUDA hidden; ALL OK
before launch).

P0  trees and inputs: wt/sm195-run at 7b7a86c7 and wt/sm179-run at cd220759, clean in rwkv/ scripts/ expertium/;
    sha256 of the base sm205sio and of SM217's sk0 master (used by the GPU smoke S2); sm216_train.py here is
    byte-identical to origin/sm216's and origin/sm217's (so SM216's G1 bitwise and its proofs hold, and sk0b runs the
    exact code of sk0); SM216's G1 verdict is "bitwise"; SM217's sk0 result.json (origin/sm217) is complete, seed 2025,
    kappa 0, base sm205sio, run tree 7b7a86c7 clean, and its argv equals the launcher's sk0b argv except --out / --seed.
P1  the Instant-Only wrapper at kappa 0 with seed 2026 on the Small (sm216_train.py --kappa 0 --seed 2026, sm205sio,
    w64, 2 users x 600 reviews, both phases, CPU): runs, finite logged losses, result.json records kappa 0.0 and seed
    2026, the master differs from the stock trainer's (same users, seed 2026).
P2  seed 2026's user order (the trainer's own code path, replicated from scripts/sm195_train.py lines 199-205): phase B
    is the same 5,000 gate users as seed 2025 in a different order; phase A is a different 500 (overlap reported).
P3  report selftest (sm220_report.py selftest): SM217's sk0 read-out recomputed from the committed rows (six
    comparisons to four decimals, both guards, "GO (one seed)"), and the seed-b path on sk0's own rows gives VALID.
P4  data separation: the 5,000 gate users overlap neither the 732 set, nor the 765 decisive users, nor the 500 sealed
    final-test users; no smoke or proof user is sealed.
"""
import hashlib
import json
import math
import os
import random
import shutil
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
BASE_SIO = (COOL / f"artifacts/small-model/sm205-io-lo-p2/expertium/{TRACK}/master.pth",
            "27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487")
SK0 = (W / "sm217/work/sm217-train/sm217-sk0/master.pth",
       "bc71ba0158a25a125917a25a14fd30b6c2934467c682964ea75f3495f4a7a705")
SM216_WRAPPER = "2c2a39878e5899f5cf87f1183e0fa5cd6002332fdafe869a1a2ee80b41edfae8"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm220/work/sm220-check"
SMALL = "w64"
SMOKE_USERS = {2388, 4676, 1712, 6810}
# the launcher's sk0b trainer argv (launch-sm220-gpu.sh train()), minus --out and --seed; the wrapper consumes
# --kappa 0 (checked through result.json's kappa)
SK0B_ARGV = ["--arm", "ctl", "--arch", "w64", "--loss", "instant", "--source", "user_id:0", "--base",
             str(BASE_SIO[0]).replace("\\", "/"), "--max-reviews", "40960", "--workers", "6",
             "--memory-fraction", "0.8", "--log-every", "100"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_show(src):
    return subprocess.run(["git", "-C", str(REPO), "show", src], capture_output=True, check=True).stdout


def env_cpu(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS", "SM189_ZERO_GATE", "SM11_INPUTS")}
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "RWKV_NO_JIT": "1", "OMP_NUM_THREADS": "4",
                "SM179_INPUTS": "session"})
    env.update(extra)
    return env


def log_lines(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith('{"phase"')]


def drop_opt(argv, opt):
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == opt:
            skip = True
            continue
        out.append(a)
    return out


def p0():
    res = {}
    for tree, want in ((PASS, PASS_COMMIT), (COOL, COOL_COMMIT)):
        dirty = subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain", "rwkv", "scripts",
                                         "expertium"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "--short=8", "HEAD"], text=True).strip()
        res[tree.name] = {"head": head, "clean": not dirty, "ok": head == want and not dirty}
    for k, (p, want) in (("sm205sio", BASE_SIO), ("sm217-sk0", SK0)):
        got = sha256(p) if p.exists() else None
        res[k] = {"path": str(p), "sha256": got, "ok": got == want}
    here = sha256(HERE / "sm216_train.py")
    o216 = hashlib.sha256(git_show("origin/sm216:artifacts/small-model/sm216/sm216_train.py")).hexdigest()
    o217 = hashlib.sha256(git_show("origin/sm217:artifacts/small-model/sm217/sm216_train.py")).hexdigest()
    res["sm216_wrapper"] = {"here": here, "origin_sm216": o216, "origin_sm217": o217,
                            "ok": here == o216 == o217 == SM216_WRAPPER}
    g1 = json.loads(git_show("origin/sm216:artifacts/small-model/sm216/gpu/check-ctl-sm216.json"))
    res["sm216_g1"] = {"verdict": g1.get("verdict"), "ok": g1.get("verdict") == "bitwise"}
    r = json.loads(git_show("origin/sm217:artifacts/small-model/sm217/gpu/train-sm217-sk0-result.json"))
    argv = [a.replace("\\", "/") for a in r.get("argv", [])]
    want_argv = drop_opt(drop_opt(argv, "--out"), "--seed")
    res["sm217_sk0_result"] = {
        "status": r.get("status"), "seed": r["args"]["seed"], "kappa": r.get("kappa"), "commit": r.get("commit"),
        "dirty": r.get("dirty"), "base_sha256": r.get("base_sha256"), "master_sha256": r.get("master_sha256"),
        "argv_minus_out_seed": want_argv, "launcher_argv": SK0B_ARGV, "argv_equal": want_argv == SK0B_ARGV,
        "reviews_per_second": r.get("reviews_per_second")}
    res["sm217_sk0_result"]["ok"] = bool(
        r.get("status") == "complete" and r["args"]["seed"] == 2025 and r.get("kappa") == 0.0
        and r.get("commit", "").startswith(PASS_COMMIT) and r.get("dirty") is False
        and r.get("base_sha256") == BASE_SIO[1] and want_argv == SK0B_ARGV
        and r.get("master_sha256") in (None, SK0[1]))
    res["ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    return res


def train(script, out, base, extra=()):
    cmd = [PY, "-X", "utf8", str(script)] + list(extra) + [
        "--arm", "ctl", "--arch", SMALL, "--loss", "instant", "--source", "user_id:0", "--base", str(base),
        "--out", str(out), "--users", "2388,4676", "--max-reviews", "600", "--workers", "1", "--log-every", "1",
        "--seed", "2026"]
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


def strip(xs):
    return [{k: v for k, v in x.items() if k != "reviews_per_second"} for x in xs]


def p1():
    base = BASE_SIO[0]
    a, c = WORK / "p1-stock-s2026", WORK / "p1-k0-s2026"
    for x in (a, c):
        shutil.rmtree(x, ignore_errors=True)
    ra, la = train(PASS / "scripts" / "sm195_train.py", a, base)
    rc, lc = train(HERE / "sm216_train.py", c, base, ["--kappa", "0"])
    r = result_of(c)
    res = {"exits": [ra, rc], "lines": strip(lc), "finite": bool(lc) and all(math.isfinite(x["ce"]) for x in lc),
           "master_differs": ra == rc == 0 and not same_tensors(a, c), "result_kappa": r.get("kappa"),
           "result_seed": (r.get("args") or {}).get("seed"), "result_arch": r.get("arch"),
           "ce4_bce_logged": [r.get("instant_ce4_mean"), r.get("instant_bce_mean")]}
    res["ok"] = bool(ra == rc == 0 and res["finite"] and res["master_differs"] and r.get("kappa") == 0.0
                     and res["result_seed"] == 2026 and r.get("arch") == SMALL)
    return res


def order(seed, pool):
    pool = list(pool)
    rng = random.Random(seed)
    rng.shuffle(pool)
    phase_a = pool[:500]
    phase_b = list(pool[:5000])
    rng.shuffle(phase_b)
    return phase_a, phase_b


def p2():
    src = (PASS / "scripts" / "sm195_train.py").read_text(encoding="utf-8")
    code_same = all(s in src for s in ("rng = random.Random(args.seed)", "rng.shuffle(pool_users)",
                                       "phase_a = pool_users[:args.phase_a_users]",
                                       "phase_b = list(pool_users[:args.phase_b_users])", "rng.shuffle(phase_b)"))
    tiers = json.loads((PASS / "artifacts" / "accuracy" / "tiers.json").read_text())
    pool = tiers["tiers"]["gate"]["train_users"]
    a25, b25 = order(2025, pool)
    a26, b26 = order(2026, pool)
    res = {"trainer_code_matches": code_same, "gate_users": len(pool), "phase_b_same_set": set(b25) == set(b26),
           "phase_b_same_order": b25 == b26, "phase_a_overlap": len(set(a25) & set(a26)),
           "first_users_2026": b26[:5]}
    res["ok"] = bool(code_same and len(pool) == 5000 and res["phase_b_same_set"] and not res["phase_b_same_order"]
                     and res["phase_a_overlap"] < 500)
    return res


def p3():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm220_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "error": (p.stdout + p.stderr)[-2000:]}
    out["ok"] = p.returncode == 0 and out["ok"]
    return out


def p4():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    gate = set(tiers["gate"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    res = {"gate": len(gate), "set_732": len(s732), "decisive": len(sdec), "gate_and_732": len(gate & s732),
           "gate_and_decisive": len(gate & sdec), "gate_and_sealed": len(gate & sealed),
           "732_and_sealed": len(s732 & sealed), "decisive_and_sealed": len(sdec & sealed),
           "smoke_and_sealed": len(SMOKE_USERS & sealed), "decisive_sha256": sha256(USERSDEC)}
    res["ok"] = (res["gate"] == 5000 and all(res[k] == 0 for k in (
        "gate_and_732", "gate_and_decisive", "gate_and_sealed", "732_and_sealed", "decisive_and_sealed",
        "smoke_and_sealed")) and res["decisive_sha256"] == "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f")
    return res


PARTS = {"p0": p0, "p1": p1, "p2": p2, "p3": p3, "p4": p4}


def part(name):
    WORK.mkdir(parents=True, exist_ok=True)
    out = PARTS[name]()
    (WORK / f"part-{name}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def cpu():
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for name in ("p0", "p4", "p3", "p2", "p1"):
        f = WORK / f"part-{name}.json"
        f.unlink(missing_ok=True)
        p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env_cpu(), capture_output=True,
                           text=True)
        (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        res[name] = json.loads(f.read_text()) if p.returncode == 0 and f.exists() else \
            {"error": (p.stdout + p.stderr)[-2000:]}
    res["checks"] = {k.upper(): bool(res[k].get("ok")) for k in PARTS}
    res["all_ok"] = all(res["checks"].values())
    res["seconds"] = round(time.time() - t0)
    res["wrapper_sha256"] = {"sm216_train.py": sha256(HERE / "sm216_train.py")}
    (HERE / "check-cpu-sm220.json").write_text(json.dumps(res, indent=1, default=str))
    print(("ALL OK " if res["all_ok"] else "FAIL ") + json.dumps(res["checks"]))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "part":
        print(json.dumps(part(sys.argv[2]), default=str)[:3000])
        sys.exit(0)
    if sys.argv[1:2] == ["cpu"]:
        sys.exit(cpu())
    raise SystemExit(__doc__)

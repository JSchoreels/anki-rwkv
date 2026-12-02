"""SM191 GPU smoke (one queue ticket, design.md "Proofs"): python sm191_gpu_check.py  ->  gpu/check-gpu-sm191.json

G1  training memory and speed with a new seed: the control arm (no writers, session base) with --seed 100000 on the
    longest gate training user (6810) at 81,920 reviews, phases A and B, GPU cap 0.8 (SM189's b-ctl peaked at 7,715 MiB).
G2  seed on the GPU: the control arm on 2 short users (100, 17), seed 2025 twice and seed 100000 once. The new seed
    must change the master; seed 2025 twice tells whether GPU training is bitwise repeatable (report only: any
    non-repeatability is part of the noise this experiment measures, since the original model is not retrained).
G3  scorer reproduction: SM189's b-ctl checkpoint scored again with the launcher's exact scorer settings on 3 users of
    the 732 set at REF equals SM189's rows within 1.5e-6 per user (rows are rounded to 6 decimals).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm189-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm191/work/sm191-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
BASE_SES = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/{TRACK}/master.pth"
SIX = "w64-c1-d2p1u1"
BCTL = "C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth"
ROWS189 = Path("C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/sm189-rows-732.jsonl")
EDGES = "0,1,3,5,9,16,32,128,300,1000"
G3_USERS = [2388, 4676, 1712]
MAX_REVIEWS = 81920
GPU_MIB = 16303


def train_env():
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0"})
    return env


def train(name, users, seed):
    out = WORK / name
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm189_train.py"), "--arm", "ctl", "--base", BASE_SES,
                        "--out", str(out), "--users", users, "--max-reviews", str(MAX_REVIEWS), "--workers", "1",
                        "--memory-fraction", "0.8", "--log-every", "1", "--seed", str(seed)], cwd=R, env=train_env(),
                       capture_output=True, text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "seed": seed, "users": users}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "master_sha256")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = p.returncode == 0 and res.get("status") == "smoke"
    return res


def max_abs(a, b):
    import torch
    sa = torch.load(WORK / a / "master.pth", map_location="cpu", weights_only=True)
    sb = torch.load(WORK / b / "master.pth", map_location="cpu", weights_only=True)
    return float(max((sa[k].float() - sb[k].float()).abs().max() for k in sa))


def g2():
    res = {k: train(f"g2-{k}", "100,17", s) for k, s in (("orig_a", 2025), ("orig_b", 2025), ("s1", 100000))}
    if all(res[k]["ok"] for k in ("orig_a", "orig_b", "s1")):
        res["same_seed_max_abs"] = max_abs("g2-orig_a", "g2-orig_b")
        res["same_seed_bitwise"] = res["orig_a"]["master_sha256"] == res["orig_b"]["master_sha256"]
        res["new_seed_max_abs"] = max_abs("g2-orig_a", "g2-s1")
        res["ok"] = res["new_seed_max_abs"] > 0
    else:
        res["ok"] = False
    return res


def g3():
    users = WORK / "users-g3.json"
    users.write_text(json.dumps({"users": G3_USERS}))
    out = WORK / "rows-g3-bctl.jsonl"
    out.unlink(missing_ok=True)
    drop = ("SM179_INPUTS", "SM189_WRITERS", "SM189_PICARD", "SM189_ZERO_GATE", "SM189_SOURCE", "SM189_WRITER_WEIGHTS",
            "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(users), "--model", f"b-ctl=expertium:{SIX}:{BCTL}",
                        "--only", "b-ctl/w8+s8hx8", "--inputs", "e2s-query", "--split-existing", "--deleted-cards",
                        "neighbour", "--nonfinite-rows", "--prior-buckets", EDGES, "--out", str(out)], cwd=R, env=env,
                       capture_output=True, text=True)
    (WORK / "g3-bctl.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got, ref = {}, {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]] = r["benchmark"]["instant"]["LogLoss"]
    for line in ROWS189.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "benchmark" in r and r["label"] == "b-ctl/w8+s8hx8@e2s-query" and r["user_id"] in G3_USERS:
            ref[r["user_id"]] = r["benchmark"]["instant"]["LogLoss"]
    d = [abs(got[u] - ref[u]) for u in G3_USERS if u in got and u in ref]
    res = {"exit": p.returncode, "rescored": got, "sm189": ref, "max_abs": max(d) if d else None}
    res["ok"] = p.returncode == 0 and len(d) == len(G3_USERS) and max(d) <= 1.5e-6
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"G1_train_81920_seed100000": train("g1-s1-6810", "6810", 100000)}
    g1 = res["G1_train_81920_seed100000"]
    g1["ok"] = g1["ok"] and (g1.get("peak_allocated_mib") or 1e9) < 0.8 * GPU_MIB
    res["G2_seed_on_gpu"] = g2()
    res["G3_scorer_reproduction"] = g3()
    res["ok"] = all(res[k]["ok"] for k in ("G1_train_81920_seed100000", "G2_seed_on_gpu", "G3_scorer_reproduction"))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm191.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"], "G1": {k: g1.get(k) for k in ("reviews_per_second", "peak_allocated_mib")},
                      "G2": {k: res["G2_seed_on_gpu"].get(k) for k in ("same_seed_bitwise", "same_seed_max_abs",
                                                                         "new_seed_max_abs")},
                      "G3": res["G3_scorer_reproduction"].get("max_abs"), "seconds": res["seconds"]}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

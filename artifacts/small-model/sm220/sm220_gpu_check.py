"""SM220 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm220_gpu_check.py  ->  gpu/check-gpu-sm220.json

S1  the recall-weighted extra pass on the GPU at K = 0 with seed 2026, Small Instant-Only (sm216_train.py --kappa 0
    --seed 2026 from sm205sio, w64, --loss instant), on the longest gate user (6810), phase A + B, cap 0.8, 40,960
    reviews. Pass: exit 0, finite logged losses, peak <= 10,400 MiB, result.json records kappa 0.0 and seed 2026.
S2  the scorer of wt/sm195-run (no dump: Small ships no instant ensemble) on SM217's sk0 master, 3 users of the 732
    set, REF and F6 in one run: rows equal SM217's committed sk0 rows (origin/sm217) within 1.5e-6 (instant LogLoss,
    4-class CE and binary LogLoss of the labelled query rows).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm195-run")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm220/work/sm220-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
SIO = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm205-io-lo-p2/expertium/{TRACK}/master.pth"
SK0 = "C:/Users/jonat/workspace/wt/sm217/work/sm217-train/sm217-sk0/master.pth"
SMALL = "w64"
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
TOL_ROW = 1.5e-6


def s1():
    out = WORK / "train-sio-k0-s2026-6810"
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm216_train.py"), "--kappa", "0",
                        "--arm", "ctl", "--arch", SMALL, "--loss", "instant", "--source", "user_id:0", "--base", SIO,
                        "--out", str(out), "--max-reviews", "40960", "--memory-fraction", "0.8", "--users", "6810",
                        "--workers", "1", "--log-every", "1", "--seed", "2026"],
                       cwd=R, env=env, capture_output=True, text=True)
    (WORK / "s1.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{"phase"')]
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "lines": lines}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "kappa")})
        res["seed"] = (r.get("args") or {}).get("seed")
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = bool(p.returncode == 0 and res.get("peak_allocated_mib") is not None
                     and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB and res.get("kappa") == 0.0
                     and res.get("seed") == 2026 and lines and all(math.isfinite(x["ce"]) for x in lines))
    return res


def rows_of(raw, label):
    got = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and r["user_id"] in USERS:
            got[r["user_id"]] = (r["benchmark"]["instant"]["LogLoss"], r.get("instant_rating_cross_entropy"),
                                 r.get("instant_log_loss"))
    return got


def s2():
    users = WORK / "users-s2.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / "rows-s2.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                              "SM189_SOURCE", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(users), "--model", f"sk0=expertium:{SMALL}:{SK0}",
                        "--only", f"sk0/{REF}", "--only", f"sk0/{F6}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour",
                        "--nonfinite-rows", "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000",
                        "--out", str(out)], cwd=R, env=env, capture_output=True, text=True)
    (WORK / "s2.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0)}
    raw = out.read_text(encoding="utf-8") if out.exists() else ""
    ref_raw = subprocess.run(["git", "-C", REPO, "show",
                              "origin/sm217:artifacts/small-model/sm217/gpu/sm217-rows-732.jsonl"],
                             capture_output=True, check=True).stdout.decode("utf-8")
    for label in (REF, F6):
        got, ref = rows_of(raw, f"sk0/{label}@e2s-query"), rows_of(ref_raw, f"sk0/{label}@e2s-query")
        d = None
        if set(got) == set(USERS) == set(ref):
            d = max(abs(a - b) for u in USERS for a, b in zip(got[u], ref[u]))
        res[label] = {"users": sorted(got), "max_abs": d, "ok": d is not None and d <= TOL_ROW}
    res["ok"] = bool(p.returncode == 0 and res[REF]["ok"] and res[F6]["ok"])
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"S1_small_io_k0_seed2026": s1(), "S2_rows_sk0": s2()}
    res["ok"] = bool(all(v["ok"] for v in res.values()))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm220.json").write_text(json.dumps(res, indent=1))
    s = res["S1_small_io_k0_seed2026"]
    print(json.dumps({"ok": res["ok"], "S1_peak_mib": s.get("peak_allocated_mib"),
                      "S1_reviews_per_second": s.get("reviews_per_second"), "S1_seed": s.get("seed"),
                      "S2": {k: res["S2_rows_sk0"][k] for k in (REF, F6)}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

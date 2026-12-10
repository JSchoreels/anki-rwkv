"""SM216 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm216_gpu_check.py  ->  gpu/check-gpu-sm216.json

S1  the recall-weighted extra pass on the GPU: sm216_train.py --kappa 0.2 (SM197's Instant-Only extra-pass command
    otherwise) on the longest gate user (6810), phase A + B, cap 0.8: six-layer Tiny Instant-Only (sm204tio) at 81,920
    reviews and Small Instant-Only (sm205sio) at 40,960 reviews. Pass: exit 0, finite logged losses, peak <= 10,400
    MiB, result.json records kappa 0.2.
S2  the scorer of wt/sm195-run reproduces the committed rows of the two shipped models on 3 users of the 732 set,
    instant head, within 2e-5 at REF and 2e-4 at the shipped formats (T24 Tiny, F6 Small): sm204tio REF + T24
    (origin/sm204 rows), sm205sio REF + F6 (origin/sm205 rows).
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
WORK = Path("C:/Users/jonat/workspace/wt/sm216/work/sm216-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
TIO = RS + f"sm204-io-lo-p2/expertium/{TRACK}/master.pth"
SIO = RS + f"sm205-io-lo-p2/expertium/{TRACK}/master.pth"
TINY, SMALL = "w64-c1-d2p1u1", "w64"
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
REF, T24, F6 = "w8+s8hx8", "w8+lr2.16.4q8x8", "w8+lr2.16.4q6x8"
TOL = {REF: 2e-5, T24: 2e-4, F6: 2e-4}


def train_smoke(name, arch, base, max_reviews):
    out = WORK / f"train-{name}"
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm216_train.py"), "--kappa", "0.2", "--arm", "ctl",
                        "--arch", arch, "--loss", "instant", "--source", "user_id:0", "--base", base, "--out", str(out),
                        "--max-reviews", str(max_reviews), "--memory-fraction", "0.8", "--users", "6810",
                        "--workers", "1", "--log-every", "1"], cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"train-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{"phase"')]
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "lines": lines, "max_reviews": max_reviews}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "kappa", "instant_ce4_mean", "instant_bce_mean")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = bool(p.returncode == 0 and res.get("peak_allocated_mib") is not None
                     and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB and res.get("kappa") == 0.2
                     and lines and all(math.isfinite(x["ce"]) for x in lines))
    return res


def rows_of(raw, label):
    got = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and r["user_id"] in USERS:
            got[r["user_id"]] = r["benchmark"]["instant"]["LogLoss"]
    return got


def score(name, arch, base, label):
    users = WORK / "users-s2.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-s2-{name}.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                              "SM189_SOURCE", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(users), "--model", f"m=expertium:{arch}:{base}", "--only", f"m/{label}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour",
                        "--nonfinite-rows", "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000", "--out", str(out)],
                       cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"s2-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = rows_of(out.read_text(encoding="utf-8"), f"m/{label}@e2s-query") if out.exists() else {}
    return got, round(time.time() - t0)


def reproduce(name, arch, base, label, branch):
    got, secs = score(name, arch, base, label)
    src = f"origin/{branch}:artifacts/small-model/{branch}/gpu/{branch}-rows-732.jsonl"
    raw = subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True).stdout
    ref = rows_of(raw.decode("utf-8"), f"io-lo/{label}@e2s-query")
    ok_users = set(got) == set(USERS) == set(ref)
    d = max((abs(got[u] - ref[u]) for u in USERS), default=None) if ok_users else None
    return {"run_tree": got, "committed": ref, "source": f"{src} io-lo/{label}", "max_abs": d,
            "tolerance": TOL[label], "seconds": secs, "ok": d is not None and math.isfinite(d) and d <= TOL[label]}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"S1_tiny_k02_81920": train_smoke("tiny-k02-6810", TINY, TIO, 81920),
           "S1_small_k02_40960": train_smoke("small-k02-6810", SMALL, SIO, 40960)}
    res["S2_sm204tio_ref"] = reproduce("tio-ref", TINY, TIO, REF, "sm204")
    res["S2_sm204tio_t24"] = reproduce("tio-t24", TINY, TIO, T24, "sm204")
    res["S2_sm205sio_ref"] = reproduce("sio-ref", SMALL, SIO, REF, "sm205")
    res["S2_sm205sio_f6"] = reproduce("sio-f6", SMALL, SIO, F6, "sm205")
    res["ok"] = bool(all(res[k]["ok"] for k in res if k.startswith(("S1", "S2"))))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm216.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"],
                      "S1_peak_mib": {k: v.get("peak_allocated_mib") for k, v in res.items() if k.startswith("S1")},
                      "S1_reviews_per_second": {k: v.get("reviews_per_second") for k, v in res.items()
                                                if k.startswith("S1")},
                      "S2_max_abs": {k: v.get("max_abs") for k, v in res.items() if k.startswith("S2")}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

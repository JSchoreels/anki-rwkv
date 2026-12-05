"""SM202 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm202_gpu_check.py  ->  gpu/check-gpu-sm202.json

S1  training memory and speed at the recipe's cap: the longest gate user (6810) at 81,920 reviews (SM189 b-ctl's
    gpu/max-reviews), phase A + B, cap 0.8, session inputs: the control (stock trainer path) and the rank-16 arm
    (--lora-rank 16). Pass: exit 0, every logged loss finite, peak allocated <= 10,400 MiB. No fallback cap.
S2  the run tree's scorer reproduces the committed rows of six-layer Tiny Instant-Only with session inputs + one extra
    pass (SM183, SM189 b-ctl; branch sm189, gpu/sm189-rows-732.jsonl) on 3 users of the 732 set, both heads, per state
    format within 2e-5 at REF and 2e-4 at T24 (GPU rounding noise about 5e-6 / 3e-5, SM201 "Smoke tolerance amended
    12-04").
S3  the GPU scoring path reads the rank-16 layout: the step-0 merged checkpoint (CPU proof K2, the SM183 base with zero
    output side) within the same tolerances of the SM183 base's rows on the same 3 users, and the S1 rank-16 checkpoint
    scores with finite rows at REF and T24.
"""
import json
import math
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm202-run")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm202/work/sm202-gpu-check")
G = HERE / "gpu"
BASE = ("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/E89-F65e-F77a/"
        "master.pth")
CTL189 = "C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth"
STEP0 = "C:/Users/jonat/workspace/wt/sm202/work/sm202-check/step0-r16-merged.pth"
ARCH, ARCH16 = "w64-c1-d2p1u1", "w64-c1-d2p1u1-r16cn"
CAP = 81920
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
TOL = {REF: 2e-5, T24: 2e-4}
EDGES = "0,1,3,5,9,16,32,128,300,1000"


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in (
        "SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE", "SM189_SOURCE", "RWKV_DELETED_CARDS",
        "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM201_GRADE_PROBES", "SM201_GRADE_OUT")}
    env.update({"PYTORCH_JIT": "0", "SM179_INPUTS": "session"}, **extra)
    return env


def train_smoke(name, *extra):
    out = WORK / f"train-{name}"
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm189_train.py"), "--arm", "ctl", "--base", BASE,
                        "--out", str(out), "--max-reviews", str(CAP), "--memory-fraction", "0.8", "--users", "6810",
                        "--workers", "1", "--log-every", "1", *extra], cwd=R, env=clean_env(), capture_output=True,
                       text=True)
    (WORK / f"train-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{") and '"phase"' in line]
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "max_reviews": CAP, "log": lines[-2:]}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "lora")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    finite = bool(lines) and all(math.isfinite(l.get("ce", float("nan"))) for l in lines)
    res["ok"] = bool(p.returncode == 0 and finite and res.get("peak_allocated_mib") is not None
                     and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB)
    res["path"] = str(out / "master.pth")
    return res


def committed(label):
    raw = subprocess.run(["git", "-C", REPO, "show", "origin/sm189:artifacts/small-model/sm189/gpu/sm189-rows-732.jsonl"],
                         capture_output=True, check=True).stdout
    got = {}
    for line in raw.decode("utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and r["user_id"] in USERS:
            got[r["user_id"]] = {"instant": r["benchmark"]["instant"]["LogLoss"],
                                 "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got


def score(name, arch, path, labels=(REF, T24)):
    users = WORK / "users-smoke.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-{name}.jsonl"
    out.unlink(missing_ok=True)
    cmd = [PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732", "--users-file",
           str(users), "--model", f"m=expertium:{arch}:{path}"]
    for label in labels:
        cmd += ["--only", f"m/{label}"]
    cmd += ["--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
            "--prior-buckets", EDGES, "--out", str(out)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=R, env=clean_env(HELDOUT_GPU_MEMORY_FRACTION="0.8"), capture_output=True, text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got.setdefault(r["label"].split("/", 1)[1].split("@")[0], {})[r["user_id"]] = {
                    "instant": r["benchmark"]["instant"]["LogLoss"], "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got, round(time.time() - t0), p.returncode


def max_abs(a, b):
    if set(a) != set(USERS) or set(b) != set(USERS):
        return None
    return max(abs(a[u][h] - b[u][h]) for u in USERS for h in ("instant", "curve"))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"S1_ctl": train_smoke("ctl"), "S1_r16": train_smoke("r16", "--lora-rank", "16")}
    a, b = res["S1_ctl"].get("reviews_per_second"), res["S1_r16"].get("reviews_per_second")
    res["S1_speed_ratio_r16_vs_ctl"] = round(b / a, 3) if a and b else None
    oks = [res["S1_ctl"]["ok"], res["S1_r16"]["ok"]]
    got, secs, rc = score("s2-ctl189", ARCH, CTL189)
    for label in (REF, T24):
        ref = committed(f"b-ctl/{label}@e2s-query")
        d = max_abs(got.get(label, {}), ref)
        res[f"S2_{label}"] = {"run_tree": got.get(label), "committed": ref, "max_abs": d, "tolerance": TOL[label],
                              "exit": rc, "seconds": secs, "ok": d is not None and d <= TOL[label]}
        oks.append(res[f"S2_{label}"]["ok"])
    gb, sb, rb = score("s3-base", ARCH, BASE)
    g0, s0, r0 = score("s3-step0", ARCH16, STEP0)
    gt, st, rt = score("s3-r16-smoke", ARCH16, res["S1_r16"]["path"])
    for label in (REF, T24):
        d = max_abs(g0.get(label, {}), gb.get(label, {}))
        fin = set(gt.get(label, {})) == set(USERS) and all(math.isfinite(v["instant"]) for v in gt[label].values())
        res[f"S3_{label}"] = {"base": gb.get(label), "step0": g0.get(label), "r16_smoke": gt.get(label),
                              "step0_vs_base_max_abs": d, "tolerance": TOL[label], "exits": [rb, r0, rt],
                              "seconds": [sb, s0, st], "ok": bool(d is not None and d <= TOL[label] and fin
                                                                  and rb == r0 == rt == 0)}
        oks.append(res[f"S3_{label}"]["ok"])
    res["ok"] = bool(all(oks))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm202.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"ok": res["ok"],
                      "S1_peak_mib": {k: res[f"S1_{k}"].get("peak_allocated_mib") for k in ("ctl", "r16")},
                      "S1_reviews_per_second": {k: res[f"S1_{k}"].get("reviews_per_second") for k in ("ctl", "r16")},
                      "S2_max_abs": {l: res[f"S2_{l}"]["max_abs"] for l in (REF, T24)},
                      "S3_step0_max_abs": {l: res[f"S3_{l}"]["step0_vs_base_max_abs"] for l in (REF, T24)},
                      "seconds": res["seconds"]}))
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

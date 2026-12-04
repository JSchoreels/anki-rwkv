"""SM201 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm201_gpu_check.py  ->  gpu/check-gpu-sm201.json

S1  training with the hinge (arm g2's settings: the probe density both arms share, the stronger weight and the margin),
    longest gate user (6810), phase A + B, cap 0.8: six-layer Tiny two-head (SM183 base) at 81,920 reviews (the cap of
    the reference SM197 tth-ctl) and Small two-head (SM185 base) at 40,960 (SM195 th-ctl's). Pass: exit 0, every logged
    loss and penalty finite, peak allocated <= 10,400 MiB. No fallback cap: a different cap would not be the reference's
    recipe.
S2  the run tree's scorer (SM201 unset) reproduces the references' committed rows on 3 users of the 732 set, both heads,
    |d| <= 1.5e-6: Small two-head + pass (SM195 th-ctl) at REF and F6 (sm195 rows), six-layer Tiny two-head + pass
    (SM197 tth-ctl) at REF and T24 (sm197 rows).
S3  measure mode (SM201_GRADE_PROBES=2000) on the same 3 users, Small th-ctl at REF and F6 in one run: rows within
    S3_TOL of S2's (per state format), an npz per user and label, the shown order (with the app's pooling) never broken,
    rates printed. Tolerance amended 12-04 (design.md "Smoke tolerance amended 12-04", gpu/s3-floor.json from
    sm201_s3_floor.py): the probe rows change the GPU kernel shapes, and a float difference of a few 1e-7 can flip a
    coded state value, which moves the 6-decimal LogLoss rows by up to 5e-6 at REF and 3.1e-5 at F6 under a leak-free
    shape change (plain scorer, prepare padding factor 0.3 / 3.0); with float states (w8) probes change nothing (0.0).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm201-run")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm201/work/sm201-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
BASE = {"small": RS + f"sm185-th-ses-p2/expertium/{TRACK}/master.pth",
        "tiny": RS + f"sm183-th-ses-p2/expertium/{TRACK}/master.pth"}
CAND = {"small": "C:/Users/jonat/workspace/wt/sm195/work/sm195-train/sm195-th-ctl/master.pth",
        "tiny": "C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth"}
ARCH = {"small": "w64", "tiny": "w64-c1-d2p1u1"}
CAP = {"small": 40960, "tiny": 81920}
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
TOL = 1.5e-6
REF, F6, T24 = "w8+s8hx8", "w8+lr2.16.4q6x8", "w8+lr2.16.4q8x8"
# S3 rows vs the plain rows, per state format: about 4-6x the measured noise floor of a leak-free GPU shape change
# (rows max |d| 5e-6 at REF, 3.1e-5 at F6; measure mode itself 4e-6 / 4.3e-5; gpu/s3-floor.json, 12-04)
S3_TOL = {REF: 2e-5, F6: 2e-4}
EDGES = "0,1,3,5,9,16,32,128,300,1000"
SPEC = json.loads((HERE / "arms.json").read_text())["arms"]["g2"]["grade_order"]


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in (
        "SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE", "SM189_SOURCE", "RWKV_DELETED_CARDS",
        "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM201_GRADE_PROBES", "SM201_GRADE_OUT")}
    env.update({"PYTORCH_JIT": "0", "SM179_INPUTS": "session"}, **extra)
    return env


def train_smoke(size):
    out = WORK / f"train-{size}"
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm195_train.py"), "--arm", "ctl", "--arch", ARCH[size],
                        "--loss", "both", "--source", "user_id:0", "--base", BASE[size], "--out", str(out),
                        "--max-reviews", str(CAP[size]), "--memory-fraction", "0.8", "--users", "6810",
                        "--workers", "1", "--log-every", "1", "--grade-order", json.dumps(SPEC)],
                       cwd=R, env=clean_env(), capture_output=True, text=True)
    (WORK / f"train-{size}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{") and '"phase"' in line]
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "max_reviews": CAP[size],
           "log": lines[-4:]}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "grade_order")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    finite = bool(lines) and all(math.isfinite(l.get("ce", float("nan"))) and math.isfinite(l.get("curve", float("nan")))
                                 and math.isfinite(l.get("grade_order_penalty", float("nan"))) for l in lines)
    res["ok"] = bool(p.returncode == 0 and finite and res.get("peak_allocated_mib") is not None
                     and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB)
    return res


def committed(branch, path, label):
    raw = subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout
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


def score(name, size, labels, extra_env=None):
    users = WORK / "users-s2.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-{name}.jsonl"
    out.unlink(missing_ok=True)
    cmd = [PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732", "--users-file",
           str(users), "--model", f"m=expertium:{ARCH[size]}:{CAND[size]}"]
    for label in labels:
        cmd += ["--only", f"m/{label}"]
    cmd += ["--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
            "--prior-buckets", EDGES, "--out", str(out)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=R, env=clean_env(HELDOUT_GPU_MEMORY_FRACTION="0.8", **(extra_env or {})),
                       capture_output=True, text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got.setdefault(r["label"].split("/", 1)[1].split("@")[0], {})[r["user_id"]] = {
                    "instant": r["benchmark"]["instant"]["LogLoss"], "curve": r["benchmark"]["ahead"]["LogLoss"],
                    "probes": r.get("sm201_probes")}
    return got, round(time.time() - t0), p.returncode


def max_abs(a, b):
    if set(a) != set(USERS) or set(b) != set(USERS):
        return None
    return max(abs(a[u][h] - b[u][h]) for u in USERS for h in ("instant", "curve"))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"spec": SPEC}
    for size in ("tiny", "small"):
        res[f"S1_{size}"] = train_smoke(size)
    s2 = {}
    for size, labels, branch, path in (
            ("small", (REF, F6), "sm195", "artifacts/small-model/sm195/gpu/sm195-rows-732.jsonl"),
            ("tiny", (REF, T24), "sm197", "artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl")):
        got, secs, rc = score(f"s2-{size}", size, labels)
        tag = "th-ctl" if size == "small" else "tth-ctl"
        for label in labels:
            ref = committed(branch, path, f"{tag}/{label}@e2s-query")
            d = max_abs(got.get(label, {}), ref)
            s2[f"{size} {label}"] = {"run_tree": got.get(label), "committed": ref, "max_abs": d, "exit": rc,
                                     "seconds": secs, "ok": d is not None and d <= TOL}
            res[f"S2_{size}_{label}"] = s2[f"{size} {label}"]
    measure = WORK / "measure"
    got, secs, rc = score("s3-small", "small", (REF, F6), {"SM201_GRADE_PROBES": "2000", "SM201_GRADE_OUT": str(measure)})
    sys.path.insert(0, str(R))
    from scripts import sm201_measure as sm
    s3 = {"exit": rc, "seconds": secs}
    ok3 = rc == 0
    for label in (REF, F6):
        plain = s2[f"small {label}"]["run_tree"] or {}
        d = max_abs(got.get(label, {}), plain)
        per = sm.summarize(measure, f"m/{label}@e2s-query")
        s3[label] = {"max_abs_vs_plain": d, "tolerance": S3_TOL[label], "users": sorted(per),
                     "rates": {u: {k: round(v[k], 4) for k in ("probes", "display_broken_90", "pool_changed_any_90",
                                                               "shown_broken_90", "raw_broken_90")}
                               for u, v in per.items()}}
        ok3 = ok3 and d is not None and d <= S3_TOL[label] and sorted(per) == sorted(USERS) \
            and all(v["shown_broken_90"] == 0.0 for v in per.values())
    s3["ok"] = bool(ok3)
    res["S3_measure"] = s3
    res["ok"] = bool(all(res[f"S1_{s}"]["ok"] for s in ("tiny", "small")) and all(v["ok"] for v in s2.values()) and ok3)
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm201.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"ok": res["ok"],
                      "S1_peak_mib": {s: res[f"S1_{s}"].get("peak_allocated_mib") for s in ("tiny", "small")},
                      "S1_reviews_per_second": {s: res[f"S1_{s}"].get("reviews_per_second") for s in ("tiny", "small")},
                      "S2_max_abs": {k: v["max_abs"] for k, v in s2.items()},
                      "S3": {k: s3[k]["max_abs_vs_plain"] for k in (REF, F6)}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

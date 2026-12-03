"""SM197 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm197_gpu_check.py  ->  gpu/check-gpu-sm197.json

S1  training memory and path, longest gate user (6810), phase A + B, cap 0.8: Small Instant-Only control (SM185 base,
    --loss instant, 40,960 reviews), Tiny two-head control (SM183 base, --loss both, 81,920 else 40,960). Pass: exit 0,
    finite result, peak allocated <= 10,400 MiB. Writes gpu/max-reviews-tth.
S2  the run tree's scorer reproduces the committed starting rows on 3 users of the 732 set, both heads, |d| <= 1.5e-6:
    Small Instant-Only (SM185) REF = sm185 rows; Tiny two-head (SM183) REF = sm183 rows; Tiny two-head (SM183) T24 =
    SM186 rows (all read with git show from their branches).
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
WORK = Path("C:/Users/jonat/workspace/wt/sm197/work/sm197-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
BASE_SIO = RS + f"sm185-io-ses-p2/expertium/{TRACK}/master.pth"
BASE_TTH = RS + f"sm183-th-ses-p2/expertium/{TRACK}/master.pth"
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
TOL = 1.5e-6
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"


def train_smoke(name, arch, loss, base, max_reviews):
    out = WORK / f"train-{name}"
    env = dict(os.environ, SM179_INPUTS="session", PYTORCH_JIT="0")
    for k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM189_WRITERS"):
        env.pop(k, None)
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm195_train.py"), "--arm", "ctl", "--arch", arch,
                        "--loss", loss, "--source", "user_id:0", "--base", base, "--out", str(out),
                        "--max-reviews", str(max_reviews), "--memory-fraction", "0.8", "--users", "6810",
                        "--workers", "1", "--log-every", "1"], cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"train-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "max_reviews": max_reviews}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = p.returncode == 0 and res.get("peak_allocated_mib") is not None \
        and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB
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
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]] = {"instant": r["benchmark"]["instant"]["LogLoss"],
                                     "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got, round(time.time() - t0)


def reproduce(name, arch, base, label, branch, path, src_label):
    got, secs = score(name, arch, base, label)
    ref = committed(branch, path, src_label)
    ok_users = set(got) == set(USERS) == set(ref)
    d = max((abs(got[u][h] - ref[u][h]) for u in USERS for h in ("instant", "curve")), default=None) \
        if ok_users else None
    return {"run_tree": got, "committed": ref, "source": f"{branch}:{path} {src_label}", "max_abs": d,
            "seconds": secs, "ok": d is not None and math.isfinite(d) and d <= TOL}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"S1_sio_40960": train_smoke("sio-40960", "w64", "instant", BASE_SIO, 40960)}
    tth_cap = 0
    for cap in (81920, 40960):
        r = train_smoke(f"tth-{cap}", "w64-c1-d2p1u1", "both", BASE_TTH, cap)
        res[f"S1_tth_{cap}"] = r
        if r["ok"]:
            tth_cap = cap
            break
    res["max_reviews_tth"] = tth_cap
    res["S2_sio_ref"] = reproduce("sio-ref", "w64", BASE_SIO, REF, "sm185",
                                  "artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl",
                                  "sm185-io-ses/" + REF + "@e2s-query")
    res["S2_tth_ref"] = reproduce("tth-ref", "w64-c1-d2p1u1", BASE_TTH, REF, "sm183",
                                  "artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl",
                                  "sm183-th-ses/" + REF + "@e2s-query")
    res["S2_tth_t24"] = reproduce("tth-t24", "w64-c1-d2p1u1", BASE_TTH, T24, "sm186",
                                  "artifacts/small-model/sm186/gpu/sm186-rows-732.jsonl",
                                  "sm183-th-ses/" + T24 + "@e2s-query")
    res["ok"] = bool(res["S1_sio_40960"]["ok"] and tth_cap and all(res[k]["ok"] for k in res if k.startswith("S2")))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm197.json").write_text(json.dumps(res, indent=1))
    if tth_cap:
        (G / "max-reviews-tth").write_text(str(tth_cap))
    print(json.dumps({"ok": res["ok"], "max_reviews_tth": tth_cap,
                      "S1_peak_mib": {k: v.get("peak_allocated_mib") for k, v in res.items() if k.startswith("S1")},
                      "S2_max_abs": {k: v.get("max_abs") for k, v in res.items() if k.startswith("S2")}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

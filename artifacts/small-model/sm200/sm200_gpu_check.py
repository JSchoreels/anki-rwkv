"""Answer-time heads for the next family (SM200): GPU smoke part R (design.md "GPU smoke"), one queue ticket.

    python sm200_gpu_check.py  ->  gpu/check-gpu-sm200.json, exit 0 iff every model passes

R  the sm200 tree's grade scorer (scripts/small_model_heldout.py, SM179_INPUTS=session, PYTORCH_JIT=0, cap 0.8) reproduces
   the committed REF rows (w8+s8hx8, show-time inputs, leak-free) of each of the six frozen next-family models on 3 users
   of the 732 set (2388, 4676, 1712), instant and curve LogLoss within 1.5e-6 (one rounding unit of the 6-decimal rows,
   the tolerance of SM189 / SM197). This proves the head-training data path feeds the session inputs exactly as the
   models were trained and scored (same tree lineage, same SM179 columns), on the GPU. The head part of the smoke (head
   training on 4 users incl. the longest, peak GPU memory, the time scorer, the bitwise grade check) is the launcher's
   per-model smoke ticket (SM138's step, unchanged).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path("C:/Users/jonat/workspace/wt/sm200")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = WT / "artifacts/small-model/sm200/work/gpu-check"
G = HERE / "gpu"
USERS = [2388, 4676, 1712]
TOL = 1.5e-6
REF = "w8+s8hx8"
EDGES = "0,1,3,5,9,16,32,128,300,1000"
# key: (committed rows (branch, path), committed tag)
SOURCES = {
    "sm197tth": ("sm197", "artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl", "tth-ctl"),
    "sm189tio": ("sm189", "artifacts/small-model/sm189/gpu/sm189-rows-732.jsonl", "b-ctl"),
    "sm195th": ("sm195", "artifacts/small-model/sm195/gpu/sm195-rows-732.jsonl", "th-ctl"),
    "sm197sio": ("sm197", "artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl", "sio-ctl"),
    "sm187": ("sm187", "artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl", "sm187-big-ses"),
    "sm188": ("sm188", "artifacts/small-model/sm188/gpu/sm188-rows-732.jsonl", "sm188-big-ses"),
}


def env_of():
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE", "SM189_SOURCE",
                                                             "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS",
                                                             "HELDOUT_EXTRA_LABEL_DB")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    return env


def spec(key):
    p = subprocess.run([PY, "-X", "utf8", str(WT / "scripts/sm117_head.py"), "info", "--model", key], cwd=WT, env=env_of(),
                       capture_output=True, text=True, check=True)
    vals = dict(line.split("=", 1) for line in p.stdout.replace("\r", "").splitlines() if "=" in line)
    return vals["SPEC"].strip("'")


def committed(branch, path, label):
    raw = subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout
    got = {}
    for line in raw.decode("utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and r["user_id"] in USERS:
            got[r["user_id"]] = {"instant": r["benchmark"]["instant"]["LogLoss"], "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got


def score(key):
    users = WORK / "users.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-{key}.jsonl"
    out.unlink(missing_ok=True)
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(WT / "scripts/small_model_heldout.py"), "--pool", "732", "--users-file", str(users),
                        "--model", f"m={spec(key)}", "--only", f"m/{REF}", "--inputs", "e2s-query", "--split-existing",
                        "--deleted-cards", "neighbour", "--nonfinite-rows", "--prior-buckets", EDGES, "--time-limit", "1800",
                        "--out", str(out)], cwd=WT, env=env_of(), capture_output=True, text=True)
    (WORK / f"score-{key}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]] = {"instant": r["benchmark"]["instant"]["LogLoss"], "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got, p.returncode, round(time.time() - t0)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    keys = sys.argv[1:] or list(SOURCES)
    t0 = time.time()
    res = {}
    for key in keys:
        branch, path, tag = SOURCES[key]
        got, rc, secs = score(key)
        ref = committed(branch, path, f"{tag}/{REF}@e2s-query")
        same_users = set(got) == set(USERS) == set(ref)
        d = max((abs(got[u][h] - ref[u][h]) for u in USERS for h in ("instant", "curve")), default=None) if same_users else None
        res[key] = {"exit": rc, "seconds": secs, "tree": got, "committed": ref, "source": f"{branch}:{path} {tag}/{REF}",
                    "max_abs": d, "ok": rc == 0 and d is not None and math.isfinite(d) and d <= TOL}
        print(f"[sm200-gpu-check] {key}: max |d| {d} ({secs} s) {'OK' if res[key]['ok'] else 'FAIL'}", flush=True)
    out = {"ok": all(r["ok"] for r in res.values()), "users": USERS, "tolerance": TOL, "label": REF, "models": res,
           "seconds": round(time.time() - t0)}
    (G / "check-gpu-sm200.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"ok": out["ok"], "max_abs": {k: r["max_abs"] for k, r in res.items()}, "seconds": out["seconds"]}))
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()

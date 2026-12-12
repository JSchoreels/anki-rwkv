"""SM219 (Tiny recall-weighted export prep): SM200's GPU smoke part R for the two SM217 recall-weighted Tiny models (fork
keys sm217tth = SM217 thk2b, sm217tio = SM217 tk0b), one queue ticket. Copy of wt/sm214 sm214_gpu_check.py (= SM200LO's) with
only the run tree, the source rows and the output paths changed.

    python sm219_gpu_check.py [key ...]  ->  gpu/check-gpu-sm219.json, exit 0 iff every model passes

R  the run tree's grade scorer (wt/sm219-run scripts/small_model_heldout.py, SM179_INPUTS=session, PYTORCH_JIT=0, cap 0.8)
   reproduces the committed REF rows (w8+s8hx8, show-time inputs, leak-free) of the frozen model on 3 users of the 732
   set (2388, 4676, 1712), instant and curve LogLoss within 1.5e-6 (one rounding unit of the 6-decimal rows, the
   tolerance of SM189 / SM197 / SM200). The rows were scored by SM217 in wt/sm195-run (7b7a86c7); the run tree is the
   same scorer lineage (7b7a86c7 + the head scripts), so this proves the head-training data path feeds the session
   inputs exactly as the model was trained and scored.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RT = Path("C:/Users/jonat/workspace/wt/sm219-run")           # run tree (code), read only here
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm219/work/gpu-check")
G = HERE / "gpu"
USERS = [2388, 4676, 1712]
TOL = 1.5e-6
REF = "w8+s8hx8"
EDGES = "0,1,3,5,9,16,32,128,300,1000"
# key: (committed rows (branch, path), committed tag)
SOURCES = {
    # the REF rows SM217 scored for its rule (seed b of arms thk2 / tk0, tags thk2b / tk0b), committed on branch sm217
    # (pinned commit d58f58a0 = origin/sm217 at the SM217 read-out)
    "sm217tth": ("d58f58a0", "artifacts/small-model/sm217/gpu/sm217-rows-732.jsonl", "thk2b"),
    "sm217tio": ("d58f58a0", "artifacts/small-model/sm217/gpu/sm217-rows-732.jsonl", "tk0b"),
}


def env_of():
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE", "SM189_SOURCE",
                                                             "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS",
                                                             "HELDOUT_EXTRA_LABEL_DB", "HELDOUT_GPU_MEMORY_FRACTION")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    return env


def spec(key):
    p = subprocess.run([PY, "-X", "utf8", str(RT / "scripts/sm117_head.py"), "info", "--model", key], cwd=RT, env=env_of(),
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
    p = subprocess.run([PY, "-X", "utf8", str(RT / "scripts/small_model_heldout.py"), "--pool", "732", "--users-file", str(users),
                        "--model", f"m={spec(key)}", "--only", f"m/{REF}", "--inputs", "e2s-query", "--split-existing",
                        "--deleted-cards", "neighbour", "--nonfinite-rows", "--prior-buckets", EDGES, "--time-limit", "1800",
                        "--out", str(out)], cwd=RT, env=env_of(), capture_output=True, text=True)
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
        print(f"[sm219-gpu-check] {key}: max |d| {d} ({secs} s) {'OK' if res[key]['ok'] else 'FAIL'}", flush=True)
    out = {"ok": all(r["ok"] for r in res.values()), "users": USERS, "tolerance": TOL, "label": REF, "models": res,
           "seconds": round(time.time() - t0)}
    (G / "check-gpu-sm219.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"ok": out["ok"], "max_abs": {k: r["max_abs"] for k, r in res.items()}, "seconds": out["seconds"]}))
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()

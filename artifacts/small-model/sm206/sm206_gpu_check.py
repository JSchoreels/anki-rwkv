"""SM206 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm206_gpu_check.py  ->  gpu/check-gpu-sm206.json

S1  the scorer of wt/sm206-run with SM206_ZERO_INPUTS unset reproduces the committed rows of Big with session inputs
    (SM187, both heads) and Big Instant-Only with session inputs (SM188, both heads) on users 2388, 4676 and 1712 of
    the 732 set at REF within 2e-5 (SM204's REF tolerance; the rows were scored in wt/sm187-run 05c20ad5, which
    wt/sm206-run equals with the switch unset). Gate: both.
S2  report only: the same 3 users with SM206_ZERO_INPUTS=22, the rows carry "zero_inputs": [22].
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm206-run")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm206/work/sm206-gpu-check")
G = HERE / "gpu"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
MODELS = {"sm187": (RS + "sm187-big-ses/expertium/big-showtime/master.pth", "origin/sm187",
                    "artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl", "sm187-big-ses"),
          "sm188": (RS + "sm188-big-ses-e2/expertium/big-inst/master.pth", "origin/sm188",
                    "artifacts/small-model/sm188/gpu/sm188-rows-732.jsonl", "sm188-big-ses")}
USERS = [2388, 4676, 1712]
REF = "w8+s8hx8"
TOL = 2e-5
FLAGS = ["--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
         "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000"]


def heads(r):
    return {"instant": r["benchmark"]["instant"]["LogLoss"], "curve": r["benchmark"]["ahead"]["LogLoss"]}


def committed(branch, path, label):
    raw = subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout
    got = {}
    for line in raw.decode("utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and r["user_id"] in USERS:
            got[r["user_id"]] = heads(r)
    return got


def score(name, pth, tag, zero):
    uf = WORK / "users.json"
    uf.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-{name}.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM206_ZERO_INPUTS", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS",
                                                              "HELDOUT_EXTRA_LABEL_DB")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    if zero:
        env["SM206_ZERO_INPUTS"] = zero
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(uf), "--model", f"{tag}=fork::{pth}", "--only", f"{tag}/{REF}", *FLAGS,
                        "--out", str(out)], cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got, zi = {}, {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]], zi[r["user_id"]] = heads(r), r.get("zero_inputs")
    return got, zi, round(time.time() - t0), p.returncode


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0, res = time.time(), {}
    for m, (pth, branch, path, src_tag) in MODELS.items():
        ref = committed(branch, path, f"{src_tag}/{REF}@e2s-query")
        got, zi, secs, rc = score(f"{m}-unset", pth, src_tag, None)
        both = set(got) == set(USERS) == set(ref)
        d = max(abs(got[u][h] - ref[u][h]) for u in USERS for h in ("instant", "curve")) if both else None
        res[f"S1_{m}"] = {"run_tree": got, "committed": ref, "source": f"{branch}:{path}", "max_abs": d, "tolerance": TOL,
                          "zero_inputs_field": zi, "seconds": secs, "exit": rc,
                          "ok": d is not None and math.isfinite(d) and d <= TOL and not any(zi.values())}
        got2, zi2, secs2, rc2 = score(f"{m}-zero22", pth, m + "z22", "22")
        res[f"S2_{m}_report_only"] = {"zero22": got2, "zero_inputs_field": zi2, "seconds": secs2, "exit": rc2}
    res["ok"] = all(res[k]["ok"] for k in res if k.startswith("S1"))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm206.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"], "max_abs": {k: v.get("max_abs") for k, v in res.items() if k.startswith("S1")}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

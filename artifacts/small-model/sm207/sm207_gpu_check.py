"""SM207 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm207_gpu_check.py  ->  gpu/check-gpu-sm207.json

S2  the scorer of wt/sm195-run reproduces the committed rows of both rule controls, both heads, within 2e-5 at REF and
    2e-4 at T24 (SM202's / SM203's / SM204's tolerances), 3 users each (the 732 set: 2388, 4676, 1712; the decisive
    users: the first 3 of users-decisive.json with a committed row):
      six-layer Tiny two-head with session inputs (SM183), arm T's control: 732 set at REF (SM183's rows), at T24
        (SM186's rows);
      six-layer Tiny Instant-Only with session inputs, labels-only cool-down (SM204 arm I), arm I2's control: 732 set
        at REF and T24, decisive users at REF (SM204's rows).
    Gate: all five.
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
WORK = Path("C:/Users/jonat/workspace/wt/sm207/work/sm207-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
BASE_IOLO = RS + f"sm204-io-lo-p2/expertium/{TRACK}/master.pth"
BASE_TTH = RS + f"sm183-th-ses-p2/expertium/{TRACK}/master.pth"
USERS732 = [2388, 4676, 1712]
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
TOL = {REF: 2e-5, T24: 2e-4}
ARCH = "w64-c1-d2p1u1"


def committed(branch, path, label, users=None):
    raw = subprocess.run(["git", "-C", REPO, "show", f"origin/{branch}:{path}"], capture_output=True, check=True).stdout
    got = {}
    for line in raw.decode("utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and (users is None or r["user_id"] in users):
            got[r["user_id"]] = {"instant": r["benchmark"]["instant"]["LogLoss"],
                                 "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got


def score(name, base, label, users, pool):
    uf = WORK / f"users-{name}.json"
    uf.write_text(json.dumps({"users": users}))
    out = WORK / f"rows-{name}.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                              "SM189_SOURCE", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", str(pool),
                        "--users-file", str(uf), "--model", f"m=expertium:{ARCH}:{base}", "--only", f"m/{label}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour",
                        "--nonfinite-rows", "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000", "--out", str(out)],
                       cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]] = {"instant": r["benchmark"]["instant"]["LogLoss"],
                                     "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got, round(time.time() - t0), p.returncode


def reproduce(name, base, label, branch, path, src_label, users, pool=732):
    ref = committed(branch, path, src_label, set(users))
    got, secs, rc = score(name, base, label, users, pool)
    ok_users = set(got) == set(users) == set(ref)
    d = max((abs(got[u][h] - ref[u][h]) for u in users for h in ("instant", "curve")), default=None) \
        if ok_users else None
    return {"run_tree": got, "committed": ref, "source": f"{branch}:{path} {src_label}", "users": users, "max_abs": d,
            "tolerance": TOL[label], "seconds": secs, "exit": rc,
            "ok": d is not None and math.isfinite(d) and d <= TOL[label]}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows204 = "artifacts/small-model/sm204/gpu/sm204-rows-{}.jsonl"
    have = committed("sm204", rows204.format("decisive"), "io-lo/" + REF + "@e2s-query")
    dec_users = [u for u in json.loads((HERE / "users-decisive.json").read_text())["users"] if u in have][:3]
    res = {
        "S2_sm183th_ref": reproduce("sm183th-ref", BASE_TTH, REF, "sm183", "artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl",
                                    "sm183-th-ses/" + REF + "@e2s-query", USERS732),
        "S2_sm183th_t24": reproduce("sm183th-t24", BASE_TTH, T24, "sm186", "artifacts/small-model/sm186/gpu/sm186-rows-732.jsonl",
                                    "sm183-th-ses/" + T24 + "@e2s-query", USERS732),
        "S2_sm204io_ref": reproduce("sm204io-ref", BASE_IOLO, REF, "sm204", rows204.format("732"),
                                    "io-lo/" + REF + "@e2s-query", USERS732),
        "S2_sm204io_t24": reproduce("sm204io-t24", BASE_IOLO, T24, "sm204", rows204.format("732"),
                                    "io-lo/" + T24 + "@e2s-query", USERS732),
        "S2_sm204io_decisive_ref": reproduce("sm204io-dec-ref", BASE_IOLO, REF, "sm204", rows204.format("decisive"),
                                             "io-lo/" + REF + "@e2s-query", dec_users, pool=1500),
    }
    res["ok"] = all(res[k]["ok"] for k in res if k.startswith("S2"))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm207.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"], "max_abs": {k: v.get("max_abs") for k, v in res.items() if k.startswith("S")}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

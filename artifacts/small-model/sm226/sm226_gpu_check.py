"""SM226 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm226_gpu_check.py  ->  gpu/check-gpu-sm226.json

S1  the recall-only extra pass (sm226_extra.py --kappa 0, filtered training exports) on the GPU on the longest gate
    user (6810), phase A + B, cap 0.8, 81,920 reviews, from the shipped Tiny Instant-Only sm217tio. Pass: exit 0,
    finite logged losses, peak <= 10,400 MiB, result.json records kappa 0.
S2  the scorer of wt/sm195-run with --dump, the two shipped Tiny models (sm217tio = SM217 tk0b, sm217tth = SM217 thk2b)
    in one run at T24 on 3 users of the 732 set: rows equal SM217's committed T24 rows within 1.5e-6, and the dumps
    equal SM217's 732 dumps (same review ids and labels, p_instant within 1e-6).
(The cool-down trainer's own smoke, sm226_run.py smoke, and the switch checks are separate tickets of the launcher.)
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm195-run")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/.codex/worktrees/sm226/anki-rwkv/work/sm226-gpu-check")
G = HERE / "gpu"
TIO = "C:/Users/jonat/workspace/wt/sm217/work/sm217-train/sm217-tk0b/master.pth"
TTH = "C:/Users/jonat/workspace/wt/sm217/work/sm217-train/sm217-thk2b/master.pth"
SHIP_DUMP = Path("C:/Users/jonat/workspace/wt/sm217/work/sm217-dump/e732")
TINY = "w64-c1-d2p1u1"
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
T24 = "w8+lr2.16.4q8x8"
TOL_ROW, TOL_DUMP = 1.5e-6, 1e-6


def s1():
    out = WORK / "train-io-k0-6810"
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm226_extra.py"), "--kappa", "0", "--arm", "ctl", "--arch", TINY,
                        "--loss", "instant", "--source", "user_id:0", "--base", TIO, "--out", str(out),
                        "--max-reviews", "81920", "--memory-fraction", "0.8", "--users", "6810", "--workers", "1",
                        "--log-every", "1"], cwd=R, env=env, capture_output=True, text=True)
    (WORK / "train-io-k0-6810.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{"phase"')]
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "lines": lines}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "kappa")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = bool(p.returncode == 0 and res.get("peak_allocated_mib") is not None
                     and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB and res.get("kappa") == 0.0 and lines
                     and all(math.isfinite(x["ce"]) for x in lines))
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


def s2():
    users = WORK / "users-s2.json"
    users.write_text(json.dumps({"users": USERS}))
    out, dump = WORK / "rows-s2.jsonl", WORK / "dump"
    out.unlink(missing_ok=True)
    dump.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                              "SM189_SOURCE", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(users), "--model", f"tk0b=expertium:{TINY}:{TIO}",
                        "--model", f"thk2b=expertium:{TINY}:{TTH}", "--only", f"tk0b/{T24}", "--only", f"thk2b/{T24}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour",
                        "--nonfinite-rows", "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000", "--dump", str(dump),
                        "--out", str(out)], cwd=R, env=env, capture_output=True, text=True)
    (WORK / "s2.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0)}
    raw = out.read_text(encoding="utf-8") if out.exists() else ""
    src = "d58f58a08b9f69fe5038256b47040399615c8f20:artifacts/small-model/sm217/gpu/sm217-rows-732.jsonl"
    committed = subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True).stdout.decode("utf-8")
    for tag in ("tk0b", "thk2b"):
        got = rows_of(raw, f"{tag}/{T24}@e2s-query")
        ref = rows_of(committed, f"{tag}/{T24}@e2s-query")
        d = max((abs(got[u] - ref[u]) for u in USERS), default=None) if set(got) == set(USERS) == set(ref) else None
        dd, same_ids = 0.0, True
        for u in USERS:
            name = f"{u}_{tag}_{T24}@e2s-query.npz"
            fa, fb = dump / name, SHIP_DUMP / name
            if not (fa.exists() and fb.exists()):
                dd, same_ids = None, False
                break
            a, b = np.load(fa), np.load(fb)
            same_ids = same_ids and np.array_equal(a["review_th"], b["review_th"]) and np.array_equal(a["y"], b["y"])
            dd = max(dd, float(np.abs(np.asarray(a["p_instant"], float) - np.asarray(b["p_instant"], float)).max()))
        res[tag] = {"rows_max_abs": d, "dump_max_abs": dd, "dump_same_reviews": same_ids,
                    "ok": d is not None and d <= TOL_ROW and dd is not None and dd <= TOL_DUMP and same_ids}
    res["ok"] = bool(p.returncode == 0 and res["tk0b"]["ok"] and res["thk2b"]["ok"])
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"S1_instant_only_k0": s1(), "S2_dump_t24": s2()}
    res["ok"] = bool(all(v["ok"] for v in res.values()))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm226.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"], "S1_peak_mib": res["S1_instant_only_k0"].get("peak_allocated_mib"),
                      "S1_reviews_per_second": res["S1_instant_only_k0"].get("reviews_per_second"),
                      "S2": {k: res["S2_dump_t24"][k] for k in ("tk0b", "thk2b")}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

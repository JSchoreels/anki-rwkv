"""SM217 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm217_gpu_check.py  ->  gpu/check-gpu-sm217.json

S1  both recall-weighted extra passes on the GPU at K = 0, on the longest gate user (6810), phase A + B, cap 0.8,
    81,920 reviews: the two-head wrapper (sm217_train.py --kappa 0 --curve-weight 2, --loss both) from sm209tth and the
    Instant-Only wrapper (sm216_train.py --kappa 0) from sm204tio. Pass: exit 0, finite logged losses, peak <= 10,400
    MiB, result.json records kappa 0 (and, two-head, curve weight 2 and one patched call per get_loss).
S2  the scorer of wt/sm195-run with --dump, the two shipped Tiny models in one run at T24 on 3 users of the 732 set:
    rows equal the committed T24 rows (sm204tio: origin/sm204 io-lo; sm209tth: origin/sm209 x2) within 1.5e-6, and the
    dumps equal SM214's 732 dumps (same review ids and labels, p_instant within 1e-6).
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
WORK = Path("C:/Users/jonat/workspace/wt/sm217/work/sm217-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
TIO = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm204-io-lo-p2/expertium/{TRACK}/master.pth"
TTH = "C:/Users/jonat/workspace/wt/sm209/work/sm209-train/sm209-x2/master.pth"
SHIP_DUMP = Path("C:/Users/jonat/workspace/wt/sm214/work/ens/dump/e732")
TINY = "w64-c1-d2p1u1"
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
T24 = "w8+lr2.16.4q8x8"
TOL_ROW, TOL_DUMP = 1.5e-6, 1e-6


def train_smoke(name, script, base, loss, extra):
    out = WORK / f"train-{name}"
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(HERE / script)] + extra + [
        "--arm", "ctl", "--arch", TINY, "--loss", loss, "--source", "user_id:0", "--base", base, "--out", str(out),
        "--max-reviews", "81920", "--memory-fraction", "0.8", "--users", "6810", "--workers", "1", "--log-every", "1"],
        cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"train-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{"phase"')]
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "lines": lines}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "kappa", "curve_loss_weight", "patched_calls",
                                          "get_loss_calls")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    ok = (p.returncode == 0 and res.get("peak_allocated_mib") is not None
          and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB and res.get("kappa") == 0.0 and lines
          and all(math.isfinite(x["ce"]) and math.isfinite(x.get("curve", 0.0)) for x in lines))
    if loss == "both":
        ok = ok and res.get("curve_loss_weight") == 2.0 and res.get("patched_calls") == res.get("get_loss_calls") == 2
    res["ok"] = bool(ok)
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
                        "--users-file", str(users), "--model", f"io-lo=expertium:{TINY}:{TIO}",
                        "--model", f"x2=expertium:{TINY}:{TTH}", "--only", f"io-lo/{T24}", "--only", f"x2/{T24}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour",
                        "--nonfinite-rows", "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000", "--dump", str(dump),
                        "--out", str(out)], cwd=R, env=env, capture_output=True, text=True)
    (WORK / "s2.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0)}
    raw = out.read_text(encoding="utf-8") if out.exists() else ""
    for tag, branch in (("io-lo", "sm204"), ("x2", "sm209")):
        got = rows_of(raw, f"{tag}/{T24}@e2s-query")
        src = f"origin/{branch}:artifacts/small-model/{branch}/gpu/{branch}-rows-732.jsonl"
        ref = rows_of(subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True)
                      .stdout.decode("utf-8"), f"{tag}/{T24}@e2s-query")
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
    res["ok"] = bool(p.returncode == 0 and res["io-lo"]["ok"] and res["x2"]["ok"])
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"S1_two_head_k0_w2": train_smoke("th-k0-6810", "sm217_train.py", TTH, "both",
                                            ["--kappa", "0", "--curve-weight", "2"]),
           "S1_instant_only_k0": train_smoke("io-k0-6810", "sm216_train.py", TIO, "instant", ["--kappa", "0"]),
           "S2_dump_t24": s2()}
    res["ok"] = bool(all(v["ok"] for v in res.values()))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm217.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"],
                      "S1_peak_mib": {k: v.get("peak_allocated_mib") for k, v in res.items() if k.startswith("S1")},
                      "S1_reviews_per_second": {k: v.get("reviews_per_second") for k, v in res.items()
                                                if k.startswith("S1")},
                      "S2": {k: res["S2_dump_t24"][k] for k in ("io-lo", "x2")}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

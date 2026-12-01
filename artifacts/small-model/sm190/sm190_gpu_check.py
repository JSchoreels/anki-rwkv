"""SM190 GPU smoke (one queue ticket, design.md "Proofs"): python sm190_gpu_check.py  ->  gpu/check-gpu-sm190.json

G2  training memory and speed: the five-layer write-back arm (session base, deck:1 cut) on the longest gate training
    user (6810) at 81,920 reviews (SM189's cap: 163,840 ran out of memory on the six-layer model), phases A and B,
    GPU cap 0.8. Failure stops the launcher (no smaller cap is tried: the arms must match SM189's 81,920).
G3  the scorer on the GPU path, 3 users of the 732 set, session inputs: the five-layer cut of the session base equals
    the six-layer session model with deck:1's residual branch zeroed (time mixer W_o = 0): REF without writers and with
    the writers' init within 1.5e-6 per user (rows are rounded to 6 decimals), T24 with the writers by the
    discrete-codec rule (per user <= 3e-4, mean <= 1e-4), and the writers change the rows (the hook is live).
The NVRTC long-T kernel check (SM189's G1) is not repeated: the kernel code is unchanged (run tree diff vs 37b5561b =
the trainer only, CPU proof C0) and it passed on this GPU on 12-01.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm190-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm190/work/sm190-gpu-check")
CHECK = Path("C:/Users/jonat/workspace/wt/sm190/work/sm190-check")   # six-zeroed.pth, five-cut.pth (CPU proof C4)
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
BASE_SES = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/{TRACK}/master.pth"
FIVE, SIX, DROP = "w64-c1-d1p1u1", "w64-c1-d2p1u1", "rwkv_modules.1.blocks.1."
USERS = [2388, 4676, 1712]
MAX_REVIEWS = 81920


def train_smoke():
    out = WORK / f"train-smoke-{MAX_REVIEWS}"
    env = dict(os.environ, SM179_INPUTS="session")
    for k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START"):
        env.pop(k, None)
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm189_train.py"), "--arm", "wb", "--base", BASE_SES,
                        "--arch", FIVE, "--drop", DROP, "--out", str(out), "--users", "6810", "--max-reviews",
                        str(MAX_REVIEWS), "--workers", "1", "--memory-fraction", "0.8", "--log-every", "1"], cwd=R,
                       env=env, capture_output=True, text=True)
    (WORK / f"train-smoke-{MAX_REVIEWS}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0)}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("reviews", "training_seconds", "reviews_per_second", "peak_allocated_mib",
                                          "trunk_parameters", "writer_parameters", "arch")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = p.returncode == 0 and res.get("arch") == FIVE
    return res


def scorer(name, arch, pth, label, extra):
    users = WORK / "users-g3.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-g3-{name}.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                              "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM11_INPUTS")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session", **extra})
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(users), "--model", f"m=expertium:{arch}:{pth}", "--only", f"m/{label}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
                        "--out", str(out)], cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"g3-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]] = r["benchmark"]["instant"]["LogLoss"]
    return got


def scorer_checks():
    writers = CHECK / "writers-init.pth"
    six, five = CHECK / "six-zeroed.pth", CHECK / "five-cut.pth"
    res = {}
    for fmt, label, wr in (("REF", "w8+s8hx8", False), ("REF_writers", "w8+s8hx8", True),
                           ("T24_writers", "w8+lr2.16.4q8x8", True)):
        extra = {"SM189_WRITERS": str(writers)} if wr else {}
        a = scorer(f"{fmt}-six-zeroed", SIX, six, label, extra)
        b = scorer(f"{fmt}-five", FIVE, five, label, extra)
        ok_users = len(a) == len(USERS) and set(a) == set(b)
        d = [b[u] - a[u] for u in a] if ok_users else []
        entry = {"six_zeroed": a, "five": b, "max_abs": max(map(abs, d)) if d else None,
                 "mean": sum(d) / len(d) if d else None}
        if fmt.startswith("REF"):
            entry["ok"] = bool(d) and entry["max_abs"] <= 1.5e-6
        else:
            entry["ok"] = bool(d) and entry["max_abs"] <= 3e-4 and abs(entry["mean"]) <= 1e-4
        res[fmt] = entry
    if res["REF"]["five"] and res["REF_writers"]["five"]:
        res["writers_live_max_abs"] = max(abs(res["REF_writers"]["five"][u] - res["REF"]["five"][u])
                                          for u in res["REF"]["five"] if u in res["REF_writers"]["five"])
    res["ok"] = all(res[f]["ok"] for f in ("REF", "REF_writers", "T24_writers")) and \
        (res.get("writers_live_max_abs") or 0) > 0
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"G2_train_81920": train_smoke()}
    res["G3_scorer"] = scorer_checks()
    res["max_reviews"] = MAX_REVIEWS if res["G2_train_81920"]["ok"] else 0
    res["ok"] = bool(res["G2_train_81920"]["ok"] and res["G3_scorer"]["ok"])
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm190.json").write_text(json.dumps(res, indent=1))
    if res["ok"]:
        (G / "max-reviews").write_text(str(MAX_REVIEWS))
    print(json.dumps({"ok": res["ok"], "G2": {k: res["G2_train_81920"].get(k) for k in
                                              ("reviews_per_second", "peak_allocated_mib")},
                      "G3": res["G3_scorer"]["ok"], "seconds": res["seconds"]}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

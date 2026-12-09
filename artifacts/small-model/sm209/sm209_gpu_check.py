"""SM209 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm209_gpu_check.py  ->  gpu/check-gpu-sm209.json

S1  the curve-weighted extra pass on the GPU: sm209_train.py --curve-weight 2 (SM197 tth's command otherwise) on the
    longest gate user (6810) at 81,920 reviews, phase A + B, cap 0.8, from the SM207 arm T base (seed 2025). Pass:
    exit 0, finite logged losses, peak <= 10,400 MiB, result.json records curve_loss_weight 2.0.
S2  the scorer of wt/sm195-run reproduces committed rows on 3 users of the 732 set, both heads, within 2e-5 at REF and
    2e-4 at T24 (SM202 / SM203's tolerances): the next-family Tiny two-head (SM197 tth) at REF and T24 (SM197's rows),
    and SM207 arm T seed 2025 at REF (SM207's rows, sha256-pinned local file).
"""
import hashlib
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
WORK = Path("C:/Users/jonat/workspace/wt/sm209/work/sm209-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
BASE_T = RS + f"sm207-th-t187-p2/expertium/{TRACK}/master.pth"
SM197_TTH = "C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth"
SM207_732 = Path("C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/sm207-rows-732.jsonl")
SM207_732_SHA = "41304fd534989af9076098c67fd4fd536dc3034c9e94f85d422fa66b5868b293"
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
TOL = {REF: 2e-5, T24: 2e-4}
ARCH = "w64-c1-d2p1u1"


def train_smoke():
    out = WORK / "train-x2-6810"
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0"})
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm209_train.py"), "--curve-weight", "2", "--arm", "ctl",
                        "--arch", ARCH, "--loss", "both", "--source", "user_id:0", "--base", BASE_T, "--out", str(out),
                        "--max-reviews", "81920", "--memory-fraction", "0.8", "--users", "6810", "--workers", "1",
                        "--log-every", "1"], cwd=R, env=env, capture_output=True, text=True)
    (WORK / "train-x2-6810.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{"phase"')]
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "lines": lines}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "curve_loss_weight")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = bool(p.returncode == 0 and res.get("peak_allocated_mib") is not None
                     and res["peak_allocated_mib"] <= PEAK_LIMIT_MIB and res.get("curve_loss_weight") == 2.0
                     and lines and all(math.isfinite(x["ce"]) and math.isfinite(x["curve"]) for x in lines))
    return res


def rows_of(raw, label):
    got = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and r["user_id"] in USERS:
            got[r["user_id"]] = {"instant": r["benchmark"]["instant"]["LogLoss"],
                                 "curve": r["benchmark"]["ahead"]["LogLoss"]}
    return got


def committed(src, label):
    if src == "sm207-local":
        raw = SM207_732.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SM207_732_SHA:
            raise SystemExit("SM207 rows changed")
        return rows_of(raw.decode("utf-8"), label)
    raw = subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True).stdout
    return rows_of(raw.decode("utf-8"), label)


def score(name, base, label):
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
                        "--users-file", str(users), "--model", f"m=expertium:{ARCH}:{base}", "--only", f"m/{label}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour",
                        "--nonfinite-rows", "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000", "--out", str(out)],
                       cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"s2-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = rows_of(out.read_text(encoding="utf-8"), f"m/{label}@e2s-query") if out.exists() else {}
    return got, round(time.time() - t0)


def reproduce(name, base, label, src, src_label):
    got, secs = score(name, base, label)
    ref = committed(src, src_label)
    ok_users = set(got) == set(USERS) == set(ref)
    d = max((abs(got[u][h] - ref[u][h]) for u in USERS for h in ("instant", "curve")), default=None) \
        if ok_users else None
    return {"run_tree": got, "committed": ref, "source": f"{src} {src_label}", "max_abs": d,
            "tolerance": TOL[label], "seconds": secs, "ok": d is not None and math.isfinite(d) and d <= TOL[label]}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    c197 = "origin/sm197:artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl"
    res = {"S1_x2_extra_pass_81920": train_smoke()}
    res["S2_sm197_ref"] = reproduce("sm197-ref", SM197_TTH, REF, c197, "tth-ctl/" + REF + "@e2s-query")
    res["S2_sm197_t24"] = reproduce("sm197-t24", SM197_TTH, T24, c197, "tth-ctl/" + T24 + "@e2s-query")
    res["S2_sm207t_ref"] = reproduce("sm207t-ref", BASE_T, REF, "sm207-local", "th-t187/" + REF + "@e2s-query")
    res["ok"] = bool(res["S1_x2_extra_pass_81920"]["ok"] and all(res[k]["ok"] for k in res if k.startswith("S2")))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm209.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"], "S1_peak_mib": res["S1_x2_extra_pass_81920"].get("peak_allocated_mib"),
                      "S1_reviews_per_second": res["S1_x2_extra_pass_81920"].get("reviews_per_second"),
                      "S2_max_abs": {k: v.get("max_abs") for k, v in res.items() if k.startswith("S2")}}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

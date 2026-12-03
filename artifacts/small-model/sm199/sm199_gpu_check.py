"""SM199 GPU smoke (the launcher's first queue ticket): python sm199_gpu_check.py  ->  gpu/check-gpu-sm199.json

G2  training memory: the two writer arms from scratch (a = five-layer + shared writer, c = six-layer + shared writer) on
    the longest gate training user (6810) at 81,920 reviews (SM189's cap), GPU cap 0.8. Both pass if they run and their
    peak allocated memory is at most 10,400 MiB (the cap 0.8 = 13,025 MiB divided by SM189's full-run / smoke peak ratio
    1.19 and a 5% margin, as SM195); otherwise 40,960 is tried the same way (design.md section 7: one cap for ALL arms).
    The chosen cap goes to gpu/max-reviews; the control b (six-layer, no writer) is measured at it for the record.
G2b speed: the first 20 users of the seed-2025 order at the chosen cap, arms a and b (reviews/s for the ETA).
G3  the scorer on the GPU path, 3 users of the 732 set, session inputs, the five-layer cut of the six-layer Tiny
    Instant-Only with session inputs (SM183) (CPU proof C7's five-cut.pth) and the shared writer's init
    (writers-init.pth): with every gate at zero (SM189_ZERO_GATE=1) it equals the stock scorer at REF (per user
    <= 3e-6, |mean| <= 1.5e-6: rows are rounded to 6 decimals, SM195's G3 bound) and at T24 (the discrete-codec rule:
    per user <= 3e-4, |mean| <= 1e-4); the same at T24 on the six-layer model (arm c's path); the init writes change the
    rows at REF and T24 (the hook is live, deck:0 included). T24 = w8+lr2.16.4q8x8 codes the card and note states only
    (scripts/state_vq.py STATE_STREAMS = (0, 2)); the deck state is float in the scorer at REF and T24, for the control
    and the writer arms alike, so the deck:0 write runs through the float interleaved WKV (no codec change).
G3 runs first (about 5 min), so a scorer failure stops the smoke before the trainings; an empty row file records
the tail of its log in the JSON. Regression (12-03 18:48): G3 found the scorer's RWKV7_WKV operators unregistered
on the GPU for the deck:0 write (fixed in the run tree: sm189_writeback.ensure_cuda_wkv).
The NVRTC long-T kernel check (SM189's G1) is not repeated: the kernels are unchanged (CPU proof C0: the run tree
differs from SM195's 7b7a86c7 only in the writer module and the new trainer) and it passed on this GPU (SM195, 12-02).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm199-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm199/work/sm199-gpu-check")
CHECK = Path("C:/Users/jonat/workspace/wt/sm199/work/sm199-check")   # five-cut.pth, writers-init.pth (CPU proof C7)
G = HERE / "gpu"
BASE6 = ("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/E89-F65e-F77a/"
         "master.pth")
FIVE, SIX = "w64-c1-d1p1u1", "w64-c1-d2p1u1"
USERS = [2388, 4676, 1712]
PEAK_LIMIT_MIB = 10400
CAPS = (81920, 40960)
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
ERRORS = {}


def train_smoke(name, arch, writer, max_reviews, extra):
    out = WORK / f"train-{name}"
    env = dict(os.environ, SM179_INPUTS="session", PYTORCH_JIT="0")
    for k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START"):
        env.pop(k, None)
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm199_train.py"), "--arch", arch, "--writer", writer,
                        "--out", str(out), "--max-reviews", str(max_reviews), "--memory-fraction", "0.8"] + extra,
                       cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"train-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0)}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r[k] for k in ("users", "reviews", "training_seconds", "reviews_per_second",
                                      "peak_allocated_mib", "trunk_parameters", "writer_parameters",
                                      "writer_gate_means_last_window", "nonfinite_users")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = p.returncode == 0 and res.get("nonfinite_users") == 0
    return res


def scorer(name, arch, pth, label, extra):
    users = WORK / "users-g3.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-g3-{name}.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                              "SM189_SOURCE", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session", **extra})
    t0 = time.time()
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
    if len(got) < len(USERS):
        ERRORS[name] = {"exit": p.returncode, "tail": (p.stdout + p.stderr)[-600:]}
    return got, round(time.time() - t0)


def scorer_checks():
    writers = CHECK / "writers-init.pth"
    five = CHECK / "five-cut.pth"
    res = {}
    cases = (("five_REF", FIVE, five, REF, True), ("five_T24", FIVE, five, T24, True),
             ("six_T24", SIX, BASE6, T24, False))
    for name, arch, pth, label, live in cases:
        stock, ts = scorer(f"{name}-stock", arch, pth, label, {})
        zero, tz = scorer(f"{name}-zero", arch, pth, label, {"SM189_WRITERS": str(writers), "SM189_ZERO_GATE": "1"})
        entry = {"stock": stock, "zero_gate": zero, "seconds": {"stock": ts, "zero_gate": tz}}
        ok_users = len(stock) == len(USERS) and set(stock) == set(zero)
        d = [zero[u] - stock[u] for u in stock] if ok_users else []
        entry["zero_max_abs"] = max(map(abs, d)) if d else None
        entry["zero_mean"] = sum(d) / len(d) if d else None
        if label == REF:
            ok = bool(d) and entry["zero_max_abs"] <= 3e-6 and abs(entry["zero_mean"]) <= 1.5e-6
        else:
            ok = bool(d) and entry["zero_max_abs"] <= 3e-4 and abs(entry["zero_mean"]) <= 1e-4
        if live:
            init, ti = scorer(f"{name}-init", arch, pth, label, {"SM189_WRITERS": str(writers)})
            entry["init"], entry["seconds"]["init"] = init, ti
            di = [abs(init[u] - stock[u]) for u in stock if u in init] if ok_users else []
            entry["init_max_abs"] = max(di) if len(di) == len(USERS) else None
            ok = ok and (entry["init_max_abs"] or 0) > 0
        entry["ok"] = bool(ok)
        res[name] = entry
    res["ok"] = all(res[n]["ok"] for n, *_ in cases)
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"G3_scorer": scorer_checks()}
    res["G3_scorer"]["errors"] = ERRORS
    chosen = 0
    if not res["G3_scorer"]["ok"]:
        res["ok"], res["seconds"] = False, round(time.time() - t0)
        (G / "check-gpu-sm199.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"ok": False, "G3": False, "errors": {k: v["tail"][-200:] for k, v in ERRORS.items()}}))
        sys.exit(1)
    one = ["--user-list", "6810", "--workers", "1", "--log-every", "1"]
    for cap in CAPS:
        ok = True
        for arm, arch in (("a", FIVE), ("c", SIX)):
            r = train_smoke(f"{arm}-6810-{cap}", arch, "shared24", cap, one)
            r["ok"] = r["ok"] and r.get("peak_allocated_mib", 1e9) <= PEAK_LIMIT_MIB
            res[f"G2_{arm}_{cap}"] = r
            ok = ok and r["ok"]
            if not ok:
                break
        if ok:
            chosen = cap
            break
    res["max_reviews"] = chosen
    if chosen:
        res[f"G2_b_{chosen}"] = train_smoke(f"b-6810-{chosen}", SIX, "none", chosen, one)
        many = ["--smoke", "20", "--workers", "6", "--log-every", "10"]
        res["G2b_a_20users"] = train_smoke("a-20users", FIVE, "shared24", chosen, many)
        res["G2b_b_20users"] = train_smoke("b-20users", SIX, "none", chosen, many)
    res["ok"] = chosen > 0 and res["G3_scorer"]["ok"] and all(res[k]["ok"] for k in res if k.startswith(("G2_b", "G2b")))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm199.json").write_text(json.dumps(res, indent=1))
    if res["ok"]:
        (G / "max-reviews").write_text(str(chosen))
    print(json.dumps({"ok": res["ok"], "max_reviews": chosen,
                      "G2_peak_mib": {k: v.get("peak_allocated_mib") for k, v in res.items() if k.startswith("G2_")},
                      "G2b_reviews_per_second": {k: v.get("reviews_per_second") for k, v in res.items()
                                                 if k.startswith("G2b")},
                      "G3": res["G3_scorer"]["ok"], "seconds": res["seconds"]}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

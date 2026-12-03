"""SM198 GPU smoke (one queue ticket, design.md "GPU smoke"): python sm198_gpu_check.py  ->  gpu/check-gpu-sm198.json

S1  trainer smoke of both pass folders (expertium_decay smoke: the folder's options and start on the trainer's smoke
    rows, 2 users x 512 reviews, scratch copy): exit 0.
S2  memory / speed probe: the probe folders (the pass folders cut to their first 40 users, 1,064,791 reviews) trained
    to completion through the real entry at cap 0.8. Pass: status complete, every update loss finite, the trainer
    implementation hash = 4654d729... and the source fingerprint = 80b9adf3... (those of both starting models), the
    first update's learning rate = 7e-5 / 200 (the pass's peak and warmup), peak allocated <= 13,000 MiB.
S3  the scorer tree (wt/sm187-run) reproduces committed rows on the GPU, 3 users of the 732 set (2388, 4676, 1712),
    both heads, cap 0.8:
    (a) Big Instant-Only with session inputs (SM188), REF, SM179_INPUTS=session = SM188's committed rows, |d| <= 1.5e-6;
    (b) Big two-head with session inputs (SM187), REF, session = SM187's committed rows, |d| <= 1.5e-6;
    (c) the show-time instant-only big model (SM99) and the show-time big model (SM91s2), F6 (w8+lr2.16.4q6x8), flag
        unset = the low-rank run's (SM152) committed F6 rows: "exact" if |d| <= 1.5e-6, else the discrete-codec rule
        (per user <= 3e-4, review-weighted mean signed <= 1e-4) = "pass (discrete rule)", else fail.
Any failure: exit 1 (the launcher stops before training).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
RUN = W / "sm179-run"
SR = W / "sm187-run"
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = W / "sm198/work/sm198-gpu-check"
G = HERE / "gpu"
RS = RUN / "artifacts/small-model"
TRACKS = {"io": "big-inst", "th": "big-showtime"}
IMPLEMENTATION = "4654d729cade8325867c0cd961c615dbad26e11d9889d4f81791edf9555c1009"
FINGERPRINT = "80b9adf3bf0e66ec3e1485f74afdfaff5733c17424328a7e79c4e3d0925908da"
PEAK, WARMUP = 7e-5, 200
PEAK_LIMIT_MIB = 13000
USERS = [2388, 4676, 1712]
TOL = 1.5e-6
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
EDGES = "0,1,3,5,9,16,32,128,300,1000"
SCORE = {   # case: (model path, inputs, label, committed (branch, path, label))
    "a_sm188_ref": (RS / "sm188-big-ses-e2/expertium/big-inst/master.pth", "session", REF,
                    ("sm188", "artifacts/small-model/sm188/gpu/sm188-rows-732.jsonl", "sm188-big-ses/" + REF)),
    "b_sm187_ref": (RS / "sm187-big-ses/expertium/big-showtime/master.pth", "session", REF,
                    ("sm187", "artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl", "sm187-big-ses/" + REF)),
    "c_sm99_f6": (W / "sm99/artifacts/small-model/sm99-big-inst-e2/expertium/big-inst/master.pth", "", F6,
                  ("sm152", "artifacts/small-model/sm152/gpu/sm152-rows-732.jsonl", "sm99-big-inst-e2/" + F6)),
    "c_sm91s2_f6": (W / "sm91s2/artifacts/small-model/sm91s2-big-showtime/expertium/big-showtime/master.pth", "", F6,
                    ("sm152", "artifacts/small-model/sm152/gpu/sm152-rows-732.jsonl", "sm91s2-big-showtime/" + F6)),
}


def env_for(inputs, deleted=None):
    e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                          "SM11_INPUTS", "HELDOUT_GPU_MEMORY_FRACTION", "HELDOUT_EXTRA_LABEL_DB")}
    e["PYTORCH_JIT"] = "0"
    if inputs:
        e["SM179_INPUTS"] = inputs
    if deleted:
        e["RWKV_DELETED_CARDS"] = deleted
    return e


def trainer(cmd, folder):
    e = dict(env_for("session", "neighbour"), SM179_CODE=str(RUN))
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm198_run.py"), cmd, "--out", str(RS / folder)], cwd=str(RUN),
                       env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"{cmd}-{folder}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    return p, round(time.time() - t0, 1)


def s1(arm):
    p, sec = trainer("smoke", f"sm198-big-{arm}-pass")
    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith('{"smoke"')), None)
    info = json.loads(line) if line else {"tail": (p.stdout + p.stderr)[-800:]}
    return {"ok": p.returncode == 0 and info.get("status") == "complete", "exit": p.returncode, "seconds": sec, **info}


def s2(arm):
    folder = f"sm198-big-{arm}-probe"
    case = RS / folder / "expertium" / TRACKS[arm]
    if not (case / "result.json").exists() or json.loads((case / "result.json").read_text()).get("status") != "complete":
        p, sec = trainer("run", folder)
        rc = p.returncode
    else:
        rc, sec = 0, 0.0
    try:
        r = json.loads((case / "result.json").read_text())
    except FileNotFoundError:
        return {"ok": False, "exit": rc, "error": "no result.json"}
    ups = [json.loads(x) for x in (case / "updates.jsonl").read_text().splitlines() if x.strip()]
    first_lr = ups[0]["lr"] if ups else None
    out = {k: r.get(k) for k in ("status", "updates", "review_presentations", "training_seconds", "reviews_per_second",
                                 "peak_allocated_mib", "peak_reserved_mib", "peak_process_tree_rss_mib",
                                 "implementation_sha256", "curve_loss_weight")}
    out.update(exit=rc, seconds=sec, source_tree_sha256=(r.get("provenance") or {}).get("source_tree_sha256"),
               first_lr=first_lr, nonfinite_losses=sum(1 for u in ups if not math.isfinite(u["loss"])),
               mean_loss=round(sum(u["loss"] for u in ups) / len(ups), 6) if ups else None)
    out["ok"] = (rc == 0 and r.get("status") == "complete" and out["nonfinite_losses"] == 0 and len(ups) > 0
                 and r.get("implementation_sha256") == IMPLEMENTATION and out["source_tree_sha256"] == FINGERPRINT
                 and first_lr is not None and abs(first_lr - PEAK / WARMUP) <= 1e-12
                 and (r.get("peak_allocated_mib") or 1e9) <= PEAK_LIMIT_MIB)
    return out


def committed(branch, path, label):
    raw = subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout
    got = {}
    for line in raw.decode("utf-8").splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if x.get("label", "").split("@")[0] == label and "benchmark" in x:
            got[x["user_id"]] = x
    return got


def s3(case):
    pth, inputs, label, (branch, path, clabel) = SCORE[case]
    out = WORK / f"s3-{case}.jsonl"
    out.unlink(missing_ok=True)
    uf = WORK / "s3-users.json"
    uf.write_text(json.dumps({"users": USERS}))
    e = dict(env_for(inputs), HELDOUT_GPU_MEMORY_FRACTION="0.8")
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", "-W", "ignore", "scripts/small_model_heldout.py", "--pool", "732",
                        "--users-file", str(uf), "--model", f"m=fork::{Path(pth).as_posix()}", "--only", f"m/{label}",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
                        "--prior-buckets", EDGES, "--time-limit", "3600", "--out", str(out)],
                       cwd=str(SR), env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"s3-{case}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    mine = {}
    if out.exists():
        for line in open(out, encoding="utf-8"):
            x = json.loads(line)
            if "benchmark" in x:
                mine[x["user_id"]] = x
    ref = committed(branch, path, clabel)
    diffs, signed, weights, sizes_ok = {}, [], [], True
    for u in USERS:
        if u not in mine or u not in ref:
            return {"ok": False, "exit": p.returncode, "missing": u, "tail": (p.stdout + p.stderr)[-600:]}
        for h in ("ahead", "instant"):
            a, b = mine[u]["benchmark"][h], ref[u]["benchmark"][h]
            sizes_ok &= a["size"] == b["size"]
            diffs[f"{u}/{h}"] = round(a["LogLoss"] - b["LogLoss"], 9)
            signed.append((a["LogLoss"] - b["LogLoss"]) * b["size"])
            weights.append(b["size"])
    worst = max(abs(v) for v in diffs.values())
    mean = sum(signed) / sum(weights)
    exact = sizes_ok and worst <= TOL
    if case.startswith("c_"):
        ok, how = (True, "exact") if exact else ((True, "pass (discrete rule)") if sizes_ok and worst <= 3e-4 and abs(mean) <= 1e-4 else (False, "fail"))
    else:
        ok, how = exact, ("exact" if exact else "fail")
    return {"ok": ok and p.returncode == 0, "result": how, "exit": p.returncode, "worst_abs_diff": worst,
            "weighted_mean_signed_diff": mean, "sizes_equal": sizes_ok, "diffs": diffs, "committed": f"{branch}:{path}",
            "seconds": round(time.time() - t0, 1)}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for arm in ("io", "th"):
        res[f"s1_smoke_{arm}"] = s1(arm)
        print(json.dumps({f"s1_smoke_{arm}": res[f"s1_smoke_{arm}"]["ok"]}), flush=True)
    for arm in ("io", "th"):
        res[f"s2_probe_{arm}"] = s2(arm)
        print(json.dumps({f"s2_probe_{arm}": res[f"s2_probe_{arm}"]["ok"],
                          "reviews_per_second": res[f"s2_probe_{arm}"].get("reviews_per_second"),
                          "peak_allocated_mib": res[f"s2_probe_{arm}"].get("peak_allocated_mib")}), flush=True)
    for case in SCORE:
        res[f"s3_{case}"] = s3(case)
        print(json.dumps({f"s3_{case}": res[f"s3_{case}"]["ok"], "result": res[f"s3_{case}"].get("result")}), flush=True)
    res["all_ok"] = all(v["ok"] for k, v in res.items() if isinstance(v, dict))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm198.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"sm198_gpu_check": res["all_ok"], "seconds": res["seconds"]}), flush=True)
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

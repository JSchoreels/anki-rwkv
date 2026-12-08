#!/usr/bin/env python
"""SM208 scorer smoke (one queue ticket, design.md "GPU smoke"): python sm208_gpu_check.py -> gpu/check-gpu-sm208.json

The scorer tree wt/sm206-run (b4522fe9 = wt/sm187-run 05c20ad5 + the opt-in SM206_ZERO_INPUTS), fork::, session and
show-time inputs, the launcher's flags, cap 0.8. Big with session inputs (SM187) = the committed sm187-big-ses master.
S1 (gate) switch unset: reproduces SM187's committed REF rows (origin/sm187) on users 2388, 4676, 1712 of the 732 set
   and on the first 3 Big decisive users (with HELDOUT_EXTRA_LABEL_DB, as SM187), both heads, within 2e-5.
S2 (gate) SM206_ZERO_INPUTS=22: reproduces SM206's committed rows of SM187 with input 22 zeroed (origin/sm206,
   sm187z22) on the same 3 users of the 732 set within 2e-5, and the rows carry "zero_inputs": [22].
S3 (report only) switch unset, SM187 at T24 (w8+lr2.16.4q8x8) and F6 (w8+lr2.16.4q6x8) on the 3 users of the 732 set:
   finite rows, and their difference to REF.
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
WORK = Path("C:/Users/jonat/workspace/wt/sm208/work/sm208-gpu-check")
G = HERE / "gpu"
PTH = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm187-big-ses/expertium/big-showtime/master.pth"
LABELS_DB = "C:/Users/jonat/workspace/wt/sm187/work/label-db-decisive-big"
USERS = [2388, 4676, 1712]
REF, T24, F6 = "w8+s8hx8", "w8+lr2.16.4q8x8", "w8+lr2.16.4q6x8"
TOL = 2e-5
FLAGS = ["--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
         "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000"]


def heads(r):
    return {"instant": r["benchmark"]["instant"]["LogLoss"], "curve": r["benchmark"]["ahead"]["LogLoss"]}


def committed(branch, path, label, users):
    raw = subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout
    got = {}
    for line in raw.decode("utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and r["user_id"] in users:
            got[r["user_id"]] = heads(r)
    return got


def score(name, tag, labels, users, pool, zero=None, extra_db=False):
    uf = WORK / f"users-{name}.json"
    uf.write_text(json.dumps({"users": users}))
    out = WORK / f"rows-{name}.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM206_ZERO_INPUTS", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS",
                                                              "HELDOUT_EXTRA_LABEL_DB")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", "SM179_INPUTS": "session"})
    if zero:
        env["SM206_ZERO_INPUTS"] = zero
    if extra_db:
        env["HELDOUT_EXTRA_LABEL_DB"] = LABELS_DB
    only = [x for lab in labels for x in ("--only", f"{tag}/{lab}")]
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", pool,
                        "--users-file", str(uf), "--model", f"{tag}=fork::{PTH}", *only, *FLAGS, "--out", str(out)],
                       cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got, zi = {}, {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got.setdefault(r["label"], {})[r["user_id"]] = heads(r)
                zi[r["user_id"]] = r.get("zero_inputs")
    return got, zi, round(time.time() - t0), p.returncode


def maxdiff(a, b, users):
    if not (set(a) >= set(users) and set(b) >= set(users)):
        return None
    return max(abs(a[u][h] - b[u][h]) for u in users for h in ("instant", "curve"))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0, res = time.time(), {}
    dec = json.loads((HERE / "users-decisive-big.json").read_text())
    dec = [int(u) for u in (dec["users"] if isinstance(dec, dict) else dec)][:3]
    lab = lambda tag, v: f"{tag}/{v}@e2s-query"  # noqa: E731
    # S1, the 732 set (REF + the report-only T24 / F6 in the same run)
    ref = committed("origin/sm187", "artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl", lab("sm187-big-ses", REF), USERS)
    got, zi, secs, rc = score("s1-732", "sm187-big-ses", [REF, T24, F6], USERS, "732")
    d = maxdiff(got.get(lab("sm187-big-ses", REF), {}), ref, USERS)
    res["S1_732"] = {"run_tree": got.get(lab("sm187-big-ses", REF)), "committed": ref, "max_abs": d, "tolerance": TOL,
                     "zero_inputs_field": zi, "seconds": secs, "exit": rc,
                     "ok": d is not None and math.isfinite(d) and d <= TOL and not any(zi.values())}
    t24, f6 = got.get(lab("sm187-big-ses", T24), {}), got.get(lab("sm187-big-ses", F6), {})
    res["S3_report_only"] = {"T24": t24, "F6": f6,
                             "finite": all(math.isfinite(v) for x in (t24, f6) for u in x for v in x[u].values())
                             and set(t24) == set(f6) == set(USERS),
                             "T24_minus_REF_max_abs": maxdiff(t24, ref, USERS), "F6_minus_REF_max_abs": maxdiff(f6, ref, USERS)}
    # S1, the decisive users
    refd = committed("origin/sm187", "artifacts/small-model/sm187/gpu/sm187-rows-decisive.jsonl", lab("sm187-big-ses", REF), dec)
    gotd, zid, secs, rc = score("s1-decisive", "sm187-big-ses", [REF], dec, "2225", extra_db=True)
    d = maxdiff(gotd.get(lab("sm187-big-ses", REF), {}), refd, dec)
    res["S1_decisive"] = {"users": dec, "run_tree": gotd.get(lab("sm187-big-ses", REF)), "committed": refd, "max_abs": d,
                          "tolerance": TOL, "seconds": secs, "exit": rc,
                          "ok": d is not None and math.isfinite(d) and d <= TOL and not any(zid.values())}
    # S2, the switch on
    refz = committed("origin/sm206", "artifacts/small-model/sm206/gpu/sm206-rows-732.jsonl", lab("sm187z22", REF), USERS)
    gotz, zz, secs, rc = score("s2-732-zero22", "sm187z22", [REF], USERS, "732", zero="22")
    d = maxdiff(gotz.get(lab("sm187z22", REF), {}), refz, USERS)
    res["S2_zero22"] = {"run_tree": gotz.get(lab("sm187z22", REF)), "committed": refz, "max_abs": d, "tolerance": TOL,
                        "zero_inputs_field": zz, "seconds": secs, "exit": rc,
                        "ok": d is not None and math.isfinite(d) and d <= TOL and all(v == [22] for v in zz.values())}
    res["ok"] = all(res[k]["ok"] for k in ("S1_732", "S1_decisive", "S2_zero22"))
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm208.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"], "max_abs": {k: res[k].get("max_abs") for k in ("S1_732", "S1_decisive", "S2_zero22")},
                      "S3_finite": res["S3_report_only"]["finite"]}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

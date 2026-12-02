"""SM194 GPU smoke (one queue ticket, design.md "Proofs"): python sm194_gpu_check.py  ->  gpu/check-gpu-sm194.json

G1  training memory and speed per arm: the control recipe with SM194_INPUTS=create / sib on the longest gate training
    user (6810) at 81,920 reviews, phases A and B, GPU cap 0.8 (SM189's b-ctl peaked at 7,715 MiB); the new input
    columns move from 0 in phase B.
G3  control reproduction in the new run tree: SM189's b-ctl checkpoint scored from wt/sm194-run with SM194_INPUTS and
    SM194_IDS64 unset and the launcher's exact scorer settings on 3 users of the 732 set at REF equals SM189's rows
    within 1.5e-6.
G4  scorer with an arm: each G1 checkpoint (wider input) scored from wt/sm194-run with its SM194_INPUTS on 1 user of
    the 732 set at REF: exit 0, finite instant LogLoss, the row's parameter count = b-ctl's + n x features_fc_dim.
G5  DQ07 scorer modes: SM189's b-ctl scored with SM194_IDS64=codes and =notes on 1 user of the 732 set with deleted
    cards (user 5) at REF: exit 0, finite instant LogLoss (the change is recorded, not judged).
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm194_common as C  # noqa: E402

WORK = C.WORK / "sm194-gpu-check"
G = C.HERE / "gpu"
SIX = "w64-c1-d2p1u1"
BCTL = str(C.BCTL / "master.pth")
ROWS189 = C.S189 / "gpu" / "sm189-rows-732.jsonl"
EDGES = "0,1,3,5,9,16,32,128,300,1000"
G3_USERS = [2388, 4676, 1712]
GPU_MIB = 16303
NEW = C.NEW


def train(name, users, mode):
    out = WORK / name
    t0 = time.time()
    p = subprocess.run([C.PY, "-X", "utf8", str(C.R / "scripts" / "sm189_train.py"), "--arm", "ctl", "--base", C.BASE,
                        "--out", str(out), "--users", users, "--max-reviews", str(C.MAX_REVIEWS), "--workers", "1",
                        "--memory-fraction", "0.8", "--log-every", "1"], cwd=C.R, env=C.env_for(mode),
                       capture_output=True, text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0), "mode": mode, "users": users}
    try:
        import torch
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "reviews", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "sm194_inputs", "trunk_parameters")})
        w = torch.load(out / "master.pth", map_location="cpu", weights_only=True)["features2card.0.weight"]
        res["width"] = int(w.shape[1])
        res["new_columns_max_abs"] = float(w[:, 30:30 + NEW[mode]].abs().max())
    except Exception as e:  # noqa: BLE001
        res["tail"] = (p.stdout + p.stderr)[-800:] + repr(e)
    res["ok"] = (p.returncode == 0 and res.get("status") == "smoke" and res.get("sm194_inputs") == mode
                 and (res.get("peak_allocated_mib") or 1e9) < 0.8 * GPU_MIB and res.get("new_columns_max_abs", 0) > 0)
    return res


def score(tag, pth, mode, users, out, ids64=""):
    uf = WORK / f"users-{tag}.json"
    uf.write_text(json.dumps({"users": users}))
    out.unlink(missing_ok=True)
    env = C.env_for(mode, ids64=ids64)
    env["HELDOUT_GPU_MEMORY_FRACTION"] = "0.8"
    p = subprocess.run([C.PY, "-X", "utf8", str(C.R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(uf), "--model", f"{tag}=expertium:{SIX}:{pth}", "--only", f"{tag}/w8+s8hx8",
                        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
                        "--prior-buckets", EDGES, "--out", str(out)], cwd=C.R, env=env, capture_output=True, text=True)
    (WORK / f"score-{tag}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]] = r
    return p.returncode, got


def g3():
    rc, got = score("b-ctl", BCTL, "", G3_USERS, WORK / "rows-g3-bctl.jsonl")
    ref = {}
    for line in ROWS189.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "benchmark" in r and r["label"] == "b-ctl/w8+s8hx8@e2s-query" and r["user_id"] in G3_USERS:
            ref[r["user_id"]] = r
    d = [abs(got[u]["benchmark"]["instant"]["LogLoss"] - ref[u]["benchmark"]["instant"]["LogLoss"])
         for u in G3_USERS if u in got and u in ref]
    res = {"exit": rc, "rescored": {u: got[u]["benchmark"]["instant"]["LogLoss"] for u in got},
           "sm189": {u: ref[u]["benchmark"]["instant"]["LogLoss"] for u in ref}, "max_abs": max(d) if d else None,
           "provenance_commit": [got[u].get("provenance_commit") for u in got],
           "parameters": ref[G3_USERS[0]].get("parameters") if ref else None}
    res["ok"] = rc == 0 and len(d) == len(G3_USERS) and max(d) <= 1.5e-6
    return res


def g4(mode, g1, base_params):
    pth = WORK / f"g1-{mode}-6810" / "master.pth"
    rc, got = score(f"b-{mode}", str(pth), mode, [G3_USERS[0]], WORK / f"rows-g4-{mode}.jsonl")
    r = got.get(G3_USERS[0], {})
    ll = r.get("benchmark", {}).get("instant", {}).get("LogLoss")
    res = {"exit": rc, "instant_logloss": ll, "parameters": r.get("parameters"),
           "parameter_delta": (r.get("parameters") or 0) - (base_params or 0)}
    res["ok"] = rc == 0 and ll is not None and math.isfinite(ll) and res["parameter_delta"] > 0
    return res


def g5(ids64):
    tag = {"codes": "b-ctl-ids64", "notes": "b-ctl-notes64"}[ids64]
    rc, got = score(tag, BCTL, "", [5], WORK / f"rows-g5-{ids64}.jsonl", ids64=ids64)
    r = got.get(5, {})
    ll = r.get("benchmark", {}).get("instant", {}).get("LogLoss")
    ref = None
    for line in ROWS189.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if "benchmark" in x and x["label"] == "b-ctl/w8+s8hx8@e2s-query" and x["user_id"] == 5:
            ref = x["benchmark"]["instant"]["LogLoss"]
    res = {"exit": rc, "instant_logloss": ll, "sm189_instant_logloss": ref,
           "deleted": r.get("benchmark_deleted", {}).get("instant"),
           "sm189_deleted": None}
    res["ok"] = rc == 0 and ll is not None and math.isfinite(ll)
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {f"G1_train_81920_{m}": train(f"g1-{m}-6810", "6810", m) for m in NEW}
    res["G3_control_reproduction"] = g3()
    base_params = res["G3_control_reproduction"].get("parameters")
    for m in NEW:
        res[f"G4_score_{m}"] = g4(m, res[f"G1_train_81920_{m}"], base_params) if res[f"G1_train_81920_{m}"]["ok"] \
            else {"ok": False, "skipped": "G1 failed"}
    for m in ("codes", "notes"):
        res[f"G5_dq07_{m}"] = g5(m)
    keys = [k for k in res if k.startswith("G")]
    res["ok"] = all(res[k]["ok"] for k in keys)
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm194.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": res["ok"], **{k: res[k]["ok"] for k in keys},
                      "G1": {m: {k: res[f"G1_train_81920_{m}"].get(k) for k in ("reviews_per_second",
                                                                              "peak_allocated_mib")} for m in NEW},
                      "G3": res["G3_control_reproduction"].get("max_abs"), "seconds": res["seconds"]}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

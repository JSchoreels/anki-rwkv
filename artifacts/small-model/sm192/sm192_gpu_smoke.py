"""ID-leak audit (SM192): GPU smoke, one queue ticket -> gpu/check-gpu-sm192.json (exit 1 on failure).

S1 the wrapper in `torch` mode (the scorer's own codes, recomputed) on 3 users of the 732 set, GPU, cap 0.8: benchmark
   instant and ahead LogLoss equal SM189's b-ctl rows within 1.5e-6 (SM191 G3's tolerance), same sizes.
S2 the wrapper in `train` and `redraw` modes on 1 user: finite, different from S1.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PY = r"C:\Users\jonat\workspace\anki-rwkv\.venv\Scripts\python.exe"
TREE = Path(r"C:\Users\jonat\workspace\wt\sm189-run")
CKPT = "C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth"
ROWS189 = Path(r"C:\Users\jonat\workspace\wt\sm189\artifacts\small-model\sm189\gpu\sm189-rows-732.jsonl")
WORK = HERE.parents[2] / "work" / "sm192-gpu-smoke"
USERS = [2388, 4676, 1712]
TOL = 1.5e-6


def run(mode, users, tag):
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"{mode}.jsonl"
    if out.exists():
        out.unlink()
    uf = WORK / f"users-{mode}.json"
    uf.write_text(json.dumps({"users": users}))
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0", "SM192_CODES": mode, "HELDOUT_GPU_MEMORY_FRACTION": "0.8"})
    cmd = [PY, "-X", "utf8", str(HERE / "sm192_codes.py"), "--pool", "732", "--users-file", str(uf),
           "--model", f"{tag}=expertium:w64-c1-d2p1u1:{CKPT}", "--only", f"{tag}/w8+s8hx8", "--inputs", "e2s-query",
           "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
           "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000", "--out", str(out)]
    res = subprocess.run(cmd, env=env, cwd=str(TREE), capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(res.stdout[-1500:], res.stderr[-1500:], flush=True)
    rows = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[r["user_id"]] = r
    return res.returncode, rows


def heads(r):
    b = r.get("benchmark", {})
    return {h: (b.get(h, {}).get("LogLoss"), b.get(h, {}).get("size")) for h in ("instant", "ahead")}


def main():
    ref = {}
    for line in ROWS189.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["label"] == "b-ctl/w8+s8hx8@e2s-query" and r["user_id"] in USERS:
            ref[r["user_id"]] = r
    out = {"S1": {}, "S2": {}}
    rc, rows = run("torch", USERS, "b-ctl-torch")
    ok1 = rc == 0 and sorted(rows) == sorted(USERS)
    diffs = []
    for u in USERS:
        if u not in rows:
            continue
        a, b = heads(rows[u]), heads(ref[u])
        for h in a:
            ok1 &= a[h][1] == b[h][1] and a[h][0] is not None
            if a[h][0] is not None:
                diffs.append(abs(a[h][0] - b[h][0]))
        out["S1"][str(u)] = {"wrapper": a, "sm189": b}
    out["S1"]["max_abs"] = max(diffs) if diffs else None
    out["S1"]["ok"] = bool(ok1 and diffs and max(diffs) <= TOL)
    ok2 = True
    for mode in ("train", "redraw"):
        rc, r2 = run(mode, USERS[:1], f"b-ctl-{mode}")
        u = USERS[0]
        ll = heads(r2[u])["instant"][0] if u in r2 else None
        base = heads(rows[u])["instant"][0] if u in rows else None
        good = rc == 0 and ll is not None and math.isfinite(ll) and base is not None and ll != base
        out["S2"][mode] = {"instant_logloss": ll, "torch": base, "ok": bool(good)}
        ok2 &= good
    out["S2"]["ok"] = bool(ok2)
    out["ok"] = bool(out["S1"]["ok"] and ok2)
    (HERE / "gpu" / "check-gpu-sm192.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"smoke ok {out['ok']}: S1 max abs {out['S1']['max_abs']} (tol {TOL}), S2 {out['S2']}", flush=True)
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()

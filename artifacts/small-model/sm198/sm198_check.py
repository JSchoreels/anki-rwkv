#!/usr/bin/env python
"""One extra training pass on Big with session inputs (SM198): CPU proofs before the GPU (design.md "Proofs").

  python sm198_check.py cpu [--only c1,c2,c3,c4]   ->  check-cpu-sm198.json (exit 0 = all ok)

C1 trainer identity: the run tree (wt/sm179-run) is at cd220759 with no source edits, and its source fingerprint
   (scripts/experiment_provenance.capture_source's manifest hash over rwkv, expertium, scripts, configs, ..., computed
   here read-only) equals the fingerprint recorded in the result.json of BOTH starting models (80b9adf3...), whose
   trainer implementation hash is 4654d729... (checked again on the GPU probe and on the pass results).
C2 data plan: `sm198_prepare.py pair` (every pass / probe folder = its source folder except rows (order, caps), the peak
   learning rate, the start and the declared bookkeeping fields; label windows checked on the capped rows), plus the
   plan's totals.
C3 held-out sets: the pass users (ids 5000-10000) share no user with the 732 set (eval-users-732-fit.json, 723) or the
   Big decisive users (users-decisive-big.json, 765), and those two sets are disjoint.
C4 the starting checkpoints reproduce their committed rows: the scorer tree (wt/sm187-run, 05c20ad5) on the CPU, REF
   (w8+s8hx8), show-time inputs, SM179_INPUTS=session, users 2388 and 4676 of the 732 set, for Big Instant-Only with
   session inputs (SM188) and Big two-head with session inputs (SM187): equal benchmark sizes and per-user benchmark
   LogLoss within 1e-5 of the committed GPU rows (sm188 / sm187 branches) on both heads (AGENT.md's strict CPU-vs-GPU
   rule for int8 states).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
RUN = W / "sm179-run"
RUN_COMMIT = "cd22075923ab092adec4abf06cac141b235c0b1e"
SCORE = W / "sm187-run"
SCORE_COMMIT = "05c20ad5"
FINGERPRINT = "80b9adf3bf0e66ec3e1485f74afdfaff5733c17424328a7e79c4e3d0925908da"
IMPLEMENTATION = "4654d729cade8325867c0cd961c615dbad26e11d9889d4f81791edf9555c1009"
RS = RUN / "artifacts/small-model"
STARTS = {   # arm: (result.json of the starting model, master.pth, committed rows (branch, path), committed label)
    "io": (RS / "sm188-big-ses-e2/expertium/big-inst/result.json", RS / "sm188-big-ses-e2/expertium/big-inst/master.pth",
           ("sm188", "artifacts/small-model/sm188/gpu/sm188-rows-732.jsonl"), "sm188-big-ses/w8+s8hx8@e2s-query"),
    "th": (RS / "sm187-big-ses/expertium/big-showtime/result.json", RS / "sm187-big-ses/expertium/big-showtime/master.pth",
           ("sm187", "artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl"), "sm187-big-ses/w8+s8hx8@e2s-query"),
}
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive-big.json"
G = HERE / "gpu" / "cpu-check"
EDGES = "0,1,3,5,9,16,32,128,300,1000"
LABEL = "w8+s8hx8"
C4_USERS = [2388, 4676]
TOL = 1e-5


def git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, check=True).stdout


def fingerprint(root):
    """capture_source's fingerprint, read-only (no archive written)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ep", root / "scripts" / "experiment_provenance.py")
    ep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ep)
    commit = git(root, "rev-parse", "--verify", "HEAD").decode().strip()
    paths = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *ep.SOURCE_PATHS).decode("utf-8").split("\0")
    manifest = {}
    for name in sorted(set(paths) - {""}):
        p = root / name
        if p.exists():
            manifest[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    identity = {"git_commit": commit, "source_paths": list(ep.SOURCE_PATHS), "files": manifest}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest(), commit


def c1():
    fp, commit = fingerprint(RUN)
    dirty = git(RUN, "status", "--porcelain", "rwkv", "scripts", "expertium").decode().strip()
    starts = {}
    for arm, (res, *_rest) in STARTS.items():
        r = json.loads(res.read_text())
        starts[arm] = {"git_commit": r["provenance"]["git_commit"], "git_dirty": r["provenance"]["git_dirty"],
                       "source_tree_sha256": r["provenance"]["source_tree_sha256"],
                       "implementation_sha256": r["implementation_sha256"], "status": r["status"]}
    ok = (commit == RUN_COMMIT and not dirty and fp == FINGERPRINT
          and all(s["git_commit"] == RUN_COMMIT and not s["git_dirty"] and s["source_tree_sha256"] == FINGERPRINT
                  and s["implementation_sha256"] == IMPLEMENTATION and s["status"] == "complete" for s in starts.values()))
    sdirty = git(SCORE, "status", "--porcelain", "rwkv", "scripts", "expertium").decode().strip()
    shead = git(SCORE, "rev-parse", "--short=8", "HEAD").decode().strip()
    ok = ok and not sdirty and shead == SCORE_COMMIT
    return ok, {"run_tree": {"head": commit, "source_edits": bool(dirty), "fingerprint_now": fp},
                "scorer_tree": {"head": shead, "source_edits": bool(sdirty)}, "starting_models": starts,
                "expected": {"commit": RUN_COMMIT, "fingerprint": FINGERPRINT, "implementation": IMPLEMENTATION}}


def c2():
    r = subprocess.run([PY, "-X", "utf8", str(HERE / "sm198_prepare.py"), "pair", "--root", str(RUN)],
                       capture_output=True, text=True)
    try:
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        info = {"stdout": r.stdout[-1500:], "stderr": r.stderr[-1500:]}
    want = {"sm198-big-io-pass", "sm198-big-th-pass", "sm198-big-io-probe", "sm198-big-th-probe"}
    ok = r.returncode == 0 and info.get("pair_ok") and set(info.get("folders", {})) == want
    return bool(ok), info


def users_of(path):
    d = json.loads(Path(path).read_text())
    return {int(u) for u in (d["users"] if isinstance(d, dict) else d)}


def c3():
    p = json.loads((RS / "sm198-big-io-pass/protocol.json").read_text())
    train = {r["user_id"] for r in p["rows"]}
    s732, sdec = users_of(USERS732), users_of(USERSDEC)
    ok = (min(train) >= 5000 and max(train) <= 10000 and len(train) == 5001 and not train & s732 and not train & sdec
          and not s732 & sdec and len(s732) == 723 and len(sdec) == 765)
    return ok, {"pass_users": len(train), "id_range": [min(train), max(train)], "set_732": len(s732),
                "decisive_big": len(sdec), "overlap_pass_732": len(train & s732), "overlap_pass_decisive": len(train & sdec),
                "overlap_732_decisive": len(s732 & sdec)}


def committed(branch, path, label):
    raw = git(REPO, "show", f"{branch}:{path}").decode("utf-8")
    rows = {}
    for line in raw.splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if x.get("label") == label and "benchmark" in x:
            rows[x["user_id"]] = x
    return rows, git(REPO, "rev-parse", "--short=8", branch).decode().strip()


def c4():
    G.mkdir(parents=True, exist_ok=True)
    uf = G / "c4-users.json"
    uf.write_text(json.dumps({"users": C4_USERS}))
    res, ok = {}, True
    for arm, (_res, pth, (branch, path), label) in STARTS.items():
        out = G / f"c4-{arm}.jsonl"
        out.unlink(missing_ok=True)
        e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM11_INPUTS", "HELDOUT_GPU_MEMORY_FRACTION", "HELDOUT_EXTRA_LABEL_DB")}
        e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="",
                 PYTORCH_JIT="0", SM179_INPUTS="session")
        cmd = [PY, "-X", "utf8", "-W", "ignore", "scripts/small_model_heldout.py", "--device", "cpu", "--workers", "1",
               "--pool", "732", "--users-file", str(uf), "--inputs", "e2s-query", "--split-existing", "--deleted-cards",
               "neighbour", "--nonfinite-rows", "--prior-buckets", EDGES, "--time-limit", "100000",
               "--model", f"start=fork::{pth.as_posix()}", "--only", f"start/{LABEL}", "--out", str(out)]
        t0 = time.time()
        r = subprocess.run(cmd, env=e, cwd=str(SCORE), capture_output=True, text=True, encoding="utf-8", errors="replace")
        (G / f"c4-{arm}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        mine = {}
        if out.exists():
            for line in open(out, encoding="utf-8"):
                x = json.loads(line)
                if "benchmark" in x:
                    mine[x["user_id"]] = x
        ref, commit = committed(branch, path, label)
        per = {}
        for u in C4_USERS:
            if u not in mine or u not in ref:
                per[u] = {"ok": False, "missing": [k for k, d in (("cpu", mine), ("committed", ref)) if u not in d]}
                continue
            d = {}
            for h in ("ahead", "instant"):
                a, b = mine[u]["benchmark"][h], ref[u]["benchmark"][h]
                d[h] = {"size_equal": a["size"] == b["size"], "logloss_cpu": a["LogLoss"], "logloss_committed": b["LogLoss"],
                        "abs_diff": abs(a["LogLoss"] - b["LogLoss"])}
            per[u] = {"ok": all(v["size_equal"] and v["abs_diff"] <= TOL for v in d.values()), **d}
        arm_ok = r.returncode == 0 and all(v["ok"] for v in per.values())
        res[arm] = {"ok": arm_ok, "exit": r.returncode, "committed": f"{branch}@{commit}:{path}", "label": label,
                    "users": per, "seconds": round(time.time() - t0)}
        ok &= arm_ok
    return ok, res


def cpu(args):
    t0 = time.time()
    report = {"checks": {}}
    oks = {}
    for name, fn in (("c1", c1), ("c2", c2), ("c3", c3), ("c4", c4)):
        if name in args.only.split(","):
            t1 = time.time()
            oks[name], info = fn()
            report["checks"][name] = {"ok": oks[name], "seconds": round(time.time() - t1), **info}
            print(json.dumps({name: oks[name], "seconds": round(time.time() - t1)}), flush=True)
    report["all_ok"] = bool(len(oks) == 4 and all(oks.values()))
    report["seconds"] = round(time.time() - t0)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({**oks, "all_ok": report["all_ok"], "seconds": report["seconds"]}))
    return 0 if report["all_ok"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--only", default="c1,c2,c3,c4")
    c.add_argument("--out", default=str(HERE / "check-cpu-sm198.json"))
    args = p.parse_args()
    return cpu(args)


if __name__ == "__main__":
    raise SystemExit(main())

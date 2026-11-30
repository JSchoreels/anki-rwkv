#!/usr/bin/env python
"""Big cool-down with session inputs (SM187): the proofs (design.md "Proofs"); SM185's sm185_check.py with the source
changed to the show-time big model (SM91s2) and a scorer proof added (the Big model is scored through "fork::").

  python sm187_check.py cpu [--out check-cpu-sm187.json]       CPU, 4 threads, well under 6 GB, about 15 minutes
  python sm187_check.py ctl [--out check-ctl-sm187.json]       after the GPU control reproduction ticket (CPU, seconds)

K1 the show-time data of every user this run reads with the session flag on: the 5,001 training users of the Big epoch
   (ids 5000-10000), the 732 set and the Big decisive users (users-decisive-big.json). For each, rwkv/extra_inputs.py's
   own alignment (shared unique parquet row index, rating and duration equal row by row) succeeds and the 6 session
   values are finite; answer-time inversions are reported.
K2 the real trainer path on CPU (SM91s2's epoch options: fork architecture, 2 strided lanes with carried state,
   show-time intervals, fresh AdamW; 1,024-review windows, users 8632, 5625, 5984, up to 3 updates each):
   (a) the start of SM91s2's epoch (the leak-free big model (SM72)), flag off: the run tree (wt/sm179-run, cd220759) =
       the tree that trained SM91s2 (wt/sm91s2) bit for bit (loss, model input, every gradient);
   (b) the padded start of sm187-big-ses with the flag on: first-update loss equal to the run tree's flag-off loss
       within 1e-6 relative, input width 98, extra columns and their gradients non-zero, everything finite.
K3 the scorer (fork:: path, REF label w8+s8hx8, show-time inputs, the launcher's flags, users 2388 and 4676, CPU):
   (a) flag unset: the scorer tree (wt/sm187-run) = wt/sm186-run (its base) on the show-time big model (SM91s2): rows
       and per-review predictions identical;
   (b) flag on, SM91s2 with 6 zero columns inserted at input 24: per-review predictions within 1e-5 of (a), equal
       benchmark sizes, LogLoss within 2e-6 per head;
   (c) flag on, the same with the 6 columns set to random values (seed 0, std 0.05): finite rows whose predictions
       differ from (b) (the scorer feeds the session columns to the fork:: model).
G0 control reproduction (GPU, `ctl`): sm187-big-ctlcheck (SM91s2's epoch folder, flag unset, run tree) trained to its
   100-user snapshot must equal SM91s2's own epoch at that snapshot bit for bit: every master.pth tensor, every
   optimizer.pth state tensor, the snapshot's counters and done users, and the per-update log (user, offset, reviews,
   seed, loss, gradient norm, labels, learning rate) of all updates up to it.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
STOCK = W / "sm91s2"                 # the tree that trained the show-time big model (SM91s2), clean scripts / rwkv / expertium
RUN = W / "sm179-run"                # training tree, branch sm179-run, cd220759
SCORE = W / "sm187-run"              # scorer tree, branch sm187-run (sm186-run + the fork:: width)
SCORE_BASE = W / "sm186-run"         # its base, 2bf73744
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
SRC = W / "sm91s2/artifacts/small-model/sm91s2-big-showtime"
RELEASE = SRC / "expertium/big-showtime/master.pth"
RS = RUN / "artifacts/small-model"
TRACK = "big-showtime"
ARCH = "fork"
DATA = r"C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k-original-20261011"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive-big.json"
G = HERE / "gpu" / "cpu-check"
EDGES = "0,1,3,5,9,16,32,128,300,1000"
LABEL = "w8+s8hx8"
K3_USERS = [2388, 4676]
SNAP = "snapshots/users-00100"


def env(mode, deleted="neighbour"):
    e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                          "SM11_INPUTS", "HELDOUT_GPU_MEMORY_FRACTION")}
    e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8")
    if deleted:
        e["RWKV_DELETED_CARDS"] = deleted
    if mode:
        e["SM179_INPUTS"] = mode
    return e


SCAN = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from rwkv import extra_inputs as ex
import pandas as pd
users = json.loads(open(sys.argv[2]).read())
out = {"users": 0, "rows": 0, "inversions": 0, "users_with_inversions": [], "failed": {}, "nonfinite": []}
for u in users:
    try:
        show, dur = ex._time_frame(sys.argv[3], u)
        rating = pd.read_parquet(f"{sys.argv[3]}/revlogs/user_id={u}", columns=["rating"]).rating.to_numpy()
        v = ex.session_values(show, dur, rating)
    except Exception as e:  # noqa: BLE001
        out["failed"][str(u)] = repr(e)[:300]
        continue
    ans = show + dur
    inv = int((np.diff(ans) < 0).sum())
    out["users"] += 1
    out["rows"] += int(len(show))
    out["inversions"] += inv
    if inv:
        out["users_with_inversions"].append(u)
    if not all(np.isfinite(v[k]).all() for k in ex.SESSION):
        out["nonfinite"].append(u)
print(json.dumps(out))
'''


def users_of(path):
    d = json.loads(Path(path).read_text())
    return [int(u) for u in (d["users"] if isinstance(d, dict) else d)]


def k1():
    train = [r["user_id"] for r in json.loads((SRC / "protocol.json").read_text())["rows"]]
    info = {}
    for name, users in (("training_5001", train), ("set_732", users_of(USERS732)), ("decisive_big", users_of(USERSDEC))):
        uf = G / f"k1-{name}.json"
        uf.write_text(json.dumps(users))
        r = subprocess.run([PY, "-X", "utf8", "-c", SCAN, str(RUN), str(uf), DATA], env=env("session", None),
                           capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(RUN))
        if r.returncode:
            raise RuntimeError(f"k1 {name}: {r.stderr[-2000:]}")
        res = json.loads(r.stdout.strip().splitlines()[-1])
        res["expected_users"] = len(users)
        res["users_with_inversions"] = res["users_with_inversions"][:50]
        res["ok"] = res["users"] == len(users) and not res["failed"] and not res["nonfinite"]
        info[name] = res
    return all(v["ok"] for v in info.values()), info


def updates(tree, mode, master, name):
    out = G / f"updates-{name}.json"
    cmd = [PY, "-X", "utf8", str(HERE / "sm187_updates.py"), "--tree", str(tree), "--master", str(master),
           "--optimizer", "none", "--release", str(SRC), "--arch", ARCH, "--out", str(out)]
    r = subprocess.run(cmd, env=env(mode), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (G / f"updates-{name}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"{name}: exit {r.returncode}: {r.stderr[-2000:]}")
    return json.loads(out.read_text())["steps"]


def k2():
    keys = ("loss_hex", "start_sha256", "grad_sha256", "start_width")
    start = json.loads((SRC / "protocol.json").read_text())["full_run"]["init_master"]
    off = updates(RUN, "", start, "off")
    stock = updates(STOCK, "", start, "stock")
    a = len(stock) == len(off) >= 6 and all(x[k] == y[k] for x, y in zip(stock, off) for k in keys)
    res = {"a_flag_off_equals_source_tree": {"ok": a, "tree": str(STOCK), "updates": len(stock), "equal_fields": list(keys),
                                             "losses": [round(s["loss"], 6) for s in stock]}}
    on = updates(RUN, "session", RS / "sm187-big-ses/start/master.pth", "session")
    rel = abs(on[0]["loss"] / off[0]["loss"] - 1)
    b = (len(on) == len(off) >= 6 and rel <= 1e-6 and on[0]["start_width"] == 98
         and all(st["extra_columns_abs_max"] > 0 for st in on) and all(st["extra_grad_abs_sum"] > 0 for st in on)
         and all(st["weights_finite"] for st in on) and all(abs(st["loss"]) < 10 for st in on))
    res["b_flag_on_step0"] = {"ok": b, "first_loss_rel_diff_vs_flag_off": rel, "width": on[0]["start_width"],
                              "losses": [round(s["loss"], 6) for s in on],
                              "flag_off_losses": [round(s["loss"], 6) for s in off],
                              "extra_grad_abs_sum": [s["extra_grad_abs_sum"] for s in on]}
    return a and b, res


def score(tree, mode, pth, name):
    """One CPU scorer run of the show-time big model (or a widened copy) through fork::; rows + dumps."""
    import numpy as np
    out, dump = G / f"k3-{name}.jsonl", G / f"k3-dump-{name}"
    out.unlink(missing_ok=True)
    shutil.rmtree(dump, ignore_errors=True)
    uf = G / "k3-users.json"
    uf.write_text(json.dumps({"users": K3_USERS}))
    e = env(mode, None)
    e.update(CUDA_VISIBLE_DEVICES="", PYTORCH_JIT="0")
    cmd = [PY, "-X", "utf8", "-W", "ignore", "scripts/small_model_heldout.py", "--device", "cpu", "--workers", "1",
           "--pool", "732", "--users-file", str(uf), "--inputs", "e2s-query", "--split-existing", "--deleted-cards",
           "neighbour", "--nonfinite-rows", "--prior-buckets", EDGES, "--time-limit", "100000",
           "--model", f"big={'fork::'}{pth}", "--only", f"big/{LABEL}", "--dump", str(dump), "--out", str(out)]
    r = subprocess.run(cmd, env=e, cwd=str(tree), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (G / f"k3-{name}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"k3 {name}: exit {r.returncode}: {r.stderr[-2000:]}")
    rows = {}
    for line in open(out, encoding="utf-8"):
        x = json.loads(line)
        if "benchmark" in x:
            rows[x["user_id"]] = x
    preds = {}
    for u in K3_USERS:
        f = dump / f"{u}_big_{LABEL}@e2s-query.npz"
        if f.exists():
            d = np.load(f)
            preds[u] = (d["y"], d["p_ahead"].astype(np.float64), d["p_instant"].astype(np.float64))
    return rows, preds


def k3():
    import numpy as np
    import torch
    wide = {}
    base = torch.load(RELEASE, map_location="cpu", weights_only=True)
    w = base["features2card.0.weight"]
    zero = dict(base, **{"features2card.0.weight": torch.cat([w[:, :24], torch.zeros(w.shape[0], 6, dtype=w.dtype), w[:, 24:]], 1)})
    g = torch.Generator().manual_seed(0)
    rnd = dict(base, **{"features2card.0.weight": torch.cat([w[:, :24], 0.05 * torch.randn(w.shape[0], 6, generator=g, dtype=w.dtype), w[:, 24:]], 1)})
    for k, sd in (("zero", zero), ("random", rnd)):
        wide[k] = G / f"k3-sm91s2-wide-{k}.pth"
        torch.save(sd, wide[k])
    a_rows, a_p = score(SCORE, "", RELEASE, "a-sm187-run")
    s_rows, s_p = score(SCORE_BASE, "", RELEASE, "a-sm186-run")
    b_rows, b_p = score(SCORE, "session", wide["zero"], "b-zero")
    c_rows, c_p = score(SCORE, "session", wide["random"], "c-random")
    heads = ("ahead", "instant")
    full = lambda rows: len(rows) == len(K3_USERS)  # noqa: E731
    res = {}
    a_ok = (full(a_rows) and full(s_rows) and set(a_p) == set(s_p) == set(K3_USERS)
            and all(a_rows[u]["benchmark"] == s_rows[u]["benchmark"] for u in K3_USERS)
            and all(np.array_equal(a_p[u][i], s_p[u][i]) for u in K3_USERS for i in range(3)))
    res["a_flag_unset_equals_base_tree"] = {"ok": bool(a_ok), "users": sorted(a_rows)}
    dp = max((float(np.abs(b_p[u][i] - a_p[u][i]).max()) for u in K3_USERS if u in b_p and u in a_p for i in (1, 2)), default=None)
    dl = max((abs(b_rows[u]["benchmark"][h]["LogLoss"] - a_rows[u]["benchmark"][h]["LogLoss"]) for u in K3_USERS
              if u in b_rows and u in a_rows for h in heads), default=None)
    b_ok = (full(b_rows) and set(b_p) == set(K3_USERS) and dp is not None and dp <= 1e-5 and dl <= 2e-6
            and all(b_rows[u]["benchmark"][h]["size"] == a_rows[u]["benchmark"][h]["size"] for u in K3_USERS for h in heads)
            and all(np.array_equal(b_p[u][0], a_p[u][0]) for u in K3_USERS))
    res["b_flag_on_zero_columns_equals_a"] = {"ok": bool(b_ok), "max_abs_prediction_diff": dp, "max_abs_logloss_diff": dl}
    dc = max((float(np.abs(c_p[u][i] - b_p[u][i]).max()) for u in K3_USERS if u in c_p and u in b_p for i in (1, 2)), default=0.0)
    c_ok = (full(c_rows) and set(c_p) == set(K3_USERS) and dc > 1e-4
            and all(np.isfinite(c_rows[u]["benchmark"][h]["LogLoss"]) for u in K3_USERS for h in heads))
    res["c_flag_on_random_columns_are_read"] = {"ok": bool(c_ok), "max_abs_prediction_diff_vs_b": dc,
                                                "logloss": {u: {h: c_rows[u]["benchmark"][h]["LogLoss"] for h in heads} for u in c_rows}}
    for p in wide.values():
        p.unlink(missing_ok=True)
    return all(v["ok"] for v in res.values()), res


def head(tree):
    return subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def dirty(tree):
    return subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "rwkv", "scripts", "expertium"],
                          capture_output=True, text=True).stdout.strip()


def cpu(args):
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trees = {"source_tree": STOCK, "run_tree": RUN, "scorer_tree": SCORE, "scorer_base_tree": SCORE_BASE}
    report = {k: {"path": str(t), "head": head(t), "dirty": bool(dirty(t))} for k, t in trees.items()}
    report = {"trees": report, "checks": {}}
    oks = {}
    for name, fn in (("k1", k1), ("k2", k2), ("k3", k3)):
        if name in args.only.split(","):
            t1 = time.time()
            oks[name], info = fn()
            report["checks"][name] = dict(info, ok=oks[name], seconds=round(time.time() - t1))
            print(json.dumps({name: oks[name], "seconds": round(time.time() - t1)}), flush=True)
    any_dirty = any(v["dirty"] for v in report["trees"].values())
    report["all_ok"] = bool(len(oks) == 3 and all(oks.values()) and not any_dirty)
    report["seconds"] = round(time.time() - t0)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({**oks, "dirty": any_dirty, "all_ok": report["all_ok"], "seconds": report["seconds"]}))
    return 0 if report["all_ok"] else 1


UPDATE_KEYS = ("step", "user_id", "offset", "reviews", "seed", "loss", "gradient_norm", "curve_labels", "instant_labels", "lr")


def ctl(args):
    """G0: the control reproduction check."""
    import torch

    def first_with_snapshot(f):
        places = [f / "expertium" / TRACK] + sorted(x / "expertium" / TRACK for x in (f / "attempts").glob("attempt-*"))
        return next((x for x in places if (x / SNAP / "snapshot.json").exists()), places[0])
    a = first_with_snapshot(RS / "sm187-big-ctlcheck")   # a restarted check: its attempt
    b = SRC / "expertium" / TRACK                         # SM91s2's epoch, trained in one go
    if not (b / SNAP / "snapshot.json").exists():
        raise SystemExit(f"the source has no {SNAP}")
    problems, info = [], {}
    if not (a / SNAP / "snapshot.json").exists():
        problems.append(f"{a / SNAP} missing (the check ticket did not reach 100 users)")
    else:
        sa, sb = (json.loads((x / SNAP / "snapshot.json").read_text()) for x in (a, b))
        for k in ("progress_users", "updates", "update_offset_end", "review_presentations", "done_users"):
            if sa.get(k) != sb.get(k):
                problems.append(f"snapshot {k} differs")
        info["snapshot"] = {k: sb.get(k) for k in ("progress_users", "updates", "update_offset_end", "review_presentations")}
        ma, mb = (torch.load(x / SNAP / "master.pth", map_location="cpu", weights_only=True) for x in (a, b))
        bad = [k for k in mb if k not in ma or not torch.equal(ma[k], mb[k])] + [k for k in ma if k not in mb]
        info["master_tensors"] = len(mb)
        if bad:
            problems.append(f"master.pth differs in {len(bad)} tensors (first {bad[:3]})")
        oa, ob = (torch.load(x / SNAP / "optimizer.pth", map_location="cpu", weights_only=False) for x in (a, b))
        n, badopt = 0, []

        def walk(x, y, path):
            nonlocal n
            if torch.is_tensor(y):
                n += 1
                if not (torch.is_tensor(x) and x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)):
                    badopt.append(path)
            elif isinstance(y, dict):
                if not isinstance(x, dict) or set(x) != set(y):
                    badopt.append(path + " (keys)")
                    return
                for k in y:
                    walk(x[k], y[k], f"{path}/{k}")
            elif isinstance(y, (list, tuple)):
                if not isinstance(x, (list, tuple)) or len(x) != len(y):
                    badopt.append(path + " (length)")
                    return
                for i, (p, q) in enumerate(zip(x, y)):
                    walk(p, q, f"{path}[{i}]")
            elif x != y:
                badopt.append(path)
        walk(oa, ob, "optimizer")
        info["optimizer_tensors"] = n
        if badopt:
            problems.append(f"optimizer.pth differs at {len(badopt)} places (first {badopt[:3]})")
        k = int(sb["updates"])
        ua, ub = ([json.loads(line) for _, line in zip(range(k), open(x / "updates.jsonl", encoding="utf-8"))] for x in (a, b))
        diff = [i for i, (x, y) in enumerate(zip(ua, ub)) if any(x.get(f) != y.get(f) for f in UPDATE_KEYS)]
        info["updates_compared"] = min(len(ua), len(ub))
        if len(ua) != k or len(ub) != k:
            problems.append(f"update logs hold {len(ua)} / {len(ub)} of {k} updates")
        if diff:
            problems.append(f"{len(diff)} updates differ (first step {ua[diff[0]].get('step')})")
    info["compared_folder"] = str(a)
    info["source_folder"] = str(b)
    out = {"what": f"G0: sm187-big-ctlcheck (run tree cd220759, flag unset) vs {SRC.name} at its 100-user snapshot",
           "ok": not problems, "problems": problems, **info, "update_fields": list(UPDATE_KEYS)}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"g0_ok": out["ok"], "problems": problems[:3]}))
    return 0 if out["ok"] else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--out", default=str(HERE / "check-cpu-sm187.json"))
    c.add_argument("--only", default="k1,k2,k3")
    c = sub.add_parser("ctl")
    c.add_argument("--out", default=str(HERE / "check-ctl-sm187.json"))
    args = p.parse_args()
    return cpu(args) if args.cmd == "cpu" else ctl(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Big Instant-Only cool-down with session inputs (SM188): the proofs (design.md "Proofs"); sm187_check.py with the source
changed to the show-time instant-only big model (SM99) (epoch 1 for the trainer, its final model for the scorer).

  python sm188_check.py cpu [--out check-cpu-sm188.json]       CPU, 4 threads, well under 6 GB, about 10 minutes
  python sm188_check.py ctl [--out check-ctl-sm188.json]       after the GPU control reproduction ticket (CPU, seconds)

K1 the show-time data with the session flag on, for the 5,001 training users of SM99's epochs (ids 5000-10000), the
   732 set and the Big decisive users: rwkv/extra_inputs.py's own alignment succeeds, the 6 values are finite.
K2 the real trainer path on CPU with SM99 epoch 1's options (fork architecture, curve loss weight 0, 2 strided lanes
   with carried state, show-time intervals, fresh AdamW; 1,024-review windows, users 8632, 5625, 5984, up to 3 updates):
   (a) the start of SM99's epoch 1 (the show-time big model (SM91s2)), flag off: the run tree (wt/sm179-run, cd220759)
       = the tree that trained SM99 (wt/sm99) bit for bit (loss, model input, every gradient);
   (b) the padded start of sm188-big-ses-e1 with the flag on: first-update loss equal to the flag-off loss within 1e-6
       relative, input width 98, extra columns and their gradients non-zero, everything finite;
   (c) curve loss weight 0 acts the same in all three runs: the same non-empty set of parameters gets a zero gradient.
K3 the scorer (fork:: path, REF label w8+s8hx8, show-time inputs, the launcher's flags, users 2388 and 4676, CPU) on
   SM99's final model: (a) flag unset: the scorer tree (wt/sm187-run, 05c20ad5) = wt/sm186-run, rows and per-review
   predictions identical, also with HELDOUT_EXTRA_LABEL_DB set (the 732 set's labels still come from the run's DB);
   (b) flag on, 6 zero columns: predictions within 1e-5 of (a); (c) flag on, random columns: predictions change.
G0 control reproduction (GPU, `ctl`): sm188-big-ctlcheck (SM99's epoch-1 folder, flag unset, run tree) trained to its
   100-user snapshot must equal SM99's own epoch 1 at that snapshot bit for bit: every master.pth tensor, every
   optimizer.pth state tensor, the snapshot's counters and done users, and the per-update log of all updates up to it.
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
STOCK = W / "sm99"                   # the tree that trained the show-time instant-only big model (SM99), clean
RUN = W / "sm179-run"                # training tree, branch sm179-run, cd220759
SCORE = W / "sm187-run"              # scorer tree, branch sm187-run (sm186-run + the fork:: width + extra label DB)
SCORE_BASE = W / "sm186-run"         # its base, 2bf73744
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
SRC = W / "sm99/artifacts/small-model/sm99-big-inst-e1"   # SM99 epoch 1 (trained in one go)
RELEASE = W / "sm99/artifacts/small-model/sm99-big-inst-e2/expertium/big-inst/master.pth"   # SM99 (final)
RS = RUN / "artifacts/small-model"
TRACK = "big-inst"
ARCH = "fork"
DATA = r"C:\Users\jonat\workspace\anki-rwkv\data\anki-revlogs-10k-original-20261011"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive-big.json"
LABELS = W / "sm187/work/label-db-decisive-big"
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
    cmd = [PY, "-X", "utf8", str(HERE / "sm188_updates.py"), "--tree", str(tree), "--master", str(master),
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
    on = updates(RUN, "session", RS / "sm188-big-ses-e1/start/master.pth", "session")
    rel = abs(on[0]["loss"] / off[0]["loss"] - 1)
    b = (len(on) == len(off) >= 6 and rel <= 1e-6 and on[0]["start_width"] == 98
         and all(st["extra_columns_abs_max"] > 0 for st in on) and all(st["extra_grad_abs_sum"] > 0 for st in on)
         and all(st["weights_finite"] for st in on) and all(abs(st["loss"]) < 10 for st in on))
    zs = [frozenset(st["zero_grad_tensors"]) for run in (stock, off, on) for st in run]
    c = bool(zs) and all(z == zs[0] for z in zs) and len(zs[0]) > 0
    res["c_curve_weight_zero"] = {"ok": c, "zero_grad_tensors": sorted(zs[0]) if zs else []}
    res["b_flag_on_step0"] = {"ok": b, "first_loss_rel_diff_vs_flag_off": rel, "width": on[0]["start_width"],
                              "losses": [round(s["loss"], 6) for s in on],
                              "flag_off_losses": [round(s["loss"], 6) for s in off],
                              "extra_grad_abs_sum": [s["extra_grad_abs_sum"] for s in on]}
    return a and b and c, res


def score(tree, mode, pth, name, extra_labels=False):
    """One CPU scorer run of the show-time big model (or a widened copy) through fork::; rows + dumps."""
    import numpy as np
    out, dump = G / f"k3-{name}.jsonl", G / f"k3-dump-{name}"
    out.unlink(missing_ok=True)
    shutil.rmtree(dump, ignore_errors=True)
    uf = G / "k3-users.json"
    uf.write_text(json.dumps({"users": K3_USERS}))
    e = env(mode, None)
    e.update(CUDA_VISIBLE_DEVICES="", PYTORCH_JIT="0")
    e.pop("HELDOUT_EXTRA_LABEL_DB", None)
    if extra_labels:
        e["HELDOUT_EXTRA_LABEL_DB"] = str(LABELS)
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
        wide[k] = G / f"k3-sm99-wide-{k}.pth"
        torch.save(sd, wide[k])
    a_rows, a_p = score(SCORE, "", RELEASE, "a-sm187-run")
    x_rows, x_p = score(SCORE, "", RELEASE, "a-sm187-run-extra-labels", extra_labels=True)
    s_rows, s_p = score(SCORE_BASE, "", RELEASE, "a-sm186-run")
    b_rows, b_p = score(SCORE, "session", wide["zero"], "b-zero")
    c_rows, c_p = score(SCORE, "session", wide["random"], "c-random")
    heads = ("ahead", "instant")
    full = lambda rows: len(rows) == len(K3_USERS)  # noqa: E731
    res = {}
    a_ok = (full(a_rows) and full(s_rows) and set(a_p) == set(s_p) == set(K3_USERS)
            and all(a_rows[u]["benchmark"] == s_rows[u]["benchmark"] for u in K3_USERS)
            and all(np.array_equal(a_p[u][i], s_p[u][i]) for u in K3_USERS for i in range(3))
            and full(x_rows) and all(a_rows[u]["benchmark"] == x_rows[u]["benchmark"] for u in K3_USERS)
            and set(x_p) == set(K3_USERS) and all(np.array_equal(a_p[u][i], x_p[u][i]) for u in K3_USERS for i in range(3)))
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
    a = first_with_snapshot(RS / "sm188-big-ctlcheck")   # a restarted check: its attempt
    b = SRC / "expertium" / TRACK                         # SM99's epoch 1, trained in one go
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
    out = {"what": f"G0: sm188-big-ctlcheck (run tree cd220759, flag unset) vs {SRC.name} at its 100-user snapshot",
           "ok": not problems, "problems": problems, **info, "update_fields": list(UPDATE_KEYS)}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"g0_ok": out["ok"], "problems": problems[:3]}))
    return 0 if out["ok"] else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--out", default=str(HERE / "check-cpu-sm188.json"))
    c.add_argument("--only", default="k1,k2,k3")
    c = sub.add_parser("ctl")
    c.add_argument("--out", default=str(HERE / "check-ctl-sm188.json"))
    args = p.parse_args()
    return cpu(args) if args.cmd == "cpu" else ctl(args)


if __name__ == "__main__":
    raise SystemExit(main())

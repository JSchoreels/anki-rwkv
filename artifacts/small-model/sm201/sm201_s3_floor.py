r"""SM201 smoke S3 diagnosis (12-04): is measure mode's deviation from the plain rows GPU numeric noise or a probe leak?

  python sm201_s3_floor.py            (one GPU queue ticket's worth: 4 scorer runs on the smoke's 3 users, + analysis)
  -> gpu/s3-floor.json

The smoke's scorer command (Small two-head + pass (SM195 th-ctl), e2s-query, session inputs, neighbour, cap 0.8) at
three labels: w8 (float state, no state code), REF (w8+s8hx8) and F6 (w8+lr2.16.4q6x8), --workers 0, in four runs:
  base    plain, prepare's default padding factor (0.9)              = the smoke's S2 rows
  pad03   plain, padding factor 0.3   \  leak-free shape changes: the same rows, grouped into other GPU kernel shapes
  pad30   plain, padding factor 3.0   /  (greedy_splits), so the GPU noise floor of a shape change
  probes  measure mode (SM201_GRADE_PROBES=2000), default padding     = the smoke's S3 rows
Every evaluation's labelled predictions (instant, ahead) are dumped by review_th (heldout_fast_metrics.collect_arrays'
keys; probe rows have has_label 0 and never appear there) with the probe marker, so each run is compared to base
prediction by prediction: max / share above 1e-6, 1e-5, 1e-4, split into the probed reviews (and the same card's later
rows are not separable here) vs the others; and the benchmark LogLoss rows (6 decimals) as in the smoke.
A leak (a probe row writing a state or feeding a later row's shift) would show at w8 (no state code) far above the
floor, concentrated on the probed reviews; noise shows at the floor's size everywhere, and grows with the state code's
coarseness (REF int8 < F6 int6 low-rank), where a float difference can flip a code.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm201-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm201/work/sm201-s3-floor")
G = HERE / "gpu"
CAND = "C:/Users/jonat/workspace/wt/sm195/work/sm195-train/sm195-th-ctl/master.pth"
USERS = [2388, 4676, 1712]
LABELS = ["w8", "w8+s8hx8", "w8+lr2.16.4q6x8"]
EDGES = "0,1,3,5,9,16,32,128,300,1000"
RUNS = {"base": (None, 0), "pad03": (0.3, 0), "pad30": (3.0, 0), "probes": (None, 2000)}


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in (
        "SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE", "SM189_SOURCE", "RWKV_DELETED_CARDS",
        "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM201_GRADE_PROBES", "SM201_GRADE_OUT")}
    env.update({"PYTORCH_JIT": "0", "SM179_INPUTS": "session", "HELDOUT_GPU_MEMORY_FRACTION": "0.8"}, **extra)
    return env


def child(name):
    """One scorer run inside this process (patched prepare padding + prediction dumps), then exit."""
    pad, probes = RUNS[name]
    out_dir = WORK / name
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(R))
    os.chdir(R)
    import torch
    from scripts import small_model_heldout as sh   # first: it installs the state-quant model before rwkv imports
    import rwkv.prepare_batch as pb
    from scripts import heldout_fast_metrics as hf
    shapes = []
    original_prepare = pb.prepare

    def prepare(data_list, target_len=None, seed=None, padding_factor=0.9, allowed_excess_in_one_step=20000):
        b = original_prepare(data_list, target_len=target_len, seed=seed,
                             padding_factor=pad if pad is not None else padding_factor,
                             allowed_excess_in_one_step=allowed_excess_in_one_step)
        shapes.append([[int(x) for x in lens] for lens in b.sub_gather_lens])
        return b
    pb.prepare = prepare
    original_eval = hf.evaluate_with_arrays
    calls = {"n": 0}

    def evaluate_with_arrays(model, batches):
        totals, preds = original_eval(model, batches)
        stats_batch = batches[0]["batch"]
        marker = stats_batch.labels[..., 1].reshape(-1).float().cpu().numpy()
        rth = stats_batch.label_review_th.reshape(-1).cpu().numpy()
        np.savez(out_dir / f"call{calls['n']:02d}.npz",
                 ik=preds.heads["instant"][0], iv=preds.heads["instant"][1],
                 ak=preds.heads["ahead"][0], av=preds.heads["ahead"][1],
                 n_probe_rows=np.int64((marker < 0).sum()), marker=marker, rth=rth)
        calls["n"] += 1
        return totals, preds
    hf.evaluate_with_arrays = evaluate_with_arrays
    users = WORK / "users.json"
    rows = out_dir / "rows.jsonl"
    rows.unlink(missing_ok=True)
    sys.argv = ["small_model_heldout.py", "--pool", "732", "--users-file", str(users), "--model",
                f"m=expertium:w64:{CAND}"] + sum((["--only", f"m/{lab}"] for lab in LABELS), []) + [
        "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
        "--prior-buckets", EDGES, "--workers", "0", "--out", str(rows)]
    sh.main()
    (out_dir / "shapes.json").write_text(json.dumps(shapes))
    print(f"[s3-floor] {name}: {calls['n']} evaluations, cuda {torch.cuda.is_available()}", flush=True)


def load(name):
    """{(user, label): {"rows": (instant, curve), "pred": {...}}} from a run's rows + dumps (dumps in call order:
    users in the rows' order, labels in LABELS order inside a user, as the scorer evaluates)."""
    d = WORK / name
    rows = [json.loads(line) for line in (d / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if "benchmark" in r]
    order = []
    for r in rows:
        if r["user_id"] not in order:
            order.append(r["user_id"])
    got = {}
    for r in rows:
        lab = r["label"].split("/", 1)[1].split("@")[0]
        got[(r["user_id"], lab)] = {"rows": (r["benchmark"]["instant"]["LogLoss"], r["benchmark"]["ahead"]["LogLoss"])}
    calls = sorted(d.glob("call*.npz"))
    if len(calls) != len(order) * len(LABELS):
        raise RuntimeError(f"{name}: {len(calls)} dumps for {len(order)} users x {len(LABELS)} labels")
    for i, path in enumerate(calls):
        user, lab = order[i // len(LABELS)], LABELS[i % len(LABELS)]
        with np.load(path, allow_pickle=True) as z:
            got[(user, lab)]["pred"] = {k: z[k] for k in z.files}
    shapes = json.loads((d / "shapes.json").read_text())
    return got, order, shapes


def compare(a, b, probed_keys=None):
    out = {}
    for head, kk, vv in (("instant", "ik", "iv"), ("ahead", "ak", "av")):
        ka, va, kb, vb = a[kk], a[vv], b[kk], b[vv]
        if not np.array_equal(ka, kb):
            out[head] = {"keys_equal": False}
            continue
        dlt = np.abs(va - vb)
        rec = {"n": int(len(dlt)), "max": float(dlt.max()), "mean": float(dlt.mean()),
               **{f"share_gt_{t:g}": float((dlt > t).mean()) for t in (1e-6, 1e-5, 1e-4)}}
        if probed_keys is not None:
            m = np.isin(ka, probed_keys)
            for part, mm in (("probed", m), ("other", ~m)):
                rec[part] = {"n": int(mm.sum()), "max": float(dlt[mm].max()) if mm.any() else None,
                             "share_gt_1e-6": float((dlt[mm] > 1e-6).mean()) if mm.any() else None,
                             "share_gt_1e-4": float((dlt[mm] > 1e-4).mean()) if mm.any() else None}
        out[head] = rec
    return out


def analyze():
    runs = {n: load(n) for n in RUNS}
    base, base_order, base_shapes = runs["base"]
    res = {"users": USERS, "labels": LABELS, "candidate": CAND, "runs": {n: {"padding_factor": RUNS[n][0] or 0.9,
                                                                              "probes": RUNS[n][1]} for n in RUNS}}
    # S2 check: base rows = the smoke's S2 rows
    smoke = json.loads((G / "check-gpu-sm201.json").read_text())
    s2 = {}
    for lab in ("w8+s8hx8", "w8+lr2.16.4q6x8"):
        ref = smoke[f"S2_small_{lab}"]["run_tree"]
        s2[lab] = max(abs(base[(u, lab)]["rows"][i] - ref[str(u)][h]) for u in USERS
                      for i, h in enumerate(("instant", "curve")))
    res["base_vs_smoke_S2_rows_max_abs"] = s2
    for name in ("pad03", "pad30", "probes"):
        got, _, shapes = runs[name]
        rec = {"shapes_differ_from_base": shapes != base_shapes}
        for lab in LABELS:
            row_d = max(abs(got[(u, lab)]["rows"][i] - base[(u, lab)]["rows"][i]) for u in USERS for i in (0, 1))
            per_user = {}
            for u in USERS:
                p = got[(u, lab)]["pred"]
                probed = None
                if name == "probes" and p["rth"] is not None:
                    probed = np.unique(p["rth"][p["marker"] < 0]).astype(np.int64)
                per_user[u] = compare(base[(u, lab)]["pred"], p, probed)
                per_user[u]["probe_rows"] = int(p["n_probe_rows"])
            rec[lab] = {"rows_max_abs": row_d, "predictions": per_user}
        res[name] = rec
    floor = {lab: max(res[n][lab]["rows_max_abs"] for n in ("pad03", "pad30")) for lab in LABELS}
    pfloor = {lab: max(res[n][lab]["predictions"][u][h]["max"] for n in ("pad03", "pad30") for u in USERS
                       for h in ("instant", "ahead")) for lab in LABELS}
    res["summary"] = {
        "rows_max_abs": {lab: {"floor (pad03, pad30)": floor[lab], "probes": res["probes"][lab]["rows_max_abs"]}
                         for lab in LABELS},
        "prediction_max_abs": {lab: {"floor": pfloor[lab],
                                     "probes": max(res["probes"][lab]["predictions"][u][h]["max"] for u in USERS
                                                   for h in ("instant", "ahead"))} for lab in LABELS},
    }
    (G / "s3-floor.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["summary"], indent=1))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "users.json").write_text(json.dumps({"users": USERS}))
    t0 = time.time()
    for name, (_, probes) in RUNS.items():
        if (WORK / name / "shapes.json").exists():
            continue
        extra = {"SM201_GRADE_PROBES": str(probes), "SM201_GRADE_OUT": str(WORK / name / "measure")} if probes else {}
        p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "child", name], cwd=R, env=clean_env(**extra),
                           capture_output=True, text=True)
        (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        print(f"[s3-floor] {name}: exit {p.returncode} after {round(time.time() - t0)} s", flush=True)
        if p.returncode:
            print((p.stdout + p.stderr)[-3000:])
            sys.exit(1)
    analyze()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "child":
        child(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze()
    else:
        main()

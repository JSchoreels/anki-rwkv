#!/usr/bin/env python
"""Does Big read the review type (SM206): CPU proofs (design.md "Proofs") -> check-cpu-sm206.json

  python -X utf8 sm206_check.py cpu        all proofs (about 10 min on the CPU)
  python -X utf8 sm206_check.py capture --tree T --npz F -- <scorer args>   (internal: one CPU scoring with the
                                           model input captured at the first Linear, saved to F)

Z0  trees: wt/sm206-run = 05c20ad5 (wt/sm187-run, the scorer tree that scored SM187 and SM188) + the opt-in switch,
    only scripts/small_model_heldout.py changed; wt/sm187-run at 05c20ad5, clean. The checkpoints have the committed
    rows' paths and the fork next-family sha256 (SM187; SM188 by the rows' checkpoint path).
Z1  switch unset = the old scorer, bit for bit: for Big with session inputs (SM187) and Big Instant-Only with session
    inputs (SM188), users 2388 and 4676 of the 732 set at REF on the CPU: the rows of wt/sm187-run and of wt/sm206-run
    (SM206_ZERO_INPUTS unset) are equal in every field except timing and provenance, and the model inputs captured at
    the first Linear (features2card[0]) are equal bit for bit.
Z2  the switch touches column 22 only: with SM206_ZERO_INPUTS=22 the captured inputs differ from the unset run only in
    column 22, column 22 is 0 on every row, and in the unset run column 22 is non-zero on some rows and 0 on every
    query row (column 23 = is_query = 1). The rows carry "zero_inputs": [22], and the predictions change.
Z3  report selftest (sm206_report.py selftest): the committed rows give SM187's -0.610% [-0.739, -0.496] instant /
    -0.018% curve and SM188's -0.785% [-0.951, -0.639] instant (716 users, 732 set, REF).
"""
import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
W = Path("C:/Users/jonat/workspace/wt")
OLD, NEW = W / "sm187-run", W / "sm206-run"
BASE_COMMIT = "05c20ad5"
WORK = W / "sm206" / "work" / "sm206-cpu-check"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
MODELS = {"sm187": (RS + "sm187-big-ses/expertium/big-showtime/master.pth",
                    "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e"),
          "sm188": (RS + "sm188-big-ses-e2/expertium/big-inst/master.pth",
                    "2f8d94eac043a87c38dd3cfe4535a8f654f1401c47c658d841ad2e58bb82ccc4")}
USERS = [2388, 4676]
REF = "w8+s8hx8"
FLAGS = ["--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
         "--prior-buckets", "0,1,3,5,9,16,32,128,300,1000"]
VOLATILE = ("prepare_seconds", "model_seconds", "provenance_commit", "provenance_dirty")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True).stdout.strip()


def capture(argv):
    """Run the scorer of --tree in this process with a forward pre-hook on features2card[0] of every fork model."""
    tree = Path(argv[argv.index("--tree") + 1])
    npz = Path(argv[argv.index("--npz") + 1])
    scorer_args = argv[argv.index("--") + 1:]
    os.chdir(tree)
    sys.path.insert(0, str(tree))
    import numpy as np
    from scripts import compress_quant as cq
    seen = []
    original = cq.load_model

    def load_model(*a, **k):
        model = original(*a, **k)
        model.features2card[0].register_forward_pre_hook(
            lambda _m, inputs: seen.append(inputs[0].detach().float().cpu().numpy().copy()))
        return model

    cq.load_model = load_model
    sys.argv = [str(tree / "scripts" / "small_model_heldout.py")] + scorer_args
    code = 0
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as e:
        code = e.code or 0
    np.savez(npz, *seen)
    return int(code)


def run_scorer(name, tree, model, zero=None):
    pth = MODELS[model][0]
    out, npz = WORK / f"rows-{name}.jsonl", WORK / f"inputs-{name}.npz"
    out.unlink(missing_ok=True)
    uf = WORK / "users.json"
    uf.write_text(json.dumps({"users": USERS}))
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM206_ZERO_INPUTS", "RWKV_DELETED_CARDS",
                                                              "EXPERTIUM_END_TO_START", "SM11_INPUTS",
                                                              "HELDOUT_EXTRA_LABEL_DB")}
    env.update({"PYTORCH_JIT": "0", "SM179_INPUTS": "session", "OMP_NUM_THREADS": "4"})
    if zero:
        env["SM206_ZERO_INPUTS"] = zero
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(Path(__file__).resolve()), "capture", "--tree", str(tree), "--npz", str(npz),
                        "--", "--device", "cpu", "--pool", "732", "--users-file", str(uf), "--model", f"{model}=fork::{pth}",
                        "--only", f"{model}/{REF}", *FLAGS, "--out", str(out)], cwd=tree, env=env, capture_output=True,
                       text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    rows = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[r["user_id"]] = r
    return rows, npz, p.returncode, round(time.time() - t0)


def strip(r):
    return {k: v for k, v in r.items() if k not in VOLATILE}


def cpu():
    import numpy as np
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    # Z0
    changed = git(NEW, "diff", "--name-only", BASE_COMMIT, "HEAD").split() + git(NEW, "status", "--porcelain").split()[1::2]
    z0 = {"sm206_run_head": git(NEW, "rev-parse", "--short=8", "HEAD"),
          "sm206_run_changed_vs_05c20ad5": sorted(set(changed)),
          "sm187_run_head": git(OLD, "rev-parse", "--short=8", "HEAD"),
          "sm187_run_dirty": git(OLD, "status", "--porcelain", "rwkv", "scripts", "expertium"),
          "checkpoints": {m: {"path": p, "sha256_ok": sha256(p) == s} for m, (p, s) in MODELS.items()}}
    fork187 = json.loads((W / "fork-next-family/qt/aqt/rwkv_inference/sm187/manifest.json").read_text())
    fork188 = json.loads((W / "fork-next-family/qt/aqt/rwkv_inference/sm188/manifest.json").read_text())
    z0["fork_next_family_sha256"] = {"sm187": json.dumps(fork187).count(MODELS["sm187"][1]) > 0,
                                     "sm188": json.dumps(fork188).count(MODELS["sm188"][1]) > 0}
    z0["ok"] = (z0["sm206_run_changed_vs_05c20ad5"] == ["scripts/small_model_heldout.py"]
                and z0["sm187_run_head"] == BASE_COMMIT and not z0["sm187_run_dirty"]
                and all(v["sha256_ok"] for v in z0["checkpoints"].values()) and all(z0["fork_next_family_sha256"].values()))
    res["Z0"] = z0
    z1, z2 = {"ok": True}, {"ok": True}
    for model in MODELS:
        a, na, ra, sa = run_scorer(f"{model}-old", OLD, model)
        b, nb, rb, sb = run_scorer(f"{model}-new-unset", NEW, model)
        c, nc, rc, sc = run_scorer(f"{model}-new-zero22", NEW, model, zero="22")
        ia, ib, ic = (np.load(n) for n in (na, nb, nc))
        ka = [ia[k] for k in ia.files]
        kb = [ib[k] for k in ib.files]
        kc = [ic[k] for k in ic.files]
        rows_ok = set(a) == set(b) == set(c) == set(USERS) and all("benchmark" in a[u] for u in USERS)
        same_rows = rows_ok and all(strip(a[u]) == strip(b[u]) for u in USERS)
        same_inputs = len(ka) == len(kb) == len(USERS) and all(x.shape == y.shape and x.tobytes() == y.tobytes()
                                                                 for x, y in zip(ka, kb))
        z1[model] = {"exit": [ra, rb], "seconds": [sa, sb], "users": sorted(a), "rows_equal_except_timing": same_rows,
                     "inputs_equal_bitwise": same_inputs, "input_shapes": [list(x.shape) for x in ka],
                     "instant_logloss": {u: a[u]["benchmark"]["instant"]["LogLoss"] for u in a if "benchmark" in a[u]}}
        z1["ok"] &= bool(same_rows and same_inputs and ra == rb == 0)
        per = []
        for x, y in zip(kb, kc):
            diff_cols = sorted(set(np.nonzero((x != y).reshape(-1, x.shape[-1]).any(0))[0].tolist()))
            flat = x.reshape(-1, x.shape[-1])
            col22, query = flat[:, 22], flat[:, 23]
            per.append({"columns_changed": diff_cols, "zero_col22_all_zero": bool((y.reshape(-1, y.shape[-1])[:, 22] == 0).all()),
                        "unset_col22_nonzero_rows": int((col22 != 0).sum()), "rows": int(flat.shape[0]),
                        "unset_col22_nonzero_on_query_rows": int(((col22 != 0) & (query == 1)).sum()),
                        "query_rows": int((query == 1).sum()),
                        "unset_col22_values": sorted(set(np.round(col22, 4).tolist()))[:8],
                        "other_columns_equal": bool(np.array_equal(np.delete(x, 22, -1), np.delete(y, 22, -1)))})
        moved = {u: {h: [b[u]["benchmark"][hh]["LogLoss"], c[u]["benchmark"][hh]["LogLoss"]]
                     for h, hh in (("instant", "instant"), ("curve", "ahead"))} for u in USERS if u in c and "benchmark" in c[u]}
        good = (rc == 0 and len(per) == len(USERS) and all(
            p["columns_changed"] == [22] and p["zero_col22_all_zero"] and p["unset_col22_nonzero_rows"] > 0
            and p["unset_col22_nonzero_on_query_rows"] == 0 and p["query_rows"] > 0 and p["other_columns_equal"] for p in per)
            and all(c[u].get("zero_inputs") == [22] and "zero_inputs" not in b[u] for u in USERS)
            and all(moved[u]["instant"][0] != moved[u]["instant"][1] for u in USERS))
        z2[model] = {"exit": rc, "seconds": sc, "per_user": dict(zip(map(str, USERS), per)),
                     "rows_zero_inputs": {u: c[u].get("zero_inputs") for u in c},
                     "benchmark_logloss_unset_vs_zero22": moved, "ok": bool(good)}
        z2["ok"] &= bool(good)
    res["Z1"], res["Z2"] = z1, z2
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm206_report.py"), "selftest"], capture_output=True, text=True,
                       cwd=HERE, env=dict(os.environ, OMP_NUM_THREADS="2"))
    try:
        res["Z3"] = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        res["Z3"] = {"ok": False, "output": (p.stdout + p.stderr)[-2000:]}
    res["all_ok"] = all(res[k]["ok"] for k in ("Z0", "Z1", "Z2", "Z3"))
    res["seconds"] = round(time.time() - t0)
    (HERE / "check-cpu-sm206.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: (v["ok"] if isinstance(v, dict) else v) for k, v in res.items()}))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["capture"]:
        sys.exit(capture(sys.argv[2:]))
    if sys.argv[1:2] == ["cpu"]:
        sys.exit(cpu())
    raise SystemExit(__doc__)

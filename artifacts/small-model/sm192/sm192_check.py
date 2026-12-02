"""ID-leak audit (SM192): CPU proofs before any GPU ticket -> check-cpu-sm192.json (the launcher refuses unless all_ok).

  python sm192_check.py        (about 3 minutes, 2 threads, < 2 GB)

P0 run tree (wt/sm189-run) at 37b5561b without source edits; the scored checkpoint (SM189's b-ctl) has the recorded sha256;
   the dataset is the original anki-revlogs-10k (per-user re-indexed ids), not the -id variant.
P1 layout: the wrapper's `torch` mode recomputes the stock scorer's 68 random columns bit for bit (whole batch.start equal).
P2 modes: `train` changes only the 68 random columns vs the stock batch; `redraw` vs `train` only the 40 ID columns;
   `all` vs `redraw` only the 28 day columns; in every mode rows of the same entity carry the same code.
P3 int64 ids: card ids exact; note / deck / preset equal the scorer's int32 ids wherever the value fits in int32; the
   share of rows with placeholder ids (deleted cards) is reported.
P4 training-loader identity: the training loader's frame (get_rwkv_data with RWKV_DELETED_CARDS=neighbour, as the base
   lineage trained) has the same int64 entity ids row by row as the wrapper's frame.
P5 scorer smoke (subprocess, CPU): `torch` mode reproduces SM189's b-ctl rows (GPU) within 2e-5 on 2 users of the 732
   set and the stock scorer's CPU rows exactly on 2 training users; `train` / `redraw` / `all` rows finite and different.
P6 dataset facts (report only, aggregates): ids are per-user integers from 0; rank correlation of card id with the
   card's first review (creation order); share of deleted-card rows.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("SM179_INPUTS", "session")
os.environ.pop("RWKV_DELETED_CARDS", None)
os.environ.pop("EXPERTIUM_END_TO_START", None)
os.environ.setdefault("PYTORCH_JIT", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sm192_codes as sc  # noqa: E402

PY = r"C:\Users\jonat\workspace\anki-rwkv\.venv\Scripts\python.exe"
TREE = sc.TREE
RUN_COMMIT = "37b5561b"
CKPT = Path(r"C:\Users\jonat\workspace\wt\sm189\work\sm189-train\sm189-b-ctl\master.pth")
CKPT_SHA = "e0816e5a752c880193ad2e3aa46c6022d3862fefaec387838f7caa45a9bf80b0"
ROWS189 = Path(r"C:\Users\jonat\workspace\wt\sm189\artifacts\small-model\sm189\gpu\sm189-rows-732.jsonl")
USERS732 = Path(r"C:\Users\jonat\workspace\wt\sm72s\artifacts\small-model\sm72s\eval-users-732-fit.json")
USERSTRAIN = HERE / "users-train-765.json"
LABELS = r"C:\Users\jonat\workspace\wt\sm187\work\label-db-decisive-big"
WORK = HERE.parents[2] / "work" / "sm192-cpu"
U732 = [2388, 4676]          # the two shortest users of the 732 set
UTRAIN = [2308, 322]         # two short users of the training sample
EDGES = "0,1,3,5,9,16,32,128,300,1000"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data():
    from scripts import compress_common as cc
    return cc.data_path()


def stock(user):
    from rwkv.prepare_batch import prepare
    frame, samples = sc.frame_and_samples(data(), user, "e2s-query", "neighbour")
    return frame, samples[0], prepare(samples, seed=2025 + user)


def p0():
    tree = subprocess.run(["git", "-C", str(TREE), "status", "--porcelain", "rwkv", "scripts", "expertium"],
                          capture_output=True, text=True).stdout.strip()
    head = subprocess.run(["git", "-C", str(TREE), "rev-parse", "--short=8", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    d = data()
    manifest = json.loads((d / "download_manifest.json").read_text())
    out = {"tree_head": head, "tree_clean": not tree, "ckpt_sha256": sha256(CKPT), "dataset": str(d),
           "dataset_repository": manifest.get("repository")}
    out["ok"] = (head == RUN_COMMIT and not tree and out["ckpt_sha256"] == CKPT_SHA
                 and manifest.get("repository") == "open-spaced-repetition/anki-revlogs-10k")
    return out


def bands(start_a, start_b):
    """Which column bands differ: raw, id (40), day (28)."""
    w = start_a.shape[1]
    diff = (start_a != start_b).any(0)
    return {"raw": int(diff[:w - 68].sum()), "id": int(diff[w - 68:w - 28].sum()), "day": int(diff[w - 28:].sum())}


def grouping_ok(frame, sample, columns):
    ids = sc.int64_ids(frame, sample)
    off, ok, collisions = 0, True, {}
    from rwkv.config import ID_ENCODE_DIMS
    for name in sc.ID_STREAMS:
        dim = ID_ENCODE_DIMS[name]
        block = columns[:, off:off + dim].numpy()
        off += dim
        values = ids[name]
        uniq, inv = np.unique(values, return_inverse=True)
        first = np.zeros(len(uniq), dtype=np.int64)
        first[inv[::-1]] = np.arange(len(values))[::-1]
        ok &= bool((block == block[first][inv]).all())
        codes = {tuple(r) for r in block[first].tolist()}
        collisions[name] = {"entities": int(len(uniq)), "distinct_codes": len(codes)}
    return ok, collisions


def p1_p2_p3_p4(users):
    out = {"users": {}, "ok": True}
    from rwkv import data_processing as dp
    for user in users:
        frame, sample, batch = stock(user)
        base = batch.start.clone()
        r = {"rows": int(sample.card_features.shape[0])}
        t = sc.replace_columns(batch, sample, sc.columns_for("torch", user, frame, sample)).start.clone()
        r["P1_torch_equal"] = bool(torch.equal(t, base))
        starts = {}
        for mode in ("train", "redraw", "all"):
            cols = sc.columns_for(mode, user, frame, sample)
            starts[mode] = sc.replace_columns(batch, sample, cols).start.clone()
            g, coll = grouping_ok(frame, sample, cols)
            r[f"P2_{mode}_grouping"] = g
            r[f"P2_{mode}_collisions"] = coll
        r["P2_train_vs_stock"] = bands(base, starts["train"])
        r["P2_redraw_vs_train"] = bands(starts["train"], starts["redraw"])
        r["P2_all_vs_redraw"] = bands(starts["redraw"], starts["all"])
        ids = sc.int64_ids(frame, sample)
        p3 = {}
        for name in sc.ID_STREAMS:
            v64, v32 = ids[name], sample.ids[name].numpy().astype(np.int64)
            fits = (v64 >= -2**31) & (v64 < 2**31)
            p3[name] = {"rows_fit_int32": int(fits.sum()), "rows_placeholder": int((~fits).sum()),
                        "equal_where_fit": bool((v64[fits] == v32[fits]).all())}
        r["P3"] = p3
        old = os.environ.get(dp.DELETED_CARDS_ENV)
        os.environ[dp.DELETED_CARDS_ENV] = "neighbour"
        try:
            train_frame = dp.get_rwkv_data(data(), user)
        finally:
            if old is None:
                os.environ.pop(dp.DELETED_CARDS_ENV, None)
            else:
                os.environ[dp.DELETED_CARDS_ENV] = old
        same = {}
        for name in sc.ID_STREAMS:
            a = torch.tensor(train_frame[name].to_numpy(), dtype=torch.int64).numpy()
            b = torch.tensor(frame[name].to_numpy(), dtype=torch.int64).numpy()
            same[name] = bool(a.shape == b.shape and (a == b).all())
        r["P4_training_loader_ids_equal"] = same
        ok = (r["P1_torch_equal"] and all(r[f"P2_{m}_grouping"] for m in ("train", "redraw", "all"))
              and r["P2_train_vs_stock"]["raw"] == 0 and r["P2_train_vs_stock"]["id"] > 0
              and r["P2_redraw_vs_train"]["raw"] == 0 and r["P2_redraw_vs_train"]["id"] > 0
              and r["P2_redraw_vs_train"]["day"] == 0
              and r["P2_all_vs_redraw"]["raw"] == 0 and r["P2_all_vs_redraw"]["id"] == 0
              and r["P2_all_vs_redraw"]["day"] > 0
              and all(v["equal_where_fit"] for v in p3.values()) and all(same.values()))
        r["ok"] = bool(ok)
        out["users"][str(user)] = r
        out["ok"] &= bool(ok)
    return out


def score(mode, users, tag, out, train_set, wrapper=True):
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START")}
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "2"})
    if mode:
        env["SM192_CODES"] = mode
    if train_set:
        env["HELDOUT_EXTRA_LABEL_DB"] = LABELS
    users_file = WORK / f"users-{out.stem}.json"
    users_file.write_text(json.dumps({"users": users}))
    script = [str(HERE / "sm192_codes.py")] if wrapper else [str(TREE / "scripts" / "small_model_heldout.py")]
    cmd = [PY, "-X", "utf8", *script, "--device", "cpu", "--pool", "2225" if train_set else "732",
           "--users-file", str(users_file),
           "--model", f"{tag}=expertium:w64-c1-d2p1u1:{CKPT.as_posix()}", "--only", f"{tag}/w8+s8hx8",
           "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
           "--prior-buckets", EDGES, "--out", str(out)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"{out.stem}.log").write_text(res.stdout[-4000:] + res.stderr[-4000:], encoding="utf-8")
    rows = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[r["user_id"]] = r
    return res.returncode, rows


def inst(r):
    b = r.get("benchmark", {}).get("instant", {})
    return b.get("LogLoss"), b.get("size")


def p5():
    WORK.mkdir(parents=True, exist_ok=True)
    for f in [*WORK.glob("*.jsonl"), *WORK.glob("users-*.json")]:
        f.unlink()
    ref = {}
    for line in ROWS189.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["label"] == "b-ctl/w8+s8hx8@e2s-query" and r["user_id"] in U732:
            ref[r["user_id"]] = r
    out = {"ok": True}
    res = {}
    for set_name, users, train in (("732", U732, False), ("train", UTRAIN, True)):
        for mode in ("torch", "train", "redraw", "all"):
            rc, rows = score(mode, users, f"b-ctl-{mode}", WORK / f"{set_name}-{mode}.jsonl", train)
            res[(set_name, mode)] = rows
            out[f"{set_name}/{mode}"] = {"rc": rc, "users": {str(u): inst(r) for u, r in rows.items()}}
        if train:
            rc, rows = score(None, users, "b-ctl-stock", WORK / "train-stock.jsonl", True, wrapper=False)
            res[(set_name, "stock")] = rows
            out["train/stock"] = {"rc": rc, "users": {str(u): inst(r) for u, r in rows.items()}}
    want = {"732": U732, "train": UTRAIN}
    for set_name, users in want.items():
        for mode in ("torch", "train", "redraw", "all"):
            got = res[(set_name, mode)]
            if sorted(got) != sorted(users) or any(inst(got[u])[0] is None for u in users):
                out["ok"] = False
                out.setdefault("problems", []).append(f"{set_name}/{mode}: users {sorted(got)} (want {users})")
    if not out["ok"]:
        return out
    d732 = [abs(inst(res[("732", "torch")][u])[0] - inst(ref[u])[0]) for u in U732]
    dtr = [abs(inst(res[("train", "torch")][u])[0] - inst(res[("train", "stock")][u])[0]) for u in UTRAIN]
    out["torch_vs_sm189_gpu_max_abs"] = max(d732)
    out["torch_vs_stock_cpu_max_abs"] = max(dtr)
    changes = {}
    for set_name, users in want.items():
        for mode in ("train", "redraw", "all"):
            changes[f"{set_name}/{mode}"] = [inst(res[(set_name, mode)][u])[0] - inst(res[(set_name, "torch")][u])[0]
                                             for u in users]
    out["changes_vs_torch"] = changes
    out["ok"] = (max(d732) <= 2e-5 and max(dtr) == 0.0
                 and all(all(np.isfinite(v) and v != 0 for v in vals) for vals in changes.values()))
    return out


def p6(n=40):
    import pandas as pd
    d = data()
    run = json.loads((Path(r"C:\Users\jonat\workspace\anki-rwkv\artifacts\full-run\run-8k-20261013") / "run.json").read_text())
    rng = np.random.default_rng(0)
    users = sorted(rng.choice(run["train_users"], size=n, replace=False).tolist())
    mins, rho, deleted, rows, maxid = [], [], 0, 0, 0
    for u in users:
        c = pd.read_parquet(d / "cards" / f"user_id={u}")
        r = pd.read_parquet(d / "revlogs" / f"user_id={u}", columns=["card_id"])
        mins.append(int(min(c.card_id.min(), r.card_id.min())))
        maxid = max(maxid, int(r.card_id.max()))
        o = r.card_id[~r.card_id.duplicated()].to_numpy()
        rho.append(float(pd.Series(o).corr(pd.Series(np.arange(len(o))), method="spearman")))
        deleted += int((~r.card_id.isin(c.card_id)).sum())
        rows += len(r)
    return {"users": n, "min_id_min": min(mins), "min_id_max": max(mins), "max_card_id": maxid,
            "spearman_card_id_vs_first_review_median": round(float(np.median(rho)), 3),
            "spearman_quartiles": [round(float(q), 3) for q in np.percentile(rho, [25, 75])],
            "deleted_card_review_share": round(deleted / rows, 4)}


def main():
    torch.set_num_threads(2)
    result = {"P0": p0()}
    result["P1_P4"] = p1_p2_p3_p4([2388, 2308, 1712])
    result["P5"] = p5()
    result["P6_report_only"] = p6()
    result["all_ok"] = bool(result["P0"]["ok"] and result["P1_P4"]["ok"] and result["P5"]["ok"])
    (HERE / "check-cpu-sm192.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"all_ok": result["all_ok"], "P0": result["P0"]["ok"], "P1_P4": result["P1_P4"]["ok"],
                      "P5": {k: result["P5"].get(k) for k in ("ok", "torch_vs_sm189_gpu_max_abs",
                                                               "torch_vs_stock_cpu_max_abs", "problems")}}))


if __name__ == "__main__":
    main()

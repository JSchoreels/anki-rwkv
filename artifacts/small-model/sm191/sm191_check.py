"""SM191 CPU proofs (design.md "Proofs"): python sm191_check.py cpu  ->  check-cpu-sm191.json

CPU only (CUDA hidden), run tree wt/sm189-run at SM189's 37b5561b, unchanged. The trainer scripts/sm189_train.py has one
seed argument (--seed, default 2025) and it drives every random choice of the recipe:
  (1) random.Random(seed): the gate pool (5,000 users) is shuffled; phase A = the first 500, phase B = the 5,000
      reshuffled (same set, other order);
  (2) per-user batch seed in the loader workers, rwkv.prepare_batch.prepare(seed = seed + user, + 10,000 in phase B):
      torch.manual_seed -> the random ID encodings (card / note / deck / preset codes) and the random day-offset
      baselines of the input features;
  (3) torch.manual_seed(seed) in the main process: dropout masks (17 Dropout modules, p 0.005-0.1, active in
      model.train()). The control arm (no writers) creates no new parameters: the trunk and head are loaded from the base.

  C0  run tree HEAD = 37b5561b, no source edits; SM189's b-ctl training: complete, that commit, clean, SM189's recipe
      (seed 2025), session base, checkpoint sha256 as recorded
  C1  user lists from the trainer's own main() (loader and pool stubbed, nothing trained) for seeds 2025 / 100000 /
      200000; with 2025 the predicted reviews (sum of each user's first 81,920 loader rows over phase A + phase B)
      equal b-ctl's recorded 222,527,100 and 5,500 users; new seeds: other phase A, same phase B set in another order
  C2  loader batches (first 2 phase-A users of seed 2025, first 3,000 rows): seed 2025 twice is bitwise identical;
      new seeds change only the random encoding columns of `start`; labels, review index, gathers, time-shift and skip
      selects, every raw feature column identical
  C3  main-process seed: the control arm's master and compute copy are identical under seeds 2025 and 100000 (no
      random init); a train-mode forward is identical for the same seed and differs for another seed (dropout); the
      eval-mode forward is identical across seeds
  C4  trainer smoke (CPU, control arm, session base, 1 user, 600 rows, phases A and B) with seeds 2025 and 100000: both
      finish; the masters differ
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["RWKV_NO_JIT"] = "1"
os.environ["PYTORCH_JIT"] = "0"
os.environ["SM179_INPUTS"] = "session"
for _k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE"):
    os.environ.pop(_k, None)
HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm189-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm191/work/sm191-check")
RUN189 = "37b5561bce242e1eecec0bb0b1b01263a087b2db"
TRACK = "E89-F65e-F77a"
BASE = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/{TRACK}/master.pth"
BASE_SHA = "8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19"
BCTL = Path("C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl")
SEEDS = {"orig": 2025, "s1": 100000, "s2": 200000}
MAX_REVIEWS = 81920
RECIPE = {"phase_a_users": 500, "phase_b_users": 5000, "max_reviews": 81920, "accum_users": 2, "lr_new": 0.0015,
          "lr_head": 0.00025, "lr_trunk": 0.00014, "picard": 3, "unroll": 2, "seed": 2025, "workers": 6,
          "memory_fraction": 0.8, "smoke": 0, "users": "", "log_every": 100}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lsha(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:16]


def setup():
    if str(R) not in sys.path:
        sys.path.insert(0, str(R))
    os.chdir(R)
    import importlib
    return importlib.import_module("scripts.sm189_train")


def frame_len(user):
    """Worker: the trainer's loader rows for one user (load_user before prepare), truncated to MAX_REVIEWS."""
    setup()
    import torch
    torch.set_num_threads(1)
    from scripts import compress_common as cc
    from scripts import sm31_inputs, sm71_leak
    data = cc.data_path()
    frame = sm31_inputs.load_frame(data, user, "e2s-query")
    frame, _ = sm71_leak.neutralise(frame, "neighbour", data, user)
    frame = sm31_inputs.apply_frame(frame, "e2s-query")
    return user, min(len(frame), MAX_REVIEWS)


# ------------------------------------------------------------------ C0
def c0():
    head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(R), "status", "--porcelain", "rwkv", "scripts", "expertium"],
                           capture_output=True, text=True).stdout.strip()
    r = json.loads((BCTL / "result.json").read_text())
    res = {"run_tree_head": head, "run_tree_dirty": bool(dirty), "bctl_status": r["status"], "bctl_commit": r["commit"],
           "bctl_dirty": r["dirty"], "bctl_args_match": all(r["args"].get(k) == v for k, v in RECIPE.items()),
           "bctl_base_sha_ok": r["base_sha256"] == BASE_SHA, "bctl_inputs": r["sm179_inputs"],
           "bctl_master_sha_ok": sha256(BCTL / "master.pth") == r["master_sha256"], "bctl_reviews": r["reviews"],
           "bctl_users": r["users"], "base_sha_ok": sha256(BASE) == BASE_SHA}
    res["ok"] = (head == RUN189 and not dirty and r["status"] == "complete" and r["commit"] == RUN189 and not r["dirty"]
                 and res["bctl_args_match"] and res["bctl_base_sha_ok"] and r["sm179_inputs"] == "session"
                 and res["bctl_master_sha_ok"] and res["base_sha_ok"])
    return res


# ------------------------------------------------------------------ C1
class _Pool:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def capture_jobs(seed):
    """The trainer's main() with the loader stubbed: returns the (user, max_reviews, batch seed) jobs of both phases."""
    T = setup()
    jobs = []

    def fake_prefetch(pool, items, depth):
        jobs.append(list(items))
        return iter(())

    saved = T.prefetch, T.ProcessPoolExecutor, sys.argv
    T.prefetch, T.ProcessPoolExecutor = fake_prefetch, _Pool
    sys.argv = ["sm189_train.py", "--arm", "ctl", "--base", BASE, "--out", str(WORK / f"jobs-{seed}"),
                "--max-reviews", str(MAX_REVIEWS), "--workers", "6", "--memory-fraction", "0.8", "--log-every", "100",
                "--seed", str(seed)]
    try:
        T.main()
    finally:
        T.prefetch, T.ProcessPoolExecutor, sys.argv = saved
    assert len(jobs) == 2
    return jobs


def c1():
    lists = {k: capture_jobs(s) for k, s in SEEDS.items()}
    pool = sorted({j[0] for j in lists["orig"][1]})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        n = dict(ex.map(frame_len, pool, chunksize=8))
    res = {"frame_seconds": round(time.time() - t0), "pool_users": len(pool), "seeds": {}}
    for k, (ja, jb) in lists.items():
        a, b = [j[0] for j in ja], [j[0] for j in jb]
        seed = SEEDS[k]
        kept = [u for u in a + b if n[u] >= 8]
        res["seeds"][k] = {
            "seed": seed, "phase_a": len(a), "phase_b": len(b), "phase_a_sha": lsha(a), "phase_b_sha": lsha(b),
            "phase_a_first5": a[:5], "phase_b_first5": b[:5],
            "max_reviews_ok": all(j[1] == MAX_REVIEWS for j in ja + jb),
            "batch_seed_ok": all(j[2] == seed for j in ja) and all(j[2] == seed + 10000 for j in jb),
            "predicted_users": len(kept), "predicted_reviews": sum(n[u] for u in kept),
            "phase_a_overlap_with_orig": len(set(a) & {j[0] for j in lists["orig"][0]}),
            "phase_b_same_set_as_orig": sorted(b) == pool,
            "phase_b_same_order_as_orig": b == [j[0] for j in lists["orig"][1]]}
    (WORK / "phase-lists.json").write_text(json.dumps({k: {"phase_a": [j[0] for j in v[0]],
                                                           "phase_b": [j[0] for j in v[1]]} for k, v in lists.items()}))
    o, s1, s2 = (res["seeds"][k] for k in ("orig", "s1", "s2"))
    bctl = json.loads((BCTL / "result.json").read_text())
    res["orig_reproduces_bctl"] = o["predicted_reviews"] == bctl["reviews"] and o["predicted_users"] == bctl["users"]
    res["ok"] = (res["orig_reproduces_bctl"] and all(v["max_reviews_ok"] and v["batch_seed_ok"] and v["phase_a"] == 500
                                                     and v["phase_b"] == 5000 and v["phase_b_same_set_as_orig"]
                                                     for v in res["seeds"].values())
                 and not s1["phase_b_same_order_as_orig"] and not s2["phase_b_same_order_as_orig"]
                 and s1["phase_a_sha"] != o["phase_a_sha"] and s2["phase_a_sha"] != o["phase_a_sha"]
                 and s1["phase_a_sha"] != s2["phase_a_sha"])
    return res, lists


# ------------------------------------------------------------------ C2
def batch_fields(b):
    flat = lambda xs: [x for sub in xs for x in sub]   # noqa: E731
    return {"num_data": b.num_data, "labels": b.labels, "label_review_th": b.label_review_th,
            "sub_gather": flat(b.sub_gather), "sub_gather_lens": b.sub_gather_lens,
            "time_shift_selects": flat(b.time_shift_selects), "skips": flat(b.skips)}


def same(x, y):
    import torch
    if isinstance(x, torch.Tensor):
        return x.shape == y.shape and x.dtype == y.dtype and bool(torch.equal(x, y))
    if isinstance(x, list):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def c2(lists, cap=3000):
    T = setup()
    from rwkv.config import DAY_OFFSET_ENCODE_PERIODS, ID_ENCODE_DIMS, RWKV_SUBMODULES
    rand_cols = sum(ID_ENCODE_DIMS[s] for s in RWKV_SUBMODULES if s != "user_id") + 4 * len(DAY_OFFSET_ENCODE_PERIODS)
    users = [j[0] for j in lists["orig"][0][:2]]
    res = {"users": users, "cap": cap, "random_columns": rand_cols, "per_user": {}}
    ok = True
    for u in users:
        b = {k: T.load_user((u, cap, s))[1] for k, s in SEEDS.items()}
        again = T.load_user((u, cap, SEEDS["orig"]))[1]
        width = b["orig"].start.shape[-1]
        raw = width - rand_cols
        entry = {"rows": int(b["orig"].start.shape[0]), "width": int(width), "raw_columns": int(raw),
                 "orig_twice_bitwise": same(b["orig"].start, again.start) and all(
                     same(v, batch_fields(again)[k]) for k, v in batch_fields(b["orig"]).items())}
        for k in ("s1", "s2"):
            fo, fk = batch_fields(b["orig"]), batch_fields(b[k])
            struct_same = all(same(fo[f], fk[f]) for f in fo)
            diff = (b["orig"].start != b[k].start).any(0).nonzero().flatten().tolist()
            entry[k] = {"structure_labels_identical": struct_same, "changed_columns": len(diff),
                        "changed_only_random_columns": bool(diff) and min(diff) >= raw,
                        "raw_columns_identical": bool(same(b["orig"].start[..., :raw], b[k].start[..., :raw]))}
            ok = ok and struct_same and entry[k]["changed_only_random_columns"] and entry[k]["raw_columns_identical"]
        ok = ok and entry["orig_twice_bitwise"]
        res["per_user"][str(u)] = entry
    res["ok"] = ok
    return res


# ------------------------------------------------------------------ C3
def c3(lists, cap=600):
    import torch
    T = setup()
    u = lists["orig"][0][0][0]
    batch = T.load_user((u, cap, SEEDS["orig"]))[1]
    builds = {}
    for k in ("orig", "s1"):
        torch.manual_seed(SEEDS[k])
        builds[k] = T.build(BASE, "ctl", torch.device("cpu"))
    m0, m1 = builds["orig"], builds["s1"]
    init_same = (m0[2] is None and m1[2] is None
                 and all(torch.equal(a, b) for a, b in zip(m0[0].state_dict().values(), m1[0].state_dict().values()))
                 and all(torch.equal(a, b) for a, b in zip(m0[1].state_dict().values(), m1[1].state_dict().values())))
    model = m0[1]

    def fwd(seed, train):
        model.train(train)
        torch.manual_seed(seed)
        with torch.no_grad():
            return T.logits_of(model, None, batch, 3, 1)[0].float()

    t_a, t_b, t_c = fwd(SEEDS["orig"], True), fwd(SEEDS["orig"], True), fwd(SEEDS["s1"], True)
    e_a, e_c = fwd(SEEDS["orig"], False), fwd(SEEDS["s1"], False)
    res = {"user": u, "cap": cap, "init_identical_across_seeds": init_same, "writers": None,
           "dropout_modules": sum(1 for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0),
           "train_same_seed_identical": bool(torch.equal(t_a, t_b)),
           "train_other_seed_max_abs": float((t_a - t_c).abs().max()),
           "eval_across_seeds_identical": bool(torch.equal(e_a, e_c))}
    res["ok"] = (init_same and res["train_same_seed_identical"] and res["train_other_seed_max_abs"] > 0
                 and res["eval_across_seeds_identical"] and res["dropout_modules"] > 0)
    return res


# ------------------------------------------------------------------ C4
def c4(lists):
    u = lists["orig"][0][0][0]
    env = {k: v for k, v in os.environ.items()}
    out = {}
    for k in ("orig", "s1"):
        d = WORK / f"trainer-smoke-{k}"
        p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm189_train.py"), "--arm", "ctl", "--base", BASE,
                            "--out", str(d), "--users", str(u), "--max-reviews", "600", "--workers", "1",
                            "--log-every", "1", "--seed", str(SEEDS[k])], cwd=R, env=env, capture_output=True,
                           text=True)
        (WORK / f"trainer-smoke-{k}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        r = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
        out[k] = {"exit": p.returncode, "status": r.get("status"), "seed": r.get("args", {}).get("seed"),
                  "steps": r.get("steps"), "master_sha256": r.get("master_sha256")}
    out["user"] = u
    out["ok"] = (all(out[k]["exit"] == 0 and out[k]["status"] == "smoke" for k in ("orig", "s1"))
                 and out["orig"]["master_sha256"] != out["s1"]["master_sha256"] and out["s1"]["seed"] == SEEDS["s1"])
    return out


def main():
    if sys.argv[1:2] != ["cpu"]:
        raise SystemExit(__doc__)
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"seeds": SEEDS, "seed_controls": [
        "random.Random(seed): phase A users (first 500 of the shuffled 5,000-user gate pool) and phase B order",
        "prepare(seed = seed + user [+ 10,000 in phase B]) in the loader: random ID encodings and day-offset baselines",
        "torch.manual_seed(seed) in the trainer process: dropout masks (no new parameters in the control arm)"],
        "not_seeded": "GPU kernel non-determinism (atomics), if any: measured by the GPU smoke (same seed twice)"}
    res["C0"] = c0()
    res["C1"], lists = c1()
    res["C2"] = c2(lists)
    res["C3"] = c3(lists)
    res["C4"] = c4(lists)
    res["all_ok"] = all(res[c]["ok"] for c in ("C0", "C1", "C2", "C3", "C4"))
    res["seconds"] = round(time.time() - t0)
    (HERE / "check-cpu-sm191.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({c: res[c]["ok"] for c in ("C0", "C1", "C2", "C3", "C4")} | {"all_ok": res["all_ok"]}))
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()

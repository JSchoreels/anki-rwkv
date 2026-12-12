#!/usr/bin/env python
"""Answer-time heads for the SM217 recall-weighted Tiny pair (SM200 recipe, run SM219, keys sm217tth and sm217tio):
package the heads for the Anki fork and the release candidate. A copy of artifacts/small-model/sm214/time_heads_package.py
(itself SM200LO's / SM200's) with only: the keys sm217tth and sm217tio, the head folders
artifacts/small-model/sm219-<key>-head, the release-candidate folder (rc-sm219/models, RC_MODELS), and the output folder
(this folder). Original docstring:


Adapted from the packager of the 11-28 heads (wt/fork-rc-export/artifacts/small-model/fork-rc/time_heads_package.py,
the SM138 heads of fork commit aecc5b09d) to the six next-family models, all trained with the six session inputs
(SM179, 98 model inputs). One command per model (CPU only; every process needs SM179_INPUTS=session):

  CUDA_VISIBLE_DEVICES= SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTORCH_JIT=0 RWKV_NO_JIT=1 \
  RWKV_TESTVECTOR_DATA=<synthetic users> SM179_TIME_DATA=<synthetic show-time export> \
    $PY -X utf8 artifacts/small-model/sm200/time_heads_package.py <key> --fork <fork worktree> [--rc <rc models dir>]

key: sm197tth, sm189tio (six-layer Tiny, 346 head inputs), sm195th, sm197sio (Small, 474), sm187, sm188 (Big, 1,306).
Defaults: --head-dir artifacts/small-model/sm200-<key>-head, --master the pinned master of scripts/sm117_head.py
(sha256 checked), --vectors <rc>/<key>/testvectors (the package's own synthetic test vectors).

Steps:
 1. trunk check: the head directory's master.pth (the frozen trunk written after head training) equals the pinned
    master and the fork's shipped weights.f32.bin tensor for tensor, bit for bit;
 2. head files into the fork: time_head.f32.bin (ARWKVWEIGHTS1), time_head.int8.bin (ARWKVWEIGHTS8PC1, 2-D weights
    int8 per output row), time_head.json; format_version 2 = show-time inputs, same-day reviews included;
 3. synthetic parity fixture (users 900001 and 900002 only, no dataset data): the show-time batch with the session
    inputs (SM117 show_time_batch on the synthetic data + its show-time export), checked equal to the package's own
    test vectors and to the rows of the fork's <key>-vectors.json.gz (which carry the session raw values: show time,
    duration, rating); per labelled instant row with a time label (duration > 0, not the card's first review) the
    frozen inputs, the 26 explicit features and the PyTorch head logits, f32 (f32 trunk + f32 head) and int8 (Small /
    Tiny: the int8 trunk = weights.int8.bin values + time_head.int8.bin values; Big: f32 trunk + int8 head, the fork
    ships no int8 Big weights); converted with the fork's qt/tools/rwkv_sm40_vectors.py --limit 500 --intervals
    --time-only into rslib/src/rwkv/testdata/<key>-time-vectors.json.gz (the rows are those of <key>-vectors.json.gz);
 4. release-candidate package (--rc): the three head files and testvectors/time_user_<u>.npz (as the 11-28 release,
    sm166/time_vectors.py: frozen inputs for the first 500 time rows, logits for all, the revlog columns of the
    explicit features) for the package's check_time_vectors.py.
The rolling recalibration (SM175, go for all six in SM200) is fitted per user by the fork's runtime; no file ships.
"""
from argparse import ArgumentParser
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("RWKV_NO_JIT", "1")
os.environ.setdefault("RWKV_DELETED_CARDS", "neighbour")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
RC = Path(os.environ.get("RC_MODELS", "C:/Users/jonat/workspace/rc-sm219/models"))
USERS = (900001, 900002)
FORMAT_VERSION = 2
PREFIX = "time_mlps.0."
FROZEN_ROWS = 500

TARGETS = {
    # key: (kind, arch, head inputs); fork weights <key>/weights.f32.bin, head stem <key>/time_head, fixture <key>
    "sm197tth": ("expertium", "w64-c1-d2p1u1", 346),
    "sm189tio": ("expertium", "w64-c1-d2p1u1", 346),
    "sm195th": ("expertium", "w64", 474),
    "sm197sio": ("expertium", "w64", 474),
    "sm187": ("fork", "", 1306),
    "sm188": ("fork", "", 1306),
    # export-instant-lo: the labels-only Instant-Only models (SM204 arm I, SM205)
    "sm204tio": ("expertium", "w64-c1-d2p1u1", 346),
    "sm205sio": ("expertium", "w64", 474),
    # SM214: the SM209 arm X2 Tiny two-head (seed a), the next family's Tiny two-head since 2026-12-10
    "sm209tth": ("expertium", "w64-c1-d2p1u1", 346),
    # SM219: the SM217 recall-weighted Tiny pair (seed 2026), the next family's Tiny pair since 2026-12-12
    "sm217tth": ("expertium", "w64-c1-d2p1u1", 346),
    "sm217tio": ("expertium", "w64-c1-d2p1u1", 346),
}
RUN = "sm219"   # head folders artifacts/small-model/<RUN>-<key>-head

SMALL_LAYOUT = [
    "layer_norm(x0) (64): the residual after the input encoder (features2card, after its SiLU)",
    "layer_norm(x1) (64): after layer round 0 (steps (0,0) (1,0) (2,0) (3,0) (4,0))",
    "layer_norm(x2) (64): after layer round 1 (steps (0,1) (1,1) (3,1) (4,1))",
    "layer_norm(x3) (64): after layer round 2 (steps (1,2) (3,2) (4,2))",
    "layer_norm(x4) (64): after layer round 3 (step (1,3)) = the final residual before prehead_norm",
    "head_p (128): relu(head_p.0(prehead_norm(x4))), the instant head's hidden layer",
]
SIX_LAYER_LAYOUT = [
    "layer_norm(x0) (64): the residual after the input encoder (features2card, after its SiLU)",
    "layer_norm(x1) (64): after layer round 0 (steps (0,0) (1,0) (2,0) (3,0) (4,0))",
    "layer_norm(x2) (64): after layer round 1 (step (1,1)) = the final residual before prehead_norm",
    "head_p (128): relu(head_p.0(prehead_norm(x2))), the instant head's hidden layer",
]
BIG_LAYOUT = [
    "layer_norm(x0) (128): the residual after the input encoder (features2card)",
    "layer_norm(x1) (128): after the card stream (layers 0-2)",
    "layer_norm(x2) (128): after the deck stream (layers 0-3)",
    "layer_norm(x3) (128): after the note stream (layers 0-1)",
    "layer_norm(x4) (128): after the preset stream (layers 0-2)",
    "layer_norm(x5) (128): after the user stream (layers 0-3) = the final residual before prehead_norm",
    "head_p (512): relu(head_p.0(prehead_norm(x5))), the instant head's hidden layer",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spec(name, kind, arch, inputs, explicit_names, edges, cap_ms, stem):
    big = kind == "fork"
    layout = BIG_LAYOUT if big else (SIX_LAYER_LAYOUT if arch == "w64-c1-d2p1u1" else SMALL_LAYOUT)
    frozen = inputs - len(explicit_names)
    return {
        "format": "anki-rwkv answer-time head", "format_version": FORMAT_VERSION,
        "model": f"{name}: the head reads its frozen trunk (time heads for the family (SM117) recipe, head trained in "
                 "the answer-time heads for the next family (SM200) run); the trunk takes the six session inputs "
                 "(SM179, 98 model inputs), so the query row needs the moment the card is shown; queries use "
                 "show-time intervals (the package's INTEGRATION.md section 6.10)",
        "answer_time": "the answer time is the whole time on the card, front and back together: from the moment the "
                       "question is shown to the moment a grade button is pressed, capped at the preset's maximum "
                       "answer seconds (the revlog time). The moment 'Show answer' is pressed is not stored, so "
                       "'recall within S seconds' means recalled (Hard, Good or Easy) and answered within S s, "
                       "reading the back included.",
        "weights": {"f32": f"{stem}.f32.bin", "int8": f"{stem}.int8.bin",
                    "tensors": {PREFIX + "hidden.weight": [128, inputs], PREFIX + "hidden.bias": [128],
                                PREFIX + "out.weight": [64, 128], PREFIX + "out.bias": [64],
                                "time_head.format_version": [1]}},
        "head": f"logits = out(relu(hidden(inputs))); inputs = {inputs} float32 values at the query (instant) row",
        "inputs": {
            "intervals": "show-time: the instant query row's interval runs from the card's previous answer to the "
                         "moment the card is shown, floor(max(elapsed_seconds - duration / 1000, 0))",
            "session": "the trunk's six session inputs (SM179) at the query row are computed from the user's earlier "
                       "reviews and the query's show time (the moment the card is shown), as for the grade outputs",
            "frozen": {"count": frozen, "layout": layout,
                       "unit": ("a snapshot after each stream of the sequential schedule (card, deck, note, preset, "
                                "user)") if big else "a snapshot after each layer round of the interleaved schedule",
                       "layer_norm": "no affine parameters, eps 1e-5, biased variance (torch.nn.functional.layer_norm)"},
            "explicit": {"count": len(explicit_names), "names": list(explicit_names),
                         "source": "the user's reviews before the query (card id, grade 1-4, duration ms) and the "
                                   "query's own card id and elapsed days",
                         "ln_time": "ln(max(duration_ms, 1) / 1000) in float64; only durations > 0 are recorded",
                         "centre": "ln times are centred on ln 8 s",
                         "median": "exact running median (two heaps; even count = mean of the two middle values) "
                                   "per grade 1-4 of recorded times, fallback the median over all grades, then ln 8 s"},
        },
        "output": {"bins": 16, "layout": "logits [4 grades (Again, Hard, Good, Easy) x 16 bins], softmax per grade",
                   "bin_edges_ms": [float(e) for e in edges],
                   "bins_meaning": "bin 0 < 500 ms, bin k = [edge k-1, edge k), bin 15 >= 60 s (the time cap)",
                   "cap_ms": int(cap_ms),
                   "median": "ln seconds, linear in ln time inside the crossing bin (bin 0 from ln 0.25 s, bin 15 = "
                             "60 s)",
                   "fast_threshold_ms": float(edges[6]),
                   "fast": "P(answer under 3.891 s | grade) = sum of bins 0..6"},
        "recalibration": "rolling per-user recalibration of the timed probabilities (SM175), fitted by the runtime "
                         "from the user's own history; verdict go for this head in SM200 (rules G1-G4)",
        "valid": "the query (instant) row of every review that is not the card's first (elapsed days >= 0, same-day "
                 "reviews included: on show-time inputs the instant row does not hold the review's own answer time); "
                 "first reviews are not predicted",
    }


def state_equal(a, b):
    return set(a) == set(b) and all(np.array_equal(np.asarray(a[k], np.float32), np.asarray(b[k], np.float32))
                                    for k in a)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("key", choices=sorted(TARGETS))
    ap.add_argument("--fork", required=True)
    ap.add_argument("--head-dir", help="default: artifacts/small-model/sm219-<key>-head")
    ap.add_argument("--master", help="default: the pinned master of scripts/sm117_head.py (sha256 checked)")
    ap.add_argument("--vectors", help="the package's testvectors folder (default: <rc>/<key>/testvectors)")
    ap.add_argument("--rc", default=str(RC), help="release-candidate models folder ('' = do not write)")
    ap.add_argument("--data", default=os.environ.get("RWKV_TESTVECTOR_DATA"), help="synthetic dataset dir")
    ap.add_argument("--out", default=None, help="scratch folder (default: <this folder>/work/export/<key>)")
    args = ap.parse_args()
    if not args.data:
        raise SystemExit("--data (the synthetic users folder) is required")
    if not os.environ.get("SM179_TIME_DATA"):
        raise SystemExit("SM179_TIME_DATA (the synthetic show-time export) is required")
    import torch
    torch.set_num_threads(4)
    from scripts import sm117_head as sh
    from scripts.sm117_timelib import EXPLICIT_NAMES, TIME_BIN_EDGES_MS, TIME_CAP_MS, explicit_table, revlog, time_labels
    from scripts.small_model_export import write_f32, write_int8, read_weights
    from scripts import compress_quant as cq

    key = args.key
    kind, arch, want_inputs = TARGETS[key]
    name = sh.MODELS[key]["name"]
    fork = Path(args.fork)
    infer = fork / "qt" / "aqt" / "rwkv_inference"
    weights_rel = f"{key}/weights.f32.bin"
    head_stem = f"{key}/time_head"
    head_dir = Path(args.head_dir) if args.head_dir else ROOT / f"artifacts/small-model/{RUN}-{key}-head"
    out = Path(args.out) if args.out else HERE / "work" / "export" / key
    out.mkdir(parents=True, exist_ok=True)
    report = {"key": key, "model": name, "head_dir": f"artifacts/small-model/{RUN}-{key}-head"}

    # 1. trunk check
    master_path = Path(args.master) if args.master else sh.verified_master(key)["master"]
    report["master"] = str(master_path)
    report["master_sha256"] = sha256(master_path)
    trunk = torch.load(head_dir / "master.pth", map_location="cpu", weights_only=True)
    released = torch.load(master_path, map_location="cpu", weights_only=True)
    if isinstance(released, dict) and "state_dict" in released and isinstance(released["state_dict"], dict):
        released = released["state_dict"]
    trunk = {k: v.float() for k, v in trunk.items()}
    if not state_equal({k: v.numpy() for k, v in trunk.items()}, {k: v.float().numpy() for k, v in released.items()}):
        raise SystemExit(f"{key}: the head's trunk is not the released master")
    shipped = read_weights(infer / weights_rel)
    trunk_np = {k: v.numpy() for k, v in trunk.items()}
    if state_equal(shipped, trunk_np):
        report["trunk_equals_fork"] = f"{weights_rel}: {len(shipped)} tensors, names and values bit for bit"
    else:
        common = set(shipped) & set(trunk_np)
        diff = sorted(set(shipped) ^ set(trunk_np))
        bad = [k for k in common if not np.array_equal(shipped[k], trunk_np[k])]
        raise SystemExit(f"{key}: fork weights differ from the trunk: {len(diff)} names differ ({diff[:6]}), "
                         f"{len(bad)} values differ ({bad[:6]})")
    report["fork_weights_sha256"] = sha256(infer / weights_rel)
    print(f"[time-heads] {key}: {report['trunk_equals_fork']}", flush=True)

    # 2. head files
    head_sd = torch.load(head_dir / "head.pth", map_location="cpu", weights_only=True)
    tensors = {PREFIX + k: v.float().numpy() for k, v in head_sd.items()}
    assert set(tensors) == {PREFIX + s for s in ("hidden.weight", "hidden.bias", "out.weight", "out.bias")}, tensors.keys()
    inputs = tensors[PREFIX + "hidden.weight"].shape[1]
    if inputs != want_inputs or tensors[PREFIX + "out.weight"].shape != (64, 128):
        raise SystemExit(f"{key}: head shapes {[(k, v.shape) for k, v in tensors.items()]}")
    tensors["time_head.format_version"] = np.array([float(FORMAT_VERSION)], np.float32)
    f32_path = infer / f"{head_stem}.f32.bin"
    i8_path = infer / f"{head_stem}.int8.bin"
    json_path = infer / f"{head_stem}.json"
    write_f32(f32_path, tensors)
    write_int8(i8_path, tensors)
    back = read_weights(f32_path)
    assert state_equal(back, tensors)
    json_path.write_text(json.dumps(spec(name, kind, arch, inputs, EXPLICIT_NAMES, TIME_BIN_EDGES_MS, TIME_CAP_MS,
                                         "time_head"), indent=1) + "\n", encoding="utf-8")
    report["head_shapes"] = {k: list(v.shape) for k, v in tensors.items()}
    report["head_files"] = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in (f32_path, i8_path, json_path)}
    print(f"[time-heads] {key}: head files {report['head_files']}", flush=True)

    def mlp(weights):
        head = sh.make_time_mlp(inputs, 128, 64)
        head.load_state_dict({k[len(PREFIX):]: torch.as_tensor(v) for k, v in weights.items() if k.startswith(PREFIX)})
        return head.eval()

    head_f32 = mlp(tensors)
    head_i8 = mlp(read_weights(i8_path))
    # the int8 trunk: weights.int8.bin's own values (Small / Tiny); Big has no int8 weights in the fork
    if kind == "fork":
        trunk_i8 = None
    else:
        i8 = read_weights(infer / weights_rel.replace("weights.f32.bin", "weights.int8.bin"))
        q = cq.quantize_state_dict(trunk, cq.linear_weight_names(trunk), 8, None)
        if not state_equal(i8, {k: v.numpy() for k, v in q.items()}):
            mx = max(float(np.abs(i8[k] - q[k].numpy()).max()) for k in i8)
            print(f"[time-heads] {key}: weights.int8.bin vs quantize_state_dict max diff {mx:.3g}; using the file's values")
        trunk_i8 = {k: torch.as_tensor(v) for k, v in i8.items()}
    models = {"fp32": sh.build_model(key, trunk, "cpu")}
    if trunk_i8 is not None:
        models["int8"] = sh.build_model(key, trunk_i8, "cpu")
    frozen = {n: sh.Frozen(m, kind) for n, m in models.items()}
    for f in frozen.values():
        assert f.inputs == inputs, (f.inputs, inputs)

    # 3. fixture
    rc = Path(args.rc) / key if args.rc else None
    vec_dir = Path(args.vectors) if args.vectors else rc / "testvectors"
    fork_rows = {u["name"]: u["rows"] for u in json.load(gzip.open(
        fork / "rslib" / "src" / "rwkv" / "testdata" / f"{key}-vectors.json.gz", "rt", encoding="utf-8"))}
    pkg = out / "package"
    (pkg / "testvectors").mkdir(parents=True, exist_ok=True)
    for old in (pkg / "testvectors").glob("*.npz"):
        old.unlink()
    report["users"] = {}
    selfcheck = 0.0
    for user in USERS:
        gb, _ = sh.show_time_batch(Path(args.data), user)
        start = gb.start.cpu().numpy()
        base = dict(np.load(vec_dir / f"user_{user}.npz", allow_pickle=False))
        if not (base["features"].shape == start.shape and np.array_equal(base["features"], start)):
            raise SystemExit(f"{key} user {user}: the show-time batch differs from {vec_dir}")
        if start.shape[1] != 98:
            raise SystemExit(f"{key} user {user}: {start.shape[1]} inputs, expected 98 (session inputs)")
        rows = fork_rows[f"user_{user}.npz"]
        fx = np.asarray([r["features"] for r in rows], np.float32)
        if not np.array_equal(fx, start[:len(rows)]) or any(
                bool(r["skip"]) != bool(base["skip"][i]) for i, r in enumerate(rows)):
            raise SystemExit(f"{key} user {user}: the fork's {key}-vectors.json.gz rows differ from the batch")
        rev = revlog(Path(args.data), user)
        table = explicit_table(rev)
        lower, _, _ = time_labels(rev["duration"].to_numpy(), rev["elapsed_days"].to_numpy(), same_day=True)
        res = {}
        with torch.inference_mode():
            for n, f in frozen.items():
                qi, th, feats, o = f.forward(gb)
                stock = f.stock(gb)
                for a, b in zip(o, stock):
                    if torch.is_tensor(a) and not torch.equal(a, b):
                        raise SystemExit(f"{key} {n}: capture outputs differ from the stock forward")
                res[n] = (qi.numpy(), th.numpy(), feats.float(), o)
                f.clear()
        qi, th, feats_f32, o = res["fp32"]
        keep = lower[th - 1] >= 0
        qi, th = qi[keep], th[keep]
        order = np.argsort(qi)
        qi, th = qi[order], th[order]
        explicit = table[th - 1].astype(np.float32)
        sel = torch.as_tensor(np.nonzero(keep)[0][order])
        x32 = torch.cat([feats_f32.index_select(0, sel), torch.as_tensor(explicit)], -1)
        with torch.inference_mode():
            l32 = head_f32(x32).numpy().astype(np.float32)
            if "int8" in res:
                q2, t2, f8, _ = res["int8"]
                assert np.array_equal(q2[keep][order], qi)
                x8 = torch.cat([f8.index_select(0, sel), torch.as_tensor(explicit)], -1)
            else:
                x8 = x32
            l8 = head_i8(x8).numpy().astype(np.float32)
        # NumPy recomputation from the written containers
        for x, lg, path in ((x32.numpy(), l32, f32_path), (x8.numpy(), l8, i8_path)):
            w = read_weights(path)
            h = np.maximum(x.astype(np.float64) @ w[PREFIX + "hidden.weight"].T.astype(np.float64)
                           + w[PREFIX + "hidden.bias"], 0)
            ref = h @ w[PREFIX + "out.weight"].T.astype(np.float64) + w[PREFIX + "out.bias"]
            selfcheck = max(selfcheck, float(np.abs(ref - lg).max()))
        if not (base["is_query"][qi].all() and base["has_label"][qi].all()):
            raise SystemExit(f"{key} user {user}: a time row is not a labelled query row")
        if not np.array_equal(base["review_th"][qi], th):
            raise SystemExit(f"{key} user {user}: time rows do not map to the vector rows")
        n = int(th.max())
        rev_cols = {"rev_card_id": rev["card_id"].to_numpy()[:n].astype(np.int64),
                    "rev_rating": rev["rating"].to_numpy()[:n].astype(np.int64),
                    "rev_duration": rev["duration"].to_numpy()[:n].astype(np.int64),
                    "rev_elapsed_days": rev["elapsed_days"].to_numpy()[:n].astype(np.int64)}
        int8_meaning = ("int8 trunk (weights.int8.bin) + int8 head (time_head.int8.bin)" if "int8" in res
                        else "f32 trunk + int8 head (time_head.int8.bin), as the fork runs Big")
        out_npz = dict(base)
        out_npz.update({"time_row": qi.astype(np.int64), "time_review_th": th.astype(np.int64),
                        "time_explicit": explicit, "fp32_time_logits": l32, "int8_time_logits": l8,
                        "time_int8_meaning": np.array(int8_meaning), **rev_cols})
        np.savez_compressed(pkg / "testvectors" / f"user_{user}.npz", **out_npz)
        # the release package's time_user_<u>.npz (format of the 11-28 release, sm166/time_vectors.py)
        k = min(FROZEN_ROWS, len(qi))
        frozen_dim = inputs - explicit.shape[1]
        tv = {"user": np.int64(user),
              "source": np.array("synthetic user (no dataset data): scripts/synthetic_testvector_users.py"),
              "time_row": qi.astype(np.int64), "time_review_th": th.astype(np.int64), "time_explicit": explicit,
              "fp32_time_frozen": x32[:k, :frozen_dim].numpy().astype(np.float32),
              "fp32_time_logits": l32, "int8_time_logits": l8, **rev_cols,
              "int8_meaning": np.array(int8_meaning)}
        if "int8" in res:
            tv["int8_time_frozen"] = x8[:k, :frozen_dim].numpy().astype(np.float32)
        np.savez_compressed(out / f"time_user_{user}.npz", **tv)
        el = rev["elapsed_days"].to_numpy()[th - 1]
        first500 = qi < 500
        report["users"][str(user)] = {
            "time_rows": int(len(qi)), "same_day": int((el == 0).sum()), "later_day": int((el >= 1).sum()),
            "first_500_rows": {"time_rows": int(first500.sum()), "same_day": int(((el == 0) & first500).sum()),
                               "later_day": int(((el >= 1) & first500).sum())}}
    report["numpy_logit_selfcheck_max_abs"] = selfcheck
    if selfcheck > 1e-4:
        raise SystemExit(f"{key}: NumPy recomputation differs from the PyTorch head by {selfcheck}")
    target = fork / "rslib" / "src" / "rwkv" / "testdata" / f"{key}-time-vectors.json.gz"
    subprocess.run([sys.executable, "-X", "utf8", str(fork / "qt" / "tools" / "rwkv_sm40_vectors.py"), str(pkg),
                    str(target), "--limit", "500", "--intervals", "--time-only"], check=True)
    report["fixture"] = {"path": f"rslib/src/rwkv/testdata/{key}-time-vectors.json.gz", "bytes": target.stat().st_size,
                         "sha256": sha256(target),
                         "rows": f"those of {key}-vectors.json.gz (first 500 per user, with the session raw values)"}
    report["int8_meaning"] = "int8 trunk + int8 head" if trunk_i8 is not None else \
        "f32 trunk + int8 head (the fork has no int8 Big weights)"

    # 4. release-candidate package
    if rc is not None:
        for p in (f32_path, i8_path, json_path):
            shutil.copyfile(p, rc / p.name)
        for user in USERS:
            shutil.copyfile(out / f"time_user_{user}.npz", rc / "testvectors" / f"time_user_{user}.npz")
        report["rc"] = {"folder": f"{rc.parent.parent.name}/models/{key}",
                        "files": ["time_head.f32.bin", "time_head.int8.bin", "time_head.json"]
                        + [f"testvectors/time_user_{u}.npz" for u in USERS]}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (HERE / f"export-{key}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()

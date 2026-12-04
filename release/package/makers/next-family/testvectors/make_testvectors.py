"""Provenance only: how the golden test vectors were made. Needs the training repo (torch, pandas); a developer who only uses the package does not run this.

Synthetic users (no dataset data): the vectors are built from users 900001 and 900002, simulated review histories that
the training repo's scripts/synthetic_testvector_users.py (main branch, fixed seed) writes in the on-disk format of
anki-revlogs-10k into a scratch folder; RWKV_TESTVECTOR_DATA points the loader at it. No row of the dataset is shipped
(it is gated and not redistributable: https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k).
To regenerate:

    python scripts/synthetic_testvector_users.py <scratch dir>        # in the training repo, main branch

    python scripts/synthetic_testvector_users.py --show-time-layout <scratch time dir>   # same users, review_time column

    cd <repo worktree that exported the package>      # next family: <workspace>/wt/next-family-export (anki-rwkv
                                                      # 7b7a86c7: the "fork" variant, scripts/sm31_inputs.py, the
                                                      # session inputs rwkv/extra_inputs.py)
    SM179_INPUTS=session SM179_TIME_DATA=<scratch time dir> RWKV_TESTVECTOR_DATA=<scratch dir>         RWKV_DELETED_CARDS=neighbour CUDA_VISIBLE_DEVICES= PYTORCH_JIT=0 RWKV_NO_JIT=1         python -X utf8 <this file> <package dir> <out dir> 900001 900002

Session inputs (next family, SM179_INPUTS=session): 98 input features, the six session columns of rwkv/extra_inputs.py
at indices 24..29, computed from the show time (review_time = revlog id - duration) of the show-time layout of the
same synthetic users (SM179_TIME_DATA, aligned by the parquet row index as in training). Every row also carries the
raw values a runtime needs to rebuild the six columns itself: show_millis (show time, Unix ms), duration_millis and ease
(the rating) of the review the row belongs to (on a query row they are the values of the review about to be answered:
only show_millis is known at that moment, and the session columns only read earlier reviews). The script checks that
the session columns recomputed from these raw values equal the model inputs.

Big packages (architecture "fork", the Anki fork's 2,762,884-parameter model): the PyTorch side is the "fork"
variant of the training code and, for fp32, also the original big-model class (scripts/compress_quant.load_model);
both must agree with the NumPy reference within 1e-5.
SM72: run with RWKV_DELETED_CARDS=neighbour (section 6.9 of INTEGRATION.md): the leak-free transform is applied by get_rwkv_data.
Show-time intervals (section 6.10 of INTEGRATION.md): the rows are the held-out scorer's `--inputs e2s-query` rows
(scripts/sm31_inputs.py), the inputs this model was trained on: every instant query row and every curve query time uses
the interval from the card's previous answer to the moment the card is shown, floor(max(elapsed_seconds - duration /
1000, 0)); update rows keep the answer-to-answer interval.
Per user it builds the full-history sample exactly like the held-out scorer (scripts/compress_common.full_history_batch,
ID-encoding seed 2025 + user), saves every model input per row (92 or 98 features, entity ids, skip flag, query time) and
the outputs of the parallel NumPy reference for fp32 and int8 weights, after checking them against PyTorch (<= 1e-5).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RWKV_NO_JIT", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.getcwd())
package, out_dir, users = Path(sys.argv[1]), Path(sys.argv[2]), [int(u) for u in sys.argv[3:]]
sys.path.insert(0, str(package / "reference"))

import torch  # noqa: E402
import pandas as pd  # noqa: E402
from rwkv import extra_inputs as ei  # noqa: E402
from scripts import compress_common as cc  # noqa: E402
from scripts import compress_quant as cq  # noqa: E402
from scripts.small_model_export import build_torch, load_checkpoint  # noqa: E402
from rwkv import data_processing as dp  # noqa: E402
from rwkv.data_processing import add_segment_features, get_rwkv_data  # noqa: E402
from scripts import sm31_inputs  # noqa: E402
from rwkv.prepare_batch import prepare  # noqa: E402
from small_model_numpy import NumpyModel  # noqa: E402
from weights_io import read_weights  # noqa: E402

torch.set_num_threads(2)
spec = json.loads((package / "architecture.json").read_text())
checkpoint = load_checkpoint(package / "master.pth")
variants = {"fp32": (checkpoint, package / "weights.f32.bin"),
            "int8": (cq.quantize_state_dict(checkpoint, cq.linear_weight_names(checkpoint), 8, None),
                     package / "weights.int8.bin")}
SWEEP = np.array([60.0, 3600.0, 86400.0, 7 * 86400.0, 30 * 86400.0, 365 * 86400.0])
STREAMS = ["card_id", "deck_id", "note_id", "preset_id", "user_id"]
out_dir.mkdir(parents=True, exist_ok=True)


def arrays(batch):
    to = lambda t: t.cpu().numpy()  # noqa: E731
    return {"start": to(batch.start), "sub_gather": [[to(g) for g in s] for s in batch.sub_gather],
            "sub_gather_lens": [list(s) for s in batch.sub_gather_lens],
            "time_shift_selects": [[to(g) for g in s] for s in batch.time_shift_selects],
            "skips": [[to(g) for g in s] for s in batch.skips], "num_data": int(batch.num_data),
            "labels": to(batch.labels)}


data = Path(os.environ["RWKV_TESTVECTOR_DATA"]) if os.environ.get("RWKV_TESTVECTOR_DATA") else cc.data_path()
for user in users:
    frame = sm31_inputs.apply_frame(get_rwkv_data(data, user), "e2s-query")   # curve query times at show time
    with sm31_inputs.query_patch("e2s-query"):                                 # instant query rows at show time
        sample = cc.make_samples(frame, user, len(frame))
        assert len(sample) == 1
        batch = prepare(sample, seed=2025 + user)
        # the same row table create_sample builds: segment features, then the query rows
        rows = dp.add_queries(add_segment_features(frame.copy()).reset_index(drop=True), [])
    T = len(rows)
    a = arrays(batch)
    width = 92 + ei.DIMS
    assert a["start"].shape == (T, width) and a["labels"].shape == (1, T, 7), a["start"].shape
    labels = a["labels"][0]
    out = {
        "user": np.int64(user), "n_rows": np.int64(T),
        "features": a["start"].astype(np.float32),
        "skip": rows["skip"].to_numpy().astype(np.uint8),
        "is_query": rows["is_query"].to_numpy().astype(np.uint8),
        "has_label": labels[:, 4].astype(np.uint8),
        "label_elapsed_seconds": labels[:, 0].astype(np.float32),
        "label_rating": labels[:, 3].astype(np.int8),
        "review_th": rows["review_th"].to_numpy().astype(np.int64),
        "sweep_seconds": SWEEP.astype(np.float32),
    }
    for name in STREAMS:
        out["id_" + name] = rows[name].to_numpy().astype(np.int64)
    # raw columns the 92 features are computed from (zeroed for query rows, as in the model input)
    for name in ("elapsed_seconds", "elapsed_days", "day_offset", "day_offset_first", "rating", "duration", "state"):
        out["raw_" + name] = rows[name].to_numpy().astype(np.float64)
    # parallel-form batch arrays for small_model_numpy.NumpyModel
    out["par_start"] = a["start"]
    out["par_num_streams"] = np.int64(len(a["sub_gather"]))
    for i, splits in enumerate(a["sub_gather"]):
        out[f"par_lens_{i}"] = np.array(a["sub_gather_lens"][i], dtype=np.int64)
        for j in range(len(splits)):
            out[f"par_gather_{i}_{j}"] = splits[j].astype(np.int64)
            out[f"par_select_{i}_{j}"] = a["time_shift_selects"][i][j].astype(np.int64)
            out[f"par_skip_{i}_{j}"] = a["skips"][i][j].astype(np.uint8)
    out["par_labels"] = a["labels"]
    if ei.MODE == "session":
        # raw session values per row (the review the row belongs to), revlog order = the frame's review_th - 1
        show, duration = ei._time_frame(data, user)
        rating = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["rating"])["rating"].to_numpy()
        k = out["review_th"] - 1
        assert k.min() >= 0 and k.max() < len(show)
        out["show_millis"] = show[k].astype(np.int64)
        out["duration_millis"] = duration[k].astype(np.int64)
        out["ease"] = rating[k].astype(np.int64)
        values = ei.session_values(show, duration, rating)
        z = np.stack([(values[n] - ei.SCALE[n][0]) / ei.SCALE[n][1] for n in ei.SESSION], axis=1)[k]
        gap = float(np.abs(z.astype(np.float32) - out["features"][:, 24:24 + ei.DIMS]).max())
        print(f"user {user}: session columns rebuilt from show_millis / duration_millis / ease: max |diff| {gap:.2e}, "
              f"column std {np.round(out['features'][:, 24:30].std(axis=0), 3).tolist()}", flush=True)
        assert gap < 1e-6, gap

    for name, (torch_state, path) in variants.items():
        ref = NumpyModel(read_weights(path), spec)
        res = ref.predict(**arrays(batch))
        models = [("torch", build_torch(spec["architecture"], torch_state))]
        if spec["architecture"] == "fork" and name == "fp32":
            models.append(("torch big-model class", cq.load_model(state=torch_state)))
        for model_name, model in models:
            with torch.inference_mode():
                stats = model.get_loss(batch)
            has = stats.has_label.bool().numpy()
            for key, theirs in (("p_curve", stats.p_curve), ("p_imm", stats.p_imm), ("p_rating", stats.p_imm_all)):
                diff = np.abs(res[key].astype(np.float64) - theirs.float().numpy().astype(np.float64))
                print(f"user {user} {name} {key}: max |numpy - {model_name}| {diff[has].max():.2e} (labelled), "
                      f"{diff.max():.2e} (all)", flush=True)
                assert diff[has].max() < 1e-5, key
        out[f"{name}_p_curve"] = res["p_curve"][0].astype(np.float32)
        out[f"{name}_p_imm"] = res["p_imm"][0].astype(np.float32)
        out[f"{name}_p_rating"] = res["p_rating"][0].astype(np.float32)
        sweep = []
        for t in SWEEP:
            lab = a["labels"].copy()
            lab[..., 0] = t
            sweep.append(ref.predict(**{**arrays(batch), "labels": lab})["p_curve"][0])
        out[f"{name}_p_curve_sweep"] = np.stack(sweep, axis=1).astype(np.float32)
    if os.environ.get("RWKV_TESTVECTOR_DATA"):
        out["source"] = np.array("synthetic user (no dataset data): scripts/synthetic_testvector_users.py")
    path = out_dir / f"user_{user}.npz"
    np.savez_compressed(path, **out)
    print(f"[testvectors] {path}: {T} rows, {path.stat().st_size:,} bytes", flush=True)

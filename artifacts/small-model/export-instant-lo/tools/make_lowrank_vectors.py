"""Low-rank state scorer vectors for a next-family package (SM179 session inputs), the schema and logic of the fork's
`qt/tools/rwkv_lowrank_state_big_vectors.py` (`lowrank-state-big-vectors.json.gz`), for any size:

- Big (architecture "fork"): exactly that tool's path: the training repository's big-model class
  (scripts/compress_quant.load_model) patched by the fork's `rwkv_compact_state_big_vectors.install_state_quant_model`
  (card / note state stored after every answer, the first row of a stream keeps its own shift input), the low-rank
  codec on the fork-model path (state_lowrank.install_fork + set_fork), card / note int8 shift vectors (COMPACT8).
- Small / Tiny (expertium variants): the held-out scorer's CPU path for an SM148 codec label on an expertium model
  (scripts/small_model_heldout.build_expertium, state_vq.install, set_expertium_state_bits(model, 0),
  state_lowrank.configure_expertium_sm148); state_vq's shift hook leaves a stream's first row (own input) unrounded,
  as the fork does.
Float32 weights in both cases (the state format is what is tested). Formats: "fp32" (float32 state) and the size's
shipped one: "t24" = w8+lr2.16.4q8x8 (Tiny), "t24_q6" = w8+lr2.16.4q6x8 (Big, Small).

Per row: features (92 + 6 session inputs), ids, skip, elapsed, label (label_y, has_label, is_query), the outputs
[p_imm, 4 ratings, curve at elapsed, curve at the 6 sweep times] per format, plus the raw session values of the review
the row belongs to (show_millis, duration_millis, ease). SYNTHETIC users only.

usage (cwd = the training worktree, CPU):
  SM179_INPUTS=session SM179_TIME_DATA=<synth time dir> RWKV_DELETED_CARDS=neighbour CUDA_VISIBLE_DEVICES= \\
  PYTORCH_JIT=0 RWKV_NO_JIT=1 python -X utf8 make_lowrank_vectors.py <package dir> <synth dir> <out .json.gz> \\
      <limit> <t24|t24_q6> <fork qt/tools dir> 900001 900002
"""
import dataclasses
import gzip
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RWKV_NO_JIT", "1")
os.environ["PYTORCH_JIT"] = "0"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.getcwd())

package, data, out_path, limit, shipped, fork_tools = (Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]),
                                                       int(sys.argv[4]), sys.argv[5], Path(sys.argv[6]))
users = [int(u) for u in sys.argv[7:]]
assert all(u >= 900_000 for u in users), "synthetic users only"
assert (data / "SYNTHETIC_README.txt").exists(), "synthetic data folder only"
assert os.environ.get("RWKV_DELETED_CARDS") == "neighbour"
SPECS = {"t24": "lr2.16.4q8x8", "t24_q6": "lr2.16.4q6x8"}
FORMATS = [("fp32", None), (shipped, SPECS[shipped])]
spec_json = json.loads((package / "architecture.json").read_text())
arch = spec_json["architecture"]
BIG = arch == "fork"

if BIG:   # must patch rwkv.model.rwkv_model before anything imports it
    sys.path.insert(0, str(fork_tools))
    from rwkv_compact_state_big_vectors import COMPACT8, SWEEP, cq  # noqa: E402
else:
    from scripts import small_model_heldout  # noqa: E402,F401  (installs the scorer's state-quant module first)
    from scripts import compress_quant as cq  # noqa: E402,F401
    from scripts.small_model_wkv import F16_SCALE  # noqa: E402
    COMPACT8 = 8 | F16_SCALE
    SWEEP = [60.0, 3600.0, 86400.0, 7 * 86400.0, 30 * 86400.0, 365 * 86400.0]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from rwkv import data_processing as dp  # noqa: E402
from rwkv import extra_inputs as ei  # noqa: E402
from rwkv.data_processing import add_segment_features, get_rwkv_data  # noqa: E402
from rwkv.prepare_batch import prepare  # noqa: E402
from scripts import compress_common as cc  # noqa: E402
from scripts import sm31_inputs, state_lowrank  # noqa: E402

assert ei.MODE == "session"
WIDTH = 92 + ei.DIMS
torch.set_num_threads(4)
state = {k: v.float() for k, v in torch.load(package / "master.pth", map_location="cpu", weights_only=True).items()}


def codec(spec):
    c = state_lowrank.parse_sm148(spec)
    assert c is not None and c.quant in ("q8", "q6"), spec
    c.rows_bits = c.shift_bits = COMPACT8
    return c


# the scorer's own descriptor of the shipped label, for the record (Small / Tiny path and Big path use COMPACT8 shifts)
from scripts.small_model_heldout import parse_variant  # noqa: E402
_, scorer_codec = parse_variant("w8+" + SPECS[shipped])
print(f"scorer label w8+{SPECS[shipped]}: {scorer_codec.fields()}; this tool: shift/rows bits {COMPACT8}", flush=True)
assert scorer_codec.shift_bits == COMPACT8, (scorer_codec.shift_bits, COMPACT8)

if BIG:
    model = cq.load_model(state=state)
    for module in model.rwkv_modules:
        for block in module.blocks:
            block.time_mixer.use_reference_wkv = True
    state_lowrank.install_fork(model)

    def set_format(spec):
        if spec is None:
            state_lowrank.set_fork(None)
            cq.set_state_streams(model, (0, 0), (0, 0))
        else:
            state_lowrank.set_fork(codec(spec))
            cq.set_state_streams(model, (COMPACT8, COMPACT8), (COMPACT8, COMPACT8))

    def outputs(batch, T):
        with torch.inference_mode():
            stats = model.get_loss(batch)
            p_imm = stats.p_imm.float().numpy().reshape(-1)
            p_rating = stats.p_imm_all.float().numpy().reshape(T, 4)
            elapsed = batch.labels[0, :, 0].float()
            _, out_w, _, _ = model.forward_batch(batch.start, batch.sub_gather, batch.sub_gather_lens,
                                                 batch.time_shift_selects, batch.skips, batch.num_data)
            curves = [model.forgetting_curve(out_w, t.unsqueeze(-1)).float().numpy().reshape(-1)
                      for t in [elapsed] + [torch.full_like(elapsed, s) for s in SWEEP]]
        return p_imm, p_rating, curves
else:
    from scripts import state_vq  # noqa: E402
    from scripts.small_model_heldout import build_expertium, set_expertium_state_bits  # noqa: E402
    model = build_expertium(arch, state).eval()
    layout = state_vq.install(model)

    def set_format(spec):
        set_expertium_state_bits(model, 0)
        if spec is None:
            state_vq.configure(layout, None, 0)
        else:
            state_lowrank.configure_expertium_sm148(layout, codec(spec))

    def outputs(batch, T):
        with torch.inference_mode():
            stats = model.get_loss(batch)
            p_imm = stats.p_imm.float().numpy().reshape(-1)
            p_rating = stats.p_imm_all.float().numpy().reshape(T, 4)
            curves = [stats.p_curve.float().numpy().reshape(-1)]
            for s in SWEEP:
                lab = batch.labels.clone()
                lab[..., 0] = s
                curves.append(model.get_loss(dataclasses.replace(batch, labels=lab)).p_curve.float().numpy()
                              .reshape(-1))
        return p_imm, p_rating, curves


out = []
for user in users:
    frame = sm31_inputs.apply_frame(get_rwkv_data(data, user), "e2s-query")
    with sm31_inputs.query_patch("e2s-query"):
        sample = cc.make_samples(frame, user, len(frame))
        assert len(sample) == 1
        batch = prepare(sample, seed=2025 + user)
        rows = dp.add_queries(add_segment_features(frame.copy()).reset_index(drop=True), [])
    features = batch.start.cpu().numpy()
    labels = batch.labels.cpu().numpy()[0]
    T = len(rows)
    assert features.shape == (T, WIDTH), features.shape
    show, duration = ei._time_frame(data, user)
    rating = pd.read_parquet(data / "revlogs" / f"user_id={user}", columns=["rating"])["rating"].to_numpy()
    k = rows["review_th"].to_numpy() - 1
    values = {}
    for label, spec in FORMATS:
        set_format(spec)
        p_imm, p_rating, curves = outputs(batch, T)
        values[label] = [[float(p_imm[i]), *map(float, p_rating[i]), *(float(c[i]) for c in curves)] for i in range(T)]
    set_format(None)
    count = T if limit == 0 else min(limit, T)
    out_rows = []
    for i in range(count):
        out_rows.append({
            "features": features[i].astype(np.float32).tolist(),
            "ids": [int(rows[s].iloc[i]) for s in ("card_id", "deck_id", "note_id", "preset_id", "user_id")],
            "skip": bool(rows["skip"].iloc[i]),
            "elapsed": float(labels[i, 0]),
            "label": [float(labels[i, 2]), float(labels[i, 4]), float(labels[i, 6])],
            **{label: values[label][i] for label, _ in FORMATS},
            "show_millis": int(show[k[i]]), "duration_millis": int(duration[k[i]]), "ease": int(rating[k[i]]),
        })
    for label, _ in FORMATS[1:]:
        diff = max(abs(a - b) for row in out_rows for a, b in zip(row["fp32"], row[label]))
        full = max(abs(a - b) for ra, rb in zip(values["fp32"], values[label]) for a, b in zip(ra, rb))
        print(f"user {user}: {T} rows, kept {count}; max |{label} - fp32| {diff:.3g} (kept), {full:.3g} (all rows)",
              flush=True)
    out.append({"name": f"synthetic_user_{user}", "sweep": list(SWEEP), "rows": out_rows})
blob = json.dumps(out, separators=(",", ":")).encode()
out_path.write_bytes(gzip.compress(blob, mtime=0))
print(f"wrote {out_path}: {sum(len(u['rows']) for u in out)} rows, {out_path.stat().st_size:,} bytes", flush=True)

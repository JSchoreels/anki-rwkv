"""Grade order in training (SM201): what-if grade probe rows on the e2s-query sample path (scripts/sm31_inputs).

SM33's probe rows (scripts/gpu_r01_samples.add_grade_probes on the columnar path; scripts/sm33_grade_order.py on the
pandas path), ported to the path the next-family trainer (scripts/sm195_train.py) and scorer
(scripts/small_model_heldout.py --inputs e2s-query) share: compress_common.make_samples -> rwkv.data_processing
.create_sample -> add_queries, wrapped by sm31_inputs.query_patch("e2s-query").

For each picked committed review row, four copies (rating g = 1..4: rating, rating_1..4 one-hot, y replaced) are inserted
right before it, as the fork's answer_heads / simulated_answer_input scores them: the review row with the ease replaced,
run from the committed state before the review, nothing committed. Probe rows have skip = True (no state commit, as query
rows), has_label = False (no curve / instant target: they never enter a loss or a metric) and label_elapsed_days = -g
(the marker expertium.model.variant_model.grade_order_penalty and scripts/sm201_measure read; real rows hold elapsed
days >= 0 or pi there). Order inside a review_th: query row, probes 1..4, the real row, so probes g and g + 1 are
adjacent rows and the real row follows probe 4. The prepared batch then needs gpu_r01_samples.fix_leading_shift (probe-led
sub-sequences read their own input in the token shift, as the real row would without probes).

The probes are inserted AFTER the e2s-query rewrite of the query rows (sm31_inputs._query_rows_show_time is wrapped, so
the chain is probes(e2s(add_queries))): the rewrite indexes the update rows by review_th and must not see the copies.

  spec (training) = {"density": D, "seed": S, ...}: a seeded share D of the committed rows of every sample
  spec (measure)  = {"count": N, ...}: N committed rows per user, numpy.random.default_rng(33_000 + user) (SM33's draw)
  None = nothing is patched (bit for bit the code without this module).
"""
import contextlib

import numpy as np

PROBE_GRADES = (1, 2, 3, 4)


def add_probes(df, spec, user):
    """The add_queries frame with probe rows (see the module docstring). Returns df unchanged when nothing is picked."""
    import pandas as pd
    real = np.flatnonzero(~df["skip"].to_numpy().astype(bool))
    if not len(real):
        return df
    if "count" in spec:
        n = int(spec["count"])
        rng = np.random.default_rng(33_000 + int(user))
        pick = np.sort(rng.choice(real, size=n, replace=False)) if n < len(real) else real
    else:
        density = float(spec.get("density", 0.0))
        if density <= 0:
            return df
        rng = np.random.default_rng([int(spec.get("seed", 201)), int(user), int(df["review_th"].min())])
        pick = real[rng.random(len(real)) < density]
    if not len(pick):
        return df
    order = np.where(df["is_query"].to_numpy().astype(np.int64) == 1, 0, 5)
    parts, orders = [df], [order]
    base = df.iloc[pick]
    for g in PROBE_GRADES:
        c = base.copy()
        c["rating"] = np.asarray(g).astype(df["rating"].dtype)
        for i in PROBE_GRADES:
            c[f"rating_{i}"] = np.asarray(int(i == g)).astype(df[f"rating_{i}"].dtype)
        c["y"] = np.asarray(int(g > 1)).astype(df["y"].dtype)
        c["skip"] = True
        c["has_label"] = np.asarray(0).astype(df["has_label"].dtype) if df["has_label"].dtype != bool else False
        c["label_elapsed_days"] = np.asarray(-g).astype(df["label_elapsed_days"].dtype)
        parts.append(c)
        orders.append(np.full(len(c), g, dtype=np.int64))
    merged = pd.concat(parts, ignore_index=True)
    key = np.lexsort((np.concatenate(orders), merged["review_th"].to_numpy()))
    merged = merged.iloc[key].reset_index(drop=True)
    merged["index"] = range(0, len(merged))
    return merged


@contextlib.contextmanager
def probes(spec, user):
    """Inside sm31_inputs.query_patch("e2s-query") or around a call that enters it: probe rows on every sample built.
    spec None / {} = no-op."""
    if not spec:
        yield
        return
    from scripts import sm31_inputs
    original = sm31_inputs._query_rows_show_time
    seen = {"calls": 0}

    def with_probes(section_df):
        seen["calls"] += 1
        return add_probes(original(section_df), spec, user)

    sm31_inputs._query_rows_show_time = with_probes
    try:
        yield seen
    finally:
        sm31_inputs._query_rows_show_time = original
    if seen["calls"] == 0:
        raise RuntimeError("SM201 probes: no e2s-query sample was built (probes need --inputs e2s-query)")


def probe_rows(labels):
    """(rows [n, 4] of probes g = 1..4 in canonical row order, real rows [n]) from a batch's labels [B, T, 7]
    (label_elapsed_days = column 1). Checks the layout: probe g + 1 right after probe g, the real row after probe 4."""
    import torch
    marker = labels[..., 1].reshape(-1)
    if isinstance(marker, torch.Tensor):
        marker = marker.detach().float().cpu().numpy()
    rows = [np.flatnonzero(marker == -g) for g in PROBE_GRADES]
    n = len(rows[0])
    if any(len(r) != n for r in rows):
        raise AssertionError("SM201 probes: unequal probe counts per grade")
    stacked = np.stack(rows, axis=1) if n else np.zeros((0, 4), dtype=np.int64)
    if n and not (np.all(np.diff(stacked, axis=1) == 1)):
        raise AssertionError("SM201 probes: probe rows are not adjacent g = 1..4")
    return stacked, stacked[:, 3] + 1 if n else np.zeros(0, dtype=np.int64)

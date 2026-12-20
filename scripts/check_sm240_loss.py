"""Audit only the pinned loss and binning functions on invented CPU logits."""
import ast
from hashlib import sha256
import math
import os
from pathlib import Path

import numpy as np


SOURCE = "455682c0346dc55389f63a21b5bf8aac2e2d6578bc5a6ad3b382439a54890181"
CUTOFF = 1e-5


def frozen_functions():
    raw = Path(__file__).with_name("sm240_tiny.py").read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("unrecognized packet source")
    nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef)
             and node.name in ("losses", "summarize")]
    if [node.name for node in nodes] != ["losses", "summarize"]:
        raise ValueError("missing frozen arithmetic")
    scope = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), scope)
    return scope["losses"], scope["summarize"]


def reference(row, grade):
    # Work in log space from the exact stored FP32 inputs, without subtracting
    # a rounded failure probability from one.
    def logsum(xs):
        peak = max(xs)
        return peak + math.log(math.fsum(math.exp(x - peak) for x in xs))

    all_grades = logsum(row)
    positive = logsum(row[1:])
    raw = math.exp(positive - all_grades)
    p = max(CUTOFF, min(1 - CUTOFF, raw))
    return (p, all_grades - row[grade - 1], positive - row[max(1, grade - 1)],
            all_grades - (positive if grade > 1 else row[0]))


def binary(p, grade):
    return -math.log(p) if grade > 1 else -math.log1p(-p)


def statistics(grades, b, four, conditional, probabilities):
    result = [len(grades), math.fsum(b), math.fsum(four), 0, 0.] + [0.] * 10
    for grade, cost, p in zip(grades, conditional, probabilities, strict=True):
        if grade > 1:
            result[3] += 1
            result[4] += cost
        result[5 + math.floor(10 * p)] += p - int(grade > 1)
    return result


def check():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    losses, summarize = frozen_functions()
    # The first nine boundaries separate calibration bins. The final two
    # bracket the binary loss clamps. Include asymmetric grade distributions.
    targets = [i / 10 for i in range(1, 10)] + [CUTOFF, 1 - CUTOFF]
    probes = []
    for target in targets:
        for offset in (-5e-6, -1e-8, 0., 1e-8, 5e-6):
            p = target + offset
            probes.append([math.log1p(-p), math.log(p / 2), math.log(p / 3), math.log(p / 6)])
    probes += [[0., 0., 0., 0.], [0., -16., -16., -16.], [0., -15., -15., -15.],
               [4e-8, 0., -55., -55.], [-4e-8, 0., -55., -55.]]
    logits = torch.tensor(probes, dtype=torch.float32).repeat_interleave(4, dim=0)
    grades = np.tile(np.arange(1, 5, dtype=np.int64), len(probes))
    values = [v.numpy() for v in losses(logits, torch.from_numpy(grades))]
    b, four, conditional, p = [v.astype(np.float64) for v in values]
    ref = np.asarray([reference(row, int(g)) for row, g in zip(logits.tolist(), grades)])
    p64, four64, conditional64, raw_cost = ref.T
    b64 = np.array([binary(prob, grade) for prob, grade in zip(p64, grades)])
    for col in (*values, *ref.T, b64):
        if not np.isfinite(col).all():
            raise ValueError("nonfinite cost")
    np.testing.assert_allclose(p, p64, atol=4e-7, rtol=0)
    np.testing.assert_allclose(b, [binary(x, g) for x, g in zip(p, grades)], atol=2e-6, rtol=0)
    np.testing.assert_allclose(four, four64, atol=5e-6, rtol=0)
    np.testing.assert_allclose(conditional, conditional64, atol=5e-6, rtol=0)
    for mask in (np.ones(len(p), bool), grades == 1, grades > 1, grades == 0):
        observed = summarize(grades, values, mask)
        expected = statistics(grades[mask], b[mask], four[mask], conditional[mask], p[mask])
        np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=0)

    # Two distinct recalled predictions below the lower clamp. Compare one
    # component of the follow-up rule at a time, never an overall verdict.
    def change(cost):
        harder, easier = cost.reshape(-1, 4)[-4:-2, 1]  # grade 2
        return float(100 * (easier / harder - 1))

    unclipped, clipped = change(raw_cost), change(b)
    if not (unclipped <= -0.05 and clipped > -0.05):
        raise AssertionError("clamp control")
    # Two opposite outcomes close to 0.5. Compare against a same-bin
    # reference with both probabilities at 0.49 (calibration error 0.01).
    def error(probs):
        below, above = probs.reshape(-1, 4)[-2:]
        a, c = below[0], above[1]  # grade 1 then grade 2
        if math.floor(a * 10) == math.floor(c * 10):
            return float(abs(a + c - 1) / 2)
        return float((a + 1 - c) / 2)

    e32, e64 = error(p), error(p64)
    if torch.cuda.is_initialized():
        raise RuntimeError("device used")
    return dict(synthetic=True, events=len(grades), grades=4, boundaries=9, clamps=2,
                matched_summaries=4, shifted_bins=int(np.count_nonzero(np.floor(p * 10) != np.floor(p64 * 10))),
                max_recall_error=float(np.max(abs(p - p64))),
                max_binary_error=float(np.max(abs(b - b64))),
                unclipped_delta_pct=unclipped, clipped_delta_pct=clipped,
                calibration_fp32=e32, calibration_fp64=e64,
                calibration_gate_differs=(e32 <= .01) != (e64 <= .01))

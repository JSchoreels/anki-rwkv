"""Identify the Tiny lapse arm from CPU state arrays. No model or file loading."""
from itertools import permutations

import numpy as np


WEIGHT = "features2card.0.weight"
BIAS = "features2card.0.bias"
# Absolute columns from the frozen design, independent of the training mask.
SUPPORT = {"A": (), "B": (98, 99, 100), "C": (101,), "D": (102, 103, 104)}


def verify_arm(arm, arrays):
    """Check all supplied arrays for finiteness and the Tiny input layer for identity."""
    if arm not in SUPPORT or not isinstance(arrays, dict) or not {WEIGHT, BIAS} <= arrays.keys():
        raise ValueError("unknown arm or missing projection")
    for value in arrays.values():
        if type(value) is not np.ndarray or not np.isfinite(value).all():
            raise ValueError("expected finite CPU arrays")
    weight, bias = arrays[WEIGHT], arrays[BIAS]
    if (weight.shape != (128, 105) or bias.shape != (128,)
            or weight.dtype != np.float32 or bias.dtype != np.float32):
        raise ValueError("unexpected projection schema")
    counts = np.count_nonzero(weight[:, 98:], axis=0)
    if tuple(98 + np.flatnonzero(counts)) != SUPPORT[arm]:
        raise ValueError("incorrect learned columns")
    return counts.tolist()


def verify_group(states):
    if set(states) != set(SUPPORT):
        raise ValueError("need exactly four arms")
    return {arm: verify_arm(arm, states[arm]) for arm in SUPPORT}


def invented(bits):
    weight = np.zeros((128, 105), np.float32)
    weight[:, :98] = 1  # The preset column does not determine lapse arm identity.
    for index in range(7):
        if bits & (1 << index):
            weight[0, 98 + index] = -0.5
            weight[-1, 98 + index] = 0.5  # A signed sum would miss both.
    return {WEIGHT: weight, BIAS: np.zeros(128, np.float32),
            "other.weight": np.ones((2, 1), np.float32)}


def check():
    expected = {"A": 0, "B": 7, "C": 8, "D": 112}
    accepted = []
    for arm in expected:
        for bits in range(128):
            try:
                verify_arm(arm, invented(bits))
            except ValueError:
                continue
            accepted.append((arm, bits))
    if accepted != list(expected.items()):
        raise AssertionError("support pattern classification")

    states = {name: invented(bits) for name, bits in expected.items()}
    accepted_orders = []
    for order in permutations("ABCD"):
        try:
            verify_group({name: states[src] for name, src in zip("ABCD", order)})
        except ValueError:
            continue
        accepted_orders.append("".join(order))
    if accepted_orders != ["ABCD"]:
        raise AssertionError("arm order")

    bad = []
    for key, value in [(WEIGHT, np.nan), (BIAS, np.inf), ("other.weight", -np.inf)]:
        row = invented(0)
        row[key].flat[0] = value
        bad.append(row)
    for shape in [(105, 128), (128, 98), (127, 105), (128, 106)]:
        bad.append(dict(invented(0), **{WEIGHT: np.zeros(shape, np.float32)}))
    for key in (WEIGHT, BIAS):
        row = invented(0)
        row[key] = row[key].astype(np.float16)
        bad.append(row)
        row = invented(0)
        del row[key]
        bad.append(row)
    leak = invented(0)
    leak[WEIGHT][-1, -1] = np.finfo(np.float32).tiny
    bad.append(leak)
    for row in bad:
        try:
            verify_arm("A", row)
        except ValueError:
            continue
        raise AssertionError("malformed or contaminated state accepted")
    for names in ("ABC", "ABCDE"):
        try:
            verify_group({key: states.get(key, states["A"]) for key in names})
        except ValueError:
            continue
        raise AssertionError("incomplete or extended group accepted")
    return dict(synthetic=True, patterns=512, accepted=dict(accepted),
                permutations=24, accepted_orders=accepted_orders, faults=len(bad) + 2)

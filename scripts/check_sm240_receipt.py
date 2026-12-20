"""Synthetic-only tests for the independent Tiny receipt verifier."""
import copy
from hashlib import sha256
import json

import numpy as np

from sm240_receipt import SOURCE, SPLIT, reduce_slice, verify


TICKET = "000000-sm240"


def encoded(value):
    return json.dumps(value, allow_nan=False).encode()


def hashed(value):
    return sha256(str(value).encode()).hexdigest()


def fixture():
    # Exactly half of the invented pilot histories have three times as many labels.
    # This makes pooled and equal-history estimates observably different.
    rows = []
    empty = [[0.] * 15 for _ in range(4)]
    for i in range(896):
        fit = i < 768
        n = 6 if i % 2 else 2
        row = dict(index=i, phase="train" if fit else "pilot", inputs=hashed(("x", i)),
                   outcomes=hashed(("y", i)), labels=n + 128)
        if fit:
            row["steps"] = {name: [1., 0.125] for name in "ABCD"}
        else:
            loss = n * (0.5 if i % 2 else 1.)
            costs = [loss, loss * 0.875, loss * 0.875, loss + (0.5 if i % 2 else -0.5)]
            stats = [[float(n), b, float(n), n / 2, n / 4, -(n / 8 if arm == 2 else n / 16),
                      *([0.] * 9)] for arm, b in enumerate(costs)]
            row["metrics"] = dict(all=stats, strict_clock=copy.deepcopy(stats),
                                  difficult=empty, leech=empty, sibling=empty)
        rows.append(row)
    baseline = dict(logloss=0.625, mean_history=0.75, grade=1., conditional=0.5,
                    calibration=0.0625, bias=-0.0625)
    arms = {name: baseline.copy() for name in "ABCD"}
    for name in "BC":
        arms[name].update(logloss=0.546875, mean_history=0.65625)
    arms["C"].update(calibration=0.125, bias=-0.125)
    arms["D"].update(mean_history=(1.5 / 2 + 3.5 / 6) / 2)
    clock = dict(events=512, histories=128, recalled=256, arms=copy.deepcopy(arms))
    for name in "BC":
        arms[name].update(delta_pct=-12.5, interval_pct=[-12.5, -12.5],
                          improved_histories=128, follow_up=name == "B")
    # Independent reference using only the number of long histories per draw.
    draws = np.random.default_rng(2026).integers(128, size=(10000, 128))
    long = np.count_nonzero(draws % 2, axis=1)
    changes = 100 * (long - 64) / (256 + long)
    bounds = np.quantile(changes, [1 / 120, 119 / 120]).tolist()
    arms["D"].update(delta_pct=0., interval_pct=bounds, improved_histories=64, follow_up=False)
    zero = dict(events=0, histories=0)
    evidence = dict(source=SOURCE, pilot=SPLIT, device="cuda", seed=2026, arm_order=list("ABCD"),
                    outcomes=sha256("".join(row["outcomes"] for row in rows).encode()).hexdigest(),
                    checkpoints={name: hashed(name) for name in "ABCD"},
                    train_events=12582912, train_labels=768 * 132, training_feature_counts=[1] * 7,
                    training_seconds=[240.] * 4, scoring_seconds=[30.] * 4, total_seconds=1120.,
                    shared_seconds=40., peak_allocated_bytes=1000,
                    training_reviews_per_second=[12582912 / 240] * 4,
                    primary=dict(events=512, histories=128, recalled=256, arms=arms),
                    slices=dict(strict_clock=clock, difficult=zero, leech=zero, sibling=zero))
    return rows, evidence


def check():
    rows, evidence = fixture()
    lines = list(map(encoded, rows))

    def validate(items, **overrides):
        data = b"\r\n".join(items) + b"\r\n"
        values = dict(evidence, paired_sha256=sha256(data).hexdigest())
        values.update(overrides)
        return verify(data, encoded(dict(ticket=TICKET, evidence=values)), TICKET)

    primary = validate(lines)
    if [a["follow_up"] for a in list(primary["arms"].values())[1:]] != [True, False, False]:
        raise AssertionError("incorrect gates")
    failures = []

    def reject(name, items=lines, **overrides):
        try:
            validate(items, **overrides)
        except ValueError:
            failures.append(name)
        else:
            raise AssertionError("accepted " + name)

    reject("missing row", lines[:-1])
    reject("repeated row", lines[:-1] + [lines[-2]])
    reject("swapped rows", [lines[1], lines[0], *lines[2:]])
    reject("duplicate field", [b'{"index":0,' + lines[0][1:], *lines[1:]])
    reject("nonfinite cost", [lines[0].replace(b"0.125", b"1e500"), *lines[1:]])
    reject("unordered outcomes", outcomes=hashed("other"))
    reject("paired hash", paired_sha256=hashed("other"))
    reject("fit labels", train_labels=evidence["train_labels"] + 1)
    reject("runtime", shared_seconds=-1)
    reject("feature coverage", training_feature_counts=[1] * 6 + [0])
    reject("checkpoint collision", checkpoints=dict.fromkeys("ABCD", hashed("same")))
    for name, pos, value in [("count", 0, 1), ("recall", 3, 0), ("negative", 1, -1)]:
        row = copy.deepcopy(rows[-1])
        row["metrics"]["all"][1][pos] = value
        reject(name, lines[:-1] + [encoded(row)])
    reject("duplicate outcome", lines[:-1] + [encoded(dict(rows[-1], outcomes=rows[0]["outcomes"]))])
    for key, value in [("follow_up", False), ("mean_history", 0.546875), ("interval_pct", [-1., 0.])]:
        bad = copy.deepcopy(evidence["primary"])
        bad["arms"]["B"][key] = value
        reject(key, primary=bad)

    for column, factor in [(2, 1.01), (4, 1.02), (1, 0.9999)]:
        stats = copy.deepcopy([row["metrics"]["all"] for row in rows[768:]])
        for group in stats:
            group[1][column] = group[0][column] * factor
        if reduce_slice(stats, True)["arms"]["B"]["follow_up"]:
            raise AssertionError("missed loss guard")
    return dict(records=len(rows), pilot=128, events=primary["events"], faults=failures,
                loss_guards=3, synthetic=True)

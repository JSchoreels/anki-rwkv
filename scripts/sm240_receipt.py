"""Independently verify Tiny lapse sufficient statistics. No model or dataset access."""
from hashlib import sha256
import json
import math
import re

import numpy as np


ARMS = "ABCD"
SLICES = ("all", "strict_clock", "difficult", "leech", "sibling")
FIT, PILOT, PREFIX, WARMUP = 768, 128, 16384, 1000
SPLIT = "0e41a6ae9d136d7884758477b166aa94734f473d8aeace2aa308ae4075e6bb29"
SOURCE = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate JSON field")
    return result


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def compare(actual, expected, path):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), path)
        for key in expected:
            compare(actual[key], expected[key], path + "." + key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), path)
        for x, y in zip(actual, expected):
            compare(x, y, path)
    elif isinstance(expected, float):
        require(numeric(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-11), path)
    else:
        require(type(actual) is type(expected) and actual == expected, path)


def verify_metrics(metrics, labels):
    require(set(metrics) == set(SLICES), "missing slice")
    for key in SLICES:
        group = metrics[key]
        require(isinstance(group, list) and len(group) == 4, "arm count")
        for stats in group:
            require(isinstance(stats, list) and len(stats) == 15 and all(map(numeric, stats)), "statistics")
            n, binary, grade, recalled, conditional, *bins = stats
            require(n == int(n) == group[0][0] and recalled == int(recalled) == group[0][3]
                    and 0 <= recalled <= n, "paired counts")
            require(min(binary, grade, conditional) >= 0 and sum(map(abs, bins)) <= n
                    and (n or not any(stats)) and (recalled or not conditional), "invalid costs")
            require(-recalled <= sum(bins) <= n - recalled, "invalid calibration")
        n, _, _, recalled = group[0][:4]
        if key == "all":
            require(0 < n <= PREFIX - WARMUP and 0 <= labels - n <= WARMUP
                    and group[0][1] > 0, "primary exposure")
        else:
            total, _, _, success = metrics["all"][0][:4]
            require(recalled <= success and n - recalled <= total - success, "slice exposure")


def reduce_slice(histories, primary):
    """Pool events for the main estimate and resample whole matched histories."""
    by_arm = list(zip(*histories))
    events = int(sum(row[0] for row in by_arm[0]))
    present = sum(row[0] > 0 for row in by_arm[0])
    if not events:
        return dict(events=0, histories=0)
    recalled = int(sum(row[3] for row in by_arm[0]))
    arms = {}
    for name, rows in zip(ARMS, by_arm):
        _, cost, grade, _, conditional, *residuals = map(sum, zip(*rows))
        arms[name] = dict(logloss=cost / events,
                          mean_history=sum(r[1] / r[0] for r in rows if r[0]) / present,
                          grade=grade / events, conditional=conditional / recalled if recalled else None,
                          calibration=sum(map(abs, residuals)) / events, bias=sum(residuals) / events)
    if primary:
        require(recalled > 0 and present == PILOT, "incomplete primary")
        reference = arms["A"]
        # Keep the frozen random stream. Sum loss by arm in small blocks.
        rng = np.random.default_rng(2026)
        indices = rng.integers(0, PILOT, (10000, PILOT))
        draws = []
        for rows in by_arm:
            costs = np.array([r[1] for r in rows], dtype=np.float64)
            totals = np.zeros(len(indices))
            for col in indices.T:
                totals += costs[col]
            draws.append(totals)
        for i, name in enumerate("BCD", 1):
            candidate = arms[name]
            changes = 100 * (draws[i] / draws[0] - 1)
            lower, upper = np.percentile(changes, [5 / 6, 100 - 5 / 6]).tolist()
            delta = 100 * (candidate["logloss"] / reference["logloss"] - 1)
            advance = (delta <= -0.05 and upper < 0
                       and candidate["calibration"] <= reference["calibration"]
                       and candidate["grade"] < reference["grade"] * 1.005
                       and candidate["conditional"] < reference["conditional"] * 1.01)
            wins = sum(r[1] < a[1] for r, a in zip(by_arm[i], by_arm[0]))
            candidate.update(delta_pct=delta, interval_pct=[lower, upper],
                             improved_histories=wins, follow_up=advance)
    return dict(events=events, histories=present, recalled=recalled, arms=arms)


def verify(paired_bytes, completion_bytes, ticket):
    """Use only with independently verified bytes and the terminal queue ticket."""
    record = json.loads(completion_bytes, object_pairs_hook=unique)
    require(record["ticket"] == ticket and re.fullmatch(r"[0-9]{6}-sm240", ticket), "ticket")
    evidence = record["evidence"]
    require(evidence["source"] == SOURCE and evidence["pilot"] == SPLIT
            and evidence["device"] == "cuda" and evidence["seed"] == 2026
            and evidence["arm_order"] == list(ARMS), "protocol")
    require(sha256(paired_bytes).hexdigest() == evidence["paired_sha256"], "paired file hash")
    lines = paired_bytes.splitlines()
    require(len(lines) == FIT + PILOT, "row count")
    seen = set()
    outcomes = sha256()
    slices = {key: [] for key in SLICES}
    labels = 0
    for index, line in enumerate(lines):
        row = json.loads(line, object_pairs_hook=unique)
        train = index < FIT
        require(set(row) == {"index", "inputs", "outcomes", "labels", "phase",
                             "steps" if train else "metrics"}, "fields")
        require(type(row["index"]) is int and row["index"] == index
                and row["phase"] == ("train" if train else "pilot"), "order")
        require(digest(row["inputs"]) and digest(row["outcomes"])
                and row["outcomes"] not in seen, "history digest")
        seen.add(row["outcomes"])
        outcomes.update(row["outcomes"].encode("ascii"))
        require(type(row["labels"]) is int and 0 < row["labels"] <= PREFIX, "label count")
        if train:
            labels += row["labels"]
            require(set(row["steps"]) == set(ARMS), "missing training arm")
            for step in row["steps"].values():
                require(isinstance(step, list) and len(step) == 2
                        and all(numeric(x) and x >= 0 for x in step), "training loss or norm")
        else:
            verify_metrics(row["metrics"], row["labels"])
            for key in SLICES:
                slices[key].append(row["metrics"][key])
    require(outcomes.hexdigest() == evidence["outcomes"], "ordered outcomes")
    require(labels == evidence["train_labels"] and evidence["train_events"] == FIT * PREFIX, "fit totals")
    counts = evidence["training_feature_counts"]
    require(len(counts) == 7 and all(type(n) is int and 0 < n <= labels for n in counts), "features")
    hashes = evidence["checkpoints"]
    require(set(hashes) == set(ARMS) and all(map(digest, hashes.values()))
            and len(set(hashes.values())) == 4, "checkpoint hashes")
    train, score, rates = (evidence[k] for k in ("training_seconds", "scoring_seconds",
                                               "training_reviews_per_second"))
    for vector in (train, score, rates):
        require(len(vector) == 4 and all(numeric(v) and v > 0 for v in vector), "costs")
    compare(rates, [FIT * PREFIX / seconds for seconds in train], "throughput")
    shared, total = evidence["shared_seconds"], evidence["total_seconds"]
    peak = evidence["peak_allocated_bytes"]
    require(numeric(shared) and shared >= 0 and numeric(total) and 0 < total <= 7200
            and math.isclose(shared + sum(train) + sum(score), total, abs_tol=1e-8)
            and type(peak) is int and peak > 0, "budget or memory")
    primary = reduce_slice(slices.pop("all"), True)
    compare(evidence["primary"], primary, "primary")
    compare(evidence["slices"], {k: reduce_slice(v, False) for k, v in slices.items()}, "slices")
    return primary

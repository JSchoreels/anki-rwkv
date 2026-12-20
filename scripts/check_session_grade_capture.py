"""Capture the historical hard-label reductions on invented packed CPU rows."""
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
import subprocess
import textwrap
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
ROOT = Path(__file__).resolve().parents[1]
COUNT = "instant_labels"
GRADE = "instant_rating_cross_entropy"
BINARY = "instant_log_loss"


def expressions(path, ranges):
    data = subprocess.check_output(["git", "show", REV + ":" + path], cwd=ROOT)
    lines = data.decode().splitlines(keepends=True)
    source = "".join(textwrap.dedent("".join(lines[i-1:j])) for i, j in ranges)
    return compile(source, path, "exec"), hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Record:
    key: tuple
    position: int
    benchmark: bool
    rating: int
    logits: tuple
    again: float
    raw: float
    clipped: float
    grade: float
    binary: float


def pack(user, size, arm):
    # Alternate odd and even positions by row, reserving a non-query and padding.
    order = [*range(1, size, 2), *range(0, size, 2), -1, -2, -3]
    labels, logits = [], []
    for i in order:
        rating = 1 + (i % 4) if i >= 0 else 0
        labels.append([0, 0, int(rating > 1), rating, int(i >= -1),
                       int(i >= 0 and i % 3 == 0), int(i != -1)])
        first = {0: -90., 1: 90.}.get(i, (i - user) / 8)
        logits.append([first, arm / 4, -1., -2.])
    return order, torch.tensor(labels).float().view(2, -1, 7), torch.tensor(logits).float().view(2, -1, 4)


def capture(model, metrics, user, size, arm):
    order, labels, logits = pack(user, size, arm)
    env = dict(torch=torch, F=F, batch_labels=labels, out_p_logits=logits,
               B=2, T=len(order)//2, NUM_LABELS=4)
    exec(model, env)
    stats = SimpleNamespace(imm_n=env["imm_n"], imm_avg=env["immediate_avg"],
                            p_imm=env["out_p_binary"], is_query=env["is_query"],
                            has_label=env["has_label"])
    totals = {COUNT: 0, GRADE: 0., BINARY: 0.}
    env.update(stats=stats, batch=SimpleNamespace(labels=labels), totals=totals)
    exec(metrics, env)
    assert torch.equal(env["immediate_mask"].bool(), env["mask"])
    assert torch.equal(env["p_binary_loss"], env["losses"])
    rows = []
    for pos, index in enumerate(order):
        at = divmod(pos, env["T"])
        if not env["mask"][at]:
            continue
        again = float(env["out_p_again"][at])
        rows.append(Record((user, arm, index), pos, bool(env["label_is_equalize"][at]),
                           int(env["label_rating"][at]) + 1, tuple(logits[at].tolist()), again,
                           float(np.float32(1. - again)), float(stats.p_imm[at]),
                           float(env["p_loss"][at]), float(env["losses"][at])))
    return rows, totals


def validate(user, size, arm, rows, totals):
    order, _, logits = pack(user, size, arm)
    positions = [pos for pos, i in enumerate(order) if i >= 0]
    assert len(rows) == totals[COUNT] == size
    for pos, row in zip(positions, rows, strict=True):
        i = order[pos]
        assert row.position == pos and row.key == (user, arm, i)
        assert row.rating == i % 4 + 1 and row.benchmark == (i % 3 == 0)
        assert row.logits == tuple(logits.view(-1, 4)[pos].tolist())
        peak = max(row.logits)
        weights = [math.exp(v - peak) for v in row.logits]
        total = math.fsum(weights)
        expected = weights[0] / total
        assert math.isclose(row.again, expected, rel_tol=1e-6, abs_tol=2e-45)
        if i == 0:
            assert 0 < row.again < np.finfo(np.float32).tiny and row.raw == 1.
        if i == 1:
            assert row.raw == 0.
        assert row.raw == float(np.float32(1. - row.again))
        assert row.clipped == float(np.float32(min(1.-1e-5, max(1e-5, row.raw))))
        grade = math.log(total) + peak - row.logits[row.rating-1]
        binary = -math.log(row.clipped) if row.rating > 1 else -math.log1p(-row.clipped)
        assert math.isclose(row.grade, grade, rel_tol=2e-6, abs_tol=2e-7)
        assert math.isclose(row.binary, binary, rel_tol=2e-6, abs_tol=2e-7)
    for k, field in [(GRADE, "grade"), (BINARY, "binary")]:
        avg = math.fsum(getattr(r, field) for r in rows) / size
        assert math.isclose(totals[k], avg, rel_tol=2e-6, abs_tol=2e-7)


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    if not torch.set_flush_denormal(False):
        raise RuntimeError('CPU subnormal support required')
    model, m = expressions("expertium/model/variant_model.py", [
        (516, 531), (548, 550), (560, 560), (581, 588), (594, 594), (646, 646)])
    metrics, e = expressions("scripts/heldout_fast_metrics.py", [
        (83, 84), (86, 86), (89, 90), (95, 96)])
    rejected = outside = 0
    by_arm = [[], []]
    for user, size in [(3, 5), (7, 9)]:
        keys = []
        for arm in (0, 1):
            rows, totals = capture(model, metrics, user, size, arm)
            validate(user, size, arm, rows, totals)
            by_arm[arm].append((rows, totals))
            keys.append([(r.key[2], r.rating, r.benchmark) for r in rows])
            outside += sum(not r.benchmark for r in rows)
            a, b, *tail = rows
            bad = [([replace(a, **kwargs), b, *tail], totals) for kwargs in (
                dict(again=.5), dict(clipped=1.), dict(raw=.5), dict(grade=b.grade),
                dict(binary=.75), dict(logits=b.logits), dict(rating=3),
                dict(benchmark=True), dict(key=b.key))]
            bad += [(rows[1:], totals), ([b, a, *tail], totals)]
            bad += [(rows, {**totals, k: totals[k]+.01}) for k in (GRADE, BINARY)]
            for trial, summary in bad:
                try:
                    validate(user, size, arm, trial, summary)
                except AssertionError:
                    rejected += 1
                else:
                    raise RuntimeError("Missed altered record or reduction")
        assert keys[0] == keys[1]
    for key, field in [(GRADE, "grade"), (BINARY, "binary")]:
        effects = [pair[1][1][key]-pair[0][1][key] for pair in zip(*by_arm)]
        assert all(delta != 0 for delta in effects)
        pooled = sum(n*d for n, d in zip((5, 9), effects)) / 14
        direct = math.fsum(getattr(r, field) * (1 if arm else -1)
                           for arm, histories in enumerate(by_arm)
                           for rows, _ in histories for r in rows) / 14
        assert math.isclose(pooled, direct, abs_tol=5e-6)
        assert not math.isclose(pooled, sum(effects)/2, abs_tol=1e-6)
    return dict(records=28, outside=outside, rejected=rejected, model=m, metrics=e, verdict=None)

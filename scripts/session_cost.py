"""Preserve original query costs and history arithmetic. No model or dataset dependency."""
import hashlib
import json
import math
import struct
from dataclasses import astuple

GRADE = "instant_rating_cross_entropy"
BINARY = "instant_log_loss"
COUNT = "instant_labels"


def number(value, single=False):
    if type(value) is not float or not math.isfinite(value) or value < 0:
        raise ValueError("invalid cost")
    if single and struct.unpack("<f", struct.pack("<f", value))[0] != value:
        raise ValueError("expected FP32")
    return value.hex()


def packet(events, pairs, means):
    """One history, all original events, a pair per selected query, original metrics."""
    if not events or any(e.history != events[0].history or e.review != i
                         for i, e in enumerate(events, 1)):
        raise ValueError("history order")
    n = sum(e.instant for e in events)
    if not n or type(means[COUNT]) is not int or n != means[COUNT]:
        raise ValueError("history count")
    rows = []
    for event, pair in zip(events, pairs, strict=True):
        if event.instant:
            if pair is None or len(pair) != 2:
                raise ValueError("missing costs")
            pair = [number(x, True) for x in pair]
        elif pair is not None:
            raise ValueError("masked contribution")
        rows.append([*astuple(event), pair])
    return json.dumps([rows, n, number(means[GRADE]), number(means[BINARY])],
                      separators=(",", ":"), allow_nan=False).encode("ascii")


def restore(payload, digest, manifest, original):
    """Require independent trusted bytes digest, ordered manifest and original totals."""
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("cost receipt")
    rows, n, grade, binary = json.loads(payload)
    pairs = [None if row[-1] is None else tuple(map(float.fromhex, row[-1])) for row in rows]
    if payload != packet(manifest, pairs, original):
        raise ValueError("manifest or reduction changed")
    return pairs, {COUNT: n, GRADE: float.fromhex(grade), BINARY: float.fromhex(binary)}


def test(histories):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from types import SimpleNamespace
    from check_session_loss import extract, sources
    from session_export import Event

    src = sources()
    model = extract(src["model"], (516, 529), (531, 531), (548, 550), (560, 560),
                    (581, 585), (594, 594), (646, 646))
    metrics = extract(src["metrics"], (83, 84), (86, 86), (89, 90), (95, 96))
    report = extract(src["report"], (133, 138))
    raw, restored, digests = {}, {}, []
    faults = passes = selected = 0
    rounding = []
    for user, length in enumerate(histories):
        events = []
        labels, scores = [], []
        for i in range(length):
            grade = i % 4 + 1
            query, has = i % 5 != 3, i % 7 != 2
            events.append(Event(user, i+1, grade, query and has, i % 2 == 0))
            labels.append([0, 0, int(grade > 1), grade, has, 0, query])
            scores.append([(-90., 90.)[i] if i < 2 else i / 13., -.8, user + .7, i % 3])
        batch = torch.tensor([labels], dtype=torch.float32)
        env = dict(torch=torch, F=F, batch_labels=batch, B=1, T=length, NUM_LABELS=4,
                   out_p_logits=torch.tensor([scores], dtype=torch.float32))
        exec(model, env)
        raw[user] = totals = {COUNT: 0, GRADE: 0., BINARY: 0.}
        env.update(batch=SimpleNamespace(labels=batch), totals=totals, stats=SimpleNamespace(
            imm_n=env["imm_n"], imm_avg=env["immediate_avg"], p_imm=env["out_p_binary"],
            is_query=env["is_query"], has_label=env["has_label"]))
        exec(metrics, env)
        assert env["mask"].tolist() == [[e.instant for e in events]]
        assert env["out_p_binary"][0, :2].tolist() == torch.tensor([1-1e-5, 1e-5]).tolist()
        pairs = [(env["p_loss"][0, i].item(), env["losses"][0, i].item()) if e.instant else None
                 for i, e in enumerate(events)]
        payload = packet(events, pairs, totals)
        digest = hashlib.sha256(payload).hexdigest()
        digests.append(digest)
        recovered, restored[user] = restore(payload, digest, events, totals)
        assert pairs == recovered and totals == restored[user]
        selected += totals[COUNT]
        passes += sum(e.instant and e.grade > 1 for e in events)
        rounding.append([math.fsum(p[j] for p in recovered if p) - totals[k] * totals[COUNT]
                         for j, k in enumerate((GRADE, BINARY))])
        for fault in ("grade", "mask", "drop", "cost", "zero", "binary", "count", "order", "ce"):
            bad = json.loads(payload)
            rows = bad[0]
            if fault == "grade":
                rows[1][2] = 4
            elif fault == "mask":
                rows[1][3], rows[2][3] = False, True
            elif fault == "drop":
                rows.pop()
            elif fault == "cost":
                rows[0][-1][1] = 0.0.hex()
            elif fault == "zero":
                rows[0][-1] = None
            elif fault == "binary":
                bad[3] = 0.0.hex()
            elif fault == "count":
                bad[1] += 1
            elif fault == "order":
                rows.reverse()
            else:
                bad[2] = 0.0.hex()
            damaged = json.dumps(bad, separators=(",", ":")).encode()
            trusted = digest if fault == "cost" else hashlib.sha256(damaged).hexdigest()
            try:
                restore(damaged, trusted, events, totals)
            except ValueError:
                faults += 1
            else:
                raise AssertionError(fault)

    def pool(records):
        out = {}
        exec(report, dict(np=np, users=list(records), a_rows=records, c_rows=records,
                          out=out, boot=lambda a, _: math.fsum(a)))
        return out

    assert pool(raw) == pool(restored) and any(x for pair in rounding for x in pair)
    return dict(histories=histories, digests=digests, selected=selected, passes=passes,
                naive_minus_original=rounding, pooled=pool(restored), faults=faults)

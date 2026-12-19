"""Cross-check invented grade packets and recall rows against a common FP32 source."""
from dataclasses import astuple
from hashlib import sha256
from types import SimpleNamespace

from check_session_evidence import digest, reject, require
from check_session_loss import extract, sources
from session_cost import BINARY, COUNT, GRADE, packet, restore
from session_export import Event
from session_recall import recall_rows


def validate(events, logits, source_pin, observations, payload, receipt, totals):
    """One invented history, one batch. Only the original source pin is independent of both streams."""
    import torch
    import torch.nn.functional as F

    require(logits.dtype == torch.float32 and logits.shape == (len(events), 4))
    require(digest([[astuple(e) for e in events], logits.tolist()]) == source_pin)
    pairs, saved = restore(payload, receipt, events, totals)
    keys = [(e.history, e.review, "live", e.grade) for e in events if e.instant]
    checked = list(recall_rows(keys, observations, "live"))
    selected = torch.tensor([e.instant for e in events], dtype=torch.bool)
    grades = torch.tensor([e.grade-1 for e in events])
    again = logits.softmax(-1)[:, 0]
    clipped = (1-again).clamp(1e-5, 1-1e-5)
    binary = F.binary_cross_entropy(clipped, (grades > 0).float(), reduction="none")
    grade = F.cross_entropy(logits, grades, reduction="none")
    require([r[4:] for r in checked] == list(zip(again[selected].tolist(),
            (1-again)[selected].tolist(), clipped[selected].tolist(), strict=True)))
    require(pairs == [(grade[i].item(), binary[i].item()) if e.instant else None
                      for i, e in enumerate(events)])
    n = len(keys)
    require(saved == {COUNT: n, GRADE: ((grade*selected).sum() / n).item()*n/n,
                      BINARY: binary[selected].sum().item()/n})
    return saved


def check():
    import math
    import numpy as np
    import torch
    import torch.nn.functional as F

    src = sources()
    model = extract(src["model"], (516, 529), (531, 531), (548, 550), (560, 560),
                    (581, 585), (594, 594), (646, 646))
    metrics = extract(src["metrics"], (83, 84), (86, 86), (89, 90), (95, 96))
    original, totals = {}, {}
    faults = outside = passes = 0
    for uid, size in [(9, 7), (3, 13)]:
        events = [Event(uid, i+1, 1+i%4, i%5 != 3, i%3 == 0) for i in range(size)]
        labels = [[0, 0, int(e.grade > 1), e.grade, 1, 0, e.instant] for e in events]
        batch = torch.tensor([labels], dtype=torch.float32)
        logits = torch.tensor([[(-90., 90.)[i] if i < 2 else i/8, -.5, uid/8, i%3]
                               for i in range(size)], dtype=torch.float32)
        pin = digest([[astuple(e) for e in events], logits.tolist()])
        env = dict(torch=torch, F=F, batch_labels=batch, B=1, T=size, NUM_LABELS=4,
                   out_p_logits=logits[None])
        exec(model, env)
        means = {COUNT: 0, GRADE: 0., BINARY: 0.}
        env.update(batch=SimpleNamespace(labels=batch), totals=means, stats=SimpleNamespace(
            imm_n=env["imm_n"], imm_avg=env["immediate_avg"], p_imm=env["out_p_binary"],
            is_query=env["is_query"], has_label=env["has_label"]))
        exec(metrics, env)
        rows = [(uid, e.review, "live", e.grade, env["out_p_again"][0, i].item(),
                 env["out_p_binary"][0, i].item()) for i, e in enumerate(events) if e.instant]
        pairs = [(env["p_loss"][0, i].item(), env["losses"][0, i].item()) if e.instant else None
                 for i, e in enumerate(events)]
        outside += sum(e.instant and not e.benchmark for e in events)
        passes += sum(e.instant and e.grade > 1 for e in events)

        def evaluate(probs, costs, sums, source=logits):
            encoded = packet(events, costs, sums)
            return validate(events, source, pin, probs, encoded, sha256(encoded).hexdigest(), sums)

        original[uid] = means.copy()
        totals[uid] = evaluate(rows, pairs, means)
        # Change even independently re-pinned evidence, including a non-benchmark event.
        require(not events[1].benchmark and rows[1][4] == 1. and rows[0][4] == 0.)
        reject(evaluate, [rows[0], (*rows[1][:4], .5, .5), *rows[2:]], pairs, means)
        reject(evaluate, [(*rows[0][:-1], 1.), *rows[1:]], pairs, means)
        reject(evaluate, [rows[0], *rows[2:]], pairs, means)
        reject(evaluate, rows, [pairs[1], pairs[0], *pairs[2:]], means)
        reject(evaluate, rows, [pairs[0], (pairs[1][0], .75), *pairs[2:]], means)
        reject(evaluate, rows, [(0., pairs[0][1]), *pairs[1:]], means)
        reject(evaluate, rows, pairs, {**means, BINARY: means[BINARY]+.01})
        reject(evaluate, rows, pairs, {**means, GRADE: means[GRADE]+.01})
        reject(evaluate, rows, pairs, means, logits.flip(0))
        faults += 9
    report = extract(src["report"], (133, 138))

    def pool(records):
        out = {}
        exec(report, dict(np=np, users=list(records), a_rows=records, c_rows=records,
                          out=out, boot=lambda a, _: math.fsum(a)))
        return out

    pooled = pool(totals)
    require(pooled == pool(original))
    return dict(labels=sum(t[COUNT] for t in totals.values()), outside=outside,
                passes=passes, faults=faults, pooled=pooled)

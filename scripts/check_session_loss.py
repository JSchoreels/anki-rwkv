"""Compare scalar evidence to isolated historical expressions on invented logits."""

import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import textwrap
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCORER = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
REPORT = "164ceed28849de5b962b81250e2d2fec668c91c0"
WRITER = "31b855cff6ed1695571da5077fbd1a3b6ff5fb05"


def sources():
    def read(rev, path):
        return subprocess.check_output(["git", "show", rev + ":" + path], cwd=ROOT).decode()

    writer = read(WRITER, "scripts/session_export.py")
    if writer != (ROOT / "scripts/session_export.py").read_text(encoding="utf-8"):
        raise ValueError("writer source changed")
    return dict(model=read(SCORER, "expertium/model/variant_model.py"),
                metrics=read(SCORER, "scripts/heldout_fast_metrics.py"),
                report=read(REPORT, "artifacts/small-model/sm226/sm226_report.py"),
                writer=writer)


def pins():
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources().items()}


def extract(source, *ranges):
    """Execute only the specified expression blocks of the immutable revisions."""
    lines = source.splitlines(keepends=True)
    return compile("".join(textwrap.dedent("".join(lines[i-1:j])) for i, j in ranges),
                   "<pinned reductions>", "exec")


def compare(histories):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from session_export import Event, write_events

    src = sources()
    model = extract(src["model"], (516, 529), (531, 531), (548, 550), (560, 560),
                    (581, 585), (594, 594), (646, 646))
    metrics = extract(src["metrics"], (83, 84), (86, 86), (89, 90), (95, 96))
    report = extract(src["report"], (133, 138))
    manifest, chunks, costs, edge = [], [], [], []
    historical = {}
    for user, rows in enumerate(histories):
        logits = torch.tensor([[r[4] for r in rows]], dtype=torch.float32)
        labels = torch.tensor([[[0, 0, int(g > 1), g, has, 0, query]
                                for g, query, has, *_ in rows]], dtype=torch.float32)
        env = dict(torch=torch, F=F, batch_labels=labels, out_p_logits=logits,
                   B=1, T=len(rows), NUM_LABELS=4)
        exec(model, env)
        totals = dict(instant_labels=0, instant_rating_cross_entropy=0., instant_log_loss=0.)
        env.update(batch=SimpleNamespace(labels=labels), totals=totals, stats=SimpleNamespace(
            imm_n=env["imm_n"], imm_avg=env["immediate_avg"], p_imm=env["out_p_binary"],
            is_query=env["is_query"], has_label=env["has_label"]))
        exec(metrics, env)
        chunk = []
        for i, (grade, query, has, benchmark, _, clamp_case) in enumerate(rows):
            event = Event(user, i+1, grade, query and has, benchmark)
            if bool(env["mask"][0, i]) != event.instant or bool(env["immediate_mask"][0, i]) != event.instant:
                raise ValueError("mask")
            manifest.append(event)
            chunk.append((event, logits[0, i].tolist() if event.instant else None))
            if event.instant:
                costs.append((env["p_loss"][0, i].item(), env["losses"][0, i].item()))
                edge.append(clamp_case)
        if totals["instant_labels"] != sum(e.instant for e, _ in chunk):
            raise ValueError("history denominator")
        historical[user] = totals
        chunks.append(chunk)

    # Apply the historical pooling arithmetic to one arm without bootstrap draws.
    out = {}
    exec(report, dict(np=np, users=list(historical), a_rows=historical, c_rows=historical,
                      out=out, boot=lambda a, _: math.fsum(a)))
    count = len(costs)
    buf = io.BytesIO()
    passes = sum(x.instant and x.grade > 1 for x in manifest)
    matched = sum(x.instant and x.benchmark for x in manifest)
    digest = write_events(manifest, chunks, buf, labels=count, passes=passes, intersection=matched)
    evidence = list(map(json.loads, buf.getvalue().splitlines()))
    for e, row in zip(manifest, evidence, strict=True):
        if vars(e) != {key: row[key] for key in vars(e)}:
            raise ValueError("ordered evidence")
    selected = [r for r in evidence if r["instant"]]
    maxima = {"ordinary": 0., "edge": 0.}
    first = None
    for row, (ce, binary), clipped in zip(selected, costs, edge, strict=True):
        for key, delta in (("ce4", ce-row["ce4"]), ("binary", binary-row["binary"]),
                           ("conditional", (ce-binary)-(row["ce4"]-row["binary"]))):
            if first is None and delta:
                first = [row["history"], row["review"], key, delta]
            if not math.isfinite(delta) or abs(delta) > (.002 if clipped else .000002):
                raise ValueError((row["history"], row["review"], key, delta))
            kind = "edge" if clipped else "ordinary"
            maxima[kind] = max(maxima[kind], abs(delta))
    scalar_ce = math.fsum(r["ce4"] for r in selected)
    scalar_binary = math.fsum(r["binary"] for r in selected)
    pooled = dict(ce4=out["rating_ce4"]-scalar_ce,
                  binary=math.fsum(r["instant_log_loss"]*r["instant_labels"]
                                   for r in historical.values())-scalar_binary,
                  conditional=out["grade_given_pass"]-(scalar_ce-scalar_binary))
    bound = sum(.002 if e else .000002 for e in edge)
    if not all(math.isfinite(x) and abs(x) <= bound for x in pooled.values()):
        raise ValueError(("pooled", pooled))
    return dict(labels=count, passes=passes, matched=matched, digest=digest, first=first,
                maxima=maxima, pooled_historical_minus_scalar=pooled, edge_rows=sum(edge))


def cases():
    # Grade, query, label, benchmark, logits and predeclared saturation flag.
    a = (0., .2, -.8, .7)
    b = (1., -.1, .4, .9)
    return [[(1, True, True, False, a, False), (2, False, True, True, b, False),
             (4, True, True, True, b, False), (3, True, False, True, a, False)],
            [(2, True, True, True, a, False), (3, True, True, False, b, False),
             (1, True, True, True, (-40., 0., 0., 0.), True),
             (4, True, True, True, (40., 0., 0., 0.), True),
             (1, True, True, False, (40., 0., 0., 0.), True)]]

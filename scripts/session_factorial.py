"""Collect paired Small live losses from synthetic history packets only."""
from dataclasses import astuple
from math import log, log1p
from random import Random
from statistics import fmean

from check_session_contrasts import contrasts, limits
from check_session_evidence import digest, require
from session_export import Event
from session_recall import recall_rows

ROLES = ("none", "history", "gap", "both")


def source_key(events):
    return digest([astuple(event) for event in events])


def mean_loss(events, packet, role, pin):
    name, mask_key, rows = packet
    require(name == role and mask_key == source_key(events) and digest(packet) == pin)
    labels = [e for e in events if e.instant]
    keys = ((e.history, e.review, "live", e.grade) for e in labels)
    evidence = recall_rows(keys, rows, "live")
    losses = []
    for event, row in zip(labels, evidence, strict=True):
        if event.benchmark:
            p = row[-1]
            losses.append(-log1p(-p) if event.grade == 1 else -log(p))
    require(losses)
    return fmean(losses)


def collect(manifest, sources, cells, draws, seed, coverages):
    """One trusted roster, ordered source pins and four ordered packet streams.

    A manifest entry contains (history, source digest, role -> packet digest).
    Keep only per-history means across iterations. Never drop an empty history.
    """
    require(set(cells) == set(ROLES) and type(draws) is int and draws > 0 and type(seed) is int)
    table = {role: [] for role in ROLES}
    seen = set()
    counts = []
    for entry, events, *packets in zip(manifest, sources, *(cells[k] for k in ROLES), strict=True):
        history, source, pins = entry
        require(type(history) is int and history not in seen and set(pins) == set(ROLES))
        seen.add(history)
        require(events and all(type(e) is Event and e.history == history and e.review == i
                               for i, e in enumerate(events, 1)))
        require(source_key(events) == source)
        counts.append((history, len(events), sum(e.instant for e in events),
                       sum(e.instant and e.benchmark for e in events)))
        for role, packet in zip(ROLES, packets, strict=True):
            table[role].append(mean_loss(events, packet, role, pins[role]))
        del events, packets, packet

    require(counts)
    n = len(counts)
    point = contrasts(table, range(n))
    require(coverages and coverages.keys() <= point.keys())
    samples = {k: [] for k in coverages}
    rng = Random(seed)
    for _ in range(draws):
        sample = contrasts(table, [rng.randrange(n) for _ in range(n)])
        for k in samples:
            samples[k].append(sample[k])
    intervals = {k: (point[k], limits(samples[k], q)) for k, q in coverages.items()}
    return counts, table, intervals

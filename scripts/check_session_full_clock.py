"""Descriptive full-input comparisons on unequal invented histories only."""
import json
from math import fsum, isclose, log
from random import Random
from statistics import fmean

from check_session_endpoints import Review
from check_session_evidence import digest, reject, require
from check_session_contrasts import limits
from check_session_mask_bind import example, project
from check_session_score_pins import (CLOCKS, DESCRIPTIVE, HISTORIES, MODES, REQUIRED, ROLES,
                                      hashes, invented, issue, verify)
from session_export import Event
from session_join import encode
from session_recall import recall_rows

PRIMARY = {"SM238-HISTORY": "SM238-NONE", "SM239-HISTORY": "SM239-NONE"}
OPTIONAL = {"SM234-STOCK": "SM238-BOTH", "SM226-STOCK": "SM239-HISTORY"}
VIEWS = ("full", "matched", "boundary")
GRADES = {19: (3, 3, 1, 3), 3: (3, 3, 1, 3, 1, 4, 2)}


def histories():
    records = {u: example(u) for u in HISTORIES}
    for i, grade in enumerate((1, 4, 2), 5):
        records[3].append((Event(3, i, grade, True, True), Review(7, 100*i, 25)))
    return records


def correct(mode, key, uid, clock, i):
    # Exact binary probabilities. Vary direction by history to detect event pooling.
    effect = ROLES.index(key) + 1
    if uid == 3:
        effect = -effect
    return (32 + effect + 3*MODES.index(mode) + 2*CLOCKS.index(clock) + i) / 64


def fabricate(training, mode):
    evidence, originals = issue(training, mode)
    for k, item in evidence.items():
        files = []
        for u in HISTORIES:
            for c in CLOCKS:
                lines = []
                for i, grade in enumerate(GRADES[u], 1):
                    if c == "boundary" and i < 3:
                        continue
                    q = correct(mode, k, u, c, i)
                    p = q if grade > 1 else 1-q
                    lines.append(encode((u, i, c, grade, 1-p, p)))
                files.append((u, c, b"".join(lines)))
        item.update(files=files, hashes=hashes(files))
        originals[k] = digest([item["identity"], item["observed"], item["hashes"]])
    return evidence, originals


def read(files, frozen, records, witnesses):
    require(tuple(files) == tuple(frozen) and set(REQUIRED) <= set(files) <= set(ROLES))
    require(tuple(records) == HISTORIES)
    means = {k: {v: [] for v in VIEWS} for k in files}
    for k in files:
        blocks = tuple(files[k])
        require(all(type(b) is bytes for _, _, b in blocks))
        require(tuple(hashes(blocks)) == frozen[k] and len(blocks) == 2*len(HISTORIES))
        for n, u in enumerate(HISTORIES):
            source, proof = project(u, records[u])
            require(proof == witnesses[u])
            by_clock = {}
            for c, (uid, name, data) in zip(CLOCKS, blocks[2*n:2*n+2], strict=True):
                require((uid, name) == (u, c))
                keys = [(u, e.review, c, e.grade) for e, _, _, _, why in source
                        if (e.instant if c == "live" else why == "paired")]
                rows = (tuple(json.loads(line)) for line in data.splitlines())
                by_clock[c] = {i: -log(p if grade > 1 else 1-p)
                               for _, i, _, grade, _, _, p in recall_rows(keys, rows, c)}
            full = [e.review for e, *_ in source if e.benchmark and e.instant]
            paired = list(by_clock["boundary"])
            require(set(paired) <= set(full) and paired)
            means[k]["full"].append(fmean(by_clock["live"][i] for i in full))
            means[k]["matched"].append(fmean(by_clock["live"][i] for i in paired))
            means[k]["boundary"].append(fmean(by_clock["boundary"].values()))
    return means


def reports(means):
    rng = Random(41)
    draws = [(rng.randrange(2), rng.randrange(2)) for _ in range(2000)]
    result = {}
    for key, base in {**PRIMARY, **OPTIONAL}.items():
        if key not in means:
            require(key in OPTIONAL)
            continue
        for v in VIEWS:
            a, b = means[key][v], means[base][v]

            def delta(i, j):
                return 100*((a[i]+a[j])/(b[i]+b[j])-1)

            coverage = .975 if key in PRIMARY else .95
            result[key, v] = (base, delta(0, 1), limits([delta(*x) for x in draws], coverage))
    return result


def oracle(mode, key, view):
    # Independent ordinal selection and equal-history weighting, no projected masks.
    clock = "boundary" if view == "boundary" else "live"
    groups = ((1, 3, 4), (1, 3, 4, 5, 6, 7)) if view == "full" else ((3, 4), (3, 4, 5, 6, 7))
    return [fsum(-log(correct(mode, key, u, clock, i)) for i in indices) / len(indices)
            for u, indices in zip((19, 3), groups, strict=True)]


def check():
    pins, training = invented()
    records = histories()
    witnesses = {u: project(u, rows)[1] for u, rows in records.items()}
    accepted = faults = optional = 0
    for mode in MODES:
        evidence, stamps = fabricate(training, mode)
        baseline = {}
        for extra in ((), DESCRIPTIVE[:1], DESCRIPTIVE[1:], DESCRIPTIVE):
            roles = REQUIRED + extra
            rows, items, originals = ({k: src[k] for k in roles} for src in (training, evidence, stamps))
            frozen = {k: tuple(item["hashes"]) for k, item in items.items()}
            require(verify(pins, rows, mode, items, originals) == originals)
            files = {k: tuple(item["files"]) for k, item in items.items()}
            means = read(files, frozen, records, witnesses)
            report = reports(means)
            require(set(report) == {(k, v) for k in (*PRIMARY, *extra) for v in VIEWS})
            for (key, v), (base, change, bounds) in report.items():
                reference = {"SM238-HISTORY": "SM238-NONE", "SM239-HISTORY": "SM239-NONE",
                             "SM234-STOCK": "SM238-BOTH", "SM226-STOCK": "SM239-HISTORY"}[key]
                require(base == reference)
                a, b = oracle(mode, key, v), oracle(mode, reference, v)
                for k, expected in ((key, a), (base, b)):
                    require(all(isclose(x, y, rel_tol=1e-12)
                                for x, y in zip(means[k][v], expected, strict=True)))
                require(isclose(change, 100*(sum(a)-sum(b))/sum(b), abs_tol=1e-11))
                tails = sorted(100*(x-y)/y for x, y in zip(a, b))
                require(all(isclose(x, y, abs_tol=1e-11) for x, y in zip(bounds, tails, strict=True)))
                require(baseline.setdefault((key, v), report[key, v]) == report[key, v])
                optional += key in OPTIONAL
            accepted += 1

        # The final configuration has both controls. Never let a missing file
        # masquerade as an optional control that was absent at verification.
        for k, control in zip(DESCRIPTIVE, ("SM238-NONE", "SM239-NONE"), strict=True):
            reject(read, {**files, control: files[k]}, frozen, records, witnesses)
            reject(read, {**files, k: files[control]}, frozen, records, witnesses)
            reject(read, {name: x for name, x in files.items() if name != k}, frozen, records, witnesses)
            faults += 3
            uid, c, data = files[k][-1]
            lines = data.splitlines(keepends=True)
            wrong = json.loads(lines[0])
            wrong[2] = "live"
            changed = json.loads(lines[0])
            changed[-2:] = [.125, .875]
            for replacement in (lines[::-1], lines[:-1], [encode(wrong), *lines[1:]],
                                [encode(changed), *lines[1:]]):
                require(replacement != lines)
                damaged = files[k][:-1] + ((uid, c, b"".join(replacement)),)
                bad = {**files, k: damaged}
                reject(read, bad, frozen, records, witnesses)
                faults += 1
                if replacement[0] != encode(changed):
                    reject(read, bad, {**frozen, k: tuple(hashes(damaged))}, records, witnesses)
                    faults += 1
    require((accepted, optional, faults) == (8, 24, 40))
    return dict(configurations=accepted, optional=optional, draws=2000, rejected=faults, verdict=None)

"""Synthetic-only bridge from verified score files to paired history reports."""
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, log
from statistics import fmean

from check_session_evidence import digest, reject, require
from check_session_mask_bind import example, guarded, project
from check_session_score_pins import CLOCKS, HISTORIES, MODES, REQUIRED, hashes, invented, issue, verify
from session_join import encode, join

PAIRS = (("SM238-NONE", "SM238-HISTORY"), ("SM239-NONE", "SM239-HISTORY"))
ARMS = ("none", "history")
TOTAL = dict(labels=8, passes=6, live=6, boundary=4, substituted_pairs=2)
BLOCK = dict(events=4, substituted=1, labels=4, passes=3, benchmark_labels=3,
             new=2, paired=2, paired_original_metadata=1)


def probability(mode, key, uid, clock, i):
    # Distinct exact FP32 files, with ties and reversals among recorded outcomes.
    offset = REQUIRED.index(key) + 6 * MODES.index(mode) + 2 * CLOCKS.index(clock)
    pattern = (8, 3, 8, 5) if key.endswith("NONE") else (9, 2, 4, 10)
    if uid == 3:
        pattern = pattern[::-1]
    return (pattern[i-1] + offset) / 32


def fabricate(training, mode):
    evidence, originals = issue(training, mode)
    for key, item in evidence.items():
        files = []
        for uid in HISTORIES:
            for clock in CLOCKS:
                lines = []
                for i, grade in enumerate((3, 3, 1, 3), 1):
                    if clock == "boundary" and i < 3:
                        continue
                    p = probability(mode, key, uid, clock, i)
                    lines.append(encode((uid, i, clock, grade, 1-p, p)))
                files.append((uid, clock, b"".join(lines)))
        item.update(files=files, hashes=hashes(files))
        originals[key] = digest([item["identity"], item["observed"], item["hashes"]])
    return evidence, originals


def joined_pin(mode, key, uid):
    # Hand-built oracle independent of the join, source projection and output files.
    lines = []
    for i, grade in enumerate((3, 3, 1, 3), 1):
        a = probability(mode, key, uid, "live", i)
        b = probability(mode, key, uid, "boundary", i)
        lines.append(encode([uid, i, (7, 8, 7, 8)[i-1], (None, None, 1, 2)[i-1],
                             grade, i == 4, "new" if i < 3 else "paired",
                             [1-a, a, a], None if i < 3 else [1-b, b, b]]))
    return sha256(b"".join(lines)).hexdigest()


def consume(mode, frozen, files, witnesses, sources):
    """Read each consumed immutable payload once. Return only complete pairs."""
    reports = []
    for keys in PAIRS:
        trust = tuple((u, witnesses[u], {a: joined_pin(mode, k, u)
                                        for a, k in zip(ARMS, keys)}) for u in HISTORIES)

        def load(u, start, records):
            packets = {}
            for arm, key in zip(ARMS, keys):
                expected = frozen[key][start:start+2]
                block = tuple(files[key][start:start+2])
                require(all(type(payload) is bytes for _, _, payload in block))
                require(tuple(hashes(block)) == expected)
                pins = dict(manifest=witnesses[u][0])
                streams = []
                for (uid, name, payload), clock, (_, _, pin) in zip(block, CLOCKS, expected, strict=True):
                    require((uid, name) == (u, clock))
                    pins[name] = pin
                    streams.append([tuple(json.loads(line)) for line in BytesIO(payload)])
                target = BytesIO()
                join(records, *streams, dict(pins=pins, counts=BLOCK), target)
                packets[arm] = arm, target.getvalue()
            return packets

        def inputs():
            for n, u in enumerate(HISTORIES):
                yield u, sources[u], lambda: load(u, 2*n, sources[u])

        require(all(len(files[k]) == len(frozen[k]) == 4 for k in keys))
        reports.append(guarded(trust, inputs(), TOTAL))
    return reports


def reference(mode, keys, report):
    require(report["counts"] == TOTAL and report["verdict"] is None)
    for clock, indices in (("live", (1, 3, 4)), ("boundary", (3, 4))):
        view = report[clock]
        require(view["included"] == list(HISTORIES) and not view["excluded"])
        require(view["pairs"] == 2 * (len(indices)-1))
        losses, auc = [], []
        for arm, key in zip(ARMS, keys):
            cells, ranks, pooled = [], [], []
            for uid in HISTORIES:
                p = {i: probability(mode, key, uid, clock, i) for i in indices}
                cells.append(fmean(-log(1-v if i == 3 else v) for i, v in p.items()))
                ranks.append(fmean(.5 if v == p[3] else float(v > p[3])
                                   for i, v in p.items() if i != 3))
                pooled.extend((i, v) for i, v in p.items())
            losses.append(cells)
            auc.append(fmean(ranks))
            require(isclose(view["loss"][arm], fmean(cells), rel_tol=1e-12))
            for group in ("all", "original", "substituted"):
                rows = [(v, v-int(i != 3)) for i, v in pooled
                        if group == "all" or (group == "substituted") == (i == 4)]
                n = len(rows)
                bias = abs(sum(err for _, err in rows)) / n
                ece = sum(abs(sum(e for v, e in rows if b <= 10*v < b+1)) for b in range(10)) / n
                require(report["calibration"][arm][clock][group] == (n, bias, ece))
        require(view["raw_auc_change"] == auc[1] - auc[0])
        if clock == "live":
            # With two histories both extreme ratios occur in the bootstrap tails.
            x, y = losses
            ratios = [100 * (b/a-1) for a, b in zip(x, y)]
            point, bounds = view["fixture_interval"]["history_pct"]
            require(isclose(point, 100*(sum(y)/sum(x)-1), abs_tol=1e-11))
            require(all(isclose(a, b, abs_tol=1e-11)
                        for a, b in zip(bounds, sorted(ratios), strict=True)))


def check():
    pins, all_rows = invented()
    training = {k: all_rows[k] for k in REQUIRED}
    sources = {u: example(u) for u in HISTORIES}
    witnesses = {u: project(u, rows)[1] for u, rows in sources.items()}
    accepted = faults = 0
    for mode in MODES:
        evidence, stamps = fabricate(training, mode)
        frozen = {k: tuple(item["hashes"]) for k, item in evidence.items()}
        require(verify(pins, training, mode, evidence, stamps) == stamps)
        files = {k: tuple(item["files"]) for k, item in evidence.items()}
        reports = consume(mode, frozen, files, witnesses, sources)
        for keys, report in zip(PAIRS, reports, strict=True):
            reference(mode, keys, report)
            accepted += 1
        for keys in PAIRS:
            for key in keys:
                uid, clock, data = files[key][-1]
                changed = [json.loads(line) for line in BytesIO(data)]
                changed[-1][-2:] = [.125, .875]
                other = PAIRS[1-PAIRS.index(keys)][keys.index(key)]
                # All replacements are parseable. The originals stay frozen.
                for replacement in (b"".join(map(encode, changed)), files[other][-1][2],
                                    files[key][-2][2]):
                    require(data != replacement)
                    damaged = files[key][:-1] + ((uid, clock, replacement),)
                    reject(consume, mode, frozen, {**files, key: damaged}, witnesses, sources)
                    faults += 1
        for u in HISTORIES:
            swapped = example(u, "swap")
            require(project(u, swapped)[1] != witnesses[u])
            reject(consume, mode, frozen, files, witnesses, {**sources, u: swapped})
            faults += 1
    require(accepted == 4 and faults == 28)
    return dict(reports=accepted, rejected=faults, counts=TOTAL, verdict=None)

"""Descriptive four-arm clock contrasts on invented Small histories only."""
import json
from math import isclose, log
from random import Random
from statistics import fmean

from check_session_contrasts import contrasts, limits
from check_session_evidence import digest, reject, require
from check_session_mask_bind import example, project
from check_session_score_pins import CLOCKS, HISTORIES, MODES, REQUIRED, hashes, invented, issue, verify
from session_factorial import ROLES
from session_join import encode
from session_recall import recall_rows

VIEWS = ("full", "matched", "boundary")
EFFECTS = ("gap_without_history", "gap_with_history", "interaction")
KEYS = dict(zip(ROLES, REQUIRED[:4], strict=True))


def correct(mode, uid, clock, i):
    """Probability assigned to the true binary outcome, in units of 1/64."""
    offset = int(mode == "lowrank") + 2 * int(uid == 3)
    if i == 1:  # New card, absent from the matched set.
        base = (32, 36, 8, 12)
    elif clock == "live":
        base = (32, 36, 48, 44)
    else:
        base = (32, 36, 40, 38)
    return [(v + offset + int(i == 4)) / 64 for v in base]


def fabricate(training, mode):
    evidence, stamps = issue(training, mode)
    for index, key in enumerate(KEYS.values()):
        item = evidence[key]
        files = []
        for u in HISTORIES:
            for c in CLOCKS:
                lines = []
                for i, grade in enumerate((3, 3, 1, 3), 1):
                    if c == "boundary" and i < 3:
                        continue
                    q = correct(mode, u, c, i)[index]
                    p = 1-q if grade == 1 else q
                    lines.append(encode((u, i, c, grade, 1-p, p)))
                files.append((u, c, b"".join(lines)))
        item.update(files=files, hashes=hashes(files))
        stamps[key] = digest([item["identity"], item["observed"], item["hashes"]])
    return evidence, stamps


def collect(files, frozen, sources, witnesses):
    """Use one independent eligibility projection for every role and both clocks."""
    tables = {v: {r: [] for r in ROLES} for v in VIEWS}
    require(tuple(sources) == HISTORIES and tuple(files) == tuple(KEYS.values()))
    for role, key in KEYS.items():
        blocks = tuple(files[key])
        require(all(type(b) is bytes for _, _, b in blocks))
        require(tuple(hashes(blocks)) == frozen[key])
        for n, (uid, records) in enumerate(sources.items()):
            source, witness = project(uid, records)
            require(witness == witnesses[uid])
            observed = {}
            for c, (h, name, data) in zip(CLOCKS, blocks[2*n:2*n+2], strict=True):
                require((h, name) == (uid, c))
                expected = [(uid, e.review, c, e.grade) for e, _, _, _, why in source
                            if (e.instant if c == "live" else why == "paired")]
                rows = (tuple(json.loads(line)) for line in data.splitlines())
                observed[c] = {i: -log(p if grade > 1 else 1-p)
                               for _, i, _, grade, _, _, p in recall_rows(expected, rows, c)}
            full = [e.review for e, *_ in source if e.benchmark and e.instant]
            paired = list(observed["boundary"])
            require(full == [1, 3, 4] and paired == [3, 4])
            tables["full"][role].append(fmean(observed["live"][i] for i in full))
            tables["matched"][role].append(fmean(observed["live"][i] for i in paired))
            tables["boundary"][role].append(fmean(observed["boundary"].values()))
    return tables


def compare(tables, mode):
    # Independent reference uses per-event log ratios instead of differencing means.
    expected = {}
    for view, clock, indices in (("full", "live", (1, 3, 4)), ("matched", "live", (3, 4)),
                                 ("boundary", "boundary", (3, 4))):
        for uid in HISTORIES:
            rows = [correct(mode, uid, clock, i) for i in indices]
            for j, role in enumerate(ROLES):
                loss = tables[view][role][HISTORIES.index(uid)]
                require(isclose(loss, fmean(-log(row[j]) for row in rows), abs_tol=1e-12))
            expected[view, uid] = (fmean(log(n/g) for n, h, g, b in rows),
                                   fmean(log(h/b) for n, h, g, b in rows),
                                   fmean(log(g*h/(b*n)) for n, h, g, b in rows))

    def estimate(sample):
        cells = {v: contrasts(tables[v], sample) for v in VIEWS}
        result = {(v, k): cells[v][k] for v in VIEWS for k in EFFECTS}
        for k in EFFECTS:
            result["change", k] = cells["matched"][k] - cells["boundary"][k]
        return result

    point = estimate([0, 1])
    gap = EFFECTS[0]
    require(point["change", gap] < 0 < point["full", gap] - point["boundary", gap])
    rng = Random(41)
    draws = [estimate([rng.randrange(2), rng.randrange(2)]) for _ in range(2000)]
    # For two histories each tail must be the more extreme single-history estimate.
    for (view, key), value in point.items():
        j = EFFECTS.index(key)
        ref = [(expected["matched", u][j] - expected["boundary", u][j]
                if view == "change" else expected[view, u][j]) for u in HISTORIES]
        require(isclose(value, fmean(ref), abs_tol=1e-12))
        bounds = limits([x[view, key] for x in draws], .95)
        require(all(isclose(x, y, abs_tol=1e-12) for x, y in zip(bounds, sorted(ref), strict=True)))
    return len(point)


def check():
    pins, rows = invented()
    training = {key: rows[key] for key in REQUIRED}
    sources = {u: example(u) for u in HISTORIES}
    witnesses = {u: project(u, s)[1] for u, s in sources.items()}
    faults = estimates = 0
    for mode in MODES:
        evidence, stamps = fabricate(training, mode)
        frozen = {k: tuple(evidence[k]["hashes"]) for k in KEYS.values()}
        require(verify(pins, training, mode, evidence, stamps) == stamps)
        files = {k: tuple(evidence[k]["files"]) for k in KEYS.values()}
        estimates += compare(collect(files, frozen, sources, witnesses), mode)
        for key in (KEYS["gap"], KEYS["both"]):
            other = KEYS["both"] if key == KEYS["gap"] else KEYS["gap"]
            u, clock, raw = files[key][-1]
            # Re-label the paired live scores as boundary, keeping valid identities.
            live = [json.loads(line) for line in files[key][-2][2].splitlines()][-2:]
            leak = b"".join(encode((h, i, clock, grade, a, p)) for h, i, _, grade, a, p in live)
            for payload in (files[other][-1][2], leak, raw.splitlines(keepends=True)[0]):
                require(payload != raw)
                bad = {**files, key: files[key][:-1] + ((u, clock, payload),)}
                reject(collect, bad, frozen, sources, witnesses)
                faults += 1
            # Even a consistently rehashed truncation must fail ordered coverage.
            reject(collect, bad, {**frozen, key: tuple(hashes(bad[key]))}, sources, witnesses)
            faults += 1
        for u in HISTORIES:
            changed = example(u, "swap")
            require(project(u, changed)[1] != witnesses[u])
            reject(collect, files, frozen, {**sources, u: changed}, witnesses)
            faults += 1
    require(estimates == 24 and faults == 20)
    return dict(formats=2, estimates=estimates, draws=2000, reversals=2, rejected=faults, verdict=None)

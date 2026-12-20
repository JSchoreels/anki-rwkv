"""Cross-check two Small live-recall reductions on a single invented stream."""
from hashlib import sha256
import json
from math import isclose, log
from random import Random
from statistics import fmean

from check_session_evidence import digest, require
from check_session_report import inputs
from check_session_strata import measure
from session_factorial import ROLES, collect, source_key
from session_join import encode
from session_recall import f32
from session_report import ARMS, report


def close(actual, expected):
    require(isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12))


def check():
    # Keep the independent grade packets for the report interface only.
    data = inputs()
    sources = []
    cells = {key: [] for key in ROLES}
    oracle = {key: [] for key in ARMS}
    manifest, calibration = [], []
    labels = passed = clipped = 0
    for i, block in enumerate(data["manifests"]):
        events = [entry[0] for entry in block]
        sources.append(events)
        uid = data["roster"][i]
        require(all(e.history == uid for e in events))
        for e, card, previous, sub, why in block:
            identity = (uid, e.review, card, previous, e.grade, sub, why)
            calibration.append((identity, e.instant, e.benchmark))
            labels += e.instant
            passed += e.instant and e.grade > 1
        pins = {}
        for j, arm in enumerate(ROLES):
            lines, rows, losses = [], [], []
            for e, card, previous, sub, why in block:
                live = boundary = None
                if e.instant:
                    # Include exact zero and one on the benchmark. A different
                    # boundary value makes accidentally mixing clocks detectable.
                    raw = ((e.review + i + 2*j) % 7) / 8
                    if e.review == 3 and j < 2:
                        raw = float((i + j) % 2)
                    p = f32(min(1-1e-5, max(1e-5, raw)))
                    live = [1-raw, raw, p]
                    rows.append((uid, e.review, "live", e.grade, 1-raw, p))
                    if e.benchmark and arm in ARMS:
                        losses.append(-log(p if e.grade > 1 else 1-p))
                        clipped += raw != p
                    if why == "paired":
                        boundary = [.625, .375, .375]
                lines.append(encode([uid, e.review, card, previous, e.grade, sub, why,
                                     live, boundary]))
            packet = (arm, source_key(events), rows)
            cells[arm].append(packet)
            pins[arm] = digest(packet)
            if arm in ARMS:
                payload = b"".join(lines)
                data["joined"][arm][i] = payload
                data["pins"][arm][i] = sha256(payload).hexdigest()
                oracle[arm].append(fmean(losses))
                # Require the exact same live identities and probability fields.
                back = [json.loads(line) for line in payload.splitlines()]
                require(rows == [(r[0], r[1], "live", r[4], r[7][0], r[7][2])
                                 for r in back if r[7] is not None])
        manifest.append((uid, source_key(events), pins))

    counts, means, intervals = collect(manifest, sources, cells, 2000, 41, {"history_pct": .975})
    joint = report(**data)
    require(joint["verdict"] is None and clipped >= 6)
    require(counts == [(9, 5, 4, 3), (3, 6, 5, 4), (4, 4, 3, 2)])
    require([r[0] for r in counts] == data["roster"])
    require((labels, passed) == (12, 9) == (joint["counts"]["labels"], joint["counts"]["passes"]))
    require(joint["counts"]["live"] == sum(r[3] for r in counts) == 9)
    joined = {arm: b"".join(data["joined"][arm]) for arm in ARMS}
    strata = measure(calibration, joined, {a: sha256(v).hexdigest() for a, v in joined.items()})
    for arm in ARMS:
        for clock, total in (("live", 9), ("boundary", 6)):
            groups = strata[arm][clock]
            require(groups["all"][0] == total and groups["substituted"][0] == 3)
            require(groups["original"][0] == total - 3)
        for actual, expected in zip(means[arm], oracle[arm], strict=True):
            close(actual, expected)
        close(joint["live"]["loss"][arm], fmean(oracle[arm]))

    def change(draw):
        c, h = [fmean(oracle[role][i] for i in draw) for role in ARMS]
        return 100 * (h - c) / c

    random = Random(41)
    draws = sorted(change([random.randrange(3) for _ in range(3)]) for _ in range(2000))
    for answer in (intervals, joint["live"]["fixture_interval"]):
        point, (lo, hi) = answer["history_pct"]
        close(point, change(range(3)))
        close(lo, draws[24])
        close(hi, draws[1974])
    return dict(histories=3, live=9, boundary=6, labels=labels, passes=passed,
                clipped=clipped, draws=2000, ranks=[25, 1975], verdict=None)

"""Descriptive share of live gain. Invented scores only, no candidate selection."""
import json
from copy import deepcopy
from math import isclose, log
from random import Random
from statistics import fmean

from check_session_contrasts import limits
from check_session_evidence import digest, reject, require
from check_session_full_clock import (HISTORIES, MODES, REQUIRED, fabricate, hashes,
                                      histories, invented, project, read, reports, verify)
from session_join import encode

TRIPLES = (("SM238-NONE", "SM238-HISTORY", "SM234-STOCK"),
           ("SM239-NONE", "SM239-HISTORY", "SM226-STOCK"))
# Each exponent k gives loss k*log(2) on every eligible row of that history.
# Unequal lengths (3 and 6) distinguish pooled and equal-history estimates.
CONTROL = (4, 6)
CASES = {
    # history exponents, full exponents, expected share, expected paired endpoints
    "zero": (CONTROL, (2, 2), 0, (0, 0)),
    "half": ((2, 5), (2, 2), .5, (.25, 1)),
    "more": ((1, 1), (2, 2), 4/3, (1.25, 1.5)),
    "negative": ((5, 8), (2, 2), -.5, (-.5, -.5)),
    "tie": ((2, 5), CONTROL, None, None),
    "worse": ((2, 5), (5, 7), None, None),
    "uncertain": ((2, 5), (5, 3), None, None),
    "missing": ((2, 5), None, None, None),
}


def retained(means, triple, draws):
    none, history, full = triple
    n, h = (means[k]["full"] for k in (none, history))
    require(len(n) == len(h) == len(HISTORIES))

    def estimate(values):
        return fmean(values), limits([fmean(values[i] for i in sample) for sample in draws], .95)

    gain = [a-b for a, b in zip(n, h, strict=True)]
    result = dict(history=estimate(gain), full=None, difference=None, fraction=None)
    if full not in means:
        return result
    f = means[full]["full"]
    denominator = [a-b for a, b in zip(n, f, strict=True)]
    result["full"] = estimate(denominator)
    result["difference"] = estimate([a-b for a, b in zip(h, f, strict=True)])
    point, (lower, _) = result["full"]
    if point > 0 and lower > 0:
        # Never discard unfavorable draws. Omit the interval if any ratio is undefined.
        pairs = [(fmean(gain[i] for i in s), fmean(denominator[i] for i in s)) for s in draws]
        bounds = limits([x/y for x, y in pairs], .95) if all(y > 0 for _, y in pairs) else None
        result["fraction"] = (result["history"][0]/point, bounds)
    return result


def assign(item, exponents):
    for j, (uid, clock, data) in enumerate(item["files"]):
        if clock != "live":
            continue
        lines = []
        for line in data.splitlines():
            u, i, c, grade, _, _ = json.loads(line)
            q = 2.0**(-exponents[HISTORIES.index(u)])
            p = q if grade > 1 else 1-q
            lines.append(encode((u, i, c, grade, 1-p, p)))
        item["files"][j] = (uid, clock, b"".join(lines))
    item["hashes"] = hashes(item["files"])
    return digest([item["identity"], item["observed"], item["hashes"]])


def check():
    pins, training = invented()
    records = histories()
    witnesses = {u: project(u, rows)[1] for u, rows in records.items()}
    require(HISTORIES == (19, 3))
    rng = Random(41)
    draws = [(rng.randrange(2), rng.randrange(2)) for _ in range(2000)]
    summaries = []
    rejected = available = 0
    for mode in MODES:
        source, original = fabricate(training, mode)
        for triple in TRIPLES:
            n, h, f = triple
            for name, (hx, fx, share, ends) in CASES.items():
                roles = REQUIRED + (() if fx is None else (f,))
                rows, items, stamps = ({k: deepcopy(src[k]) for k in roles}
                                       for src in (training, source, original))
                for key, exponents in zip(triple, (CONTROL, hx, fx), strict=True):
                    if exponents is not None:
                        stamps[key] = assign(items[key], exponents)
                require(verify(pins, rows, mode, items, stamps) == stamps)
                frozen = {k: tuple(item["hashes"]) for k, item in items.items()}
                files = {k: tuple(item["files"]) for k, item in items.items()}
                means = read(files, frozen, records, witnesses)
                primary = reports({k: means[k] for k in REQUIRED})
                result = retained(means, triple, draws)
                combined = reports(means)
                require(all(combined[k] == v for k, v in primary.items()))
                for field, a, b in (("history", CONTROL, hx), ("full", CONTROL, fx),
                                    ("difference", hx, fx)):
                    if b is None:
                        require(result[field] is None)
                        continue
                    expected = sorted((x-y)*log(2) for x, y in zip(a, b, strict=True))
                    point, bounds = result[field]
                    require(all(isclose(x, y, abs_tol=1e-14) for x, y in
                                zip((point, *bounds), (fmean(expected), *expected), strict=True)))
                if share is None:
                    require(result["fraction"] is None)
                else:
                    value, interval = result["fraction"]
                    require(all(isclose(x, y, abs_tol=1e-14) for x, y in
                                zip((value, *interval), (share, *ends), strict=True)))
                    available += 1
                summaries.append(dict(mode=mode, roles=triple, case=name, **result))
                if name == "half":
                    for key in (n, h):
                        bad = deepcopy(items)
                        bad[f]["files"], bad[key]["files"] = bad[key]["files"], bad[f]["files"]
                        for arm in (key, f):
                            bad[arm]["hashes"] = hashes(bad[arm]["files"])
                        reject(verify, pins, rows, mode, bad, stamps)
                        rejected += 1
    return dict(cases=len(summaries), available=available, rejected=rejected, draws=len(draws),
                summaries=summaries, verdict=None)

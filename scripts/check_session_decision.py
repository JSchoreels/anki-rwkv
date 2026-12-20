"""Exercise live and scheduling screens on invented reports only. No scoring API."""
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite, nextafter

from check_session_evidence import reject, require
from check_session_report import inputs
from check_session_score_report import PAIRS
from session_report import report


@dataclass(frozen=True)
class Example:
    pair: tuple
    # Dyadic losses put the relative change exactly on the inclusive boundary.
    live: tuple = (2000/4096, 1999/4096)
    interval: tuple = (-.10, -.01)
    coverage: float = .975
    grade: tuple = (200, 200)
    conditional: tuple = (100, 100)
    boundary: tuple = (.5, .5)
    auc_delta: float = 0.
    # Invented evidence flags only. No calibration tolerance is set here.
    roster: bool = True
    precision: bool = True
    linked: bool = True
    live_calibration: bool = True
    boundary_calibration: bool = True


def change(pair):
    reference, candidate = pair
    require(all(type(v) in (float, int) and isfinite(v) for v in pair))
    require(reference > 0 and candidate >= 0)
    return Fraction(candidate)/Fraction(reference) - 1


def screens(case, pair):
    require(pair in PAIRS and case.pair == pair)
    if any(v is None for v in vars(case).values()):
        return "hold", "hold"
    require(case.coverage == .975 and len(case.interval) == 2)
    require(all(isfinite(v) for v in case.interval) and case.interval[0] <= case.interval[1])
    require(isfinite(case.auc_delta) and -1 <= case.auc_delta <= 1)
    flags = (case.roster, case.precision, case.linked,
             case.live_calibration, case.boundary_calibration)
    require(all(type(v) is bool for v in flags))
    if not all(flags[:3]):
        return "hold", "hold"
    live, grade, conditional, boundary = map(
        change, (case.live, case.grade, case.conditional, case.boundary))
    live_ok = (live <= Fraction(-1, 2000) and case.interval[1] < 0
               and grade < Fraction(1, 200) and conditional < Fraction(1, 100)
               and case.live_calibration)
    boundary_ok = boundary <= 0 and case.auc_delta >= 0 and case.boundary_calibration
    return tuple("pass" if ok else "fail" for ok in (live_ok, boundary_ok))


def from_reader(pair, evidence):
    # The original synthetic reader has deliberately separate grade packets.
    # Its favorable live result must stay blocked without a linkage witness.
    def losses(clock):
        return tuple(evidence[clock]["loss"][a] for a in ("none", "history"))

    def sums(key):
        return tuple(evidence["grade_limits"][key][k] for k in ("reference", "candidate"))

    _, bounds = evidence["live"]["fixture_interval"]["history_pct"]
    return Example(pair, losses("live"), bounds, .975, sums("rating_ce4"),
                   sums("grade_given_pass"), losses("boundary"),
                   evidence["boundary"]["raw_auc_change"], linked=False,
                   precision=None, live_calibration=None, boundary_calibration=None)


def check():
    require(PAIRS == (("SM238-NONE", "SM238-HISTORY"), ("SM239-NONE", "SM239-HISTORY")))
    evidence = report(**inputs())
    require(evidence["verdict"] is None)
    held = rejected = compared = 0
    both, live, schedule = ("pass", "pass"), ("pass", "fail"), ("fail", "pass")
    for pair in PAIRS:
        base = Example(pair)
        # Expected outcomes are specified independently of the arithmetic above.
        examples = (
            (base, both),
            (replace(base, live=(2000, nextafter(1999., 2000.))), schedule),
            (replace(base, interval=(-.1, 0.)), schedule),
            (replace(base, grade=(200, 201)), schedule),
            (replace(base, conditional=(100, 101)), schedule),
            (replace(base, grade=(200, nextafter(201., 200.)),
                     conditional=(100, nextafter(101., 100.))), both),
            (replace(base, boundary=(.5, nextafter(.5, 1.))), live),
            (replace(base, auc_delta=-.001), live),
            (replace(base, boundary=(.5, .48), auc_delta=.001), both),
            (replace(base, live_calibration=False), schedule),
            (replace(base, boundary_calibration=False), live),
            (replace(base, interval=(-.1, 0.), auc_delta=-.001), ("fail", "fail")),
        )
        for case, expected in examples:
            require(screens(case, pair) == expected)
            compared += 1
        for field in vars(base):
            if field != "pair":
                require(screens(replace(base, **{field: None}), pair) == ("hold", "hold"))
                held += 1
        for case in (from_reader(pair, evidence), replace(base, linked=False),
                     replace(base, roster=False), replace(base, precision=False)):
            require(screens(case, pair) == ("hold", "hold"))
            held += 1
        for bad in (dict(pair=pair[::-1]), dict(pair=PAIRS[1-PAIRS.index(pair)]),
                    dict(coverage=.95), dict(interval=(0., -.1)), dict(auc_delta=float("nan")),
                    dict(grade=(0, 1)), dict(conditional=(1, float("inf"))),
                    dict(live_calibration=1)):
            reject(screens, replace(base, **bad), pair)
            rejected += 1
    require(evidence["verdict"] is None)
    return dict(compared=compared, held=held, rejected=rejected, verdict=None)

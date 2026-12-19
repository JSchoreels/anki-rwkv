"""Read externally pinned grade packets without reconstructing losses from logits."""
from fractions import Fraction
import math

from session_cost import GRADE, BINARY, COUNT, restore


def read_arm(arm, histories, signed, packets):
    """The trusted caller supplies arm-specific pins independently from the packets."""
    if not histories or len(histories) != len(signed) or len(packets) != len(histories):
        raise ValueError("coverage")
    result = {}
    for events, (name, history, digest, original), (owner, payload) in zip(histories, signed, packets, strict=True):
        if not events or history in result or (name, owner, history) != (arm, arm, events[0].history):
            raise ValueError("arm binding")
        _, totals = restore(payload, digest, events, original)
        result[history] = totals
    return result


def compare(histories, arms, trusted, packets):
    import numpy as np

    if (len(arms) != 2 or arms[0] == arms[1] or set(arms) != set(trusted) or set(arms) != set(packets)):
        raise ValueError("require two declared arms")
    sums = {}
    for name in arms:
        totals = read_arm(name, histories, trusted[name], packets[name])
        grade, binary = [np.array([t[key]*t[COUNT] for t in totals.values()], dtype=float)
                         for key in (GRADE, BINARY)]
        sums[name] = (float(grade.sum()), float((grade-binary).sum()))
    result = {}
    for key, base, test, scale in zip(("rating_ce4", "grade_given_pass"), *[sums[n] for n in arms], (200, 100)):
        if not (math.isfinite(base) and base > 0 and math.isfinite(test)):
            raise ValueError("invalid pooled costs")
        # Decide using exact ratios of the original floating-point sums, before display rounding.
        change = Fraction(test)/Fraction(base) - 1
        result[key] = dict(reference=base, candidate=test, pct=float(change*100), passes=change < Fraction(1, scale))
    return result

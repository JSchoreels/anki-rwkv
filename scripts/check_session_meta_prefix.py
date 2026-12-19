"""Audit invented completed updates, including those absent from the paired metric."""
from dataclasses import astuple, dataclass, replace
from struct import pack

from check_session_endpoints import Review, table
from check_session_evidence import reject, require
from check_session_meta import Record
from session_adapter import Entity


@dataclass(frozen=True)
class Update:
    record: Record
    encoded: bytes


def stamp(index, step):
    """Independent fixture oracle must supply this exact assignment and availability."""
    e = step.record.entity
    return (index, step.record.review.answer, astuple(e), step.record.missing)


def trace(reference, observed, proofs):
    """Keep the original denominator, marking uncertainty in every later prefix.

    A proof is either absent or a pair of the exact source stamp and the first
    completed-update ordinal at which this assignment was available. No imputation.
    """
    require(reference and len(reference) == len(observed) == len(proofs))
    first = None
    unsafe, inherited = [], []
    paired = []
    user = reference[0].record.entity.user
    endpoints = table([s.record.review for s in reference])
    for i, (expected, actual, proof, endpoint) in enumerate(
            zip(reference, observed, proofs, endpoints, strict=True), 1):
        require(expected == actual and type(actual.encoded) is bytes and len(actual.encoded) == 98 * 4)
        row = actual.record
        require(row.entity.user == user and row.entity.card == row.review.card)
        require(len(row.missing) == 3 and all(type(x) is bool for x in row.missing))
        require(row.entity.substituted is row.review.substituted is any(row.missing))
        if first is not None:
            inherited.append(i)
        if endpoint[-1] == "paired":
            paired.append(i)
        available = None
        if proof is not None:
            identity, available = proof
            require(identity == stamp(i, expected) and type(available) is int and available >= 0)
        if available is None or available > i:
            unsafe.append(i)
            first = first or i
    return dict(first=first, unsafe=unsafe, inherited=inherited, paired=paired,
                affected=sorted(set(inherited).intersection(paired)))


def require_clean(reference, observed, proofs):
    # Reject the entire history. Dropping affected rows would change the comparison.
    require(trace(reference, observed, proofs)["first"] is None)


def check():
    a = Entity(10, 81, 3, 5, 1)
    b = Entity(20, 81, 3, 5, 1)
    c = Entity(30, 93, 4, 6, 1, True)
    d = Entity(40, 94, 4, 6, 1)
    steps = []
    for i, entity in enumerate((a, b, a, c, b, c, d, a, d), 1):
        review = Review(entity.card, i * 100, 5, benchmark=i not in (1, 5),
                        instant=i != 6, substituted=entity.substituted)
        row = Record(entity, review, (False, False, entity.substituted))
        steps.append(Update(row, pack("<98f", *([float(i)] * 98))))
    original = tuple(steps)
    known = [(stamp(i, step), i) for i, step in enumerate(steps, 1)]
    require_clean(steps, steps, known)
    matched = [3, 8, 9]
    require(trace(steps, steps, known)["paired"] == matched)
    # Removing proof of a later update must not affect any earlier decision.
    for i in range(1, 10):
        missing = known.copy()
        missing[i-1] = None
        late = known.copy()
        late[i-1] = (known[i-1][0], i+1)
        for variant in (missing, late):
            report = trace(steps, steps, variant)
            require(report == dict(first=i, unsafe=[i], inherited=list(range(i+1, 10)),
                                   paired=matched, affected=[k for k in matched if k > i]))
            reject(require_clean, steps, steps, variant)

    # Missing proof on two excluded updates affects later cards, even across notes.
    combined = known.copy()
    combined[3] = combined[5] = None
    report = trace(steps, steps, combined)
    require(report["first"] == 4 and report["unsafe"] == [4, 6] and report["affected"] == [8, 9])
    reject(require_clean, steps, steps, combined)
    changed = steps.copy()
    changed[0] = replace(steps[0], encoded=bytes(392))
    reject(trace, steps, changed, known)
    changed[0] = replace(steps[0], record=replace(steps[0].record, entity=replace(a, deck=2)))
    reject(trace, steps, changed, known)
    reject(trace, steps, steps, known[:-1])
    reject(trace, steps, steps, [known[1], known[0], *known[2:]])
    reject(trace, steps, steps[1:], known)
    reject(trace, steps, steps, [(known[0][0], True), *known[1:]])
    require(tuple(steps) == original)
    return dict(updates=len(steps), paired=matched, variants=18, faults=25, combined=report)

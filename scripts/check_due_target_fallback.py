"""Two invented cards at fixed recall. No client, scoring or provider calls."""
from math import isclose, isfinite
from struct import pack, unpack


def wire(value):
    return unpack("<f", pack("<f", value))[0]


def valid(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


def resolve(inputs, batch, single=None, installed=None):
    """Model the Good target. None for batch means no batch API is available."""
    targets = {} if installed is None else dict(installed)
    current = {i: value for i, value in inputs.items() if valid(value)}
    for card, base in current.items():
        proposal = None
        if batch is not None:
            proposal = single if len(current) == 1 and valid(single) else batch.get(card)
        if valid(proposal) and not isclose(base, proposal, abs_tol=1e-6, rel_tol=0):
            targets[card] = proposal
        else:
            targets[card] = base
    return targets


def order(targets):
    # Both scores are present. Unspecified wire targets use the preset at 80%.
    return tuple(i for i, r in ((1, .81), (2, .83)) if wire(r) <= wire(targets.get(i, .80)))


def check():
    if not __debug__:
        raise RuntimeError("Target checks require assertions")
    base = {1: .80, 2: .85}
    old = {1: .82, 2: .85}
    examples = [
        # A complete response, a partial response, and an invalid override.
        (resolve(base, {1: .82, 2: .80}), {1: .82, 2: .80}, (1,)),
        (resolve(base, {2: .80}), {1: .80, 2: .80}, ()),
        (resolve(base, {1: float("nan")}), base, (2,)),
        # The single-card shortcut requires the batch API to exist.
        (resolve({1: .80}, {}, .82, old), old, (1, 2)),
        (resolve({1: .80}, None, .82, old), base, (2,)),
        (resolve({1: .80}, {1: .82}, 1.2, old), old, (1, 2)),
        (resolve({1: .80}, {}, .8000005, old), base, (2,)),
        # Without a valid base, a fresh score can retain the old candidate target.
        (resolve({1: None, 2: .85}, {1: .82}, None, old), old, (1, 2)),
        (resolve({1: None, 2: .85}, {1: .82}), {2: .85}, (2,)),
        # A missing provider result with a valid base overwrites the old override.
        (resolve({1: .80}, {}, None, old), base, (2,)),
    ]
    for actual, expected, visible in examples:
        assert actual == expected and order(actual) == visible
    return len(examples)


if __name__ == "__main__":
    print(check())

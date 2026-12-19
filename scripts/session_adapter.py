"""Pair already reconstructed clocks without changing entity identity or answer updates."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Entity:
    card: int
    note: int
    deck: int
    preset: int
    user: int
    substituted: bool = False


def pair(prefix, candidate, updates, clocks, encode, mask_input):
    """Use a fixed prefix-only ID dictionary and explicit clock-specific features and days.

    Callers supply source identities and actual answer features plus independent
    live and boundary rows. This adapter does not infer a review's presentation time.
    """
    import torch

    if not prefix or len(updates) != len(prefix) or set(clocks) != {"live", "boundary"}:
        raise ValueError("coverage")
    previous = next((e for e in reversed(prefix) if e.card == candidate.card), None)
    if previous != candidate or any(e.user != candidate.user for e in prefix):
        raise ValueError("unknown card, history or metadata change")
    if any(e != candidate for e in prefix if e.card == candidate.card):
        raise ValueError("inconsistent metadata in prefix")
    if updates.shape != (len(prefix), 98) or not torch.isfinite(updates).all():
        raise ValueError("invalid answer inputs")
    baseline = updates.clone()
    outputs = {}
    for endpoint, (entity, day, raw) in clocks.items():
        if entity != candidate or type(day) is not int or raw.shape != (30,) or raw[23] != 1:
            raise ValueError("query binding")
        query = encode(prefix, entity, day, raw.clone())
        if (query.shape != (98,) or not torch.equal(query[:30], raw) or
                not torch.isfinite(query).all() or query.dtype != updates.dtype):
            raise ValueError("invalid encoded query")
        outputs[endpoint] = mask_input(torch.cat([updates, query[None]], dim=0))
    left, right = outputs["live"], outputs["boundary"]
    if (not torch.equal(baseline, updates) or not torch.equal(left[:-1], right[:-1]) or
            not torch.equal(left[-1, 30:70], right[-1, 30:70])):
        raise ValueError("answer or entity encoding drift")
    return outputs

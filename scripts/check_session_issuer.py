"""Synthetic-only exclusion evidence. Never read or authorize real identities."""
from copy import deepcopy

from check_session_evidence import reject, require
from check_session_split import PIN, digest, verify

GATES = {"training": "training_disjoint", "protected": "protected_excluded"}


def issue(split, tier, subset, manifests, expected, stratify):
    """The trusted fixture supplies separate roster and source digests, outside the payloads."""
    pins = dict(split=digest(split), tier=digest(tier), subset=digest(subset))
    require(expected["roster"] == pins and expected["revision"] == PIN)
    require(set(manifests) == set(expected["sources"]) == set(GATES))
    proof = dict(source=PIN, pool=464, **pins)
    bindings = {}
    for kind, gate in GATES.items():
        doc = manifests[kind]
        require(set(doc) == {"synthetic", "kind", "revision", "ids"})
        require(doc["synthetic"] is True and doc["kind"] == kind and doc["revision"] == PIN)
        ids = doc["ids"]
        require(type(ids) is list and ids and all(type(i) is int and i >= 0 for i in ids))
        require(len(set(ids)) == len(ids) and set(ids).isdisjoint(subset))
        source = digest(doc)
        require(source == expected["sources"][kind])
        proof[gate] = digest([gate, PIN, 464, pins, True])
        bindings[gate] = digest([gate, PIN, 464, pins, source])
    require(verify(split, tier, subset, proof, stratify) == tuple(subset))
    # Keep provenance attached. A historical boolean alone cannot authenticate its source.
    return dict(synthetic=True, sources=expected["sources"].copy(), roster=pins, bindings=bindings)


def check():
    # A complete synthetic pool of 1,000 isolates the issuer from sampling choices.
    ids = list(range(1000, 2000))
    counts = {i: i for i in ids}
    split = dict(quick=ids[:300], validation=ids, counts=counts)
    tier = dict(screen=ids)
    from check_session_roster import historical_order
    subset = historical_order(ids, counts, set())[:7]
    docs = {k: dict(synthetic=True, kind=k, revision=PIN, ids=[i, i+1])
            for k, i in zip(GATES, [10, 20], strict=True)}
    pins = dict(revision=PIN, sources={k: digest(v) for k, v in docs.items()},
                roster=dict(split=digest(split), tier=digest(tier), subset=digest(subset)))

    def select(others, sizes, groups, seed):
        require(groups == {"extra": 700, "rest": 0} and seed == 20261015)
        return dict(extra=others)

    def evaluate(chosen, sources, trust):
        return issue(split, tier, chosen, sources, trust, select)

    original = evaluate(subset, docs, pins)
    require(original["sources"] == pins["sources"] and set(original["bindings"]) == set(GATES.values()))
    faults = 0
    for kind in GATES:
        for field, value in [("ids", [subset[-1]]), ("ids", [1, 1]), ("ids", [True]),
                             ("ids", []), ("revision", "unbound"), ("synthetic", False), ("kind", "wrong")]:
            changed, trusted = deepcopy(docs), deepcopy(pins)
            changed[kind][field] = value
            trusted["sources"][kind] = digest(changed[kind])
            reject(evaluate, subset, changed, trusted)
            faults += 1
        changed = deepcopy(docs)
        changed[kind]["ids"].append(42)
        reject(evaluate, subset, changed, pins)
        trusted = deepcopy(pins)
        trusted["sources"][kind] = digest(changed[kind])
        updated = evaluate(subset, changed, trusted)
        require([k for k in GATES if updated["bindings"][GATES[k]] != original["bindings"][GATES[k]]] == [kind])
        del changed[kind]
        reject(evaluate, subset, changed, pins)
        del trusted["sources"][kind]
        reject(evaluate, subset, docs, trusted)
        faults += 3
    reject(evaluate, subset[::-1], docs, pins)
    reject(evaluate, subset[:-1], docs, pins)
    reject(evaluate, subset, docs, {**pins, "revision": "wrong"})
    print(f"Two independently bound synthetic exclusions. Rejected {faults+3} invalid inputs.")


if __name__ == "__main__":
    check()

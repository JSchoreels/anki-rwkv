"""Synthetic scoring provenance. Verify evidence only, never score or select a format."""
from copy import deepcopy
from hashlib import sha256
from itertools import product

from check_session_evidence import digest, reject, require
from check_session_pair_pins import DESCRIPTIVE, MASKS, REQUIRED, SMALL, bind, invented
from check_session_slots import REV, pins as scorer_sources

ROLES = REQUIRED + DESCRIPTIVE
MODES = ("reference", "lowrank")
HISTORIES = (19, 3)
CLOCKS = ("live", "boundary")
SOURCES = {
    "small_model_heldout": "8117f45097217a81636438c9e36cb57a7f6be014489066d8356b09658ac324c1",
    "small_model_wkv": "705db0b1dbfcebfe45ec0cbc2f3afed737b2eafc23623d7724745774c28b5c60",
    "state_lowrank": "c1f4d82f309759a30ce84b3c824833a357949dd6e3f4bb4648db3f17f6afd9d2",
    "state_vq": "a0129ca9d3c81169e33fa2cda246760ca7e3cb94513a084586c35939a4ca11ff",
}


def route(key, mode):
    require(mode in MODES and key in ROLES)
    if mode == "reference":
        return "w8+s8hx8", dict(codec="integer", row_bits=8, scale_bits=16)
    bits = 6 if key in SMALL else 8
    return f"w8+lr2.16.4q{bits}x8", dict(codec="lowrank", qmax=(1 << (bits-1))-1,
                                       rank_at_15=2, rank_at_16=4)


def hashes(files):
    return [(u, clock, sha256(data).hexdigest()) for u, clock, data in files]


def verify(pins, training, mode, evidence, originals):
    """Call with separately frozen training pins, format policy and ordered output pins."""
    core, optional = bind(pins, training)
    roles = tuple(core) + tuple(optional)
    require(tuple(evidence) == tuple(originals) == roles)
    verified = {}
    for key in roles:
        item = evidence[key]
        spec, codec = route(key, mode)
        identity = dict(role=key, ticket=pins[key]["ticket"], receipt=pins[key]["receipt"],
                        checkpoint=pins[key]["endpoint"], mask=MASKS[key.split("-")[1]],
                        format=spec, scorer=REV, size="Small" if key in SMALL else "Tiny")
        # Require the effective routes independently at each clock, even when
        # the configured preset string is correct. Both shifts use FP16 scales.
        expected = [dict(clock=c, slot=s, codec=codec, shifts=[264, 264])
                    for c, s in product(CLOCKS, (0, 2))]
        require(digest(item["identity"]) == digest(identity))
        require(digest(item["observed"]) == digest(expected))
        files = item["files"]
        require(tuple((u, c) for u, c, _ in files) == tuple(product(HISTORIES, CLOCKS)))
        require(all(type(data) is bytes and data for _, _, data in files))
        ordered = hashes(files)
        require(ordered == item["hashes"])
        # A digest supplied alongside swapped bytes is insufficient.
        stamp = digest([identity, expected, ordered])
        require(stamp == originals[key])
        verified[key] = stamp
    return verified


def issue(training, mode):
    """Fabricate the observer separately from the format policy in route()."""
    evidence, originals = {}, {}
    for key, row in training.items():
        small = row["size"] == "Small"
        if mode == "reference":
            spec = "w8+s8hx8"
            codec = dict(codec="integer", row_bits=8, scale_bits=16)
        else:
            spec = "w8+lr2.16.4q6x8" if small else "w8+lr2.16.4q8x8"
            codec = dict(codec="lowrank", qmax=31 if small else 127, rank_at_15=2, rank_at_16=4)
        endpoint = sha256(row["weights"]).hexdigest()
        identity = dict(role=key, ticket=row["verified"]["ticket"], receipt=row["verified"]["receipt"],
                        checkpoint=endpoint, mask=list(row["mask"]), format=spec,
                        scorer=REV, size=row["size"])
        observed = [dict(clock=c, slot=s, codec=codec.copy(), shifts=[264, 264])
                    for c in ("live", "boundary") for s in (0, 2)]
        files = [(u, c, f"invented/{endpoint}/{spec}/{u}/{c}".encode())
                 for u in HISTORIES for c in CLOCKS]
        evidence[key] = dict(identity=identity, observed=observed, files=files, hashes=hashes(files))
        originals[key] = digest([identity, observed, hashes(files)])
    return evidence, originals


def check():
    require(REV == "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090" and scorer_sources() == SOURCES)
    pins, training = invented()
    require(tuple(training) == ROLES)
    sets = {mode: issue(training, mode) for mode in MODES}
    accepted = faults = 0
    for mode, (clean, originals) in sets.items():
        other_mode = sets["lowrank" if mode == "reference" else "reference"][0]
        for extra in ((), DESCRIPTIVE[:1], DESCRIPTIVE[1:], DESCRIPTIVE):
            keys = REQUIRED + extra
            rows, blocks, expected = ({k: src[k] for k in keys} for src in (training, clean, originals))
            require(verify(pins, rows, mode, blocks, expected) == expected)
            accepted += 1
        for i, key in enumerate(ROLES):
            neighbor = clean[ROLES[i-1]]
            for fault in ("role", "ticket", "receipt", "checkpoint", "mask", "scorer",
                          "format", "card", "note", "shift", "slot", "clock", "precision",
                          "order", "swap", "relabel"):
                damaged = deepcopy(clean[key])
                meta, routes, files = damaged["identity"], damaged["observed"], damaged["files"]
                if fault in ("role", "ticket", "receipt", "checkpoint"):
                    meta[fault] = neighbor["identity"][fault]
                elif fault == "mask":
                    meta["mask"] = []
                elif fault == "scorer":
                    meta["scorer"] = "stale"
                elif fault == "format":
                    meta["format"] = "default"
                elif fault in ("card", "note"):
                    j = 0 if fault == "card" else 3
                    routes[j]["codec"] = other_mode[key]["observed"][j]["codec"].copy()
                elif fault == "shift":
                    routes[1]["shifts"][1] = 8
                elif fault == "slot":
                    routes[1]["slot"] = 0
                elif fault == "clock":
                    routes[2]["clock"] = "live"
                elif fault == "precision":
                    damaged = deepcopy(other_mode[key])
                elif fault == "order":
                    files.reverse()
                elif fault == "swap":
                    damaged["files"] = neighbor["files"].copy()
                else:
                    u, c, _ = files[0]
                    files[0] = (u, c, files[1][2])
                damaged["hashes"] = hashes(damaged["files"])
                require(damaged != clean[key])
                reject(verify, pins, training, mode, {**clean, key: damaged}, originals)
                faults += 1
    require(accepted == 8 and faults == 256)
    return dict(roles=len(ROLES), formats=len(sets), accepted=accepted,
                rejected=faults, scorer=REV, verdict=None)

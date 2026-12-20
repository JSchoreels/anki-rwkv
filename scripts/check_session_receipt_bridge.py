"""Bind two-pass verification results to comparison roles on isolated invented records."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from check_session_evidence import digest, require
from check_session_pair_pins import bind, REQUIRED, DESCRIPTIVE, MASKS, SMALL


def packet(key, verified, complete, launch, start, weights, authority):
    """Keep the original completion bytes and the reader's exact verification record."""
    require(key in REQUIRED and verified["arm"] == key and verified["verified_passes"] == 2)
    require(sha256(complete).hexdigest() == verified["receipt"] == authority["receipt"])
    require(launch["ticket"] == verified["ticket"] == authority["ticket"])
    require(launch["key"] == key and digest(launch) == authority["launch"])
    require(start == authority["start"] and verified["order_sha256"] == authority["order"])
    size = "Small" if key in SMALL else "Tiny"
    options = dict(launch["options"])
    arch = options["architecture"]
    require(arch["base"] == ("w64" if size == "Small" else "w64-c1-d2p1u1"))
    require(arch["zero_features"] == MASKS[key.split("-")[1]])
    options["architecture"] = arch["base"]
    return {"size": size, "mask": arch["zero_features"], "verified": verified,
            "start": start, "settings": [launch["source"], options],
            "pass": 2, "weights": weights, "complete": complete}


def check(issue):
    """The isolated producer supplies pins before verification, separate from the reader."""
    if not __debug__:
        raise RuntimeError("Assertions required")
    # Archived endpoints are unavailable in this test. Never invent a verified stock arm.
    pins = dict.fromkeys(DESCRIPTIVE)
    rows, arguments = {}, {}
    with TemporaryDirectory(prefix="session-bridge-") as directory:
        for i, key in enumerate(REQUIRED):
            root = Path(directory) / key / "root"
            authority, verify, read = issue(root, key, i)
            verified = verify()
            complete, launch, start, weights = read()
            args = (key, verified, complete, launch, start, weights, authority)
            row = packet(*args)
            require(row["complete"] is complete and row["verified"] is verified)
            pins[key], rows[key], arguments[key] = authority, row, args
        required, optional = bind(pins, rows)
        require(not optional and tuple(required) == REQUIRED)
        require(all(required[k] == pins[k]["endpoint"] for k in REQUIRED))

    rejected = 0

    def reject(fn, *args):
        nonlocal rejected
        try:
            fn(*args)
        except (ValueError, KeyError):
            rejected += 1
        else:
            raise AssertionError("Invalid handoff accepted")

    for i, key in enumerate(REQUIRED):
        _, verified, raw, launch, start, weights, pin = arguments[key]
        other = arguments[REQUIRED[i-1]]
        reject(packet, key, other[1], raw, launch, start, weights, pin)
        reject(packet, key, verified, other[2], launch, start, weights, pin)
        reject(packet, key, verified, raw, other[3], start, weights, pin)
        reject(packet, key, verified, raw, launch, start, weights, {})
        reject(packet, key, verified, raw, launch, "stale", weights, pin)
        reject(packet, key, verified, raw, launch, start, weights,
               {**pin, "order": "missing"})
        # A fresh local digest cannot authorize a reserialized document.
        altered = raw + b"\n"
        reject(packet, key, dict(verified, receipt=sha256(altered).hexdigest()),
               altered, launch, start, weights, pin)
        reject(bind, pins, {**rows, key: dict(rows[key], weights=other[5])})
    require(rejected == 48)
    return dict(bound=len(required), descriptive=len(optional), rejected=rejected)

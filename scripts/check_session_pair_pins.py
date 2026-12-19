"""Synthetic comparison manifest, downstream of independent two-pass verification."""
from copy import deepcopy
from hashlib import sha256
import json

from check_session_evidence import digest, require

# The eight endpoint roles are fixed by docs/session-selector/COMPARISONS.md.
REQUIRED = ("SM238-NONE", "SM238-HISTORY", "SM238-GAP", "SM238-BOTH",
            "SM239-NONE", "SM239-HISTORY")
DESCRIPTIVE = ("SM234-STOCK", "SM226-STOCK")
MASKS = {"NONE": [22, 24, 25, 26, 27, 28, 29], "HISTORY": [22, 24, 25, 26, 27],
         "GAP": [22, 25, 26, 27, 28, 29], "BOTH": [22, 25, 26, 27], "STOCK": [22]}
SMALL = REQUIRED[:4] + DESCRIPTIVE[:1]


def bind(pins, packets):
    """Pins come from a separate authority. Packets cannot supply their own pins."""
    require(set(pins) == set(REQUIRED + DESCRIPTIVE))
    require(set(REQUIRED) <= set(packets) <= set(pins))
    tickets, endpoints, settings = set(), set(), {}
    bound = {}
    for key in REQUIRED + DESCRIPTIVE:
        if key not in packets:
            continue
        pin = pins[key]
        row = packets[key]
        receipt = row["verified"]
        require(receipt["arm"] == key and receipt["verified_passes"] == 2)
        require(receipt["ticket"] == pin["ticket"] and receipt["ticket"] not in tickets)
        tickets.add(receipt["ticket"])
        raw = row["complete"]
        require(sha256(raw).hexdigest() == receipt["receipt"] == pin["receipt"])
        complete = json.loads(raw)
        require(complete["ticket"] == receipt["ticket"])
        passes = complete["evidence"]["passes"]
        require(len(passes) == 2 and row["pass"] == 2)
        require(passes[0]["master"] != passes[1]["master"])
        endpoint = sha256(row["weights"]).hexdigest()
        require(row["weights"] and endpoint == passes[1]["master"] == pin["endpoint"])
        require(endpoint not in endpoints)
        endpoints.add(endpoint)
        size = "Small" if key in SMALL else "Tiny"
        require(row["size"] == size and row["mask"] == MASKS[key.split("-")[1]])
        # Settings exclude the intentional input mask. Bind the initial state,
        # trainer, filtering, label weights, optimizer and both pass orders.
        identity = digest([row["start"], row["settings"], [p["order"] for p in passes]])
        require(identity == pin["identity"] == settings.setdefault(size, identity))
        bound[key] = endpoint
    return tuple({k: bound[k] for k in group if k in bound}
                 for group in (REQUIRED, DESCRIPTIVE))


def invented():
    from factory_live_train import SESSION_KEEP, session_architecture

    require(set(SESSION_KEEP) == set(REQUIRED))
    pins, packets = {}, {}
    for number, key in enumerate(REQUIRED + DESCRIPTIVE):
        size = "Small" if key in SMALL else "Tiny"
        mask = session_architecture(key)["zero_features"] if key in REQUIRED else [22]
        first, final = [(key + str(i)).encode() for i in (1, 2)]
        passes = [dict(master=sha256(blob).hexdigest(), order=digest(["order", i]))
                  for i, blob in enumerate((first, final), 1)]
        raw = json.dumps(dict(ticket=f"invented-{number}", evidence=dict(passes=passes))).encode()
        receipt = dict(arm=key, ticket=f"invented-{number}", verified_passes=2,
                       receipt=sha256(raw).hexdigest())
        start = digest([size, "padded"])
        options = dict(trainer="fixture", data="filtered-v2", seed=2026, grade=1,
                       optimizer="fresh-muon", carry=32768, head="instant")
        packets[key] = {"size": size, "mask": mask, "verified": receipt, "start": start,
                        "settings": options, "pass": 2, "weights": final, "complete": raw}
        pins[key] = dict(ticket=receipt["ticket"], receipt=receipt["receipt"],
                         endpoint=passes[1]["master"],
                         identity=digest([start, options, [p["order"] for p in passes]]))
    return pins, packets


def check():
    pins, rows = invented()
    core, full = bind(pins, rows)
    require(tuple(core) == REQUIRED and tuple(full) == DESCRIPTIVE)
    for keep in ((), DESCRIPTIVE[:1], DESCRIPTIVE[1:]):
        available = {k: rows[k] for k in REQUIRED + keep}
        require(bind(pins, available) == (core, {k: full[k] for k in keep}))

    rejected = 0

    def reject(altered, expected=pins):
        nonlocal rejected
        try:
            bind(expected, altered)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("Invalid comparison accepted")

    keys = REQUIRED + DESCRIPTIVE
    for i, key in enumerate(keys):
        if key in REQUIRED:
            reject({k: v for k, v in rows.items() if k != key})
        for other in keys[i+1:]:
            reject({**rows, key: rows[other], other: rows[key]})
        for fault in ("ticket", "arm", "stale", "partial", "pass", "weights",
                      "mask", "size", "start", "settings"):
            bad, expected = deepcopy(rows), deepcopy(pins)
            row = bad[key]
            if fault == "ticket":
                # Both pins and evidence agree on a duplicated ticket.
                row["verified"]["ticket"] = expected[key]["ticket"] = pins[keys[i-1]]["ticket"]
                complete = json.loads(row["complete"])
                complete["ticket"] = row["verified"]["ticket"]
                row["complete"] = json.dumps(complete).encode()
                row["verified"]["receipt"] = expected[key]["receipt"] = sha256(row["complete"]).hexdigest()
            elif fault == "arm":
                row["verified"]["arm"] = keys[i-1]
            elif fault == "stale":
                row["complete"] += b" "
                row["verified"]["receipt"] = sha256(row["complete"]).hexdigest()
            elif fault == "partial":
                row["verified"]["verified_passes"] = 1
            elif fault == "pass":
                row["pass"] = 1
            elif fault == "weights":
                row["weights"] = (key + "1").encode()
            elif fault == "mask":
                row["mask"] = row["mask"][1:]
            elif fault == "size":
                row["size"] = "Tiny" if key in SMALL else "Small"
            else:
                if fault == "start":
                    row["start"] = digest("wrong start")
                else:
                    row["settings"]["grade"] = .2
                # A valid per-arm pin still cannot excuse a cross-arm mismatch.
                orders = [p["order"] for p in json.loads(row["complete"])["evidence"]["passes"]]
                expected[key]["identity"] = digest([row["start"], row["settings"], orders])
            reject(bad, expected)
    require(rejected == 114)
    return dict(required=len(core), descriptive=len(full), availability=4, rejected=rejected)

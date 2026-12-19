"""Synthetic calibration by provenance. No real inputs or acceptance thresholds."""
from hashlib import sha256
import json

from check_session_evidence import calibration, reject, require
from session_join import encode
from session_recall import f32, recall_rows


def measure(manifest, packets, pins):
    """Use the independent event list and substitution flag for both arms and both clocks."""
    require(set(packets) == set(pins) == {"none", "history"} and manifest)
    result = {}
    for arm, payload in packets.items():
        require(sha256(payload).hexdigest() == pins[arm])
        groups = {clock: {k: [] for k in ("all", "original", "substituted")}
                  for clock in ("live", "boundary")}
        for expected, line in zip(manifest, payload.splitlines(), strict=True):
            user, review, card, previous, grade, flag, reason, live, boundary = json.loads(line)
            identity, labeled, benchmark = expected
            require(type(flag) is bool and (user, review, card, previous, grade, flag, reason) == identity)
            require((live is not None) == labeled and (boundary is not None) == (reason == "paired"))
            require(boundary is None or (labeled and benchmark and previous is not None))
            for clock, fields in (("live", live), ("boundary", boundary)):
                if fields is None:
                    continue
                again, raw, clipped = fields
                key = user, review, clock, grade
                obs, = recall_rows([key], [(*key, again, clipped)], clock)
                require(obs[-2] == raw)
                if benchmark:
                    row = ((user, review), clock, int(grade > 1), raw)
                    groups[clock]["all"].append(row)
                    groups[clock]["substituted" if flag else "original"].append(row)
        result[arm] = {clock: {k: (len(rows), *calibration(rows, clock)) if rows else (0, None, None)
                               for k, rows in cells.items()} for clock, cells in groups.items()}
    return result


def check():
    # Unequal histories. Original and substituted errors cancel in the pooled live bin.
    manifest = [
        ((9, 1, 4, None, 2, False, "new"), False, False),
        ((9, 2, 4, 1, 1, False, "paired"), True, True),
        ((3, 1, 6, None, 4, True, "new"), True, False),
        ((3, 2, 6, 1, 3, True, "paired"), True, True),
        ((3, 3, 7, None, 1, False, "new"), True, True),
        ((3, 4, 7, 3, 4, False, "overlap"), True, True),
    ]

    def packet(arm, items):
        def prob(p):
            return [1-p, p, f32(min(1-1e-5, max(1e-5, p)))]
        out = []
        for identity, labeled, _ in items:
            hit = identity[4] > 1
            q = identity[-1] == "paired"
            a = .5 if arm == "history" and q else float(hit)
            b = (.75 if hit else .25) if arm == "history" else float(hit)
            out.append(encode([*identity, prob(a) if labeled else None, prob(b) if q else None]))
        return b"".join(out)

    def evaluate(items, candidate):
        packets = dict(none=packet("none", items), history=candidate)
        return measure(items, packets, {k: sha256(v).hexdigest() for k, v in packets.items()})

    data = packet("history", manifest)
    result = evaluate(manifest, data)
    live, boundary = (result["history"][k] for k in ("live", "boundary"))
    require(live == dict(all=(4, 0., 0.), original=(3, 1/6, 1/6), substituted=(1, .5, .5)))
    require(boundary == dict(all=(2, 0., .25), original=(1, .25, .25), substituted=(1, .25, .25)))
    require(all(v[1:] == (0., 0.) for groups in result["none"].values() for v in groups.values()))
    original = [((*key[:5], False, key[6]), label, bench) for key, label, bench in manifest]
    empty = evaluate(original, packet("history", original))
    require(all(e["substituted"] == (0, None, None) for groups in empty.values() for e in groups.values()))
    reject(evaluate, manifest, packet("history", original))
    reject(evaluate, manifest, packet("history", manifest[::-1]))
    reject(evaluate, manifest, packet("history", manifest[:-1]))
    for index, value in [(0, 7), (4, 3), (5, True), (7, None), (8, None)]:
        rows = [json.loads(line) for line in data.splitlines()]
        rows[1][index] = value
        reject(evaluate, manifest, b"".join(map(encode, rows)))
    print("Synthetic calibration verified for both clocks and arms. Eight changed inputs rejected.")


if __name__ == "__main__":
    check()

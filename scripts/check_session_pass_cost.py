"""Account for two full passes on invented training receipts. No timing run."""
from copy import deepcopy
from math import isfinite

PRESENTATIONS = 579585986
LABELS = 503568522


def require(condition):
    if not condition:
        raise ValueError("Invalid training cost evidence")


def duration(value, *, positive=False):
    require(type(value) in (float, int) and isfinite(value))
    require(value > 0 if positive else value >= 0)
    return value


def account(rows):
    results = {}
    for queue, receipt in rows:
        ticket = queue["ticket"]
        require(type(ticket) is str and ticket and ticket not in results and ticket == receipt["ticket"])
        require(type(queue["exit_code"]) is int and queue["exit_code"] == 0)
        wait = duration(queue["waited_seconds"])
        occupancy = duration(queue["ran_seconds"], positive=True)
        passes = receipt["evidence"]["passes"]
        require(len(passes) == 2)
        seconds = []
        for i, record in enumerate(passes, 1):
            require(type(record["presentations"]) is int and record["presentations"] == PRESENTATIONS)
            require(record["labels"] == LABELS and record["updates"] == 22006)
            require(record["offset"] == i * 22006)
            seconds.append(duration(record["seconds"], positive=True))
        train = sum(seconds)
        require(train <= occupancy and isfinite(wait + occupancy))
        rates = [PRESENTATIONS / elapsed for elapsed in seconds]
        combined = 2 * PRESENTATIONS / train
        require(all(isfinite(rate) for rate in [*rates, combined]))
        results[ticket] = dict(wait=wait, occupied=occupancy, training=train,
                               residual=occupancy-train, elapsed=wait+occupancy,
                               per_pass=rates, combined=combined)
    require(results)
    return results


def check():
    # Normalized pass records include counts that must come from separate input verification.
    queue = dict(ticket="invented", exit_code=0, waited_seconds=600, ran_seconds=42000)
    passes = [dict(presentations=PRESENTATIONS, labels=LABELS, updates=22006,
                   offset=i * 22006, seconds=t) for i, t in enumerate((16000, 24000), 1)]
    receipt = dict(ticket="invented", evidence=dict(passes=passes))
    baseline = [(queue, receipt)]
    result = account(baseline)["invented"]
    require(result == dict(wait=600, occupied=42000, training=40000, residual=2000, elapsed=42600,
                           per_pass=[579585986/16000, 579585986/24000], combined=1159171972/40000))
    require(result["combined"] != sum(result["per_pass"]) / 2)
    require(result["combined"] != 2 * LABELS / 40000)
    rejected = 0

    def reject(rows):
        nonlocal rejected
        try:
            account(rows)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("Invalid receipt accepted")

    reject([])
    reject(baseline * 2)
    reject([(queue, dict(receipt, ticket="other"))])
    reject([(queue, dict(receipt, evidence=dict(passes=passes[:1])))])
    reject([(queue, dict(receipt, evidence=dict(passes=passes[::-1])))])
    for key, value in [("exit_code", 1), ("exit_code", None), ("waited_seconds", -1),
                       ("waited_seconds", float("nan")), ("ran_seconds", 39999),
                       ("ran_seconds", float("inf"))]:
        reject([({**queue, key: value}, receipt)])
    for i in range(2):
        for key, value in [("presentations", LABELS), ("updates", 22005), ("labels", PRESENTATIONS),
                           ("seconds", 0), ("seconds", -1), ("seconds", float("nan")),
                           ("seconds", float("inf"))]:
            bad = deepcopy(receipt)
            bad["evidence"]["passes"][i][key] = value
            reject([(queue, bad)])
    require(rejected == 25)
    return dict(passes=2, rejected=rejected, accounting=result)

"""WL01 second view: FSRS desired retention chosen so its retention on review answers equals SM-2's (actual or replay).

usage: python retention_match.py   (reads per_user.jsonl.gz next to this file, prints the table rows of RESULT.md)
"""
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def interp(x, xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    if x < xs[0] or x > xs[-1]:
        return None
    return float(np.interp(x, xs, ys))


def boot(v, n=2000):
    v = np.asarray(v)
    rng = np.random.default_rng(0)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), np.median(v)


rows = [json.loads(line) for line in gzip.open(HERE / "per_user.jsonl.gz", "rt")]
for ver in ("v0", "v1"):
    for ref in ("actual", "sm2_replay"):
        wr, mr = [], []
        for r in rows:
            v, f = r[ver], r[ver]["fsrs"]
            tgt = v[ref]["retention"]
            a = interp(tgt, f["retention"], f["answers"])
            m = interp(tgt, f["retention"], f["memorized"])
            if a is None:
                continue
            wr.append(a / v[ref]["answers"])
            mr.append(m / v[ref]["memorized"])
        print(ver, ref, len(wr), "workload %.3f [%.3f, %.3f] (%.3f)" % boot(wr),
              "memorized %.3f [%.3f, %.3f] (%.3f)" % boot(mr),
              "less work %.0f%%" % (100 * np.mean(np.array(wr) < 1)), "more memorized %.0f%%" % (100 * np.mean(np.array(mr) > 1)))

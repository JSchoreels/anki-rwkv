"""Read-out for design-clock.md. Equal weight per review; paired user bootstrap."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
A = Path("C:/Users/jonat/.codex/worktrees/sm231/anki-rwkv/artifacts/small-model/sm231/gpu")
N = Path(__file__).resolve().parent / "clock/gpu"
SRC = {"mix": (N, "mix"), "sm205": (A, "current"), "sm113": (A, "prior")}
CLK = ("stock", "live", "boundary")      # stock question time, controlled question time, previous answer
GAPS = ["0", "0.2", "0.5", "1", "2", "2.5", "3", "5", "10", "30", "60", "120"]


def one(k):
    out, base = {}, None
    for m, (d, a) in SRC.items():
        z = np.load(d / f"{a}-{k}.npz")
        y = z["y"].astype(float)
        if base is None: base = (z["keys"], y)
        assert np.array_equal(base[0], z["keys"]) and np.array_equal(base[1], y)
        for c in CLK:
            p = z[c].astype(float); q = np.clip(p, 1e-7, 1 - 1e-7)
            b = np.minimum((p * 10).astype(int), 9)
            out[m, c] = (-(y * np.log(q) + (1 - y) * np.log(1 - q)).sum(), np.bincount(b, p, 10), np.bincount(b, y, 10))
        if m != "sm113":
            P = np.stack([z["pool_" + g] for g in GAPS]); due = P < .82
            n = due.sum(1)
            out[m, "pool"] = (int((n != n[0]).any()), int(n.max() - n.min()), int((due[1:] != due[:-1]).sum()))
    return len(base[1]), out


with ThreadPoolExecutor(6) as ex:
    R = list(ex.map(one, range(723)))
n = np.array([r[0] for r in R], float); print("users", len(R), "reviews", int(n.sum()))
idx = np.random.default_rng(20261223).integers(0, 723, (10000, 723))
S = {(m, c): np.array([r[1][m, c][0] for r in R]) for m in SRC for c in CLK}
res = {}
for m in SRC:
    for c in CLK:
        p, y = (sum(r[1][m, c][i] for r in R) for i in (1, 2))
        res[f"{m} {c}"] = dict(logloss=S[m, c].sum() / n.sum(), bias=(p - y).sum() / n.sum(), ece=np.abs(p - y).sum() / n.sum())
        print(f"{m:6} {c:9}", {k: round(v, 6) for k, v in res[f'{m} {c}'].items()})
for a, b in (("mix", "sm205"), ("mix", "sm113"), ("sm205", "sm113")):
    for c in CLK:
        x, y = S[a, c], S[b, c]; d = 100 * (x[idx].sum(1) / y[idx].sum(1) - 1)
        eq = 100 * ((x / n).mean() / (y / n).mean() - 1)
        v = [100 * (x.sum() / y.sum() - 1), *np.percentile(d, [2.5, 97.5])]
        res[f"{a}-{b} {c}"] = v + [eq, int((x < y).sum())]
        print(f"{a} vs {b} {c:9} {v[0]:+.4f}% [{v[1]:+.4f}, {v[2]:+.4f}] equal-user {eq:+.4f}% better {int((x < y).sum())}/723")
for m in ("mix", "sm205"):
    q = np.array([r[1][m, "pool"] for r in R]); res[m + " pool"] = q.sum(0).tolist()
    print(m, "82% idle 0-120 s: users with a count change", q[:, 0].sum(), "| sum of ranges", q[:, 1].sum(), "| crossings", q[:, 2].sum())
(Path(__file__).resolve().parent / "gpu/readout-clock.json").write_text(json.dumps(res, indent=1, default=float))

"""SM248 read-out (design.md), on the CPU: readout.py tiny|small. Pooled LogLoss of RWKV-Instant, paired bootstrap over users, aggregates only -> gpu/readout-<size>.json
Tiny is also scored as the app uses it: 0.74 RWKV-Instant model + 0.26 two-head model on the logit, the MIT pair against the Anki pair."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; EV = Path("C:/Users/jonat/workspace/wt/sm246-run/work/mit-eval"); size = sys.argv[1]; N = dict(test=700, public=678)
TWO = dict(tiny="mit-tiny-e15-cool", small="mit-small-e6-cool")[size]; T = dict(io=f"mit-{size}-io-cool", two=TWO, aio=f"anki-{size}-io", atwo=f"anki-{size}")
clip = lambda p: np.clip(p.astype(float), 1e-5, 1 - 1e-5); lg = lambda p: np.log(clip(p) / (1 - clip(p))); mix = lambda a, b: 1 / (1 + np.exp(-(.74 * lg(a) + .26 * lg(b))))


def one(j):
    g, f = j; P = {}; ref = None
    for k, t in T.items():
        if not (EV / g / t / f).exists(): continue
        with np.load(EV / g / t / f) as z:
            if ref is None: ref = z["th"], z["y"]
            assert np.array_equal(ref[0], z["th"]) and np.array_equal(ref[1], z["y"]); P[k] = clip(z["instant"])
    if size == "tiny": P["pair"], P["apair"] = clip(mix(P["io"], P["two"])), clip(mix(P["aio"], P["atwo"]))
    y = ref[1] > 0; return g, dict(n=len(y), y=int(y.sum()), **{k: -np.where(y, np.log(p), np.log1p(-p)).sum() for k, p in P.items()}, **{"b_" + k: p.sum() for k, p in P.items()})


if __name__ == "__main__":
    jobs = [(g, p.name) for g in N for p in sorted((EV / g / T["io"]).glob("[0-9]*.npz"))]; R = {g: [] for g in N}
    with ProcessPoolExecutor(8) as ex: [R[g].append(d) for g, d in ex.map(one, jobs, chunksize=16)]
    out = {}; PAIRS = [("io", "aio"), ("pair", "apair"), ("io", "two"), ("pair", "io"), ("two", "atwo")]
    for g, rows in R.items():
        assert len(rows) == N[g]; A = {k: np.array([r[k] for r in rows], float) for k in rows[0]}; n = A["n"].sum(); i = np.random.default_rng(0).integers(0, len(rows), (5000, len(rows)))
        o = out[g] = dict(users=len(rows), reviews=int(n), logloss={k: round(A[k].sum() / n, 6) for k in A if "b_" + k in A}, bias={k[2:]: round((A[k].sum() - A["y"].sum()) / n, 5) for k in A if k[:2] == "b_"}, change={})
        for a, b in PAIRS:
            if a in A and b in A: d = 100 * (A[a][i].sum(1) / A[b][i].sum(1) - 1); o["change"][f"{a} vs {b}"] = [round(100 * (A[a].sum() / A[b].sum() - 1), 3), *np.percentile(d, (2.5, 97.5)).round(3).tolist(), f"{100 * np.mean(A[a] < A[b]):.0f}% of users better"]
        print(g, json.dumps(o, indent=1))
    (S / f"gpu/readout-{size}.json").write_text(json.dumps(dict(models=T, **out), indent=1))

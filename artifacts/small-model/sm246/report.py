"""SM246 read-out (design.md). Reads whatever sets are scored; writes gpu/report.json (aggregates only, groups of 10+ donors)."""
import json, os, sys
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; RUN = Path("C:/Users/jonat/workspace/wt/sm246-run"); EV = Path(os.environ.get("SM246_OUT", RUN / "work/eval")); SCHED = RUN / "data/sm246-sched"
L = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm246"; D = json.loads((L / "eval-users.json").read_text()); GROUP = {u: g for g in ("random", "fork") for u in D[g]}
SETS = [s for s in ("app", "s2025", "s2026") if (EV / s).exists() and (s == "app" or (S / f"gpu/eval-{s}.done").exists() or "--partial" in sys.argv)]
FORK = {p["user"] for p in json.loads((L / "eval-pick.json").read_text(encoding="utf-8")) if p["fork"]}; SCH = ("SM-2", "FSRS", "learning steps or unknown"); DAY = 86_400_000


def ll(p, y): p = np.clip(p.astype(float), 1e-5, 1 - 1e-5); return -np.where(y > 0, np.log(p), np.log1p(-p))


def scheduler(u, th, y):
    with np.load(SCHED / f"{u}.npz") as z: ids, fac, card, rat = z["id"], z["factor"], z["card"], z["rating"]
    r = th - 1; assert ((rat[r] > 1) == (y > 0)).all(), "rows do not line up"
    o = np.lexsort((np.arange(len(card)), card)); prev = np.full(len(card), -1); same = card[o][1:] == card[o][:-1]; prev[o[1:][same]] = o[:-1][same]
    q = prev[r]; assert (q >= 0).all(), "review without a previous answer"
    f = fac[q]; s = np.full(len(r), 2); s[f >= 1300] = 0; s[(f >= 100) & (f <= 1100)] = 1
    return s, (s == 1) & (ids[r] > ids[-1] - 30 * DAY)


rows = {}                                           # (population, slice) -> list of per-user {n, y, model: (loss, sum p)}
base = [set(f.name for f in (EV / s).glob("*/*.npz")) for s in SETS]; common = set.intersection(*base)
for pop in ("public", "donated"):
    for f in sorted((EV / SETS[0] / pop).glob("*.npz")):
        if f.name not in common: continue
        u, P, th = int(f.stem), {}, None
        for s in SETS:
            with np.load(EV / s / pop / f.name) as z:
                assert th is None or np.array_equal(th, z["th"]); th, y = z["th"], z["y"]; P.update({k: z[k] for k in z.files if k not in ("th", "y", "rating")})
        if not len(th) or not all(np.isfinite(p).all() for p in P.values()): continue
        cuts = {}
        if pop == "public": cuts["public users"] = np.ones(len(th), bool)
        else:
            s, recent = scheduler(u, th, y)
            if GROUP[u] == "random": cuts["donors"] = np.ones(len(th), bool)
            for i, n in enumerate(SCH): cuts["donors: " + n] = s == i
            cuts["last 30 days, FSRS range: " + ("uploaded from the fork" if u in FORK else "other donors")] = recent
            with np.load(SCHED / f"{u}-rwkv.npz") as z: on, cu = (z["instant"] | z["curve"])[th - 1], z["curve"][th - 1]     # added 2026-12-26 after the first pair
            cuts["last 30 days, RWKV on"] = recent & on; cuts["last 30 days, RWKV off"] = recent & ~on; cuts["last 30 days, RWKV-Curve on"] = recent & cu; cuts["last 30 days, only RWKV-Instant on"] = recent & on & ~cu
        E = {k: ll(p, y) for k, p in P.items()}
        for c, m in cuts.items():
            if m.any(): rows.setdefault(c, []).append(dict(n=int(m.sum()), y=float(y[m].sum()), **{k: (float(E[k][m].sum()), float(P[k][m].sum())) for k in P}))
models = [k for k in rows["public users"][0] if k not in ("n", "y")]; res = {"sets": SETS, "groups": {}, "changes": {}}
for c, R in rows.items():
    if len(R) < 10: continue
    n, y = sum(r["n"] for r in R), sum(r["y"] for r in R)
    res["groups"][c] = dict(users=len(R), reviews=n, recall=round(y / n, 4), logloss={k: round(sum(r[k][0] for r in R) / n, 5) for k in models}, predicted_minus_actual={k: round((sum(r[k][1] for r in R) - y) / n, 4) for k in models})


def change(c, new, old):
    R = rows[c]; a = np.array([[sum(r[k][0] for k in new) / len(new), sum(r[k][0] for k in old) / len(old)] for r in R]); i = np.random.default_rng(0).integers(0, len(a), (5000, len(a)))
    b = a[i].sum(1); d = 100 * (b[:, 0] / b[:, 1] - 1); t = a.sum(0); return dict(change=round(100 * (t[0] / t[1] - 1), 3), ci=np.percentile(d, [2.5, 97.5]).round(3).tolist(), better=int((a[:, 0] < a[:, 1]).sum()), users=len(a)), d


seeds = [s for s in ("2025", "2026") if "public" + s in models]; pairs = {}
if seeds:
    pairs["donated-trained vs public-trained, all seeds"] = (["donated" + s for s in seeds], ["public" + s for s in seeds])
    for s in seeds: pairs[f"donated vs public, seed {s}"] = (["donated" + s], ["public" + s])
    if len(seeds) == 2: pairs["seed noise: public 2026 vs 2025"] = (["public2026"], ["public2025"]); pairs["seed noise: donated 2026 vs 2025"] = (["donated2026"], ["donated2025"])
    for a in ("public", "donated"): pairs[f"{a}-trained vs today's Tiny"] = ([a + s for s in seeds], ["tiny-app"])
pairs["new Tiny vs today's Tiny"] = (["tiny-new"], ["tiny-app"]); pairs["new Small vs new Tiny"] = (["small-new"], ["tiny-new"])
for name, (a, b) in pairs.items():
    res["changes"][name] = {}; keep = {}
    for c in res["groups"]: res["changes"][name][c], keep[c] = change(c, a, b)
    if "donors" in keep: g = keep["donors"] - keep["public users"]; x = res["changes"][name]; x["donors minus public"] = dict(change=round(x["donors"]["change"] - x["public users"]["change"], 3), ci=np.percentile(g, [2.5, 97.5]).round(3).tolist())
(S / "gpu").mkdir(exist_ok=True); "SM246_OUT" in os.environ or (S / "gpu/report.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

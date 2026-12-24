"""SM243-PAIR (design-pair.md). score = GPU; report = read-out."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sm234-read"))
import run_read as R
G = H / "gpu"; ROWS = G / "rows-pair.jsonl"; T24 = "w8+lr2.16.4q8x8"; W = R.W; DUMP = H.parents[2] / "work/sm243-pair-dump"
SRC = {t: W / f"sm130/artifacts/small-model/sm130-{t}-dec2ep32k-p2/expertium/E89-F65e-F77a/master.pth" for t in ("io", "th")}
NEW = ("score-b", "SM243-MIXB") if sys.argv[1] == "report-b" else ("score", "SM243-MIX")          # second seed: same rules, alone
R.S, R.G, R.DUMP, R.CAP_MIN = H, G, DUMP, 45
if sys.argv[1] == "score":
    import hashlib
    assert hashlib.sha256(SRC["io"].read_bytes()).hexdigest() == "23f037282379199bd113a5297737c920fcbefd702b7b76eecc0095b8a31186a2"
    DUMP.mkdir(parents=True, exist_ok=True); call = R.subprocess.call

    def patched(cmd, **kw):
        cmd = list(cmd); cmd[cmd.index("--owner") + 1] = "sm243"; cmd[cmd.index("--purpose") + 1] = f"Tiny pair used by the app: scoring {tag} (SM243-PAIR)"
        kw["env"] = {a: b for a, b in kw["env"].items() if a != "SM179_INPUTS"}; return call(cmd, **kw)
    R.subprocess.call = patched
    for tag in SRC:
        R.MODELS[tag] = (R.TINY, SRC[tag]); key = f"{tag}/{T24}@e2s-query"
        for cap in (0.8, 0.92, 0.92):
            n = len(R.load(ROWS).get(key, {}))
            if n >= 723: break
            R.score(tag, T24, R.USERS, ROWS, 16 if n == 0 else 3, cap)
        R.log(f"{key}: {len(R.load(ROWS).get(key, {}))} of 723 users")
    R.log("PAIR DONE"); sys.exit(0)
rows = R.load(ROWS); users = json.load(open(H / "score/members.json"))["users"]; assert len(users) == 723
old = {r["user_id"]: r for r in map(json.loads, open(W / "best-rescore-run/artifacts/small-model/sm148/gpu/sm148-rows-732.jsonl", encoding="utf-8")) if r.get("label") == f"sm130-io-dec2ep32k-t99/{T24}@e2s-query" and "benchmark" in r}
b0, b1 = ([r[u]["benchmark"] for u in users] for r in (rows[f"io/{T24}@e2s-query"], old)); gap = 100 * (sum(b["instant"]["LogLoss"] * b["size"] for b in b0) / sum(b["instant"]["LogLoss"] * b["size"] for b in b1) - 1)
print(f"SM130io against its saved scores: pooled {gap:+.6f}%, largest user difference {max(abs(a['instant']['LogLoss'] - b['instant']['LogLoss']) for a, b in zip(b0, b1)):.1e}"); assert abs(gap) < 1e-3
logit = lambda p: np.log((p := np.clip(p.astype(float), 1e-7, 1 - 1e-7)) / (1 - p)); GRID = np.round(np.arange(.5, 1.001, .01), 2)


def one(i):
    u = users[i]; z = np.load(H / f"{NEW[0]}/{i:04d}-{NEW[1]}.npz"); k = z["allkeys"]; y = (z["allgrades"] > 1).astype(float); L = {"new": logit(z["all_live"])}
    for t in SRC:
        f, = DUMP.glob(f"{u}_{t}_{T24}@e2s-query.npz"); d = np.load(f); o = np.argsort(d["review_th"]); j = o[np.searchsorted(d["review_th"][o], k)]
        assert np.array_equal(d["review_th"][j], k); assert np.array_equal(d["y"][j], y); L[t] = logit(d["p_instant"][j])
    ll = lambda m: float((np.logaddexp(0, m) - y * m).sum())
    def bins(m): p = 1 / (1 + np.exp(-m)); return np.bincount(np.minimum((p * 10).astype(int), 9), p - y, 10)
    mix = lambda a, w: w * L[a] + (1 - w) * L["th"]
    return len(y), [ll(mix("new", w)) for w in GRID], [ll(mix("io", w)) for w in GRID], ll(mix("io", .69)), ll(mix("new", .69)), ll(L["new"]), bins(mix("io", .69)), [bins(mix("new", w)) for w in GRID], ll(L["io"])


with ThreadPoolExecutor(8) as ex: X = list(ex.map(one, range(723)))
n = np.array([x[0] for x in X], float); N = np.array([x[1] for x in X]); app = np.array([x[3] for x in X]); half = np.random.default_rng(1).permutation(723) < 361
pick = {}; best = np.empty(723); B = np.zeros(10)
for tr in (half, ~half):
    w = int(N[tr].sum(0).argmin()); pick[f"weight {len(pick)}"] = float(GRID[w]); best[~tr] = N[~tr, w]; B += sum(X[i][7][w] for i in np.flatnonzero(~tr))
idx = np.random.default_rng(0).integers(0, 723, (10000, 723))


def change(a, b=app): d = 100 * (a[idx].sum(1) / b[idx].sum(1) - 1); return [round(float(v), 4) for v in (100 * (a.sum() / b.sum() - 1), *np.percentile(d, [2.5, 97.5]))]


ece = (float(abs(B).sum() / n.sum()), float(abs(sum(x[6] for x in X)).sum() / n.sum()))
res = dict(weights=pick, new_pair=change(best), better=int((best < app).sum()), fixed_069=change(np.array([x[4] for x in X])), new_alone=change(np.array([x[5] for x in X])), app_alone=change(np.array([x[8] for x in X])), app_best_weight=float(GRID[np.array([x[2] for x in X]).sum(0).argmin()]), ece_new_vs_app=ece)
res["passed"] = res["new_pair"][0] <= -.05 and res["new_pair"][2] < 0 and ece[0] - ece[1] <= 5e-4
print(json.dumps(res, indent=1)); (G / f"readout-pair{NEW[0][5:]}.json").write_text(json.dumps(res, indent=1))

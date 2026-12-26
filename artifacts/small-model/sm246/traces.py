"""Which RWKV traces survive in campaign uploads? Aggregates only."""
import json, sqlite3, tempfile, collections, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import eval_donors as E
def one(p):
    d = p["donor"]; t = Path(tempfile.mkdtemp()); out = None
    try:
        for kk, (_, sq, _, _) in enumerate(E.inv.entry_sources(d["paths"][-1], t, "z")):
            if kk != d["subs"][-1]: continue
            con = sqlite3.connect(f"file:{Path(sq).as_posix()}?mode=ro&immutable=1", uri=True)
            try: rows = con.execute("select data, ivl from cards where data like '{%'").fetchall()
            except sqlite3.OperationalError: rows = []
            con.close(); keys = collections.Counter(); r = []; fast = 0
            for s, ivl in rows:
                try: v = json.loads(s)
                except ValueError: continue
                keys.update(k for k in v if k in ("s", "s_int", "s_fast", "d", "decay", "dr", "review_step_secs", "rwkv_reset_after", "lrt"))
                if v.get("s_int") and v.get("s"): r.append((v["s"], v["s_int"], v.get("s_fast") or 0, v.get("decay") or 0, ivl))
            out = (len(rows), keys, np.array(r, float).reshape(-1, 5))
    finally: shutil.rmtree(t, ignore_errors=True)
    return p["fork"], out
if __name__ == "__main__":
    P = E.J(E.L / "eval-pick.json"); P = [p for p in P if p["fork"]] + [p for p in P if not p["fork"]][:150]
    with ProcessPoolExecutor(4) as ex: R = [x for x in ex.map(one, P, chunksize=4) if x[1]]
    for f in (True, False):
        X = [o for g, o in R if g == f]; K = sum((o[1] for o in X), collections.Counter()); print("fork uploads" if f else "other uploads", len(X), "cards with data", sum(o[0] for o in X), dict(K)); A = [o[2] for o in X if len(o[2])]
        if A:
            B = np.concatenate(A); q = B[:, 0] / B[:, 1]; print("   donors with s and s_int", len(A), "| share of cards with s = s_int within 1%", round(float((abs(q - 1) < .01).mean()), 3), "| s/s_int quantiles", np.quantile(q, [.01, .1, .5, .9, .99]).round(2), "| with s_fast", round(float((B[:, 2] > 0).mean()), 3), "| donors where over 5% differ", sum((abs(a[:, 0] / a[:, 1] - 1) > .01).mean() > .05 for a in A))

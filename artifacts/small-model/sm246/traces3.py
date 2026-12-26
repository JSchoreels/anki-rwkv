"""Without FSRS-7 parameters: under FSRS, s is a smooth function of (s_int, s_fast, d) inside a preset, so near-identical states have near-identical s. RWKV's s does not follow it.
gap = |log s - median log s of the 5 nearest states|, only where those states are really close. Aggregates only."""
import json, sqlite3, tempfile, shutil, collections, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import eval_donors as E
def one(p):
    d = p["donor"]; t = Path(tempfile.mkdtemp()); out = []
    try:
        for kk, (_, sq, _, _) in enumerate(E.inv.entry_sources(d["paths"][-1], t, "z")):
            if kk != d["subs"][-1]: continue
            con = sqlite3.connect(f"file:{Path(sq).as_posix()}?mode=ro&immutable=1", uri=True)
            try:
                dk = E.dtd.read_decks(con.cursor()); home = dict(zip(dk["id"].tolist(), dk["preset"].tolist()))
                rows = con.execute("select case when odid=0 then did else odid end, data from cards where data like '%s_int%'").fetchall()
            except sqlite3.OperationalError: rows = []
            G = collections.defaultdict(list)
            for did, s in rows:
                try: v = json.loads(s)
                except ValueError: continue
                if all(v.get(k) for k in ("s", "s_int", "s_fast", "d", "lrt")): G[home.get(did)].append((v["s"], v["s_int"], v["s_fast"], v["d"], v["lrt"]))
            con.close()
            for r in G.values():
                a = np.array(r, float)
                if len(a) < 200: continue
                X = np.c_[np.log(a[:, 1]), np.log(a[:, 2]), a[:, 3] / 3]; q, i = cKDTree(X).query(X, 6); L = np.log(a[:, 0]); near = q[:, 5] < .05
                out.append(np.c_[abs(L - np.median(L[i[:, 1:]], 1))[near], a[near, 4]])
    finally: shutil.rmtree(t, ignore_errors=True)
    return np.concatenate(out) if out else np.zeros((0, 2))
if __name__ == "__main__":
    P = [p for p in E.J(E.L / "eval-pick.json") if p["fork"]]
    with ProcessPoolExecutor(4) as ex: A = [a for a in ex.map(one, P, chunksize=4) if len(a) >= 200]
    B = np.concatenate(A); print("donors usable", len(A), "of", len(P), "| cards with close matches", len(B)); print("gap quantiles", np.quantile(B[:, 0], [.1, .25, .5, .75, .9, .99]).round(4))
    print("gap histogram", dict(zip(("<0.01", "<0.03", "<0.1", "<0.3", "more"), np.histogram(B[:, 0], [0, .01, .03, .1, .3, 99])[0].tolist())))
    sh = np.array([(a[:, 0] > .1).mean() for a in A]); print("donors by share of cards with gap > 0.1:", dict(zip(("0-1%", "1-5%", "5-20%", "20-50%", "50-90%", "90%+"), np.histogram(sh, [0, .01, .05, .2, .5, .9, 1.01])[0].tolist())))
    age = np.concatenate([(a[:, 1].max() - a[:, 1]) / 86400 for a in A])
    for lo, hi in ((0, 7), (7, 30), (30, 90), (90, 180), (180, 365), (365, 9999)):
        m = (age >= lo) & (age < hi); print(f"last review {lo}-{hi} days before the upload: {m.sum()} cards, gap > 0.1 in {100 * (B[m, 0] > .1).mean():.1f}%")

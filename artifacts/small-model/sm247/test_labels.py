"""SM247: ease value and RWKV setting of every review of the 700 test donors (design.md read-out 3). Local files only; stdout is aggregate only."""
import json, os, shutil, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import mit_data as M
import eval_donors as E, labels as B
E.SCHED = Path("C:/Users/jonat/workspace/wt/sm246-run/data/sm247-sched"); S, L = M.S, M.L; D = E.dtd
def one(job):
    p, fs = job; t = Path(tempfile.mkdtemp()); fac = []
    try:
        for path, k in zip(p["donor"]["paths"], p["donor"]["subs"]):
            for kk, (_, sq, _, _) in enumerate(E.inv.entry_sources(path, t, f"y{k}")):
                if kk == k: fac.append(D.extract_arrays(sq)[0][["id", "factor"]])
    finally: shutil.rmtree(t, ignore_errors=True)
    f = np.concatenate(fac); f = f[np.unique(f["id"], return_index=True)[1]]; u = p["user"]
    show = pd.read_parquet(S.DATA_SHOW / f"revlogs/user_id={u}/data.parquet"); ans = pd.read_parquet(S.DATA_ANSWER / f"revlogs/user_id={u}/data.parquet"); ids = (show["review_time"] + show["duration"]).reindex(ans.index).to_numpy(); at = np.searchsorted(f["id"], ids); assert (f["id"][at] == ids).all()
    E.SCHED.mkdir(parents=True, exist_ok=True); np.savez_compressed(E.SCHED / f"{u}.npz", id=ids, factor=f["factor"][at].astype(np.int32), card=ans["card_id"].to_numpy(), rating=ans["rating"].to_numpy())
    p["fork"] = False; r = B.one((p, fs)); return r[2], r[3]
if __name__ == "__main__":
    A = {f: os.path.join(r, f) for r, _, fs in os.walk("D:/Dropbox/Collection Archive") for f in fs}; T = set(M.J(L / "groups.json")["test"]); J = []
    for p in M.J(L / "pick.json"):
        if p["user"] in T: n = list(dict.fromkeys(Path(x).name for x in p["donor"]["paths"])); J.append((p, [A[x] for x in n if x in A] or list(dict.fromkeys(p["donor"]["paths"]))))
    with ProcessPoolExecutor(5) as ex: R = np.array(list(ex.map(one, J, chunksize=4)))
    print("LABELS DONE", len(R), "test donors | RWKV-Curve on", int(R[:, 0].sum()), "| RWKV-Instant on", int(R[:, 1].sum()))

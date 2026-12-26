"""RWKV labels for the evaluation donors, from the ARCHIVED ORIGINAL uploads (read only): per card, the RWKV mode of its preset at the newest upload, and whether its last answer was scheduled by RWKV-Curve (stored S90 not explained by the preset's FSRS-7). -> sm246-sched/<user>-rwkv.npz (local, never committed); stdout is aggregate only."""
import collections, json, os, shutil, sqlite3, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import eval_donors as E
from traces2 import recall
from traces4 import f255
def one(job):
    p, fs = job; t = Path(tempfile.mkdtemp()); best = None
    try:
        for f in fs:
            for _, sq, _, _ in E.inv.entry_sources(f, t, "o"):
                con = sqlite3.connect(f"file:{Path(sq).as_posix()}?mode=ro&immutable=1", uri=True)
                try:
                    last = con.execute("select max(id) from revlog").fetchone()[0] or 0
                    if best and last <= best[0]: continue
                    pre = {}
                    for i, c in con.execute("select id, config from deck_config"):
                        try: j = json.loads(f255(bytes(c or b"")) or b"{}")
                        except ValueError: j = {}
                        r = {**(j.get("jschoreels.fsrs") or {}), **(j.get("jschoreels.rwkv") or {})}; pre[int(i)] = (bool(r.get("rwkv_review_enabled")), bool(r.get("rwkv_review_instant_order_enabled")), r.get("fsrs_params_7"))
                    dk = E.dtd.read_decks(con.cursor()); home = dict(zip(dk["id"].tolist(), dk["preset"].tolist())); C = {}
                    for cid, did, s in con.execute("select id, case when odid=0 then did else odid end, data from cards"):
                        cu, ins, w = pre.get(home.get(did), (False, False, None)); mis = False
                        if w and len(w) >= 34 and s and "s_int" in s:
                            try: v = json.loads(s)
                            except ValueError: v = {}
                            if all(v.get(k) for k in ("s", "s_int", "s_fast", "d")): mis = abs(float(recall(np.array(w), *(np.array([v[k]], float) for k in ("s", "s_int", "s_fast", "d")))[0]) - .9) > .01
                        C[cid] = (cu, ins, mis)
                    best = (last, C)
                except sqlite3.OperationalError: pass
                finally: con.close()
    finally: shutil.rmtree(t, ignore_errors=True)
    C = best[1] if best else {}
    ids, cards = [], []
    for path, k in zip(p["donor"]["paths"], p["donor"]["subs"]):          # review id -> card id from the files the donor was built from
        t = Path(tempfile.mkdtemp())
        try:
            for kk, (_, sq, _, _) in enumerate(E.inv.entry_sources(path, t, "c")):
                if kk == k: rev = E.dtd.extract_arrays(sq)[0]; ids.append(rev["id"]); cards.append(rev["cid"])
        finally: shutil.rmtree(t, ignore_errors=True)
    i, c = np.concatenate(ids), np.concatenate(cards); i, at = np.unique(i, return_index=True); c = c[at]
    with np.load(E.SCHED / f"{p['user']}.npz") as z: x = z["id"]
    a = np.searchsorted(i, x); assert (i[a] == x).all(); L = np.array([C.get(q, (False, False, False)) for q in c[a].tolist()], bool).reshape(-1, 3)
    np.savez_compressed(E.SCHED / f"{p['user']}-rwkv.npz", curve=L[:, 0], instant=L[:, 1], trace=L[:, 2]); return p["fork"], bool(C), bool(L[:, 0].any()), bool(L[:, 1].any()), bool(L[:, 2].any())
if __name__ == "__main__":
    A = {f: os.path.join(r, f) for r, _, fs in os.walk("D:/Dropbox/Collection Archive") for f in fs}; J = []
    for p in E.J(E.L / "eval-pick.json"): n = [Path(x).name for x in p["donor"]["paths"]]; J.append((p, [A[x] for x in dict.fromkeys(n) if x in A] or list(dict.fromkeys(p["donor"]["paths"]))))
    with ProcessPoolExecutor(5) as ex: R = np.array(list(ex.map(one, J, chunksize=4)))
    for f in (1, 0): m = R[:, 0] == f; print("fork uploads" if f else "other uploads", int(m.sum()), "| settings read", int(R[m, 1].sum()), "| RWKV-Curve on", int(R[m, 2].sum()), "| RWKV-Instant on", int(R[m, 3].sum()), "| cards last scheduled by RWKV-Curve", int(R[m, 4].sum()))

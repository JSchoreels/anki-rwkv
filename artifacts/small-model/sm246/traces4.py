"""RWKV evidence in the ARCHIVED ORIGINAL uploads (read only): preset switches from other['jschoreels.rwkv'], and the exact FSRS-7 test per card. Aggregates only."""
import collections, json, os, shutil, sqlite3, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import eval_donors as E
from traces2 import recall
def f255(b):
    i, r = 0, None
    def vi(i):
        v = s = 0
        while True:
            x = b[i]; i += 1; v |= (x & 127) << s; s += 7
            if x < 128: return v, i
    while i < len(b):
        k, i = vi(i); w = k & 7
        if w == 0: _, i = vi(i)
        elif w == 1: i += 8
        elif w == 5: i += 4
        else:
            n, i = vi(i); r = b[i:i + n] if k >> 3 == 255 else r; i += n
    return r
def one(job):
    user, f = job; t = Path(tempfile.mkdtemp()); K = collections.Counter(); out = []; on = set()
    try:
        _, sq, _, _ = next(iter(E.inv.entry_sources(f, t, "o"))); con = sqlite3.connect(f"file:{Path(sq).as_posix()}?mode=ro&immutable=1", uri=True)
        try:
            pre = {}
            for i, c in con.execute("select id, config from deck_config"):
                try: j = json.loads(f255(bytes(c or b"")) or b"{}")
                except ValueError: j = {}
                r = j.get("jschoreels.rwkv") or {}; K.update(f"{k}={v}" if isinstance(v, bool) else k for k, v in r.items()); pre[int(i)] = (r, (j.get("jschoreels.fsrs") or {}).get("fsrs_params_7"))
            dk = E.dtd.read_decks(con.cursor()); home = dict(zip(dk["id"].tolist(), dk["preset"].tolist())); G = collections.defaultdict(list)
            for did, s in con.execute("select case when odid=0 then did else odid end, data from cards where data like '%s_int%'"):
                try: v = json.loads(s)
                except ValueError: continue
                if all(v.get(k) for k in ("s", "s_int", "s_fast", "d", "lrt")): G[home.get(did)].append((v["s"], v["s_int"], v["s_fast"], v["d"], v["lrt"]))
            for k, rows in G.items():
                r, w = pre.get(k, ({}, None)); a = np.array(rows, float)
                if w and len(w) >= 34: out.append(np.c_[recall(np.array(w), a[:, 0], a[:, 1], a[:, 2], a[:, 3]), a[:, 4], np.full(len(a), 1.0 if any(v is True and "enabled" in q and "review_enabled" in q for q, v in r.items()) else 0.0)])
        except sqlite3.OperationalError: pass
        con.close()
    except Exception as e: K["error " + type(e).__name__] += 1
    finally: shutil.rmtree(t, ignore_errors=True)
    return user, K, np.concatenate(out) if out else np.zeros((0, 3))
if __name__ == "__main__":
    A = {f: os.path.join(r, f) for r, _, fs in os.walk("D:/Dropbox/Collection Archive") for f in fs}; P = [p for p in E.J(E.L / "eval-pick.json") if p["fork"]]
    J = [(p["user"], A[n]) for p in P if (n := Path(p["donor"]["paths"][-1]).name) in A]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, J, chunksize=4))
    D = collections.Counter(); [D.update(set(k)) for _, k, _ in R]; print("donors", len(R), "| donors per setting:", dict(D.most_common(28)))
    X = [a for *_, a in R if len(a) >= 50]; B = np.concatenate(X); e = abs(B[:, 0] - .9); print("exact test: donors", len(X), "cards", len(B), dict(zip(("<0.0005", "<0.002", "<0.01", "<0.03", "<0.1", "more"), np.histogram(e, [0, .0005, .002, .01, .03, .1, 2])[0].tolist())))
    age = np.concatenate([(a[:, 1].max() - a[:, 1]) / 86400 for a in X])
    for z in (1, 0):
        for lo, hi in ((0, 30), (30, 90), (90, 365), (365, 9999)):
            m = (B[:, 2] == z) & (age >= lo) & (age < hi)
            if m.any(): print("RWKV switch on" if z else "RWKV switch off", f"| last review {lo}-{hi} days before the upload: {m.sum()} cards, {100 * (e[m] > .01).mean():.1f}% not explained by FSRS")

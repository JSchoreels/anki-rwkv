"""Cards whose displayed stability is not the FSRS-7 S90 of their stored FSRS state were last scheduled by RWKV (rwkv_s90). Aggregates only."""
import json, sqlite3, struct, tempfile, shutil, collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import eval_donors as E
def params(blob):
    """Packed float list of field 52 (fsrs_params_7)."""
    i, out = 0, None
    def vi(i):
        v = s = 0
        while True:
            b = blob[i]; i += 1; v |= (b & 127) << s; s += 7
            if b < 128: return v, i
    while i < len(blob):
        t, i = vi(i); w = t & 7
        if w == 0: _, i = vi(i)
        elif w == 1: i += 8
        elif w == 5: i += 4
        else:
            n, i = vi(i)
            if t >> 3 == 52 and n % 4 == 0: out = np.array(struct.unpack(f"<{n // 4}f", blob[i:i + n]))
            i += n
    return out
def recall(w, t, s, f, d):
    d = d.clip(1, 10); a = -(w[23] * f ** (w[33] - .3)).clip(.01, .95); r1 = (1 + (np.exp(np.minimum(np.log(w[25]) / a, 60)) - 1) * t / f) ** a
    b = -min(max(w[24], .01), .95); r2 = (1 + (w[26] ** (1 / b) - 1) * np.exp((d - 5) * (w[32] - .3)) * t / s) ** b
    x, y = w[27] * f ** -w[29], w[28] * s ** w[30] * np.exp((d - 5) * (w[31] - .5)); return (x * r1 + y * r2) / (x + y)
def one(p):
    d = p["donor"]; t = Path(tempfile.mkdtemp()); out = []; n7 = 0
    try:
        for kk, (_, sq, _, _) in enumerate(E.inv.entry_sources(d["paths"][-1], t, "z")):
            if kk != d["subs"][-1]: continue
            con = sqlite3.connect(f"file:{Path(sq).as_posix()}?mode=ro&immutable=1", uri=True)
            try:
                pre = {int(i): params(bytes(c or b"")) for i, c in con.execute("select id, config from deck_config")}; dk = E.dtd.read_decks(con.cursor()); home = dict(zip(dk["id"].tolist(), dk["preset"].tolist()))
                rows = con.execute("select case when odid=0 then did else odid end, data, ivl, id from cards where data like '%s_int%'").fetchall()
            except sqlite3.OperationalError: rows, pre = [], {}
            G = collections.defaultdict(list)
            for did, s, ivl, cid in rows:
                try: v = json.loads(s)
                except ValueError: continue
                if all(v.get(k) for k in ("s", "s_int", "s_fast", "d")): G[home.get(did)].append((v["s"], v["s_int"], v["s_fast"], v["d"], v.get("lrt") or 0, ivl))
            n7 = sum(w is not None and len(w) >= 34 for w in pre.values())
            for k, r in G.items():
                w = pre.get(k)
                if w is not None and len(w) >= 34: a = np.array(r, float); out.append(np.c_[recall(w, a[:, 0], a[:, 1], a[:, 2], a[:, 3]), a[:, 4], a[:, 0], a[:, 5]])
            con.close()
    finally: shutil.rmtree(t, ignore_errors=True)
    return p["user"], n7, np.concatenate(out) if out else np.zeros((0, 4))
if __name__ == "__main__":
    P = [p for p in E.J(E.L / "eval-pick.json") if p["fork"]]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, P, chunksize=4))
    A = [a for *_, a in R if len(a)]; B = np.concatenate(A); e = abs(B[:, 0] - .9); print("donors", len(P), "| with FSRS-7 parameters", sum(n > 0 for _, n, _ in R), "| usable", len(A), "| cards", len(B))
    print("|recall(s) - 0.9| histogram", dict(zip(("<0.001", "<0.003", "<0.01", "<0.03", "<0.1", "more"), np.histogram(e, [0, .001, .003, .01, .03, .1, 2])[0].tolist())))
    sh = np.array([(abs(a[:, 0] - .9) > .01).mean() for a in A]); print("share of mismatching cards per donor, histogram", dict(zip(("0-1%", "1-5%", "5-20%", "20-50%", "50-90%", "90%+"), np.histogram(sh, [0, .01, .05, .2, .5, .9, 1.01])[0].tolist())))
    now = np.concatenate([np.full(len(a), a[:, 1].max()) for a in A]); age = (now - B[:, 1]) / 86400
    for lo, hi in ((0, 7), (7, 30), (30, 90), (90, 180), (180, 365), (365, 9999)):
        m = (age >= lo) & (age < hi) & (B[:, 1] > 0); print(f"last review {lo}-{hi} days before the upload: {m.sum()} cards, mismatch {100 * (e[m] > .01).mean():.1f}%")

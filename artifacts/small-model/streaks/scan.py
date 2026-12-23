"""Leftover-signal scan (SIGNAL-SCAN): does a signal known before the answer predict the model's error on held-out users?
Correction = one logit offset per (signal bin x predicted-recall bin), fitted on half the users, judged on the other half."""
import json, os, sys, time
os.environ.update(OMP_NUM_THREADS="1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); D = ROOT / "artifacts/factory-page/codex/approved/SM238-SCORE"
A, B = ROOT / "data/anki-revlogs-10k-original-20261011", ROOT / "data/anki-revlogs-10k"
USERS = json.load(open(D / "members.json"))["users"]
CAT = {"weekday", "last two grades", "hour from the quietest hour"}


def near(rank, r, t, ncards, K, day):              # mean last error of the K cards created just before and after; the same within a day
    last = [None] * (ncards + 2 * K); when = [0.0] * (ncards + 2 * K); o1 = []; o2 = []; nan = float("nan"); side = [j for j in range(-K, K + 1) if j]
    for c, e, now in zip((rank + K).tolist(), r.tolist(), t.tolist()):
        s = s2 = 0.0; n = n2 = 0
        for d in side:
            v = last[c + d]
            if v is not None:
                s += v; n += 1
                if now - when[c + d] < day: s2 += v; n2 += 1
        o1.append(s / n if n else nan); o2.append(s2 / n2 if n2 else nan)
        if e == e: last[c] = e; when[c] = now
    return np.array(o1), np.array(o2)


def ewma(x, g, ng, w):                             # per group, strictly before the current row; unknown errors are skipped
    m = [None] * ng; o = []; nan = float("nan")
    for v, k in zip(x.tolist(), g.tolist()):
        c = m[k]; o.append(nan if c is None else c)
        if v == v: m[k] = v if c is None else c + (v - c) / w
    return np.array(o)


def user(i):
    u = USERS[i]; z = np.load(D / f"{i:04d}-SM238-NONE.npz"); k = z["allkeys"] - 1
    a = pd.read_parquet(A / f"revlogs/user_id={u}"); b = pd.read_parquet(B / f"revlogs/user_id={u}", columns=["review_time"]).reindex(a.index)
    cf = A / f"cards/user_id={u}"                  # some users have no card table: then no note or deck is known
    c = pd.read_parquet(cf).set_index("card_id") if cf.exists() else pd.DataFrame(dict(note_id=[], deck_id=[]), dtype=float)
    n = len(a); g = a.rating.to_numpy(); assert (g[k] == z["allgrades"]).all()
    p = np.clip(z["all_live"], 1e-5, 1 - 1e-5); y = g[k] > 1; r = np.full(n, np.nan); r[k] = y - p
    t = b.review_time.to_numpy().astype(float); day = a.day_offset.to_numpy(); card, _ = pd.factorize(a.card_id, sort=True)
    note = pd.factorize(a.card_id.map(c.note_id).fillna(-1 - a.card_id))[0]; deck = pd.factorize(a.card_id.map(c.deck_id).fillna(-1))[0]
    zero = np.zeros(n, np.int64); nc = card.max() + 1; ld = np.log(np.clip(a.duration.to_numpy(), 200, 60000.0)); f = {}
    hr = (t // 3600000 % 24).astype(int); q = np.bincount(hr, minlength=24); q3 = q + np.roll(q, 1) + np.roll(q, -1)
    f["hour from the quietest hour"] = (hr - q3.argmin()) % 24; f["weekday"] = day % 7
    new = np.r_[True, np.diff(day) > 0]; st = np.maximum.accumulate(np.where(new, np.arange(n), 0)); gap = np.r_[0, np.diff(day)]
    f["days off before today"] = gap[st]; f["answers today"] = np.arange(n) - st
    size = np.diff(np.r_[np.flatnonzero(new), n]); prev = pd.Series(size).shift(1).ewm(span=10).mean().to_numpy()
    f["answers today vs usual"] = np.log((np.arange(n) - st + 1) / prev[np.cumsum(new) - 1])
    speed = ld - ewma(ld, zero, 1, 200.0); f["speed of the previous answer"] = np.r_[np.nan, speed[:-1]]; f["speed of the last 10 answers"] = ewma(speed, zero, 1, 10.0)
    s = pd.DataFrame(dict(c=card, sp=speed, g=g, r=r, i=np.arange(n), t=t, e=np.maximum(a.elapsed_seconds.to_numpy(), 1.0))); G = s.groupby("c")
    f["answer speed on this card last time"] = G.sp.shift(1).to_numpy(); f["last two grades"] = (G.g.shift(1).fillna(0) * 5 + G.g.shift(2).fillna(0)).to_numpy()
    f["reviews of this card"] = G.cumcount().to_numpy(); s["l"] = (g == 1) * 1.0; f["lapses of this card"] = (s.groupby("c").l.cumsum() - s.l).to_numpy()
    f["time since this card"] = np.log(s.e.to_numpy()); f["time vs previous interval"] = np.log(s.e / G.e.shift(1)).to_numpy(); f["answers since this card"] = np.log(s.i - G.i.shift(1)).to_numpy()
    f["model error on this card"] = ewma(r, card, nc, 3.0); f["model error on this note"] = ewma(r, note, note.max() + 1, 3.0); f["model error in this deck"] = ewma(r, deck, deck.max() + 1, 50.0)
    f["model error today"] = ewma(r, np.cumsum(new) - 1, int(new.sum()), 30.0)
    f["errors on cards created nearby"], f["errors on nearby cards, last 24 h"] = near(card, r, t, nc, 3, 86400000.0)
    return np.column_stack([v[k] for v in f.values()]).astype(np.float32), np.log(p / (1 - p)).astype(np.float32), y, np.full(len(k), i, np.int16), list(f)


def main():
    t0 = time.time()
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(user, range(len(USERS)), chunksize=4))
    names = R[0][4]; X, off, Y, U = (np.concatenate([r[j] for r in R]) for j in range(4)); del R; nu = len(USERS)
    print(len(Y), "answers,", len(names), f"signals, {time.time() - t0:.0f} s", flush=True)
    half = np.random.default_rng(1).permutation(nu) < nu // 2; tr = half[U]; Y = Y.astype(np.float32)
    pb = np.digitize(off, np.quantile(off[::50], np.linspace(0, 1, 11)[1:-1])).astype(np.int32)
    def loss(b, m):
        out = np.empty(len(Y), np.float32)
        for T in (tr, ~tr):
            d = np.zeros(m); o, yy, bb = off[T], Y[T], b[T]
            for _ in range(6):
                q = 1 / (1 + np.exp(-(o + d[bb].astype(np.float32)))); d += (np.bincount(bb, yy - q, m) - d * 5) / (np.bincount(bb, q * (1 - q), m) + 5)
            v = off[~T] + d[b[~T]].astype(np.float32); out[~T] = np.logaddexp(0, v) - Y[~T] * v
        return np.bincount(U, out, nu)
    base = loss(pb, 10); idx = np.random.default_rng(0).integers(0, nu, (5000, nu)); res = []
    for j, name in enumerate(names):
        x = X[:, j]; ok = np.isfinite(x)
        if name in CAT: b = np.where(ok, x, 0).astype(np.int32); m = int(b.max()) + 1
        else:
            e = np.unique(np.quantile(x[ok][::50], np.linspace(0, 1, 21)[1:-1])); b = np.where(ok, np.digitize(x, e), len(e) + 1).astype(np.int32); m = len(e) + 2
        l = loss(b * 10 + pb, m * 10); d = 100 * (l[idx].sum(1) / base[idx].sum(1) - 1)
        res.append((100 * (l.sum() / base.sum() - 1), *np.percentile(d, [2.5, 97.5]), int((l < base).sum()), name))
    for r in sorted(res): print(f"{r[0]:+.4f}% [{r[1]:+.4f}, {r[2]:+.4f}] better {r[3]:3d}/{nu}  {r[4]}")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__": main()

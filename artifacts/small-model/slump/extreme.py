"""SLUMP, exploratory variant written AFTER the main result: fast = 18+ of 20 Again at half the usual time; slow = z <= -4 at 0.7x; normal = z <= -4 at any speed; clicking = 19+ of 20 the same pass button at a quarter of the usual time.
Rules fixed before any result. Saved show-time RWKV-Instant predictions of Anki Small's two-head model (sm118), 700 test donors, CPU, aggregates only.
  session   answers less than 20 minutes apart
  window    20 labelled answers in a row in one session. z = sum(recalled - predicted) / sqrt(sum p(1-p)). speed = answer time / the person's own usual time
            (log ratio, corrected for predicted recall and outcome, against their previous ~300 answers)
  slump     z <= -3. fast: at most 0.6x the usual time; slow: at least 1.5x; normal: between
  clicking  at least 19 of 20 answers the same passing button at 0.4x the usual time or less
  chance    the same detector on outcomes drawn from the model's own predictions, same cards and times
Test: a card failed in a slump, at its next labelled answer on a LATER day: recalled minus predicted, against the same person's other failed cards.
Not trying -> remembered better than predicted. Clicking through -> passed cards remembered worse than predicted."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
S = Path(__file__).resolve().parent; W = Path("C:/Users/jonat/workspace/wt"); EV = W / "sm246-run/work/mit-eval/test/anki-small"; SC = W / "sm246-run/data/sm247-sched"
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data/mit-donors-20261226-answer-time/revlogs"); N = 20; KINDS = ("fast", "slow", "normal", "clicking")


def detect(t, dur, p, y, rating):
    """Arrays of the labelled answers in order. Returns flags per answer and kind, plus z and speed at each window's last answer."""
    n = len(t); ses = np.cumsum(np.r_[True, np.diff(t) > 20 * 60_000]); ld = np.log(np.clip(dur, 300, 60_000)); X = np.c_[np.ones(n), 1 - p, (rating == 1)]
    prev = lambda v: pd.Series(v).ewm(halflife=300, min_periods=100).mean().shift(1).to_numpy()
    b = np.linalg.lstsq(X, ld, rcond=None)[0]; r = ld - X @ b; rel = r - prev(r)      # one global fit per person for the effect of difficulty and outcome; the level is past-only
    roll = lambda v: np.r_[np.full(N - 1, np.nan), np.convolve(v, np.ones(N), "valid")] if n >= N else np.full(n, np.nan)
    same = np.r_[np.zeros(N - 1, bool), ses[N - 1:] == ses[:n - N + 1]] if n >= N else np.zeros(n, bool)
    z = roll(y - p) / np.sqrt(roll(p * (1 - p))); sp = np.exp(roll(np.nan_to_num(rel)) / N); sp[~np.isfinite(rel)] = np.nan; top = np.max([roll((rating == k).astype(float)) for k in (2, 3, 4)], 0)
    again = roll((rating == 1).astype(float)); fin = np.isfinite(sp); ends = dict(fast=same & (again >= 18) & (sp <= .5), slow=same & (z <= -4) & (sp <= .7), normal=same & (z <= -4) & fin, clicking=same & (top >= 19) & (sp <= .25)); out = {}
    for k, e in ends.items(): c = np.zeros(n + 1); i = np.flatnonzero(e); np.add.at(c, i - N + 1, 1); np.add.at(c, i + 1, -1); out[k] = np.cumsum(c)[:n] > 0
    return out, z, sp, ses, ends


def episodes(f): return int((np.diff(np.r_[0, f.astype(int)]) == 1).sum())


def one(u):
    with np.load(EV / f"{u}.npz") as z: th, y, p = z["th"], z["y"].astype(float), np.clip(z["instant"].astype(float), 1e-4, 1 - 1e-4)
    with np.load(SC / f"{u}.npz") as z: t, card, rat = z["id"], z["card"], z["rating"]
    q = pq.read_table(DATA / f"user_id={u}/data.parquet", columns=["card_id", "day_offset", "duration", "rating"]); assert np.array_equal(q["card_id"].to_numpy(), card) and np.array_equal(q["rating"].to_numpy(), rat)
    r = th - 1; t, card, rat, day, dur = t[r], card[r], rat[r], q["day_offset"].to_numpy()[r], q["duration"].to_numpy()[r]; assert ((rat > 1) == (y > 0)).all()
    if len(t) < 500 or np.median(dur) < 300: return None
    F, z, sp, ses, _ = detect(t, dur, p, y, rat); g = np.random.default_rng(u); ys = (g.random(len(p)) < p).astype(float); rs = np.where(ys > 0, np.where(rat > 1, rat, 3), 1); C = detect(t, dur, p, ys, rs)[0]
    o = np.lexsort((np.arange(len(t)), card)); nx = np.full(len(t), -1); a, b = o[:-1], o[1:]; m = card[a] == card[b]; nx[a[m]] = b[m]      # next labelled answer of the card
    later = nx.copy()
    for _ in range(12):
        s = (later >= 0) & (day[later] == day); later[s] = nx[later[s]]
    later[(later >= 0) & (day[later] == day)] = -1; anyf = F["fast"] | F["slow"] | F["normal"] | F["clicking"]; R = dict(n=len(t), sessions=int(ses[-1]), months=(t[-1] - t[0]) / 86_400_000 / 30.4)
    for k in KINDS: R[f"ep_{k}"], R[f"ch_{k}"], R[f"an_{k}"] = episodes(F[k]), episodes(C[k]), int(F[k].sum())
    ok = later >= 0; T = lambda s: [int(s.sum()), float((y[later[s]] - p[later[s]]).sum()), float(y[later[s]].sum()), float((p[later[s]] * (1 - p[later[s]])).sum())]
    for w, res in (("fail", rat == 1), ("pass", rat > 1)):
        for k in KINDS: R[f"{w}_{k}"] = T(ok & res & F[k])
        R[f"{w}_other"] = T(ok & res & ~anyf)
    return R


def main():
    us = sorted(int(f.stem) for f in EV.glob("[0-9]*.npz")); lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    with ProcessPoolExecutor(4) as ex: rows = [r for r in ex.map(one, us[:lim], chunksize=4) if r]
    n = len(rows); g = np.random.default_rng(0); I = g.integers(0, n, (4000, n)); s = lambda k: np.array([r[k] for r in rows], float); out = dict(donors=n, answers=int(s("n").sum()), sessions=int(s("sessions").sum()), kinds={}, later={})
    for k in KINDS:
        e, c = s(f"ep_{k}"), s(f"ch_{k}"); out["kinds"][k] = dict(episodes=int(e.sum()), by_chance=int(c.sum()), donors_with_one=round(float((e > 0).mean()), 3), share_of_answers=round(s(f"an_{k}").sum() / s("n").sum(), 5), per_active_year=round(float(e.sum() / s("months").sum() * 12), 2))
    for w in ("fail", "pass"):
        B = s(f"{w}_other")
        for k in (*KINDS, "other"):
            A = s(f"{w}_{k}"); m = A[:, 0].sum(); gap = lambda A: 100 * A[..., 1].sum(-1) / np.maximum(A[..., 0].sum(-1), 1); d = dict(cards=int(m), recalled=round(100 * A[:, 2].sum() / max(m, 1), 2), gap=round(float(gap(A)), 2), gap_ci=np.percentile(gap(A[I]), (2.5, 97.5)).round(2).tolist())
            if k != "other":      # against the same person's other cards: their own gap, weighted by their flagged cards
                own = B[:, 1] / np.maximum(B[:, 0], 1); D = lambda i: 100 * (A[i, 1] - A[i, 0] * own[i]).sum(-1) / np.maximum(A[i, 0].sum(-1), 1); d.update(vs_own=round(float(D(np.arange(n))), 2), vs_own_ci=np.percentile(D(I), (2.5, 97.5)).round(2).tolist())
            out["later"][f"{w}_{k}"] = d
    print(json.dumps(out, indent=1).replace("\n   ", " ")); (S / f"extreme{'-' + str(lim) if lim else ''}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()

"""WL01: SM-2-era workload and memorized vs an FSRS-6 counterfactual at equal memorized.

Per user (one JSON file per user under --out, resumable):
  1. load the SM-2-era segment (review_time < 2022-09-01 UTC), card learning phases, behaviour stats;
  2. fit FSRS-6 (same formulas and bounds as py-fsrs 6.3.4) on all SM-2-era rows (theta_all) and on two
     disjoint random card halves (theta_A, theta_B), plus a 3-parameter logistic recalibration of theta_B
     on half B's outcomes (logit R, log(1+t));
  3. actual SM-2 metrics (workload, true retention, memorized under each truth model);
  4. simulate, on a random card subset (cards are independent: no daily limits), the same cards with the same
     learning phases, graduation days, study days and retirement days, scheduled by FSRS at a grid of desired
     retentions and by a default SM-2 rule (replay), outcomes drawn from the truth model:
       V0 in-model:  scheduler theta_all, truth theta_all;
       V1 cross-fit: scheduler theta_A,   truth theta_B + recalibration.
Matching (equal memorized / equal workload) and tables are done by aggregate.py.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF_MS = 1661990400000  # 2022-09-01 00:00 UTC
DAY_MS = 86400000
CAP_MS = 60000  # duration cap for seconds/day
DR_GRID = tuple(float(x) for x in os.environ["WL01_DR_GRID"].split(",")) if os.environ.get("WL01_DR_GRID") else (0.70, 0.75, 0.80, 0.83, 0.86, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99)
EVAL_STEP = 5  # memorized is averaged over every 5th day of the window (5 is coprime with 7)
MAX_SIM_CARDS = 4000
FIT_MAX_CARDS = 6000
FIT_MAX_LEN = 32
FIT_ITERS = 150
FIT_LR = 0.1
S_MIN, S_MAX, D_MIN, D_MAX = 0.001, 36500.0, 1.0, 10.0
BIG = 1 << 40

DEFAULT_W = np.array([0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796,
                      1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542])
LOWER = np.array([S_MIN] * 4 + [1.0, 0.001, 0.001, 0.001, 0.0, 0.0, 0.001, 0.001, 0.001, 0.001, 0.0, 0.0, 1.0,
                                0.0, 0.0, 0.0, 0.1])
UPPER = np.array([100.0] * 4 + [10.0, 4.0, 4.0, 0.75, 4.5, 0.8, 3.5, 5.0, 0.25, 0.9, 4.0, 1.0, 6.0, 2.0, 2.0,
                                0.8, 0.8])


# ----------------------------------------------------------------------------------------- FSRS-6 (numpy)

def factor(w):
    return 0.9 ** (-1.0 / w[20]) - 1.0


def curve(w, t, s):
    return (1.0 + factor(w) * t / s) ** (-w[20])


def init_state(w, r):
    s = np.clip(w[r - 1], S_MIN, S_MAX)
    d = np.clip(w[4] - np.exp(w[5] * (r - 1)) + 1.0, D_MIN, D_MAX)
    return s, d


def next_state(w, s, d, t, r):
    """FSRS-6 update for arrays: t days since the previous answer (0 = same day), rating r in 1..4."""
    R = curve(w, t, s)
    hp = np.where(r == 2, w[15], 1.0)
    eb = np.where(r == 4, w[16], 1.0)
    s_rec = s * (1.0 + np.exp(w[8]) * (11.0 - d) * s ** (-w[9]) * (np.exp((1.0 - R) * w[10]) - 1.0) * hp * eb)
    s_fail = np.minimum(w[11] * d ** (-w[12]) * ((s + 1.0) ** w[13] - 1.0) * np.exp((1.0 - R) * w[14]),
                        s / np.exp(w[17] * w[18]))
    sinc = np.exp(w[17] * (r - 3.0 + w[18])) * s ** (-w[19])
    s_st = s * np.where(r >= 2, np.maximum(sinc, 1.0), sinc)
    s_new = np.where(t == 0, s_st, np.where(r == 1, s_fail, s_rec))
    d0_easy = w[4] - np.exp(w[5] * 3.0) + 1.0
    d_new = d + (10.0 - d) * (-w[6] * (r - 3.0)) / 9.0
    d_new = w[7] * d0_easy + (1.0 - w[7]) * d_new
    return np.clip(s_new, S_MIN, S_MAX), np.clip(d_new, D_MIN, D_MAX)


def interval(w, s, dr):
    ivl = s / factor(w) * (dr ** (-1.0 / w[20]) - 1.0)
    return np.clip(np.rint(ivl), 1, 36500).astype(np.int64)


class Truth:
    """Outcome model: FSRS-6 parameters plus an optional logistic recalibration a + b logit(R) + c log(1+t)."""

    def __init__(self, w, recal=None):
        self.w, self.recal = w, recal

    def prob(self, t, s):
        return self.recal_r(curve(self.w, t, s), t)

    def recal_r(self, r, t):
        if self.recal is None:
            return r
        a, b, c = self.recal
        rc = np.clip(r, 1e-6, 1 - 1e-6)
        z = a + b * np.log(rc / (1 - rc)) + c * np.log1p(t)
        return np.where(t == 0, 1.0, 1.0 / (1.0 + np.exp(-z)))


# ----------------------------------------------------------------------------------------- data

def load_user(root, user):
    d = pd.read_parquet(Path(root) / "revlogs" / f"user_id={user}" / "data.parquet",
                        columns=["card_id", "day_offset", "rating", "state", "duration", "review_time"])
    last_ms = int(d.review_time.max())
    post_cards = np.unique(d.card_id[d.review_time >= CUTOFF_MS].to_numpy())
    pre = d[d.review_time < CUTOFF_MS]
    if pre.empty:
        return None
    pre = pre.sort_values(["card_id", "review_time"], kind="stable")
    cid = pre.card_id.to_numpy()
    day = pre.day_offset.to_numpy().astype(np.int64)
    day -= day.min()
    n_days = int(day.max()) + 1
    rating = pre.rating.to_numpy().astype(np.int64)
    state = pre.state.to_numpy().astype(np.int64)
    dur = np.minimum(pre.duration.to_numpy().astype(np.float64), CAP_MS) / 1000.0
    start = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
    length = np.diff(np.r_[start, cid.size])
    first_ok = state[start] == 0
    # keep only cards whose segment starts with the learning-start row (all should)
    keep_rows = np.repeat(first_ok, length)
    if not first_ok.all():
        cid, day, rating, state, dur = cid[keep_rows], day[keep_rows], rating[keep_rows], state[keep_rows], dur[keep_rows]
        start = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
        length = np.diff(np.r_[start, cid.size])
    card_of_row = np.repeat(np.arange(start.size), length)
    pos = np.arange(cid.size) - start[card_of_row]
    delta = np.zeros(cid.size, np.int64)
    delta[1:] = day[1:] - day[:-1]
    delta[pos == 0] = -1
    is_rev = (state == 2) | (state == 4)
    # learning phase = rows before the first review-state row
    first_rev = np.full(start.size, BIG, np.int64)
    np.minimum.at(first_rev, card_of_row[is_rev], pos[is_rev])
    graduated = first_rev < BIG
    n_learn = np.where(graduated, first_rev, length)
    last_learn_row = start + n_learn - 1
    grad_day = day[last_learn_row]
    last_learn_rating = rating[last_learn_row]
    card_last_day = day[start + length - 1]
    in_learn = pos < n_learn[card_of_row]
    learn_secs = np.bincount(card_of_row, weights=dur * in_learn, minlength=start.size)
    long_after = (last_ms - CUTOFF_MS) >= 365 * DAY_MS
    alive_post = np.isin(cid[start], post_cards)
    retire = np.where(alive_post | (not long_after), n_days, card_last_day + 1)
    study = np.zeros(n_days, bool)
    study[np.unique(day)] = True
    # behaviour on review-state answers
    rev_fail = is_rev & (rating == 1)
    rev_pass = is_rev & (rating > 1)
    n_fail, n_pass = int(rev_fail.sum()), int(rev_pass.sum())
    pr = np.array([(rev_pass & (rating == k)).sum() for k in (2, 3, 4)], float)
    relearn = state == 3
    beh = dict(p_hge=(pr / max(pr.sum(), 1)).tolist(), relearn_extra=float(relearn.sum() / max(n_fail, 1)),
               dur_pass=float(dur[rev_pass].mean()) if n_pass else 0.0,
               dur_fail=float(dur[rev_fail].mean()) if n_fail else 0.0,
               dur_relearn=float(dur[relearn].mean()) if relearn.any() else 0.0)
    return dict(cid=cid, day=day, rating=rating, state=state, dur=dur, delta=delta, start=start, length=length,
                card_of_row=card_of_row, pos=pos, is_rev=is_rev, graduated=graduated, n_learn=n_learn,
                grad_day=grad_day, last_learn_rating=last_learn_rating, learn_secs=learn_secs, retire=retire,
                study=study, n_days=n_days, beh=beh, long_after=bool(long_after),
                retired_share=float((retire < n_days).mean()))


def subset(u, cards):
    """Restrict a loaded user to a sorted array of card indices (rows re-gathered)."""
    rows = np.concatenate([np.arange(u["start"][c], u["start"][c] + u["length"][c]) for c in cards]) if len(cards) else np.array([], np.int64)
    out = {k: u[k] for k in ("n_days", "study", "beh", "long_after")}
    for k in ("cid", "day", "rating", "state", "dur", "delta", "pos", "is_rev"):
        out[k] = u[k][rows]
    length = u["length"][cards]
    out["length"] = length
    out["start"] = np.r_[0, np.cumsum(length)[:-1]].astype(np.int64)
    out["card_of_row"] = np.repeat(np.arange(len(cards)), length)
    for k in ("graduated", "n_learn", "grad_day", "last_learn_rating", "learn_secs", "retire"):
        out[k] = u[k][cards]
    return out


# ----------------------------------------------------------------------------------------- replay (numpy)

def replay(w, u):
    """Run FSRS-6 over each card's actual rows. Returns per-row S, D after the answer and R before it."""
    n = u["cid"].size
    S, D, Rp = np.empty(n), np.empty(n), np.full(n, np.nan)
    start, length = u["start"], u["length"]
    order = np.argsort(-length, kind="stable")
    st, ln = start[order], length[order]
    s, d = init_state(w, u["rating"][st])
    S[st], D[st] = s, d
    for k in range(1, int(ln.max()) if ln.size else 0):
        m = int(np.searchsorted(-ln, -k, side="left"))  # cards with length > k
        idx = st[:m] + k
        s, d = s[:m], d[:m]
        t = u["delta"][idx].astype(float)
        Rp[idx] = curve(w, t, s)
        s, d = next_state(w, s, d, t, u["rating"][idx])
        S[idx], D[idx] = s, d
    return S, D, Rp


def segment_memorized(eval_days, seg_a, seg_b, seg_day, seg_s, truth, n_days):
    """Sum over segments [a,b) of truth.prob(d - seg_day, s) on eval days d (multiples of EVAL_STEP)."""
    first = ((seg_a + EVAL_STEP - 1) // EVAL_STEP) * EVAL_STEP
    cnt = np.maximum(0, (seg_b - first + EVAL_STEP - 1) // EVAL_STEP)
    total = np.zeros(n_days)
    if cnt.sum() == 0:
        return total
    for chunk in np.array_split(np.arange(seg_a.size), max(1, int(cnt.sum() // 5_000_000) + 1)):
        c = cnt[chunk]
        rep = np.repeat(chunk, c)
        off = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        dd = first[rep] + off * EVAL_STEP
        total += np.bincount(dd, weights=truth.prob((dd - seg_day[rep]).astype(float), seg_s[rep]), minlength=n_days)
    return total


def actual_memorized(u, truth, S_rows, learn_only=False):
    """Per-day memorized sum (eval days only) from the actual history; learn_only keeps learning-phase segments
    of graduated cards (ending at the graduation day) and all segments of never-graduated cards."""
    day, cor, pos = u["day"], u["card_of_row"], u["pos"]
    # last answer of each (card, day) is the event
    ev = np.r_[(cor[1:] != cor[:-1]) | (day[1:] != day[:-1]), True]
    if learn_only:
        ev &= (pos < u["n_learn"][cor]) | ~u["graduated"][cor]
    idx = np.flatnonzero(ev)
    c = cor[idx]
    a = day[idx]
    nxt = np.r_[a[1:], 0]
    same = np.r_[c[1:] == c[:-1], False]
    end = np.where(same, nxt, u["retire"][c])
    if learn_only:
        end = np.where(u["graduated"][c] & ~same, u["grad_day"][c], end)
        # learning events of graduated cards: the last one ends at grad_day (sim takes over there)
        end = np.where(u["graduated"][c], np.minimum(end, u["grad_day"][c]), end)
    end = np.minimum(end, u["retire"][c])
    return segment_memorized(None, a, end, a, S_rows[idx], truth, u["n_days"])


# ----------------------------------------------------------------------------------------- fitting (torch)

def fit_fsrs(u, cards, seed=0, iters=FIT_ITERS):
    import torch
    rng = np.random.default_rng(seed)
    if cards.size > FIT_MAX_CARDS:
        cards = np.sort(rng.choice(cards, FIT_MAX_CARDS, replace=False))
    start = u["start"][cards]
    length = np.minimum(u["length"][cards], FIT_MAX_LEN)
    order = np.argsort(-length, kind="stable")
    st, ln = start[order], length[order]
    L = int(ln.max())
    steps = []
    n_lab = 0
    for k in range(1, L):
        m = int(np.searchsorted(-ln, -k, side="left"))
        idx = st[:m] + k
        t = u["delta"][idx].astype(np.float32)
        r = u["rating"][idx]
        lab = t >= 1
        n_lab += int(lab.sum())
        steps.append((m, torch.from_numpy(t), torch.from_numpy(r), torch.from_numpy(lab),
                      torch.from_numpy((r > 1).astype(np.float32))))
    if n_lab < 50:
        return DEFAULT_W.copy(), float("nan"), n_lab
    r0 = torch.from_numpy(u["rating"][st])
    w = torch.tensor(DEFAULT_W, dtype=torch.float32, requires_grad=True)
    lo, hi = torch.tensor(LOWER, dtype=torch.float32), torch.tensor(UPPER, dtype=torch.float32)
    opt = torch.optim.Adam([w], lr=FIT_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)

    def loss_fn():
        s = w[r0 - 1].clamp(S_MIN, S_MAX)
        d = (w[4] - torch.exp(w[5] * (r0 - 1)) + 1).clamp(D_MIN, D_MAX)
        fac = 0.9 ** (-1.0 / w[20]) - 1.0
        d0e = w[4] - torch.exp(w[5] * 3.0) + 1.0
        tot = 0.0
        for m, t, r, lab, y in steps:
            s, d = s[:m], d[:m]
            R = (1 + fac * t / s) ** (-w[20])
            Rl = R[lab].clamp(1e-6, 1 - 1e-6)
            yl = y[lab]
            tot = tot - (yl * torch.log(Rl) + (1 - yl) * torch.log(1 - Rl)).sum()
            hp = torch.where(r == 2, w[15], torch.ones_like(R))
            eb = torch.where(r == 4, w[16], torch.ones_like(R))
            s_rec = s * (1 + torch.exp(w[8]) * (11 - d) * s ** (-w[9]) * (torch.exp((1 - R) * w[10]) - 1) * hp * eb)
            s_fail = torch.minimum(w[11] * d ** (-w[12]) * ((s + 1) ** w[13] - 1) * torch.exp((1 - R) * w[14]),
                                   s / torch.exp(w[17] * w[18]))
            sinc = torch.exp(w[17] * (r - 3.0 + w[18])) * s ** (-w[19])
            s_st = s * torch.where(r >= 2, sinc.clamp(min=1.0), sinc)
            s = torch.where(t == 0, s_st, torch.where(r == 1, s_fail, s_rec)).clamp(S_MIN, S_MAX)
            dn = d + (10 - d) * (-w[6] * (r - 3.0)) / 9
            d = (w[7] * d0e + (1 - w[7]) * dn).clamp(D_MIN, D_MAX)
        return tot / n_lab

    best, best_w = float("inf"), DEFAULT_W.copy()
    for _ in range(iters):
        opt.zero_grad()
        loss = loss_fn()
        if not torch.isfinite(loss):
            break
        if loss.item() < best:
            best, best_w = loss.item(), w.detach().double().numpy().copy()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            w.copy_(torch.maximum(torch.minimum(w, hi), lo))
    with torch.no_grad():
        final = loss_fn().item()
    if final < best:
        best, best_w = final, w.detach().double().numpy().copy()
    return np.clip(best_w, LOWER, UPPER), best, n_lab


def fit_recal(R, t, y):
    """Logistic recalibration z = a + b logit(R) + c log(1+t), Newton iterations from (0,1,0)."""
    Rc = np.clip(R, 1e-6, 1 - 1e-6)
    X = np.stack([np.ones_like(R), np.log(Rc / (1 - Rc)), np.log1p(t)], 1)
    beta = np.array([0.0, 1.0, 0.0])
    for _ in range(25):
        p = 1 / (1 + np.exp(-(X @ beta)))
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(3)
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


# ----------------------------------------------------------------------------------------- simulation

def simulate(u, truth, sched_w, same, rng):
    """Arms 0..len(DR_GRID)-1: FSRS at each DR; last arm: default SM-2 rule. Returns per-arm counts and
    the per-eval-day memorized of graduated cards (learning-phase part added by the caller)."""
    A = len(DR_GRID) + 1
    n = u["graduated"].size
    dr = np.array(DR_GRID)
    beh = u["beh"]
    p_cum = np.cumsum(beh["p_hge"])
    use_relearn = beh["relearn_extra"] > 0.5
    # state at graduation from the actual learning phase
    tw = truth.w
    last_row = u["start"] + u["n_learn"] - 1
    S_l, D_l, _ = replay_learning(tw, u)
    St = np.tile(S_l, (A, 1)); Dt = np.tile(D_l, (A, 1))
    if same:
        Ss, Ds = St, Dt
    else:
        S2, D2, _ = replay_learning(sched_w, u)
        Ss = np.tile(S2, (A, 1)); Ds = np.tile(D2, (A, 1))
    g = u["grad_day"].astype(np.int64)
    retire = u["retire"].astype(np.int64)
    grad = u["graduated"]
    last = np.tile(g, (A, 1))
    ivl = np.empty((A, n), np.int64)
    ivl[:-1] = interval(sched_w, Ss[:-1], dr[:, None])
    ivl[-1] = np.where(u["last_learn_rating"] == 4, 4, 1)
    ease = np.full(n, 2.5)
    due = last + ivl
    due[:, ~grad] = BIG
    due[due >= retire[None, :]] = BIG
    n_rev = np.zeros(A); n_fail = np.zeros(A); n_pass = np.zeros(A)
    memo = np.zeros((A, u["n_days"]))
    study = u["study"]
    for d in range(u["n_days"]):
        if study[d]:
            ai, ci = np.nonzero(due <= d)
            if ai.size:
                t = (d - last[ai, ci]).astype(float)
                s_t, d_t = St[ai, ci], Dt[ai, ci]
                p = truth.prob(t, s_t)
                ok = rng.random(ai.size) < p
                rr = np.where(ok, 2 + np.searchsorted(p_cum, rng.random(ai.size) * p_cum[-1], side="right"), 1)
                rr = np.minimum(rr, 4)
                s_n, d_n = next_state(tw, s_t, d_t, t, rr)
                if use_relearn:
                    f = rr == 1
                    if f.any():
                        s_n[f], d_n[f] = next_state(tw, s_n[f], d_n[f], np.zeros(f.sum()), np.full(f.sum(), 3))
                St[ai, ci], Dt[ai, ci] = s_n, d_n
                if not same:
                    s_s, d_s = next_state(sched_w, Ss[ai, ci], Ds[ai, ci], t, rr)
                    if use_relearn:
                        f = rr == 1
                        if f.any():
                            s_s[f], d_s[f] = next_state(sched_w, s_s[f], d_s[f], np.zeros(f.sum()), np.full(f.sum(), 3))
                    Ss[ai, ci], Ds[ai, ci] = s_s, d_s
                    s_sched = s_s
                else:
                    s_sched = s_n
                n_rev += np.bincount(ai, minlength=A)
                n_fail += np.bincount(ai[rr == 1], minlength=A)
                new = np.empty(ai.size, np.int64)
                fs = ai < A - 1
                new[fs] = interval(sched_w, s_sched[fs], dr[ai[fs]])
                sm = ~fs
                if sm.any():
                    c = ci[sm]; r = rr[sm]; iv = ivl[A - 1, c].astype(float); e = ease[c]
                    delay = np.maximum(0.0, t[sm] - iv)
                    hard = np.maximum(iv + 1, np.rint((iv + delay / 4) * 1.2))
                    good = np.maximum(hard + 1, np.rint((iv + delay / 2) * e))
                    easy = np.maximum(good + 1, np.rint((iv + delay) * e * 1.3))
                    nv = np.select([r == 1, r == 2, r == 3], [np.ones_like(iv), hard, good], easy)
                    e = np.select([r == 1, r == 2, r == 4], [e - 0.2, e - 0.15, e + 0.15], e)
                    ease[c] = np.maximum(1.3, e)
                    new[sm] = np.clip(nv, 1, 36500).astype(np.int64)
                ivl[ai, ci] = new
                last[ai, ci] = d
                nd = d + new
                nd[nd >= retire[ci]] = BIG
                due[ai, ci] = nd
        if d % EVAL_STEP == 0:
            alive = grad & (g <= d) & (d < retire)
            if alive.any():
                memo[:, d] = truth.prob((d - last[:, alive]).astype(float), St[:, alive]).sum(1)
    n_pass = n_rev - n_fail
    return dict(n_rev=n_rev, n_fail=n_fail, n_pass=n_pass, memo=memo)


def replay_learning(w, u):
    """Memory state after each card's learning phase (rows before the first review-state row)."""
    start, n_learn = u["start"], u["n_learn"]
    order = np.argsort(-n_learn, kind="stable")
    st, ln = start[order], n_learn[order]
    s, d = init_state(w, u["rating"][st])
    for k in range(1, int(ln.max()) if ln.size else 0):
        m = int(np.searchsorted(-ln, -k, side="left"))
        idx = st[:m] + k
        s_new, d_new = next_state(w, s[:m], d[:m], u["delta"][idx].astype(float), u["rating"][idx])
        s = np.r_[s_new, s[m:]]; d = np.r_[d_new, d[m:]]
    S = np.empty(start.size); D = np.empty(start.size)
    S[order], D[order] = s, d
    return S, D, None


# ----------------------------------------------------------------------------------------- per user

def calib_bins(Rp, t, y):
    edges = [1, 3, 8, 22, 61, 181, 10 ** 9]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t >= lo) & (t < hi)
        out.append([int(m.sum()), float(Rp[m].sum()), float(y[m].sum())])
    return out


def actual_metrics(u, n_days):
    rows = u["cid"].size
    rev = u["is_rev"]
    return dict(answers=rows / n_days, review_answers=float(rev.sum()) / n_days, secs=float(u["dur"].sum()) / n_days,
                retention=float((u["rating"][rev] > 1).mean()) if rev.any() else float("nan"),
                n_rev=int(rev.sum()))


def process_user(root, user, seed=0):
    t0 = time.time()
    u = load_user(root, user)
    if u is None:
        return None
    n_cards, n_days = u["graduated"].size, u["n_days"]
    eval_days = np.arange(0, n_days, EVAL_STEP)
    rng = np.random.default_rng(1000003 * user + seed)
    out = dict(user=user, n_cards=int(n_cards), n_rows=int(u["cid"].size), n_days=int(n_days),
               study_share=float(u["study"].mean()), retired_share=u["retired_share"], long_after=u["long_after"],
               beh=u["beh"], actual_full=actual_metrics(u, n_days))
    # fits
    all_cards = np.arange(n_cards)
    half = rng.random(n_cards) < 0.5
    A_cards, B_cards = all_cards[half], all_cards[~half]
    w_all, ll_all, nl_all = fit_fsrs(u, all_cards, seed=user)
    w_A, ll_A, _ = fit_fsrs(u, A_cards, seed=user + 1)
    w_B, ll_B, _ = fit_fsrs(u, B_cards, seed=user + 2)
    out["fit"] = dict(w_all=w_all.tolist(), w_A=w_A.tolist(), w_B=w_B.tolist(), ll_all=ll_all, ll_A=ll_A, ll_B=ll_B,
                      n_labels=nl_all, secs=time.time() - t0)
    # full-set replay with theta_all: calibration + V0 memorized of the whole collection
    S_all, _, Rp = replay(w_all, u)
    lab = (u["delta"] >= 1) & ~np.isnan(Rp)
    y = (u["rating"][lab] > 1).astype(float)
    tl = u["delta"][lab].astype(float)
    out["calib_all"] = calib_bins(Rp[lab], tl, y)
    out["ll_all_full"] = logloss(Rp[lab], y)
    revlab = lab & u["is_rev"]
    out["pred_ret_rev"] = float(Rp[revlab].mean()) if revlab.any() else float("nan")
    tr0 = Truth(w_all)
    out["actual_full"]["memorized_v0"] = float(actual_memorized(u, tr0, S_all)[eval_days].mean())
    # recalibration of theta_B on half B outcomes
    uB = subset(u, B_cards)
    SB, _, RpB = replay(w_B, uB)
    labB = (uB["delta"] >= 1) & ~np.isnan(RpB)
    yB = (uB["rating"][labB] > 1).astype(float)
    recal = fit_recal(RpB[labB], uB["delta"][labB].astype(float), yB)
    tr1 = Truth(w_B, recal)
    out["recal"] = recal.tolist()
    out["ll_B_raw"] = logloss(RpB[labB], yB)
    out["ll_B_recal"] = logloss(tr1.recal_r(RpB[labB], uB["delta"][labB].astype(float)), yB)
    # simulation subset
    sim_cards = all_cards if n_cards <= MAX_SIM_CARDS else np.sort(rng.choice(n_cards, MAX_SIM_CARDS, replace=False))
    us = subset(u, sim_cards)
    us["n_days"] = n_days
    out["n_sim_cards"] = int(sim_cards.size)
    act = actual_metrics(us, n_days)
    learn_rows = float(us["n_learn"].sum())
    learn_secs = float(us["learn_secs"].sum())
    beh = u["beh"]
    for name, truth, sw, same in (("v0", tr0, w_all, True), ("v1", tr1, w_A, False)):
        S_rows, _, _ = replay(truth.w, us)
        m_act = actual_memorized(us, truth, S_rows)[eval_days].mean()
        m_learn = actual_memorized(us, truth, S_rows, learn_only=True)
        res = simulate(us, truth, sw, same, rng)
        memo = (res["memo"] + m_learn[None, :])[:, eval_days].mean(1)
        answers = (learn_rows + res["n_rev"] + res["n_fail"] * beh["relearn_extra"]) / n_days
        secs = (learn_secs + res["n_pass"] * beh["dur_pass"] + res["n_fail"] * (beh["dur_fail"] + beh["relearn_extra"] * beh["dur_relearn"])) / n_days
        retention = 1 - res["n_fail"] / np.maximum(res["n_rev"], 1)
        out[name] = dict(actual=dict(act, memorized=float(m_act)),
                         fsrs=dict(dr=list(DR_GRID), answers=answers[:-1].tolist(), review_answers=(res["n_rev"][:-1] / n_days).tolist(),
                                   secs=secs[:-1].tolist(), memorized=memo[:-1].tolist(), retention=retention[:-1].tolist()),
                         sm2_replay=dict(answers=float(answers[-1]), review_answers=float(res["n_rev"][-1] / n_days),
                                         secs=float(secs[-1]), memorized=float(memo[-1]), retention=float(retention[-1])),
                         learn_answers=learn_rows / n_days)
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--users", required=True, help="text file with one user id per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    users = [int(x) for x in Path(a.users).read_text().split()]
    users = users[a.shard::a.nshards]
    for user in users:
        f = out / f"user_{user}.json"
        if f.exists():
            continue
        try:
            res = process_user(a.data, user)
        except Exception as exc:  # noqa: BLE001
            res = dict(user=user, error=f"{type(exc).__name__}: {exc}"[:300])
        if res is None:
            res = dict(user=user, error="no SM-2-era rows")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(f)
        print(f"user {user} {res.get('secs', -1):.1f}s {res.get('error', '')}", flush=True)
    print(f"SHARD DONE {a.shard}/{a.nshards}", flush=True)


if __name__ == "__main__":
    main()

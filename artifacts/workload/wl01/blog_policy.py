"""WL01 blog analyses A and B (CPU): per-difficulty workload and recall, SM-2's hidden desired retention, and an
FSRS policy that imitates SM-2 with a difficulty-dependent desired retention.

Per user (V0 only: scheduler = truth = the user's FSRS-6 fit `fit.w_all` from per_user.jsonl.gz, no refit):
  * actual SM-2 history replayed with the fit: per FSRS-difficulty bin (D before the answer), review-state answers,
    recall R at review (t >= 1 day) and card-days with their mean R (graduated cards, from graduation on);
  * the same simulator as wl01.py (same cards, learning phases, study days, retirement days, no daily limits,
    at most 4,000 cards) with arms: FSRS at a DR grid, the default SM-2 rule (replay), and two imitation
    policies "FSRS with DR(D)": DR(D) = SM-2's mean R at review in each difficulty bin, taken from the actual
    history (imit_act) or from the SM-2 replay of the first pass (imit_rep, second pass);
  * per arm: totals as wl01.py (answers/day incl. relearning, review answers/day, retention, memorized) and per
    difficulty bin: reviews (by D before the review), sum of R at review, card-days and sum of R over card-days
    (eval days every 5th day; bins by the card's current D).
Difficulty bins: [1,2), [2,3), ..., [9,10] (FSRS-6 D range 1..10).

usage: python blog_policy.py --data <anki-revlogs-10k> --out work/blog --shard i --nshards n [--limit N]
       python blog_policy.py --two-d --data <anki-revlogs-10k> --out work/blog2d --shard i --nshards n   (imitation by difficulty and stability)
       python blog_policy.py --aggregate work/blog --json blog_numbers_policy.json   (reads work/blog2d too)
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

import wl01
from wl01 import BIG, EVAL_STEP, MAX_SIM_CARDS, Truth, curve, interval, load_user, next_state, replay, replay_learning, subset

HERE = Path(__file__).resolve().parent
GRID = (0.70, 0.75, 0.80, 0.83, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98)
NB = 9
SHRINK = 30.0  # pseudo-reviews pulling a sparse bin's hidden DR towards the user's overall mean
S_EDGES = np.array([3.0, 10.0, 30.0, 100.0, 365.0])  # stability bins (days) for the (D, S) imitation
NS = S_EDGES.size + 1
NC = NB * NS


def dbin(d):
    return np.clip(np.floor(d).astype(np.int64) - 1, 0, NB - 1)


def cell(d, s):
    return dbin(d) * NS + np.searchsorted(S_EDGES, s, side="right")


def hidden_table2(n, sumr):
    """(D, S) cells shrunk towards their D bin's value (itself shrunk towards the overall mean)."""
    n, sumr = np.asarray(n, float).reshape(NB, NS), np.asarray(sumr, float).reshape(NB, NS)
    tabd = hidden_table(n.sum(1), sumr.sum(1))
    return np.clip((sumr + SHRINK * tabd[:, None]) / (n + SHRINK), 0.5, 0.995).ravel()


def hidden_table(n, sumr):
    """Per-bin DR from review counts and sums of R at review, shrunk towards the overall mean."""
    n, sumr = np.asarray(n, float), np.asarray(sumr, float)
    mean = sumr.sum() / max(n.sum(), 1)
    return np.clip((sumr + SHRINK * mean) / (n + SHRINK), 0.5, 0.995)


def actual_bins(u, w):
    """Actual SM-2 history replayed with the FSRS-6 fit, by difficulty bin."""
    S, D, Rp = replay(w, u)
    cor, pos, day = u["card_of_row"], u["pos"], u["day"]
    Dprev = np.r_[np.nan, D[:-1]]
    Dprev[pos == 0] = np.nan
    rev = u["is_rev"] & (pos > 0)
    b = dbin(np.nan_to_num(Dprev[rev], nan=5.0))
    rev_n = np.bincount(b, minlength=NB).astype(float)
    lab = rev & (u["delta"] >= 1)
    bl = dbin(Dprev[lab])
    rr_n = np.bincount(bl, minlength=NB).astype(float)
    rr_s = np.bincount(bl, weights=Rp[lab], minlength=NB)
    # card-days after graduation: segments from the last answer of each (card, day), graduated cards only
    ev = np.r_[(cor[1:] != cor[:-1]) | (day[1:] != day[:-1]), True]
    ev &= u["graduated"][cor] & (pos >= u["n_learn"][cor] - 1)
    idx = np.flatnonzero(ev)
    c, a = cor[idx], day[idx]
    same = np.r_[c[1:] == c[:-1], False]
    end = np.minimum(np.where(same, np.r_[a[1:], 0], u["retire"][c]), u["retire"][c])
    bseg = dbin(D[idx])
    first = ((a + EVAL_STEP - 1) // EVAL_STEP) * EVAL_STEP
    cnt = np.maximum(0, (end - first + EVAL_STEP - 1) // EVAL_STEP)
    cd_n = np.bincount(bseg, weights=cnt, minlength=NB)
    cd_s = np.zeros(NB)
    rep = np.repeat(np.arange(idx.size), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    dd = first[rep] + off * EVAL_STEP
    cd_s += np.bincount(bseg[rep], weights=curve(w, (dd - a[rep]).astype(float), S[idx][rep]), minlength=NB)
    return dict(rev_n=rev_n, rr_n=rr_n, rr_s=rr_s, cd_n=cd_n, cd_s=cd_s)


def simulate_bins(u, w, arms, rng):
    """arms: list of ('fsrs', dr) | ('sm2', None) | ('imit', table[NB]). Same dynamics as wl01.simulate (V0)."""
    A = len(arms)
    n = u["graduated"].size
    beh = u["beh"]
    p_cum = np.cumsum(beh["p_hge"])
    use_relearn = beh["relearn_extra"] > 0.5
    truth = Truth(w)
    S_l, D_l, _ = replay_learning(w, u)
    St = np.tile(S_l, (A, 1)); Dt = np.tile(D_l, (A, 1))
    kind = np.array([k for k, _ in arms])
    is_sm2 = kind == "sm2"
    dr_const = np.array([v if k == "fsrs" else 0.9 for k, v in arms])
    tables = np.array([v if k == "imit" else np.zeros(NB) for k, v in arms])
    tables2 = np.array([v if k == "imit2" else np.zeros(NC) for k, v in arms])
    is_imit = kind == "imit"
    is_imit2 = kind == "imit2"

    def target(ai, d_state, s_state):
        dr = dr_const[ai].copy()
        m = is_imit[ai]
        if m.any():
            dr[m] = tables[ai[m], dbin(d_state[m])]
        m = is_imit2[ai]
        if m.any():
            dr[m] = tables2[ai[m], cell(d_state[m], s_state[m])]
        return dr

    g = u["grad_day"].astype(np.int64)
    retire = u["retire"].astype(np.int64)
    grad = u["graduated"]
    last = np.tile(g, (A, 1))
    ivl = np.empty((A, n), np.int64)
    aa = np.repeat(np.arange(A), n)
    ivl[:] = interval(w, St.ravel(), target(aa, Dt.ravel(), St.ravel())).reshape(A, n)
    ivl[is_sm2] = np.where(u["last_learn_rating"] == 4, 4, 1)
    ease = np.full((A, n), 2.5)
    due = last + ivl
    due[:, ~grad] = BIG
    due[due >= retire[None, :]] = BIG
    n_rev = np.zeros(A); n_fail = np.zeros(A)
    memo = np.zeros((A, u["n_days"]))
    rev_n = np.zeros(A * NB); rr_s = np.zeros(A * NB); cd_n = np.zeros(A * NB); cd_s = np.zeros(A * NB)
    rev2_n = np.zeros(A * NC); rr2_s = np.zeros(A * NC)
    study = u["study"]
    for d in range(u["n_days"]):
        if study[d]:
            ai, ci = np.nonzero(due <= d)
            if ai.size:
                t = (d - last[ai, ci]).astype(float)
                s_t, d_t = St[ai, ci], Dt[ai, ci]
                p = truth.prob(t, s_t)
                key = ai * NB + dbin(d_t)
                rev_n += np.bincount(key, minlength=A * NB)
                rr_s += np.bincount(key, weights=p, minlength=A * NB)
                key2 = ai * NC + cell(d_t, s_t)
                rev2_n += np.bincount(key2, minlength=A * NC)
                rr2_s += np.bincount(key2, weights=p, minlength=A * NC)
                ok = rng.random(ai.size) < p
                rr = np.where(ok, 2 + np.searchsorted(p_cum, rng.random(ai.size) * p_cum[-1], side="right"), 1)
                rr = np.minimum(rr, 4)
                s_n, d_n = next_state(w, s_t, d_t, t, rr)
                if use_relearn:
                    f = rr == 1
                    if f.any():
                        s_n[f], d_n[f] = next_state(w, s_n[f], d_n[f], np.zeros(f.sum()), np.full(f.sum(), 3))
                St[ai, ci], Dt[ai, ci] = s_n, d_n
                n_rev += np.bincount(ai, minlength=A)
                n_fail += np.bincount(ai[rr == 1], minlength=A)
                new = np.empty(ai.size, np.int64)
                fs = ~is_sm2[ai]
                new[fs] = interval(w, s_n[fs], target(ai[fs], d_n[fs], s_n[fs]))
                sm = ~fs
                if sm.any():
                    a2 = ai[sm]; c = ci[sm]; r = rr[sm]; iv = ivl[a2, c].astype(float); e = ease[a2, c]
                    delay = np.maximum(0.0, t[sm] - iv)
                    hard = np.maximum(iv + 1, np.rint((iv + delay / 4) * 1.2))
                    good = np.maximum(hard + 1, np.rint((iv + delay / 2) * e))
                    easy = np.maximum(good + 1, np.rint((iv + delay) * e * 1.3))
                    nv = np.select([r == 1, r == 2, r == 3], [np.ones_like(iv), hard, good], easy)
                    e = np.select([r == 1, r == 2, r == 4], [e - 0.2, e - 0.15, e + 0.15], e)
                    ease[a2, c] = np.maximum(1.3, e)
                    new[sm] = np.clip(nv, 1, 36500).astype(np.int64)
                ivl[ai, ci] = new
                last[ai, ci] = d
                nd = d + new
                nd[nd >= retire[ci]] = BIG
                due[ai, ci] = nd
        if d % EVAL_STEP == 0:
            alive = grad & (g <= d) & (d < retire)
            if alive.any():
                R = truth.prob((d - last[:, alive]).astype(float), St[:, alive])
                memo[:, d] = R.sum(1)
                key = (np.arange(A)[:, None] * NB + dbin(Dt[:, alive])).ravel()
                cd_n += np.bincount(key, minlength=A * NB)
                cd_s += np.bincount(key, weights=R.ravel(), minlength=A * NB)
    sh = (A, NB)
    return dict(n_rev=n_rev, n_fail=n_fail, memo=memo, rev_n=rev_n.reshape(sh), rr_s=rr_s.reshape(sh),
                cd_n=cd_n.reshape(sh), cd_s=cd_s.reshape(sh), rev2_n=rev2_n.reshape(A, NC), rr2_s=rr2_s.reshape(A, NC))


def arm_out(res, k, u, m_learn, eval_days, learn_rows):
    beh, n_days = u["beh"], u["n_days"]
    memo = float((res["memo"][k] + m_learn)[eval_days].mean())
    return dict(answers=float((learn_rows + res["n_rev"][k] + res["n_fail"][k] * beh["relearn_extra"]) / n_days),
                review_answers=float(res["n_rev"][k] / n_days), memorized=memo,
                retention=float(1 - res["n_fail"][k] / max(res["n_rev"][k], 1)),
                rev_n=res["rev_n"][k].tolist(), rr_s=res["rr_s"][k].tolist(), cd_n=res["cd_n"][k].tolist(),
                cd_s=res["cd_s"][k].tolist())


def process_user(root, user, w):
    t0 = time.time()
    u = load_user(root, user)
    n_cards, n_days = u["graduated"].size, u["n_days"]
    rng = np.random.default_rng(7919 * user + 5)
    sim_cards = np.arange(n_cards) if n_cards <= MAX_SIM_CARDS else np.sort(rng.choice(n_cards, MAX_SIM_CARDS, replace=False))
    us = subset(u, sim_cards)
    us["n_days"] = n_days
    eval_days = np.arange(0, n_days, EVAL_STEP)
    truth = Truth(w)
    act = actual_bins(us, w)
    S_rows, _, _ = replay(w, us)
    m_act = float(wl01.actual_memorized(us, truth, S_rows)[eval_days].mean())
    m_learn = wl01.actual_memorized(us, truth, S_rows, learn_only=True)
    am = wl01.actual_metrics(us, n_days)
    learn_rows = float(us["n_learn"].sum())
    tab_act = hidden_table(act["rr_n"], act["rr_s"])
    arms = [("fsrs", dr) for dr in GRID] + [("sm2", None), ("imit", tab_act)]
    res = simulate_bins(us, w, arms, rng)
    out = dict(user=user, n_days=n_days, n_sim_cards=int(sim_cards.size),
               actual=dict(am, memorized=m_act, **{k: v.tolist() for k, v in act.items()}),
               fsrs=[arm_out(res, k, us, m_learn, eval_days, learn_rows) for k in range(len(GRID))],
               sm2=arm_out(res, len(GRID), us, m_learn, eval_days, learn_rows),
               imit_act=arm_out(res, len(GRID) + 1, us, m_learn, eval_days, learn_rows),
               table_act=tab_act.tolist())
    tab_rep = hidden_table(res["rev_n"][len(GRID)], res["rr_s"][len(GRID)])
    res2 = simulate_bins(us, w, [("imit", tab_rep)], rng)
    out["imit_rep"] = arm_out(res2, 0, us, m_learn, eval_days, learn_rows)
    out["table_rep"] = tab_rep.tolist()
    out["secs"] = time.time() - t0
    return out


def process_user_2d(root, user, w):
    """Imitation by (difficulty, stability) cell: SM-2 replay first (its R at review per cell), then FSRS with that
    cell table as desired retention. Same card subset and dynamics as process_user."""
    t0 = time.time()
    u = load_user(root, user)
    n_cards, n_days = u["graduated"].size, u["n_days"]
    rng = np.random.default_rng(7919 * user + 5)
    sim_cards = np.arange(n_cards) if n_cards <= MAX_SIM_CARDS else np.sort(rng.choice(n_cards, MAX_SIM_CARDS, replace=False))
    us = subset(u, sim_cards)
    us["n_days"] = n_days
    eval_days = np.arange(0, n_days, EVAL_STEP)
    S_rows, _, _ = replay(w, us)
    m_learn = wl01.actual_memorized(us, Truth(w), S_rows, learn_only=True)
    learn_rows = float(us["n_learn"].sum())
    res = simulate_bins(us, w, [("sm2", None)], rng)
    tab = hidden_table2(res["rev2_n"][0], res["rr2_s"][0])
    res2 = simulate_bins(us, w, [("imit2", tab)], rng)
    return dict(user=user, sm2=arm_out(res, 0, us, m_learn, eval_days, learn_rows),
                imit2=arm_out(res2, 0, us, m_learn, eval_days, learn_rows), table2=tab.tolist(),
                cell_reviews=res["rev2_n"][0].tolist(), secs=time.time() - t0)


# ----------------------------------------------------------------------------------------- aggregation

def boot(v, n=2000):
    v = np.asarray(v, float)
    rng = np.random.default_rng(0)
    m = v[rng.integers(0, v.size, (n, v.size))].mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)),
                median=float(np.median(v)), n=int(v.size))


def match_dr(target, mem):
    mem = np.maximum.accumulate(np.asarray(mem, float))
    if target < mem[0] or target > mem[-1]:
        return None
    keep = np.r_[True, np.diff(mem) > 0]
    return float(np.interp(target, mem[keep], np.asarray(GRID)[keep]))


def at_dr(arms, dr, key):
    vals = np.array([a[key] for a in arms], float)
    g = np.asarray(GRID)
    if vals.ndim == 1:
        return float(np.interp(dr, g, vals))
    return np.array([np.interp(dr, g, vals[:, j]) for j in range(vals.shape[1])])


COARSE = {"easy (D below 4)": [0, 1, 2], "medium (D 4 to 7)": [3, 4, 5], "hard (D 7 and above)": [6, 7, 8]}


def coarse(arr):
    arr = np.asarray(arr, float)
    return np.array([arr[..., idx].sum(-1) for idx in COARSE.values()]).T if arr.ndim > 1 else np.array([arr[idx].sum() for idx in COARSE.values()])


def aggregate(run_dir, out_json):
    rows = [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("user_*.json"))]
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    res = dict(users=len(rows), errors=len(errs), note="V0 in-model (scheduler = truth = per-user FSRS-6 fit); "
               "per-bin numbers pooled over users (sum of reviews / sum of card-years); bins by FSRS-6 difficulty D")
    # ---- A: per-difficulty, FSRS at equal memorized vs SM-2 replay and vs actual
    for ref in ("sm2", "actual"):
        pooled = {k: np.zeros(3) for k in ("ref_rev", "ref_cd", "ref_cds", "f_rev", "f_cd", "f_cds", "ref_rrn", "ref_rrs", "f_rrs")}
        ratios, drs = [], []
        for r in rows:
            refm = r[ref]["memorized"]
            dr = match_dr(refm, [a["memorized"] for a in r["fsrs"]])
            if dr is None:
                continue
            drs.append(dr)
            ratios.append(at_dr(r["fsrs"], dr, "answers") / r[ref]["answers"])
            R = r[ref]
            pooled["ref_rev"] += coarse(R["rev_n"]); pooled["ref_cd"] += coarse(R["cd_n"]); pooled["ref_cds"] += coarse(R["cd_s"])
            rrn_key = "rr_n" if ref == "actual" else "rev_n"
            pooled["ref_rrn"] += coarse(R[rrn_key]); pooled["ref_rrs"] += coarse(R["rr_s"])
            pooled["f_rev"] += coarse(at_dr(r["fsrs"], dr, "rev_n")); pooled["f_cd"] += coarse(at_dr(r["fsrs"], dr, "cd_n"))
            pooled["f_cds"] += coarse(at_dr(r["fsrs"], dr, "cd_s")); pooled["f_rrs"] += coarse(at_dr(r["fsrs"], dr, "rr_s"))
        years = lambda cd: cd * EVAL_STEP / 365.0  # noqa: E731
        tab = {}
        for i, name in enumerate(COARSE):
            tab[name] = dict(
                sm2_reviews_per_card_year=float(pooled["ref_rev"][i] / years(pooled["ref_cd"][i])),
                fsrs_reviews_per_card_year=float(pooled["f_rev"][i] / years(pooled["f_cd"][i])),
                sm2_mean_recall=float(pooled["ref_cds"][i] / pooled["ref_cd"][i]),
                fsrs_mean_recall=float(pooled["f_cds"][i] / pooled["f_cd"][i]),
                sm2_recall_at_review=float(pooled["ref_rrs"][i] / pooled["ref_rrn"][i]),
                fsrs_recall_at_review=float(pooled["f_rrs"][i] / pooled["f_rev"][i]),
                sm2_share_of_card_days=float(pooled["ref_cd"][i] / pooled["ref_cd"].sum()),
                fsrs_share_of_card_days=float(pooled["f_cd"][i] / pooled["f_cd"].sum()),
                sm2_share_of_reviews=float(pooled["ref_rev"][i] / pooled["ref_rev"].sum()),
                fsrs_share_of_reviews=float(pooled["f_rev"][i] / pooled["f_rev"].sum()))
        tab["all"] = dict(sm2_reviews_per_card_year=float(pooled["ref_rev"].sum() / years(pooled["ref_cd"].sum())),
                          fsrs_reviews_per_card_year=float(pooled["f_rev"].sum() / years(pooled["f_cd"].sum())),
                          sm2_mean_recall=float(pooled["ref_cds"].sum() / pooled["ref_cd"].sum()),
                          fsrs_mean_recall=float(pooled["f_cds"].sum() / pooled["f_cd"].sum()))
        res[f"A_equal_memorized_vs_{ref}"] = dict(users_matched=len(drs), dr_mean=float(np.mean(drs)),
                                                    answers_ratio=boot(ratios), bins=tab)
    # ---- B: SM-2's hidden desired retention by difficulty (actual history and replay), fine and coarse bins
    for src, nkey in (("actual", "rr_n"), ("sm2", "rev_n")):
        n = np.sum([r[src][nkey] for r in rows], 0); s = np.sum([r[src]["rr_s"] for r in rows], 0)
        res[f"B_hidden_dr_{src}"] = dict(fine={f"D {i + 1}-{i + 2}": dict(reviews=int(n[i]), mean_recall_at_review=float(s[i] / max(n[i], 1)))
                                               for i in range(NB)},
                                         coarse={k: float(coarse(s)[j] / coarse(n)[j]) for j, k in enumerate(COARSE)},
                                         overall=float(s.sum() / n.sum()))
    # per-user median of the table spread (easy - hard)
    spread = [np.mean(np.array(r["table_act"])[:3]) - np.mean(np.array(r["table_act"])[6:]) for r in rows]
    res["B_hidden_dr_actual"]["per_user_easy_minus_hard_median"] = float(np.median(spread))
    # ---- B: imitation policies
    for pol, ref in (("imit_act", "actual"), ("imit_rep", "sm2"), ("imit_act", "sm2")):
        o = {}
        for key in ("answers", "review_answers", "memorized", "retention"):
            o[key] = boot([r[pol][key] / r[ref][key] for r in rows])
        o["mean_values"] = {k: dict(policy=float(np.mean([r[pol][k] for r in rows])), ref=float(np.mean([r[ref][k] for r in rows])))
                            for k in ("answers", "review_answers", "memorized", "retention")}
        o["users_within_5pct_answers"] = float(np.mean([abs(r[pol]["answers"] / r[ref]["answers"] - 1) <= 0.05 for r in rows]))
        o["users_within_2pct_memorized"] = float(np.mean([abs(r[pol]["memorized"] / r[ref]["memorized"] - 1) <= 0.02 for r in rows]))
        res[f"B_{pol}_vs_{ref}"] = o
    # per-bin view of the imitation (replay table vs replay): reviews per card-year and recall
    for pol, ref in (("imit_rep", "sm2"),):
        P = {k: np.sum([coarse(r[pol][k]) for r in rows], 0) for k in ("rev_n", "cd_n", "cd_s", "rr_s")}
        Q = {k: np.sum([coarse(r[ref][k]) for r in rows], 0) for k in ("rev_n", "cd_n", "cd_s", "rr_s")}
        res[f"B_{pol}_bins"] = {name: dict(policy_reviews_per_card_year=float(P["rev_n"][i] / (P["cd_n"][i] * EVAL_STEP / 365)),
                                           sm2_reviews_per_card_year=float(Q["rev_n"][i] / (Q["cd_n"][i] * EVAL_STEP / 365)),
                                           policy_recall_at_review=float(P["rr_s"][i] / P["rev_n"][i]),
                                           sm2_recall_at_review=float(Q["rr_s"][i] / Q["rev_n"][i]))
                                for i, name in enumerate(COARSE)}
    d2 = Path(run_dir).parent / "blog2d"
    rows2 = [json.loads(p.read_text()) for p in sorted(d2.glob("user_*.json"))] if d2.exists() else []
    rows2 = [r for r in rows2 if "error" not in r]
    if rows2:
        o = dict(users=len(rows2))
        for key in ("answers", "review_answers", "memorized", "retention"):
            o[key] = boot([r["imit2"][key] / r["sm2"][key] for r in rows2])
        o["users_within_5pct_answers"] = float(np.mean([abs(r["imit2"]["answers"] / r["sm2"]["answers"] - 1) <= 0.05 for r in rows2]))
        o["users_within_2pct_memorized"] = float(np.mean([abs(r["imit2"]["memorized"] / r["sm2"]["memorized"] - 1) <= 0.02 for r in rows2]))
        n = np.sum([r["cell_reviews"] for r in rows2], 0).reshape(NB, NS)
        s2 = np.sum([np.array(r["table2"]) * np.array(r["cell_reviews"]) for r in rows2], 0).reshape(NB, NS)
        o["pooled_table_review_weighted"] = {f"D {i + 1}-{i + 2}": [round(float(s2[i, j] / max(n[i, j], 1)), 4) for j in range(NS)] for i in range(NB)}
        o["s_bins_days"] = ["<3", "3-10", "10-30", "30-100", "100-365", ">=365"]
        res["B_imit_dS_rep_vs_sm2"] = o
    res["secs_per_user_median"] = float(np.median([r["secs"] for r in rows]))
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default=str(HERE / "work" / "blog"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--aggregate")
    ap.add_argument("--two-d", action="store_true", help="run the (D, S) imitation pass (process_user_2d)")
    ap.add_argument("--json", default=str(HERE / "blog_numbers_policy.json"))
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.aggregate, a.json)
        return
    W = {}
    for line in gzip.open(HERE / "per_user.jsonl.gz", "rt"):
        r = json.loads(line)
        if "error" not in r:
            W[r["user"]] = np.array(r["fit"]["w_all"])
    users = sorted(W)
    if a.limit:
        users = users[:a.limit]
    users = users[a.shard::a.nshards]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for user in users:
        f = out / f"user_{user}.json"
        if f.exists():
            continue
        try:
            res = (process_user_2d if a.two_d else process_user)(a.data, user, W[user])
        except Exception as exc:  # noqa: BLE001
            res = dict(user=user, error=f"{type(exc).__name__}: {exc}"[:300])
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(f)
        print(f"user {user} {res.get('secs', -1):.1f}s {res.get('error', '')}", flush=True)
    print(f"SHARD DONE {a.shard}/{a.nshards}", flush=True)


if __name__ == "__main__":
    main()

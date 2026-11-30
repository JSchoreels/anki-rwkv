"""WL01 blog, part C: two illustrative cards over one year, SM-2 (Anki defaults) vs FSRS-6 at desired retention 0.90.

Memory model = FSRS-6 with the population median of the 3,433 per-user fits (`fit.w_all` in per_user.jsonl.gz).
  * "Capital of France?" (easy): known at first sight, first answer Easy (FSRS difficulty D = 1); every later
    recalled review is answered Good.
  * "Capital of Burkina Faso?" (hard): first day Again, Again, Good, Good (D about 8.9 after the learning steps);
    every later recalled review is answered Good.
Each review is recalled with the model's probability R; a lapse adds one same-day relearning Good (10 min step).
SM-2: Anki v2 defaults (graduating interval 1 day, easy interval 4 days, starting ease 250%, lapse: ease -20%, new
interval 1 day, ease floor 130%), same rule as wl01.py's replay arm. FSRS: interval = S/factor*(DR^(-1/w20)-1),
at least 1 day, no fuzz. 20,000 Monte Carlo runs per card and scheduler give the averages; the plotted run is a
typical one (reviews and lapses equal to the medians, closest mean recall to the average).

Also writes the per-user workload-ratio histogram used by the blog (from per_user.jsonl.gz, via aggregate.per_user)
and the SVG charts (work/blog_svg/*.svg, not committed).

usage: python blog_cards.py   (writes blog_cards.json and work/blog_svg/)
"""
import gzip
import json
from pathlib import Path

import numpy as np

from aggregate import per_user
from wl01 import curve, init_state, interval, next_state

HERE = Path(__file__).resolve().parent
DAYS = 365
N_MC = 20000
DR = 0.90
YMIN = 0.5  # card charts show recall from 50% to 100%


def median_w():
    rows = [json.loads(line) for line in gzip.open(HERE / "per_user.jsonl.gz", "rt")]
    rows = [r for r in rows if "error" not in r]
    return np.median(np.array([r["fit"]["w_all"] for r in rows]), 0), rows


def learn(w, ratings):
    s, d = init_state(w, np.array([ratings[0]]))
    for r in ratings[1:]:
        s, d = next_state(w, s, d, np.array([0.0]), np.array([r]))
    return float(s[0]), float(d[0])


def run(w, card, sched, rng):
    """One year of one card. Returns review days, outcomes and the memory state history."""
    ratings, first_easy = card["learn"], card["learn"][-1] == 4
    s, d = learn(w, ratings)
    hist = [(0, s, d)]  # (day of last answer, S, D) segments
    if sched == "sm2":
        ivl, ease = (4 if first_easy else 1), 2.5
    else:
        ivl = int(interval(w, np.array([s]), DR)[0])
    day, reviews = 0, []
    while day + ivl <= DAYS:
        t = float(ivl)
        day += ivl
        p = float(curve(w, t, s))
        ok = rng.random() < p
        r = 3 if ok else 1
        s2, d2 = next_state(w, np.array([s]), np.array([d]), np.array([t]), np.array([r]))
        if not ok:
            s2, d2 = next_state(w, s2, d2, np.array([0.0]), np.array([3]))
        s, d = float(s2[0]), float(d2[0])
        reviews.append((day, p, ok))
        hist.append((day, s, d))
        if sched == "sm2":
            if ok:
                hard = max(ivl + 1, round(ivl * 1.2))
                ivl = int(max(hard + 1, round(ivl * ease)))
            else:
                ease, ivl = max(1.3, ease - 0.2), 1
        else:
            ivl = int(interval(w, np.array([s]), DR)[0])
    return reviews, hist


def mean_recall(w, hist):
    """Time-average of R over days 0..365 (0.25-day grid)."""
    tt = np.arange(0, DAYS, 0.25)
    starts = np.array([h[0] for h in hist])
    k = np.searchsorted(starts, tt, side="right") - 1
    S = np.array([h[1] for h in hist])[k]
    return float(curve(w, tt - starts[k], S).mean())


def card_stats(w, card, sched):
    rng = np.random.default_rng(12345)
    runs = []
    for _ in range(N_MC):
        rv, hist = run(w, card, sched, rng)
        runs.append(dict(n=len(rv), lapses=sum(1 for x in rv if not x[2]), rbar=mean_recall(w, hist),
                         r_at=float(np.mean([x[1] for x in rv])) if rv else float("nan"), rv=rv, hist=hist))
    n = np.array([r["n"] for r in runs]); la = np.array([r["lapses"] for r in runs]); rb = np.array([r["rbar"] for r in runs])
    med_n, med_l = int(np.median(n)), int(np.median(la))
    cand = [r for r in runs if r["n"] == med_n and r["lapses"] == med_l] or runs
    typ = min(cand, key=lambda r: abs(r["rbar"] - rb.mean()))
    return dict(reviews_mean=float(n.mean()), reviews_median=med_n, lapses_mean=float(la.mean()), lapses_median=med_l,
                share_forgotten_at_least_once=float((la > 0).mean()),
                mean_recall=float(rb.mean()), recall_at_review=float(np.nanmean([r["r_at"] for r in runs])),
                typical=dict(reviews=[[int(a), round(b, 4), bool(c)] for a, b, c in typ["rv"]],
                             hist=[[int(a), b, c] for a, b, c in typ["hist"]], mean_recall=typ["rbar"]))


# ----------------------------------------------------------------------------------------- SVG

COL = {"sm2": "var(--c-sm2)", "fsrs": "var(--c-fsrs)"}
NAME = {"sm2": "SM-2", "fsrs": "FSRS (90%)"}


def r_path(w, hist, x, y):
    pts = []
    for i, (d0, s, _) in enumerate(hist):
        d1 = hist[i + 1][0] if i + 1 < len(hist) else DAYS
        tt = np.unique(np.r_[np.arange(d0, d1, 0.5 if d1 - d0 < 20 else 2.0), d1])
        rr = curve(w, tt - d0, s)
        seg = [f"{x(a):.1f},{y(b):.1f}" for a, b in zip(tt, rr)]
        pts.append(("M" if i == 0 else "L") + " L".join(seg))
    return " ".join(pts)


def card_svg(w, title, stats):
    W, PH, L, R, T, GAP = 480, 150, 44, 12, 30, 44
    H = T + 2 * PH + GAP + 34
    x = lambda d: L + (W - L - R) * d / DAYS  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}: recall over one year, SM-2 vs FSRS" '
           f'xmlns="http://www.w3.org/2000/svg" class="chart">']
    for k, sched in enumerate(("sm2", "fsrs")):
        top = T + k * (PH + GAP)
        y = lambda r, top=top: top + PH * (1 - max(r, YMIN)) / (1 - YMIN)  # noqa: E731
        st = stats[sched]
        n, la = len(st["typical"]["reviews"]), sum(1 for v in st["typical"]["reviews"] if not v[2])
        lab = f'{NAME[sched]}: {n} reviews, forgotten {la}×' if la else f'{NAME[sched]}: {n} reviews, never forgotten'
        out.append(f'<text x="{L}" y="{top - 9}" class="ptitle">{lab}</text>')
        for g in (0.5, 0.75, 1.0):
            out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>'
                       f'<text x="{L - 6}" y="{y(g) + 4:.1f}" class="tick" text-anchor="end">{int(g * 100)}%</text>')
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(0.9):.1f}" y2="{y(0.9):.1f}" class="target"/>'
                   f'<text x="{L - 6}" y="{y(0.9) + 4:.1f}" class="tick" text-anchor="end">90%</text>')
        out.append(f'<path d="{r_path(w, st["typical"]["hist"], x, y)}" fill="none" stroke="{COL[sched]}" '
                   f'stroke-width="2" stroke-linejoin="round"/>')
        for d, p, ok in st["typical"]["reviews"]:
            cx, cy = x(d), y(p)
            tip = f'<title>day {d}: recall {p * 100:.0f}% before the review, {"remembered" if ok else "forgotten"}</title>'
            if ok:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{COL[sched]}" class="mk">{tip}</circle>')
            else:
                out.append(f'<g class="miss">{tip}<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" class="missring"/>'
                           f'<path d="M{cx - 3:.1f},{cy - 3:.1f}L{cx + 3:.1f},{cy + 3:.1f}M{cx - 3:.1f},{cy + 3:.1f}L{cx + 3:.1f},{cy - 3:.1f}" '
                           f'stroke="{COL[sched]}" stroke-width="2"/></g>')
    base = T + 2 * PH + GAP
    for m in range(0, 13, 3):
        d = m * 365 / 12
        out.append(f'<text x="{x(d):.1f}" y="{base + 18}" class="tick" text-anchor="{"start" if m == 0 else ("end" if m == 12 else "middle")}">{"start" if m == 0 else ("1 year" if m == 12 else f"{m} mo")}</text>')
    out.append(f'<text x="{W - R}" y="{base + 34}" class="tick" text-anchor="end">dot = remembered, × = forgotten'
               f'</text>')
    out.append("</svg>")
    return "".join(out)


def hist_svg(h):
    W, H, L, R, T, B = 480, 250, 40, 10, 40, 48
    bins = h["labels"]
    nb = len(bins)
    pw = (W - L - R) / nb
    ymax = 0.5
    y = lambda v: T + (H - T - B) * (1 - v / ymax)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Distribution over users of FSRS workload divided by SM-2 workload at equal memorized" '
           f'xmlns="http://www.w3.org/2000/svg" class="chart">']
    for g in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{y(g) + 4:.1f}" class="tick" text-anchor="end">{int(g * 100)}%</text>')
    bw = (pw - 8) / 2
    for j, (key, cls, nm) in enumerate((("vs_replay", "sm2rep", "vs SM-2 in the same simulator"), ("vs_actual", "sm2act", "vs what users actually did"))):
        for i, v in enumerate(h[key]):
            x0 = L + i * pw + 4 + j * (bw + 2)
            out.append(f'<rect x="{x0:.1f}" y="{y(v):.1f}" width="{bw - 1:.1f}" height="{y(0) - y(v):.1f}" rx="2" class="{cls}">'
                       f'<title>{nm}: {v * 100:.1f}% of users have a ratio in {bins[i]}</title></rect>')
    for i, lb in enumerate(bins):
        out.append(f'<text x="{L + (i + 0.5) * pw:.1f}" y="{H - B + 16}" class="tick" text-anchor="middle">{lb}</text>')
    x1 = L + h["one_index"] * pw
    out.append(f'<line x1="{x1:.1f}" x2="{x1:.1f}" y1="{T - 6}" y2="{y(0):.1f}" class="target"/>'
               f'<text x="{x1 - 4:.1f}" y="{T - 10}" class="tick" text-anchor="end">← FSRS cheaper</text>'
               f'<text x="{x1 + 4:.1f}" y="{T - 10}" class="tick">SM-2 cheaper →</text>')
    out.append(f'<text x="{(W + L) / 2:.1f}" y="{H - 12}" class="tick" text-anchor="middle">FSRS answers per day ÷ SM-2 answers per day (same memorized)</text>')
    out.append("</svg>")
    return "".join(out)


def bins_svg(A):
    """Reviews per card per year by difficulty, SM-2 (replay) vs FSRS at equal memorized: grouped horizontal bars."""
    names = [k for k in A["bins"] if k != "all"]
    short = {names[0]: "Easy cards", names[1]: "Medium cards", names[2]: "Hard cards"}
    W, rowh, L, R, T = 480, 62, 118, 84, 14
    H = T + rowh * len(names) + 30
    vmax = max(max(A["bins"][k]["sm2_reviews_per_card_year"], A["bins"][k]["fsrs_reviews_per_card_year"]) for k in names) * 1.05
    x = lambda v: L + (W - L - R) * v / vmax  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Reviews per card per year by difficulty, SM-2 vs FSRS at equal memorized" '
           f'xmlns="http://www.w3.org/2000/svg" class="chart">']
    for i, k in enumerate(names):
        y0 = T + i * rowh
        out.append(f'<text x="{L - 8}" y="{y0 + 24}" class="lab" text-anchor="end">{short[k]}</text>')
        for j, (key, cls, nm) in enumerate((("sm2_reviews_per_card_year", "sm2rep", "SM-2"), ("fsrs_reviews_per_card_year", "fsrsbar", "FSRS"))):
            v = A["bins"][k][key]
            yy = y0 + 4 + j * 20
            out.append(f'<rect x="{L}" y="{yy}" width="{x(v) - L:.1f}" height="16" rx="2" class="{cls}"><title>{nm}: {v:.1f} reviews per card per year</title></rect>'
                       f'<text x="{x(v) + 5:.1f}" y="{yy + 12.5}" class="val">{nm} {v:.1f}</text>')
    out.append(f'<text x="{L}" y="{H - 6}" class="tick">reviews per card per year, same total memorized</text>')
    out.append("</svg>")
    return "".join(out)


def main():
    w, rows = median_w()
    cards = {"france": dict(question="What is the capital of France?", answer="Paris", learn=[4]),
             "burkina": dict(question="What is the capital of Burkina Faso?", answer="Ouagadougou", learn=[1, 1, 3, 3])}
    res = dict(w_median=w.tolist(), dr=DR, days=DAYS, runs=N_MC, cards={})
    for name, card in cards.items():
        s, d = learn(w, card["learn"])
        res["cards"][name] = dict(card, S_after_learning=s, D_after_learning=d,
                                  sm2=card_stats(w, card, "sm2"), fsrs=card_stats(w, card, "fsrs"))
    # per-user workload ratio histogram (V0, equal memorized)
    edges = [0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 9]
    labels = ["<0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", "0.9–1.0", "1.0–1.1", "≥1.1"]
    pu = [per_user(r, "v0") for r in rows]
    h = dict(labels=labels, one_index=5)
    for key, ref in (("vs_replay", "rep"), ("vs_actual", "act")):
        v = np.array([p[ref]["ratio_answers"] for p in pu])
        h[key] = (np.histogram(v, edges)[0] / v.size).tolist()
        h[key + "_share_below_1"] = float((v < 1).mean())
    res["ratio_histogram"] = h
    (HERE / "blog_cards.json").write_text(json.dumps(res, indent=1))
    svg = HERE / "work" / "blog_svg"
    svg.mkdir(parents=True, exist_ok=True)
    (svg / "france.svg").write_text(card_svg(w, "Capital of France", res["cards"]["france"]), encoding="utf-8")
    (svg / "burkina.svg").write_text(card_svg(w, "Capital of Burkina Faso", res["cards"]["burkina"]), encoding="utf-8")
    (svg / "ratio_hist.svg").write_text(hist_svg(h), encoding="utf-8")
    pol = HERE / "blog_numbers_policy.json"
    if pol.exists():
        A = json.loads(pol.read_text())["A_equal_memorized_vs_sm2"]
        (svg / "bins.svg").write_text(bins_svg(A), encoding="utf-8")
    for name, c in res["cards"].items():
        print(name, f"S={c['S_after_learning']:.2f} D={c['D_after_learning']:.2f}")
        for sch in ("sm2", "fsrs"):
            st = c[sch]
            print(f"  {sch}: reviews/yr {st['reviews_mean']:.2f} (median {st['reviews_median']}), lapses {st['lapses_mean']:.2f}, "
                  f"forgotten>=1 {st['share_forgotten_at_least_once']:.2f}, mean R {st['mean_recall']:.3f}, R at review {st['recall_at_review']:.3f}; "
                  f"typical {[(a, round(b, 2), c2) for a, b, c2 in st['typical']['reviews']]}")
    print({k: v for k, v in h.items()})


if __name__ == "__main__":
    main()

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

Also stores the per-user workload-ratio histogram data in blog_cards.json (the blog chart itself, ratio_hist.svg, is
drawn by blog_hist.py) and writes the SVG charts france.svg, burkina.svg and bins.svg (work/blog_svg/, not committed).
Card charts: predicted chance of remembering over the year, 70-100%, square-root time axis (stretches the first weeks),
a labelled FSRS target line and a time axis under every panel; the legend lives in the blog HTML.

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
YMIN = 0.7  # card charts show recall from 70% to 100% (lower values drawn at the floor, flagged when run)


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


def at_review_avg(rv):
    """Mean chance of remembering at review time, leaving out a day-1 review (the hard card's first review the day
    after a hard first day, shared by both schedulers). This is the coloured dash-dot line of the card charts."""
    ps = [p for d, p, _ in rv if d > 1]
    return float(np.mean(ps)) if ps else float("nan")


def card_stats(w, card, sched):
    rng = np.random.default_rng(12345)
    runs = []
    for _ in range(N_MC):
        rv, hist = run(w, card, sched, rng)
        runs.append(dict(n=len(rv), lapses=sum(1 for x in rv if not x[2]), rbar=mean_recall(w, hist),
                         r_at=float(np.mean([x[1] for x in rv])) if rv else float("nan"),
                         r_at2=at_review_avg(rv), rv=rv, hist=hist))
    n = np.array([r["n"] for r in runs]); la = np.array([r["lapses"] for r in runs]); rb = np.array([r["rbar"] for r in runs])
    med_n, med_l = int(np.median(n)), int(np.median(la))
    cand = [r for r in runs if r["n"] == med_n and r["lapses"] == med_l] or runs
    typ = min(cand, key=lambda r: abs(r["rbar"] - rb.mean()))
    return dict(reviews_mean=float(n.mean()), reviews_median=med_n, lapses_mean=float(la.mean()), lapses_median=med_l,
                share_forgotten_at_least_once=float((la > 0).mean()),
                mean_recall=float(rb.mean()), recall_at_review=float(np.nanmean([r["r_at"] for r in runs])),
                recall_at_review_after_day1=float(np.nanmean([r["r_at2"] for r in runs])),
                typical=dict(reviews=[[int(a), round(b, 4), bool(c)] for a, b, c in typ["rv"]],
                             hist=[[int(a), b, c] for a, b, c in typ["hist"]], mean_recall=typ["rbar"],
                             recall_at_review_after_day1=typ["r_at2"]))


# ----------------------------------------------------------------------------------------- SVG

COL = {"sm2": "var(--c-sm2)", "fsrs": "var(--c-fsrs)"}
NAME = {"sm2": "SM-2", "fsrs": "FSRS (90%)"}
TICKS = ((7, "1 week"), (365 / 12, "1 month"), (365 / 4, "3 months"), (365 / 2, "6 months"), (DAYS, "1 year"))


def tx(d):
    """Square-root time axis (0..1): stretches the first weeks, where reviews are dense."""
    return float(np.sqrt(max(d, 0.0) / DAYS))


def r_samples(w, hist, n_per_seg=80):
    """(days, R) samples of the recall curve per segment, evenly spaced on the square-root time axis."""
    out = []
    for i, (d0, s, _) in enumerate(hist):
        d1 = hist[i + 1][0] if i + 1 < len(hist) else DAYS
        tt = np.linspace(np.sqrt(d0), np.sqrt(d1), n_per_seg) ** 2
        out.append((tt, curve(w, tt - d0, s)))
    return out


def r_path(w, hist, x, y):
    return " ".join(("M" if i == 0 else "L") + " L".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(tt, rr))
                    for i, (tt, rr) in enumerate(r_samples(w, hist)))


def free_spot(pts, cands):
    """Candidate text box (x0, y0, x1, y1) covering the fewest given points (the first one on ties)."""
    hits = [sum(1 for px, py in pts if c[0] - 5 <= px <= c[2] + 5 and c[1] - 1 <= py <= c[3] + 1) for c in cands]
    return cands[hits.index(min(hits))]


def card_svg(w, title, stats):
    """One card, two stacked panels (SM-2, FSRS): recall over a year on a square-root time axis, 70-100%.

    Every panel has its own y axis ("Chance of remembering"), a labelled dashed FSRS target line, a labelled dash-dot line
    at the panel's average chance of remembering at review (day-1 review left out) and its own time axis.
    Recall below YMIN is drawn at the floor; returns (svg, lowest plotted recall) so main() can flag it."""
    W, L, R, PH, TOP_T, TOP_P, BOT, GAP = 420, 62, 14, 145, 20, 30, 26, 16
    PW = W - L - R
    panel = TOP_P + PH + BOT
    H = 2 * panel + GAP
    x = lambda d: L + PW * tx(d)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}: predicted chance of remembering over one year, '
           f'SM-2 vs FSRS" xmlns="http://www.w3.org/2000/svg" class="chart card">']
    low = []
    for k, sched in enumerate(("sm2", "fsrs")):
        top = k * (panel + GAP)
        pt, pb = top + TOP_P, top + TOP_P + PH
        y = lambda r, pt=pt: pt + PH * (1 - max(r, YMIN)) / (1 - YMIN)  # noqa: E731
        st = stats[sched]
        rv = st["typical"]["reviews"]
        n, la = len(rv), sum(1 for v in rv if not v[2])
        rest = f'{n} reviews, forgotten {la}×' if la else f'{n} reviews, never forgotten'
        out.append(f'<text x="{L}" y="{top + TOP_T}" class="ptitle"><tspan fill="{COL[sched]}">{NAME[sched]}</tspan>: '
                   f'{rest}</text>')
        # y axis: grid, ticks, rotated label
        for g in (0.7, 0.8, 1.0):
            out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>')
        for g in (0.7, 0.8, 0.9, 1.0):
            out.append(f'<text x="{L - 6}" y="{y(g) + 4.5:.1f}" class="tick" text-anchor="end">{int(round(g * 100))}%</text>')
        out.append(f'<text transform="translate(14,{(pt + pb) / 2:.1f}) rotate(-90)" class="axl" text-anchor="middle">'
                   f'Chance of remembering</text>')
        # time axis, one per panel
        for d, lab in TICKS:
            out.append(f'<line x1="{x(d):.1f}" x2="{x(d):.1f}" y1="{pt}" y2="{pb + 4}" class="vgrid"/>'
                       f'<text x="{x(d):.1f}" y="{pb + 18}" class="ttick" text-anchor="{"end" if d == DAYS else "middle"}">'
                       f'{lab}</text>')
        out.append(f'<line x1="{L}" x2="{L}" y1="{pt}" y2="{pb + 4}" class="vgrid"/>')
        # FSRS target line with a label placed where the curve and dots leave room
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(0.9):.1f}" y2="{y(0.9):.1f}" class="target"/>')
        samples = r_samples(w, st["typical"]["hist"])
        pts = [(x(a), y(b)) for tt, rr in samples for a, b in zip(tt, rr)] + [(x(d), y(p) + e) for d, p, _ in rv for e in (-4.5, 0, 4.5)]
        pts += [(x(d), yy) for d, p, _ in rv for yy in np.arange(y(1.0), y(p), 2.0)]  # the jumps at reviews
        low += [float(rr.min()) for _, rr in samples] + [p for _, p, _ in rv]
        tw, th, y9, G = 112, 12, y(0.9), 8  # label box width, height, line y, gap to the line
        xs = range(W - R, L + tw - 1, -8)
        cands = [(x1 - tw, y9 + G, x1, y9 + G + th) for x1 in xs] + [(x1 - tw, y9 - G - th, x1, y9 - G) for x1 in xs]
        bx = free_spot(pts, cands)
        # this panel's average chance of remembering at review (day-1 review left out): series-coloured dash-dot line
        avg = at_review_avg(rv)
        ya = y(avg)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="{COL[sched]}" class="avgline"/>')
        alab = f'{NAME[sched].split(" ")[0]} average at review: {avg * 100:.0f}%'
        aw = 6.9 * len(alab)
        busy = pts + [(px, py) for px in np.arange(bx[0], bx[2], 4.0) for py in (bx[1], (bx[1] + bx[3]) / 2, bx[3])] * 50
        acands = [(W - R - aw, ya + G, W - R, ya + G + th), (W - R - aw, ya - G - th, W - R, ya - G),
                  (L + 4, ya + G, L + 4 + aw, ya + G + th), (L + 4, ya - G - th, L + 4 + aw, ya - G)]
        ab = free_spot(busy, acands)
        out.append(f'<path d="{r_path(w, st["typical"]["hist"], x, y)}" fill="none" stroke="{COL[sched]}" '
                   f'stroke-width="2" stroke-linejoin="round"/>')
        for i, (d, p, ok) in enumerate(rv):
            cx, cy = x(d), y(p)
            tip = (f'<title>day {d}: {p * 100:.0f}% chance of remembering before the review, '
                   f'{"remembered" if ok else "forgotten"}</title>')
            if ok:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{COL[sched]}" class="mk">{tip}</circle>')
            else:
                out.append(f'<g class="miss">{tip}<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" class="missring"/>'
                           f'<path d="M{cx - 3:.1f},{cy - 3:.1f}L{cx + 3:.1f},{cy + 3:.1f}M{cx - 3:.1f},{cy + 3:.1f}L{cx + 3:.1f},{cy - 3:.1f}" '
                           f'stroke="{COL[sched]}" stroke-width="2"/></g>')
            if i == 0 and p < 0.8:  # hard card: first review the day after a hard first day
                out.append(f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" class="ann">day {d}: barely learned</text>')
        # drawn last: its background halo keeps it readable where a curve has to cross it
        out.append(f'<text x="{bx[2]:.1f}" y="{bx[3] - 1.5:.1f}" class="tlab" text-anchor="end">FSRS target: 90%</text>')
        right = ab[2] == W - R
        out.append(f'<text x="{ab[2] if right else ab[0]:.1f}" y="{ab[3] - 1.5:.1f}" class="alab" style="fill:{COL[sched]}" '
                   f'text-anchor="{"end" if right else "start"}">{alab}</text>')
    out.append("</svg>")
    return "".join(out), min(low)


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
    for name, title in (("france", "Capital of France"), ("burkina", "Capital of Burkina Faso")):
        txt, lo = card_svg(w, title, res["cards"][name])
        (svg / f"{name}.svg").write_text(txt, encoding="utf-8")
        print(f"{name}.svg: lowest plotted recall {lo:.3f}"
              + ("  WARNING: below the 70% axis floor, say so in the caption" if lo < YMIN else ""))
    pol = HERE / "blog_numbers_policy.json"
    if pol.exists():
        A = json.loads(pol.read_text())["A_equal_memorized_vs_sm2"]
        (svg / "bins.svg").write_text(bins_svg(A), encoding="utf-8")
    for name, c in res["cards"].items():
        print(name, f"S={c['S_after_learning']:.2f} D={c['D_after_learning']:.2f}")
        for sch in ("sm2", "fsrs"):
            st = c[sch]
            print(f"  {sch}: reviews/yr {st['reviews_mean']:.2f} (median {st['reviews_median']}), lapses {st['lapses_mean']:.2f}, "
                  f"forgotten>=1 {st['share_forgotten_at_least_once']:.2f}, mean R {st['mean_recall']:.3f}, R at review {st['recall_at_review']:.3f} "
                  f"(after day 1 {st['recall_at_review_after_day1']:.3f}); typical: mean R {st['typical']['mean_recall']:.3f}, "
                  f"R at review after day 1 {st['typical']['recall_at_review_after_day1']:.3f}; "
                  f"typical {[(a, round(b, 2), c2) for a, b, c2 in st['typical']['reviews']]}")
    print({k: v for k, v in h.items()})


if __name__ == "__main__":
    main()

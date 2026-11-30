"""Blog chart: per-user workload change with FSRS at equal memorized (replaces blog_cards.py's ratio histogram).

Reader feedback (11-30): the ratio axis ("FSRS answers per day / SM-2 answers per day") was hard to read. This version
shows the workload change in %, a title with the takeaway, "Share of users" on the y axis, shaded "less work" /
"more work" zones, and each series' average (the 9% and 16% of the text) as a marker.

usage: python blog_hist.py   (writes work/blog_svg/ratio_hist.svg and blog_hist.json)
"""
import gzip
import json
from pathlib import Path

import numpy as np

from aggregate import per_user

HERE = Path(__file__).resolve().parent
EDGES = [0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 99]
LABELS = [("≥40%", "less"), ("30–40%", "less"), ("20–30%", "less"), ("10–20%", "less"), ("0–10%", "less"),
          ("0–10%", "more"), ("≥10%", "more")]
SERIES = (("rep", "var(--c-fsrs)", "vs SM-2 in the same simulator"), ("act", "var(--c-alt)", "vs what users actually did"))


def xpos(r, L, pw):
    """Position of a ratio on the binned axis (linear inside the 0.1-wide bins, clamped to the open-ended ones)."""
    i = int(np.clip(np.searchsorted(EDGES, r, side="right") - 1, 0, len(EDGES) - 2))
    lo, hi = EDGES[i], EDGES[i + 1]
    f = 0.5 if hi - lo > 0.2 else (r - lo) / (hi - lo)
    return L + (i + f) * pw


def svg(h, stats):
    W, H, L, R, T, B = 480, 300, 52, 10, 74, 62
    nb, pw = len(LABELS), (W - 52 - 10) / len(LABELS)
    ymax = 0.5
    y = lambda v: T + (H - T - B) * (1 - v / ymax)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="For most users, FSRS means less work than SM-2: share of users '
         f'by workload change with FSRS at the same memorized" xmlns="http://www.w3.org/2000/svg" class="chart">',
         f'<text x="{L}" y="20" class="ptitle">For most users, FSRS means less work than SM-2</text>']
    xs = L + 5 * pw
    # zones: less work with FSRS (first five bins), more work (last two)
    o.append(f'<rect x="{L}" y="{T - 22}" width="{xs - L:.1f}" height="{y(0) - T + 22:.1f}" fill="var(--c-fsrs)" fill-opacity="0.07"/>'
             f'<rect x="{xs:.1f}" y="{T - 22}" width="{W - R - xs:.1f}" height="{y(0) - T + 22:.1f}" fill="var(--c-sm2)" fill-opacity="0.09"/>'
             f'<text x="{(L + xs) / 2:.1f}" y="{T - 8}" class="tick" text-anchor="middle" font-weight="600">Less work with FSRS</text>'
             f'<text x="{(xs + W - R) / 2:.1f}" y="{T - 8}" class="tick" text-anchor="middle" font-weight="600">More work</text>')
    for g in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{y(g) + 4:.1f}" class="tick" text-anchor="end">{int(g * 100)}%</text>')
    o.append(f'<text transform="translate(12,{(T + y(0)) / 2:.1f}) rotate(-90)" class="tick" text-anchor="middle">Share of users</text>')
    bw = (pw - 8) / 2
    for j, (key, col, nm) in enumerate(SERIES):
        for i, v in enumerate(h[key]):
            x0 = L + i * pw + 4 + j * (bw + 2)
            a, b = LABELS[i]
            o.append(f'<rect x="{x0:.1f}" y="{y(v):.1f}" width="{bw - 1:.1f}" height="{y(0) - y(v):.1f}" rx="2" fill="{col}">'
                     f'<title>{nm}: {v * 100:.1f}% of users have {a} {b} workload with FSRS</title></rect>')
    for i, (a, b) in enumerate(LABELS):
        cx = L + (i + 0.5) * pw
        o.append(f'<text x="{cx:.1f}" y="{y(0) + 16}" class="tick" text-anchor="middle">{a}</text>'
                 f'<text x="{cx:.1f}" y="{y(0) + 29}" class="tick" text-anchor="middle">{b}</text>')
    # averages (the 9% and 16% of the text) as small triangles under the axis line
    for j, (key, col, nm) in enumerate(SERIES):
        m = stats[key]["mean_ratio"]
        x = xpos(m, L, pw)
        yy = y(0) + 2
        o.append(f'<path d="M{x:.1f},{yy:.1f} l-5,-9 h10 z" fill="{col}" stroke="var(--bg)" stroke-width="1">'
                 f'<title>{nm}: average {abs(m - 1) * 100:.0f}% less workload</title></path>')
    o.append(f'<text x="{(W + L) / 2:.1f}" y="{H - 12}" class="tick" text-anchor="middle">Workload with FSRS vs SM-2, '
             f'same cards memorized</text>')
    o.append("</svg>")
    return "".join(o)


def main():
    rows = [json.loads(line) for line in gzip.open(HERE / "per_user.jsonl.gz", "rt")]
    rows = [r for r in rows if "error" not in r]
    pu = [per_user(r, "v0") for r in rows]
    h, stats = {}, {}
    for key, _, _ in SERIES:
        v = np.array([p[key]["ratio_answers"] for p in pu])
        h[key] = (np.histogram(v, EDGES)[0] / v.size).tolist()
        stats[key] = dict(users=int(v.size), mean_ratio=float(v.mean()), median_ratio=float(np.median(v)),
                          share_less=float((v < 1).mean()))
    out = HERE / "work" / "blog_svg"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ratio_hist.svg").write_text(svg(h, stats), encoding="utf-8")
    (HERE / "blog_hist.json").write_text(json.dumps(dict(bins=h, stats=stats), indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

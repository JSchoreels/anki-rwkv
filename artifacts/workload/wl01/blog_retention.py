"""Blog chart: share of users by their real SM-2 retention, each bar split into "less work" / "more work" with FSRS.

Retention = the users' real SM-2 retention on review answers (v0 actual, simulated card subset). Split = FSRS at the
same memorized against what users actually did (v0, aggregate.per_user), on the Anki-floor numbers (desired retention
grid 0.70-0.99, per_user.jsonl.gz). The same split without the floor (floor_users_rows.jsonl.gz replacing the 727
floor users' rows, grid down to 0.40) is written to the json for the caption.

usage: python blog_retention.py   (writes work/blog_svg/retention_hist.svg and blog_retention.json)
"""
import gzip
import json
from pathlib import Path

import numpy as np

from aggregate import per_user

HERE = Path(__file__).resolve().parent
EDGES = [0, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 2]
LABELS = ["<70", "70–75", "75–80", "80–85", "85–90", "90–95", "≥95"]


def split(rows):
    ret = np.array([r["v0"]["actual"]["retention"] for r in rows])
    more = np.array([per_user(r, "v0")["act"]["ratio_answers"] >= 1 for r in rows])
    b = np.clip(np.digitize(ret, EDGES) - 1, 0, len(LABELS) - 1)
    n = ret.size
    return [dict(bin=LABELS[i], users=int((b == i).sum()), share=float((b == i).sum() / n),
                 share_less=float(((b == i) & ~more).sum() / n), share_more=float(((b == i) & more).sum() / n),
                 more_within=float(more[b == i].mean()) if (b == i).any() else 0.0) for i in range(len(LABELS))], \
        dict(users=int(n), more=int(more.sum()), median_retention=float(np.median(ret)),
             more_below80=float(more[ret < 0.8].mean()), more_above80=float(more[ret >= 0.8].mean()),
             users_below80=int((ret < 0.8).sum()))


def svg(bins):
    W, H, L, R, T, B = 480, 318, 52, 10, 78, 58
    pw = (W - L - R) / len(bins)
    ymax = 0.30
    y = lambda v: T + (H - T - B) * (1 - v / ymax)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share of users by their real SM-2 retention, split into users '
         f'with less and with more work with FSRS at the same memorized" xmlns="http://www.w3.org/2000/svg" class="chart">',
         f'<text x="{L}" y="20" class="ptitle">More work with FSRS: mostly users who forgot a lot</text>',
         f'<rect x="{L}" y="36" width="12" height="12" rx="2" fill="var(--c-fsrs)"/>'
         f'<text x="{L + 18}" y="46.5" class="tick">less work with FSRS</text>'
         f'<rect x="{L + 178}" y="36" width="12" height="12" rx="2" fill="var(--c-sm2)"/>'
         f'<text x="{L + 196}" y="46.5" class="tick">more work (% of the bar)</text>']
    for g in (0, 0.1, 0.2, 0.3):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{y(g) + 4:.1f}" class="tick" text-anchor="end">{int(round(g * 100))}%</text>')
    o.append(f'<text transform="translate(12,{(T + y(0)) / 2:.1f}) rotate(-90)" class="tick" text-anchor="middle">Share of users</text>')
    bw = pw - 12
    for i, b in enumerate(bins):
        x0 = L + i * pw + 6
        yl, ym = y(b["share_less"]), y(b["share_less"] + b["share_more"])
        o.append(f'<rect x="{x0:.1f}" y="{yl:.1f}" width="{bw:.1f}" height="{y(0) - yl:.1f}" fill="var(--c-fsrs)">'
                 f'<title>{b["bin"]}% real retention: {100 * b["share_less"]:.1f}% of all users, less work with FSRS</title></rect>')
        if b["share_more"] > 0:
            o.append(f'<rect x="{x0:.1f}" y="{ym:.1f}" width="{bw:.1f}" height="{yl - ym:.1f}" fill="var(--c-sm2)">'
                     f'<title>{b["bin"]}% real retention: {100 * b["share_more"]:.1f}% of all users, more work with FSRS</title></rect>')
        o.append(f'<text x="{x0 + bw / 2:.1f}" y="{ym - 6:.1f}" class="tick" text-anchor="middle" font-weight="600" '
                 f'fill="var(--c-sm2)" style="fill:var(--c-sm2)">{100 * b["more_within"]:.0f}%</text>')
        o.append(f'<text x="{L + (i + 0.5) * pw:.1f}" y="{y(0) + 18}" class="tick" text-anchor="middle">{b["bin"]}</text>')
    o.append(f'<text x="{(W + L) / 2:.1f}" y="{H - 12}" class="tick" text-anchor="middle">Real retention under SM-2 on review answers (%)'
             '</text>')
    o.append("</svg>")
    return "".join(o)


def main():
    old = {}
    for line in gzip.open(HERE / "per_user.jsonl.gz", "rt"):
        r = json.loads(line)
        if "error" not in r:
            old[r["user"]] = r
    new = {}
    for line in gzip.open(HERE / "floor_users_rows.jsonl.gz", "rt"):
        r = json.loads(line)
        new[r["user"]] = r
    floor_bins, floor_stats = split(list(old.values()))
    nofloor_bins, nofloor_stats = split(list({**old, **new}.values()))
    out = HERE / "work" / "blog_svg"
    out.mkdir(parents=True, exist_ok=True)
    (out / "retention_hist.svg").write_text(svg(floor_bins), encoding="utf-8")
    res = dict(comparison="v0, FSRS at the same memorized vs what users actually did; split on workload ratio >= 1",
               anki_floor=dict(bins=floor_bins, stats=floor_stats), no_floor=dict(bins=nofloor_bins, stats=nofloor_stats))
    (HERE / "blog_retention.json").write_text(json.dumps(res, indent=1))
    for nm in ("anki_floor", "no_floor"):
        print(nm, res[nm]["stats"], [(b["bin"], round(100 * b["share"], 1), round(100 * b["more_within"])) for b in res[nm]["bins"]])


if __name__ == "__main__":
    main()

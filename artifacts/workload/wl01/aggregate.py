"""WL01 aggregation: equal-memorized matching per user, bootstrap CIs over users, Markdown tables.
Usage: python aggregate.py --runs <dir with user_*.json> --out-md tables.md --out-json summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

B = 2000


def boot(x, fn, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, x.size, (B, x.size))
    v = np.array([fn(x[i]) for i in idx])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def match(target, xs, grid):
    """DR where the (monotone-forced) curve xs(DR) equals target; flag below/above the grid."""
    xs = np.maximum.accumulate(np.asarray(xs, float))
    if target < xs[0]:
        return grid[0], "below"
    if target > xs[-1]:
        return grid[-1], "above"
    # np.interp needs strictly increasing xp: drop flat duplicates
    keep = np.r_[True, np.diff(xs) > 0]
    return float(np.interp(target, xs[keep], np.asarray(grid)[keep])), "in"


def per_user(r, v):
    x = r[v]
    grid = np.array(x["fsrs"]["dr"])
    f = {k: np.array(x["fsrs"][k]) for k in ("answers", "review_answers", "secs", "memorized", "retention")}
    out = {}
    for ref_name, ref in (("act", x["actual"]), ("rep", x["sm2_replay"])):
        dr, flag = match(ref["memorized"], f["memorized"], grid)
        at = {k: float(np.interp(dr, grid, f[k])) for k in f}
        out[ref_name] = dict(dr=dr, flag=flag, ratio_answers=at["answers"] / ref["answers"],
                             ratio_review=at["review_answers"] / max(ref["review_answers"], 1e-9),
                             ratio_secs=at["secs"] / ref["secs"], fsrs_answers=at["answers"],
                             fsrs_review=at["review_answers"], fsrs_secs=at["secs"], fsrs_retention=at["retention"])
        drw, flagw = match(ref["answers"], f["answers"], grid)
        mw = float(np.interp(drw, grid, f["memorized"]))
        out[ref_name].update(dr_eqw=drw, flag_eqw=flagw, mem_ratio_eqw=mw / ref["memorized"])
    return out


def pct(x):
    return f"{100 * (x - 1):+.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, nargs="+")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--pack", default=None, help="also write all per-user results to this .jsonl.gz")
    a = ap.parse_args()
    rows, errors = [], []
    for d in a.runs:
        for f in sorted(Path(d).glob("user_*.json")):
            r = json.loads(f.read_text())
            (errors if "error" in r else rows).append(r)
    if a.pack:
        import gzip
        with gzip.open(a.pack, "wt", encoding="utf-8") as fh:
            for r in sorted(rows + errors, key=lambda r: r["user"]):
                fh.write(json.dumps(r) + "\n")
    rng = np.random.default_rng(20261130)
    n = len(rows)
    S = {"users": n, "errors": len(errors), "error_examples": [e["error"] for e in errors[:5]]}
    af = {k: np.array([r["actual_full"][k] for r in rows]) for k in ("answers", "review_answers", "secs", "retention", "memorized_v0")}
    S["sm2_rows"] = int(sum(r["n_rows"] for r in rows))
    S["sm2_review_rows"] = int(sum(r["actual_full"]["n_rev"] for r in rows))
    md = [f"Users: {n} (errors {len(errors)}); SM-2-era answers: {S['sm2_rows']:,}; review-state answers: {S['sm2_review_rows']:,}.", ""]
    md += ["### SM-2 era, actual (whole collection, per-user values; mean [95% CI] and median)", "",
           "| Measure | Mean | 95% CI of mean | Median | P10 | P90 |", "|---|---|---|---|---|---|"]
    desc = [("Answers per day (all)", af["answers"], 1), ("Review-state answers per day", af["review_answers"], 1),
            ("Minutes per day (60 s cap)", af["secs"] / 60, 1), ("True retention (review state)", af["retention"] * 100, 1),
            ("Memorized (cards, FSRS-6 fit)", af["memorized_v0"], 0),
            ("Cards introduced", np.array([r["n_cards"] for r in rows]), 0),
            ("Window length (days)", np.array([r["n_days"] for r in rows]), 0),
            ("Share of days studied (%)", np.array([r["study_share"] for r in rows]) * 100, 1)]
    S["sm2"] = {}
    for name, x, dp in desc:
        lo, hi = boot(x, np.mean, rng)
        md.append(f"| {name} | {x.mean():.{dp}f} | {lo:.{dp}f} to {hi:.{dp}f} | {np.median(x):.{dp}f} | {np.percentile(x, 10):.{dp}f} | {np.percentile(x, 90):.{dp}f} |")
        S["sm2"][name] = dict(mean=float(x.mean()), ci=[lo, hi], median=float(np.median(x)))
    pred = np.array([r["pred_ret_rev"] for r in rows])
    md += ["", f"FSRS-6 predicted mean retention on the same review-state answers: mean {100 * np.nanmean(pred):.1f}% vs actual {100 * af['retention'].mean():.1f}%.", ""]
    # calibration bins
    cb = np.sum([np.array(r["calib_all"]) for r in rows], 0)
    md += ["### Calibration of the per-user FSRS-6 fit on SM-2-era answers (all users pooled, t >= 1 day)", "",
           "| Days since previous answer | Answers | Predicted recall | Actual recall |", "|---|---|---|---|"]
    for lab, (cnt, p, y) in zip(["1-2", "3-7", "8-21", "22-60", "61-180", "181+"], cb):
        md.append(f"| {lab} | {int(cnt):,} | {100 * p / max(cnt, 1):.1f}% | {100 * y / max(cnt, 1):.1f}% |")
    ll = np.array([[r["ll_B_raw"], r["ll_B_recal"]] for r in rows])
    rc = np.array([r["recal"] for r in rows])
    md += ["", f"Recalibration on half B (V1 truth): LogLoss {ll[:, 0].mean():.4f} -> {ll[:, 1].mean():.4f} (mean over users); median coefficients a={np.median(rc[:, 0]):.3f}, b={np.median(rc[:, 1]):.3f}, c={np.median(rc[:, 2]):.3f}.", ""]
    # replay validation
    S["variants"] = {}
    for v, title in (("v0", "V0 in-model (scheduler = truth = FSRS-6 fit on all SM-2-era answers)"),
                     ("v1", "V1 cross-fit (scheduler = FSRS-6 fit on card half A; truth = FSRS-6 fit on half B + logistic recalibration)")):
        act = np.array([[r[v]["actual"][k] for k in ("answers", "review_answers", "secs", "retention", "memorized")] for r in rows])
        rep = np.array([[r[v]["sm2_replay"][k] for k in ("answers", "review_answers", "secs", "retention", "memorized")] for r in rows])
        md += [f"### {title}", "", "Replay check: the default SM-2 rule run in the simulator on the same cards, learning phases, study days and retirement days, outcomes drawn from the truth model, against what the SM-2 users actually did (simulated card subset).", "",
               "| Measure | Actual (mean) | Replay (mean) | Median of replay/actual | P10 to P90 of replay/actual |", "|---|---|---|---|---|"]
        for j, (name, scale) in enumerate([("Answers per day", 1), ("Review-state answers per day", 1), ("Minutes per day", 1 / 60), ("Retention (%)", 100), ("Memorized (cards)", 1)]):
            q = rep[:, j] / act[:, j]
            md.append(f"| {name} | {act[:, j].mean() * scale:.1f} | {rep[:, j].mean() * scale:.1f} | {np.median(q):.3f} | {np.percentile(q, 10):.3f} to {np.percentile(q, 90):.3f} |")
        m = [per_user(r, v) for r in rows]
        S["variants"][v] = {}
        for ref, ref_title in (("act", "FSRS (simulated) vs SM-2 actual"), ("rep", "FSRS (simulated) vs SM-2 replay (both simulated)")):
            flags = np.array([x[ref]["flag"] for x in m])
            dr = np.array([x[ref]["dr"] for x in m])
            md += ["", f"**{ref_title}, at equal memorized** (users matched inside the DR grid 0.70-0.99: {(flags == 'in').sum()}; SM-2 memorized below FSRS at DR 0.70: {(flags == 'below').sum()}; above FSRS at DR 0.99: {(flags == 'above').sum()}; all users kept, out-of-grid users at the grid end)", "",
                   "| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |", "|---|---|---|---|---|---|---|---|---|---|"]
            S["variants"][v][ref] = {"flags": {k: int((flags == k).sum()) for k in ("in", "below", "above")}}
            for key, name in (("ratio_answers", "All answers per day"), ("ratio_review", "Review-state answers per day"), ("ratio_secs", "Seconds per day (60 s cap)")):
                q = np.array([x[ref][key] for x in m])
                lo, hi = boot(q, np.mean, rng)
                mlo, mhi = boot(q, np.median, rng)
                md.append(f"| {name} | {q.mean():.3f} | {lo:.3f} to {hi:.3f} | {np.median(q):.3f} | {mlo:.3f} to {mhi:.3f} | {np.percentile(q, 10):.3f} | {np.percentile(q, 25):.3f} | {np.percentile(q, 75):.3f} | {np.percentile(q, 90):.3f} | {100 * (q < 1).mean():.0f}% |")
                S["variants"][v][ref][key] = dict(mean=float(q.mean()), ci=[lo, hi], median=float(np.median(q)), median_ci=[mlo, mhi],
                                                  p10=float(np.percentile(q, 10)), p90=float(np.percentile(q, 90)))
            fa = np.array([x[ref]["fsrs_answers"] for x in m]); fr = np.array([x[ref]["fsrs_review"] for x in m])
            fs = np.array([x[ref]["fsrs_secs"] for x in m]); ft = np.array([x[ref]["fsrs_retention"] for x in m])
            md += ["", f"DR needed by FSRS: mean {dr.mean():.3f}, median {np.median(dr):.3f}, P10 {np.percentile(dr, 10):.3f}, P90 {np.percentile(dr, 90):.3f}. FSRS true retention there: mean {100 * ft.mean():.1f}%. FSRS workload there (simulated subset, mean per user): {fa.mean():.1f} answers/day, {fr.mean():.1f} review-state answers/day, {fs.mean() / 60:.1f} min/day.",
                   f"Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): {fa.sum() / (act[:, 0] if ref == 'act' else rep[:, 0]).sum():.3f}."]
            S["variants"][v][ref]["dr"] = dict(mean=float(dr.mean()), median=float(np.median(dr)))
            q = np.array([x[ref]["mem_ratio_eqw"] for x in m])
            fl = np.array([x[ref]["flag_eqw"] for x in m])
            lo, hi = boot(q, np.mean, rng)
            mlo, mhi = boot(q, np.median, rng)
            md += [f"Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean {q.mean():.3f} (95% CI {lo:.3f} to {hi:.3f}), median {np.median(q):.3f} (95% CI {mlo:.3f} to {mhi:.3f}); users inside the grid {(fl == 'in').sum()}.", ""]
            S["variants"][v][ref]["mem_ratio_eqw"] = dict(mean=float(q.mean()), ci=[lo, hi], median=float(np.median(q)), median_ci=[mlo, mhi])
        # single population DR: mean over users of M(DR)/M_act == 1
        grid = np.array(rows[0][v]["fsrs"]["dr"])
        rel = np.array([np.array(r[v]["fsrs"]["memorized"]) / r[v]["actual"]["memorized"] for r in rows]).mean(0)
        wrel = np.array([np.array(r[v]["fsrs"]["answers"]) / r[v]["actual"]["answers"] for r in rows]).mean(0)
        dpop, fpop = match(1.0, rel, grid)
        md += [f"One DR for everybody: the DR at which the mean over users of memorized FSRS/SM-2 equals 1 is {dpop:.3f} ({fpop}); mean workload ratio there {np.interp(dpop, grid, wrel):.3f}.", ""]
        S["variants"][v]["pop_dr"] = dict(dr=dpop, workload_ratio=float(np.interp(dpop, grid, wrel)))
    Path(a.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(a.out_json).write_text(json.dumps(S, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()

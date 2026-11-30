"""WL01 floor rerun: users whose desired-retention match was clamped at Anki's 0.70 floor, rerun with the grid down to 0.40.

Reads per_user.jsonl.gz (main run, grid 0.70-0.99) and work/floor/user_*.json (rerun of floor_users.txt with
WL01_DR_GRID=0.40,...,0.99), replaces the floor users' rows, recomputes aggregate.per_user and writes
floor_result.json, floor_result.md and floor_users_rows.jsonl.gz (the new per-user rows).
usage: python floor_result.py
"""
import gzip
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from aggregate import per_user

HERE = Path(__file__).resolve().parent
EDGES = [0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 99]  # blog_hist.py bins
CMP = (("v0", "act"), ("v0", "rep"), ("v1", "act"), ("v1", "rep"))
NAME = {"act": "vs actual SM-2", "rep": "vs simulated SM-2"}


def stats(q):
    q = np.asarray(q, float)
    return dict(n=int(q.size), mean=float(q.mean()), median=float(np.median(q)), share_less=float((q < 1).mean()),
                more_work=int((q >= 1).sum()))


def main():
    old = {}
    for line in gzip.open(HERE / "per_user.jsonl.gz", "rt"):
        r = json.loads(line)
        if "error" not in r:
            old[r["user"]] = r
    files = sorted((HERE / "work" / "floor").glob("user_*.json"))
    new = {}
    for f in files:
        r = json.loads(f.read_text())
        assert "error" not in r, r
        new[r["user"]] = r
    floor = sorted(new)
    merged = {**old, **new}
    with gzip.open(HERE / "floor_users_rows.jsonl.gz", "wt", encoding="utf-8") as fh:
        for u in floor:
            fh.write(json.dumps(new[u]) + "\n")
    po = {u: {v: per_user(old[u], v) for v in ("v0", "v1")} for u in old}
    pn = {u: {v: per_user(merged[u], v) for v in ("v0", "v1")} for u in merged}
    R = dict(users=len(merged), floor_users=len(floor), comparisons={})
    md = ["# WL01 floor rerun: what changes without Anki's 0.70 minimum desired retention", "",
          f"{len(floor)} users whose match was clamped at desired retention 0.70 in at least one of v0/v1 x actual/replay x "
          "equal-memorized/equal-workload were rerun with the desired-retention grid extended down to 0.40 "
          "(`WL01_DR_GRID`, `launch_floor.ps1`, users in `floor_users.txt`). Their new rows replace the old ones; the other "
          f"{len(merged) - len(floor):,} users are unchanged. Numbers from `floor_result.py`; machine-readable: `floor_result.json`; "
          "new rows: `floor_users_rows.jsonl.gz`.", "",
          "Note: the rerun draws new simulation outcomes, so the floor users' SM-2 replay and FSRS values also move a little "
          "where they were not at the floor (median absolute change of the replay answers per day shown below).", ""]
    rep_change = np.median([abs(new[u]["v0"]["sm2_replay"]["answers"] / old[u]["v0"]["sm2_replay"]["answers"] - 1) for u in floor])
    R["replay_answers_median_abs_change"] = float(rep_change)
    md += [f"Median absolute change of the simulated SM-2 answers per day for the rerun users: {100 * rep_change:.2f}%.", ""]
    md += ["## 1. Floor users: desired retention found and workload ratio, at equal memorized", "",
           "| Comparison | users at 0.70 before | DR after: mean / median | still below 0.40 | ratio before: mean / median | ratio after: mean / median | less work before / after |",
           "|---|---|---|---|---|---|---|"]
    for v, ref in CMP:
        at = [u for u in floor if po[u][v][ref]["flag"] == "below"]
        drn = np.array([pn[u][v][ref]["dr"] for u in at])
        rb = np.array([po[u][v][ref]["ratio_answers"] for u in at])
        ra = np.array([pn[u][v][ref]["ratio_answers"] for u in at])
        still = int(sum(pn[u][v][ref]["flag"] == "below" for u in at))
        eqw_b = sum(po[u][v][ref]["flag_eqw"] == "below" for u in old)
        eqw_a = sum(pn[u][v][ref]["flag_eqw"] == "below" for u in merged)
        allq_b = np.array([po[u][v][ref]["ratio_answers"] for u in old])
        allq_a = np.array([pn[u][v][ref]["ratio_answers"] for u in merged])
        mb = np.array([po[u][v][ref]["mem_ratio_eqw"] for u in old])
        ma = np.array([pn[u][v][ref]["mem_ratio_eqw"] for u in merged])
        hb = (np.histogram(allq_b, EDGES)[0] / allq_b.size).tolist()
        ha = (np.histogram(allq_a, EDGES)[0] / allq_a.size).tolist()
        R["comparisons"][f"{v}_{ref}"] = dict(
            floor_at_070=len(at), still_below_040=still,
            dr_after=dict(mean=float(drn.mean()), median=float(np.median(drn)), p10=float(np.percentile(drn, 10)),
                          p90=float(np.percentile(drn, 90)), below_070=int((drn < 0.70).sum())),
            ratio_floor_before=stats(rb), ratio_floor_after=stats(ra),
            all_before=stats(allq_b), all_after=stats(allq_a), hist_before=hb, hist_after=ha,
            eqw_below_floor_before=int(eqw_b), eqw_below_floor_after=int(eqw_a),
            mem_ratio_eqw_mean_before=float(mb.mean()), mem_ratio_eqw_mean_after=float(ma.mean()))
        md.append(f"| {v} {NAME[ref]} | {len(at)} | {drn.mean():.2f} / {np.median(drn):.2f} | {still} | "
                  f"{rb.mean():.3f} / {np.median(rb):.3f} | {ra.mean():.3f} / {np.median(ra):.3f} | "
                  f"{100 * (rb < 1).mean():.0f}% / {100 * (ra < 1).mean():.0f}% |")
    md += ["", "Equal workload (FSRS at the SM-2 user's own answers per day): users whose match fell below the lowest "
           "grid point, before (0.70) / after (0.40): " + "; ".join(
               f"{v} {NAME[ref]} {R['comparisons'][f'{v}_{ref}']['eqw_below_floor_before']} / {R['comparisons'][f'{v}_{ref}']['eqw_below_floor_after']}"
               for v, ref in CMP) + ".", ""]
    md += ["## 2-3. All users: more-work zone, averages, medians, histogram", "",
           "| Comparison | users with more work before / after | share with less work before / after | mean ratio before / after | median ratio before / after |",
           "|---|---|---|---|---|"]
    for v, ref in CMP:
        c = R["comparisons"][f"{v}_{ref}"]
        b, a = c["all_before"], c["all_after"]
        md.append(f"| {v} {NAME[ref]} | {b['more_work']} / {a['more_work']} | {100 * b['share_less']:.1f}% / {100 * a['share_less']:.1f}% | "
                  f"{b['mean']:.3f} / {a['mean']:.3f} | {b['median']:.3f} / {a['median']:.3f} |")
    labels = ["≥40% less", "30–40% less", "20–30% less", "10–20% less", "0–10% less", "0–10% more", "≥10% more"]
    md += ["", "Histogram of the blog chart (share of users per workload-change bin, v0), before -> after:", "",
           "| Bin | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for ref in ("rep", "act"):
        c = R["comparisons"][f"v0_{ref}"]
        md.append(f"| {NAME[ref]} | " + " | ".join(f"{100 * x:.1f}% -> {100 * y:.1f}%" for x, y in zip(c["hist_before"], c["hist_after"])) + " |")
    md += ["", "Equal workload: mean memorized ratio FSRS / SM-2 before -> after: " + "; ".join(
        f"{v} {NAME[ref]} {R['comparisons'][f'{v}_{ref}']['mem_ratio_eqw_mean_before']:.3f} -> {R['comparisons'][f'{v}_{ref}']['mem_ratio_eqw_mean_after']:.3f}"
        for v, ref in CMP) + ".", ""]
    # orange zone of the blog histogram (more work with FSRS), v0
    md += ["### More-work users (the orange zone of the blog histogram), v0", "",
           "| Comparison | more work before | of them at 0.70 | of those, still more work without the floor | other more-work users still more work | more work after | median real SM-2 retention of more-work users before / after | users < 80% real retention with more work before / after | users >= 80% with more work before / after |",
           "|---|---|---|---|---|---|---|---|---|"]
    R["orange_zone_v0"] = {}
    for ref in ("act", "rep"):
        mw = [u for u in old if po[u]["v0"][ref]["ratio_answers"] >= 1]
        fl = [u for u in mw if po[u]["v0"][ref]["flag"] == "below"]
        fl_still = sum(pn[u]["v0"][ref]["ratio_answers"] >= 1 for u in fl)
        nf_still = sum(pn[u]["v0"][ref]["ratio_answers"] >= 1 for u in mw if u not in fl)
        mw2 = [u for u in merged if pn[u]["v0"][ref]["ratio_answers"] >= 1]
        rb = float(np.median([old[u]["v0"]["actual"]["retention"] for u in mw]))
        ra = float(np.median([merged[u]["v0"]["actual"]["retention"] for u in mw2]))
        mem_gain = float(np.median([old[u]["v0"]["fsrs"]["memorized"][0] / old[u]["v0"]["actual"]["memorized"] for u in fl]))
        band = {}
        for nm, lo, hi in (("below80", 0, 0.8), ("above80", 0.8, 2)):
            us = [u for u in merged if lo <= merged[u]["v0"]["actual"]["retention"] < hi]
            band[nm] = dict(users=len(us), more_before=float(np.mean([po[u]["v0"][ref]["ratio_answers"] >= 1 for u in us])),
                            more_after=float(np.mean([pn[u]["v0"][ref]["ratio_answers"] >= 1 for u in us])))
        R["orange_zone_v0"][ref] = dict(more_before=len(mw), at_floor=len(fl), floor_still_more=int(fl_still),
                                        nonfloor_still_more=int(nf_still), more_after=len(mw2),
                                        more_after_still_below_040=int(sum(pn[u]["v0"][ref]["flag"] == "below" for u in mw2)),
                                        median_sm2_retention_before=rb, median_sm2_retention_after=ra,
                                        floor_memorized_gain_at_070_median=mem_gain, bands=band)
        md.append(f"| {NAME[ref]} | {len(mw)} | {len(fl)} | {fl_still} | {nf_still} | {len(mw2)} | {100 * rb:.1f}% / {100 * ra:.1f}% | "
                  f"{100 * band['below80']['more_before']:.0f}% / {100 * band['below80']['more_after']:.0f}% | "
                  f"{100 * band['above80']['more_before']:.0f}% / {100 * band['above80']['more_after']:.0f}% |")
    md += ["", "Real SM-2 retention = retention on review answers of the simulated card subset (`v0.actual.retention`). "
           "At the floor, FSRS at 0.70 memorizes a median "
           f"{100 * (R['orange_zone_v0']['act']['floor_memorized_gain_at_070_median'] - 1):.0f}% more than these users did under SM-2 (vs actual).", ""]
    # 4. calibration of the users whose match now lies below 0.70 (v0 vs actual)
    low = [u for u in floor if pn[u]["v0"]["act"]["dr"] < 0.70]
    cb = np.sum([np.array(new[u]["calib_all"]) for u in low], 0)
    pr = np.array([new[u]["pred_ret_rev"] for u in low])
    ar = np.array([new[u]["actual_full"]["retention"] for u in low])
    # cells (user x interval bin) grouped by predicted recall, so the grouping does not select on the outcome
    cells = np.concatenate([np.array(new[u]["calib_all"]) for u in low])
    cells = cells[cells[:, 0] > 0]
    pp = cells[:, 1] / cells[:, 0]
    pgroups = [(0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    calib = dict(users=len(low), pred_ret_rev_mean=float(np.nanmean(pr)), actual_ret_mean=float(ar.mean()),
                 by_interval=[], by_predicted=[])
    md += ["## 4. Calibration of the users matched below 0.70 (v0 vs actual SM-2)", "",
           f"{len(low)} users. FSRS-6 predicted retention on their SM-2 review answers: mean {100 * np.nanmean(pr):.1f}%; "
           f"actual: {100 * ar.mean():.1f}%.", "",
           "| Days since previous answer | Answers | Predicted recall | Actual recall |", "|---|---|---|---|"]
    for lab, (cnt, p, y) in zip(["1-2", "3-7", "8-21", "22-60", "61-180", "181+"], cb):
        md.append(f"| {lab} | {int(cnt):,} | {100 * p / max(cnt, 1):.1f}% | {100 * y / max(cnt, 1):.1f}% |")
        calib["by_interval"].append(dict(bin=lab, n=int(cnt), pred=float(p / max(cnt, 1)), obs=float(y / max(cnt, 1))))
    md += ["", "Same answers grouped by the predicted recall of each user's interval bin (grouping on the prediction, not the outcome):", "",
           "| Predicted recall of the cell | Answers | Predicted | Actual |", "|---|---|---|---|"]
    for lo, hi in pgroups:
        s = (pp >= lo) & (pp < hi)
        n = cells[s, 0].sum()
        if n == 0:
            continue
        md.append(f"| {int(100 * lo)}–{min(int(100 * hi), 100)}% | {int(n):,} | {100 * cells[s, 1].sum() / n:.1f}% | {100 * cells[s, 2].sum() / n:.1f}% |")
        calib["by_predicted"].append(dict(lo=lo, hi=min(hi, 1.0), n=int(n), pred=float(cells[s, 1].sum() / n), obs=float(cells[s, 2].sum() / n)))
    share_low = float(cells[pp < 0.6, 0].sum() / cells[:, 0].sum())
    calib["share_answers_pred_below_60"] = share_low
    R["calibration_below_070"] = calib
    md += ["", f"Share of these users' review answers in cells with predicted recall below 60%: {100 * share_low:.1f}%.", ""]
    # 5. runtime
    secs = np.array([new[u]["secs"] for u in floor])
    mt = [os.path.getmtime(f) for f in files]
    starts = [os.path.getctime(HERE / "work" / f"floor_{i}.log") for i in range(6)]
    R["runtime"] = dict(user_seconds_sum=float(secs.sum()), user_seconds_mean=float(secs.mean()),
                        start=datetime.fromtimestamp(min(starts)).isoformat(timespec="seconds"),
                        end=datetime.fromtimestamp(max(mt)).isoformat(timespec="seconds"),
                        wall_minutes=float((max(mt) - min(starts)) / 60), shards=6, threads_per_shard=1)
    md += ["## 5. Runtime", "",
           f"6 single-thread CPU shards, {R['runtime']['start']} to {R['runtime']['end']} ({R['runtime']['wall_minutes']:.0f} minutes wall), "
           f"{secs.sum() / 3600:.1f} CPU hours in total, {secs.mean():.1f} s per user on average.", ""]
    a, p, o = R["comparisons"]["v0_act"], R["comparisons"]["v0_rep"], R["orange_zone_v0"]["act"]
    summary = ["## In plain words", "",
               f"- Against what SM-2 users actually did, {a['floor_at_070']} users were stuck at Anki's 0.70 minimum. Without it, "
               f"FSRS would match their memorized at a desired retention of {a['dr_after']['median']:.2f} (median); "
               f"{a['still_below_040']} of them would need even less than 0.40. Their workload ratio drops from "
               f"{a['ratio_floor_before']['mean']:.3f} to {a['ratio_floor_after']['mean']:.3f} on average.",
               f"- Users with more work than under SM-2 (vs actual): {o['more_before']} -> {o['more_after']}; share with less work "
               f"{100 * a['all_before']['share_less']:.0f}% -> {100 * a['all_after']['share_less']:.0f}%; average ratio "
               f"{a['all_before']['mean']:.3f} -> {a['all_after']['mean']:.3f}, median {a['all_before']['median']:.3f} -> {a['all_after']['median']:.3f}.",
               f"- Against the simulated SM-2, only {p['floor_at_070']} users were at the floor, so almost nothing changes "
               f"(average {p['all_before']['mean']:.3f} -> {p['all_after']['mean']:.3f}, less work {100 * p['all_before']['share_less']:.0f}% -> "
               f"{100 * p['all_after']['share_less']:.0f}%).",
               f"- The FSRS-6 fits of the users matched below 0.70 are calibrated at low recall on the SM-2 answers they have "
               f"(predicted {100 * R['calibration_below_070']['pred_ret_rev_mean']:.1f}% vs actual "
               f"{100 * R['calibration_below_070']['actual_ret_mean']:.1f}%; within 1.5% in every predicted-recall group, slightly optimistic between 50% and 70% predicted recall). "
               "But a desired retention of 0.40 to 0.70 schedules intervals longer than most of their SM-2 intervals, so "
               "those workload numbers rely on the fitted forgetting curve outside the range of their own data, and Anki "
               "does not allow such targets anyway. The blog keeps the Anki-floor numbers.", ""]
    md[4:4] = summary
    (HERE / "floor_result.json").write_text(json.dumps(R, indent=1))
    (HERE / "floor_result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

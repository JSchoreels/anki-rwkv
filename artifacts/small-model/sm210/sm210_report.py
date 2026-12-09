"""SM210 read-out (design.md "Rule"):
  python sm210_report.py report    ->  sm210-result.json / sm210-result.md; exit 0 decided, 2 pending
  python sm210_report.py selftest  ->  committed rows: the next-family Small two-head (SM195 th-ctl, SM197's "sth") vs
                                       Small two-head with session inputs (SM185) gives SM197's published numbers
                                       (732 REF instant -0.167% [-0.206, -0.133], curve -0.018% [-0.060, +0.030];
                                       decisive instant -0.155% [-0.197, -0.123]; 732 F6 instant -0.165%); the verdict
                                       function on synthetic cells.

Statistic (SM183 / SM197 / SM203 / SM207 / SM209, unchanged): per head, % = 100 x (sum over users of LogLoss x reviews
of the arm / the same of the control - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0),
95% percentile CI, on the rule users (a finite row on both heads for every model, equal benchmark sizes).

Rule control CTL: the next-family Small two-head = Small two-head with session inputs (SM185) + SM197's extra pass
(SM195's th-ctl; SM197's key "sth"), its committed rows (origin/sm195). G1 (a rerun of its first 1,000 users in the same
tree) must be bitwise or near; a partial G1 cannot replace the control, so the committed rows are the control either
way (gpu/control = "sth").
Rule sets: the 732 set at REF (w8+s8hx8), the 732 set at F6 (w8+lr2.16.4q6x8, Small's shipped state format; SM209 used
Tiny's T24 here), the 765 decisive users at REF.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM210_REPORT_G", HERE / "gpu"))
OUT = HERE if "SM210_REPORT_G" not in os.environ else G
REPO = "C:/Users/jonat/workspace/anki-rwkv"
W = Path("C:/Users/jonat/workspace/wt")
TR = W / "sm210/work/sm210-train"
RS = W / "sm179-run/artifacts/small-model"
TRACK = "E89-F65e-F77a"
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
HEADS = {"instant": "instant", "curve": "ahead"}
MIN_USERS = {"732": 720, "decisive": 743}
GAIN = -0.02                            # free change (D-1202-01 / D-1202-07)
OTHER_POINT, OTHER_UPPER = 0.02, 0.05   # the other head: no worse than +0.02% (point), CI upper bound <= +0.05%
STOP_RULE = -0.05                       # D-1207-01: a go counts for the stopping rule at >= 0.05% (732 set, REF)
RULE_SETS = (("732_ref", "732", REF), ("732_f6", "732", F6), ("decisive_ref", "decisive", REF))
C = lambda b, s: f"origin/{b}:artifacts/small-model/{b}/gpu/{b}-rows-{s}.jsonl"  # noqa: E731
COMMITTED = {   # committed model: {(set, format): (source, row tags)}
    "sth": {("732", REF): (C("sm195", "732"), ("th-ctl",)), ("732", F6): (C("sm195", "732"), ("th-ctl",)),
            ("decisive", REF): (C("sm195", "decisive"), ("th-ctl",))},
    "sm185th": {("732", REF): (C("sm185", "732"), ("sm185-th-ses",)), ("732", F6): (C("sm186", "732"), ("sm185-th-ses",)),
                ("decisive", REF): (C("sm185", "decisive"), ("sm185-th-ses",))},
}
LOCAL = {"x2": ("x2",)}
NAMES = {
    "sth": "next-family Small two-head: Small two-head with session inputs (SM185) + SM197's extra pass (SM195 th-ctl, "
           "SM197 key sth)",
    "sm185th": "Small two-head with session inputs (SM185), teacher the show-time big model (SM91s2)",
    "x2": "Small two-head cooled down with the session-aware teacher Big with session inputs (SM187) + SM197's extra "
          "pass with curve weight 2 (SM210 arm X2, one seed)",
}
ARMS = ("x2",)   # rule arm (pre-registered), against CTL, both heads
EXTRA = (("x2", "sm185th"), ("sth", "sm185th"))
SM195_TH_CTL = {"training_seconds": 4080.5, "reviews_per_second": 36894, "peak_allocated_mib": 8119}
SM185_PASSES = {"p1": {"minutes": 337.0, "reviews_per_second": 28777, "peak_allocated_mib": 7442},
                "p2": {"minutes": 338.1, "reviews_per_second": 28684, "peak_allocated_mib": 7454}}


def control():
    return "sth"


def parse(raw):
    out = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" in r:
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
    return out


_cache = {}


def source(src):
    if src not in _cache:
        raw = subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True).stdout
        _cache[src] = parse(raw.decode("utf-8"))
    return _cache[src]


def local(s):
    p = G / f"sm210-rows-{s}.jsonl"
    return parse(p.read_text(encoding="utf-8")) if p.exists() else {}


def ll_n(r, head):
    b = r["benchmark"][HEADS[head]]
    return b["LogLoss"], b["size"]


def finite(r, heads):
    return all(ll_n(r, h)[0] is not None and math.isfinite(ll_n(r, h)[0]) and ll_n(r, h)[1] > 0 for h in heads)


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def model_sets(who, s, label):
    if who in COMMITTED:
        src, tags = COMMITTED[who][(s, label)]
        rows = source(src)
        return [rows.get(f"{t}/{label}", {}) for t in tags]
    rows = local(s)
    return [rows.get(f"{t}/{label}", {}) for t in LOCAL[who]]


def compare(arm_sets, ctl_sets, need, heads=("instant", "curve")):
    every = arm_sets + ctl_sets
    common = set.intersection(*(set(s) for s in every)) if every and all(every) else set()
    sizes_ok = lambda u: all(len({ll_n(s[u], h)[1] for s in every}) == 1 for h in heads)  # noqa: E731
    users = sorted(u for u in common if all(finite(s[u], heads) for s in every) and sizes_ok(u))
    nonfinite = sorted({u for s in every for u in s if not finite(s[u], heads)})
    out = {"seeds": len(arm_sets), "rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < need or bool(nonfinite)}
    if not users:
        return out
    for head in heads:
        a = [np.mean([ll_n(s[u], head)[0] * ll_n(s[u], head)[1] for s in arm_sets]) for u in users]
        c = [np.mean([ll_n(s[u], head)[0] * ll_n(s[u], head)[1] for s in ctl_sets]) for u in users]
        n = sum(ll_n(arm_sets[0][u], head)[1] for u in users)
        h = boot(a, c)
        h["arm_logloss"], h["control_logloss"] = round(float(sum(a) / n), 6), round(float(sum(c) / n), 6)
        h["users_better"], h["users_worse"] = int(sum(x < y for x, y in zip(a, c))), int(sum(x > y for x, y in zip(a, c)))
        try:   # report only: cards with 128+ earlier answers (prior buckets of the benchmark reviews)
            def ll128(s, u):
                pb = s[u]["prior_buckets"]
                return sum(pb["benchmark"][HEADS[head]]["ll"][k] for k, e in enumerate(pb["edges"]) if e >= 128)
            ea = [np.mean([ll128(s, u) for s in arm_sets]) for u in users]
            ec = [np.mean([ll128(s, u) for s in ctl_sets]) for u in users]
            h["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
        except (KeyError, TypeError):
            h["answers_128_plus"] = None
        out[head] = h
    return out


def comparison(arm, ctl):
    return {key: compare(model_sets(arm, s, label), model_sets(ctl, s, label), MIN_USERS[s])
            for key, s, label in RULE_SETS}


def verdict(sets):
    """GO (free change) if one head gains on all three rule sets (<= -0.02%, CI upper < 0) and the other head is no
    worse on all three (<= +0.02%, CI upper <= +0.05%). SM209's function, unchanged."""
    if any(c["pending"] for c in sets.values()):
        return "PENDING", {k: c["rule_users"] for k, c in sets.items()}, None
    gain = {h: {k: c[h]["pct"] <= GAIN and c[h]["ci"][1] < 0 for k, c in sets.items()} for h in HEADS}
    ok = {h: {k: c[h]["pct"] <= OTHER_POINT and c[h]["ci"][1] <= OTHER_UPPER for k, c in sets.items()} for h in HEADS}
    head = None
    for h, other in (("instant", "curve"), ("curve", "instant")):
        if all(gain[h].values()) and all(ok[other].values()):
            head = h
            break
    if head:
        v = f"GO ({head})"
    elif all(gain["instant"].values()):
        v = "NO GO (instant gains, curve worse than the limit)"
    elif all(gain["curve"].values()):
        v = "NO GO (curve gains, instant worse than the limit)"
    else:
        v = "NO GO"
    return v, {"gain": gain, "no_worse": ok}, head


def fmt(h):
    return f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def table(sets):
    md = ["| set / format | users | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, c in sets.items():
        for head in HEADS:
            if head not in c:
                md.append(f"| {key} | {c['rule_users']} | {head} | - | - | - | - | - | - |")
                continue
            h = c[head]
            l128 = h.get("answers_128_plus")
            md.append(f"| {key} | {c['rule_users']} | {head} | {h['control_logloss']:.6f} | {h['arm_logloss']:.6f} | "
                      f"{h['pct']:+.4f}% | [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}] | {h['users_better']} / "
                      f"{h['users_worse']} | {fmt(l128) if l128 else '-'} |")
    return md


def training():
    out = {}
    for p in ("p1", "p2"):   # the cool-down passes vs SM185's
        q = RS / f"sm210-th-t187-{p}" / "expertium" / TRACK / "result.json"
        if q.exists():
            r = json.loads(q.read_text())
            d = (r.get("expertium_catch_up") or {}).get("distillation") or {}
            out[f"cool-down {p}"] = {"status": r.get("status"), "reviews": r.get("review_presentations"),
                                     "minutes": round(r.get("training_seconds", 0) / 60, 1),
                                     "reviews_per_second": round(r.get("reviews_per_second") or 0),
                                     "peak_allocated_mib": round(r.get("peak_allocated_mib") or 0),
                                     "teacher_sha256": d.get("teacher_sha256"), "replay": d.get("replay"),
                                     "speed_ratio_vs_sm185": round((r.get("reviews_per_second") or 0)
                                                                   / SM185_PASSES[p]["reviews_per_second"], 4)}
    q = TR / "sm210-x2" / "result.json"
    if q.exists():
        r = json.loads(q.read_text())
        row = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds", "reviews_per_second",
                                      "peak_allocated_mib", "master_sha256", "base_sha256", "curve_loss_weight")}
        row["speed_ratio_vs_sm195_th_ctl"] = round(r["reviews_per_second"] / SM195_TH_CTL["reviews_per_second"], 4) \
            if r.get("reviews_per_second") else None
        out["extra pass x2"] = row
    out["sm195_th_ctl_reference"] = SM195_TH_CTL
    out["sm185_reference"] = SM185_PASSES
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(line)["minutes"] for line in f.read_text().splitlines() if line.strip()), 1) \
        if f.exists() else 0


def g1():
    f = G / "check-ctl-sm210.json"
    return json.loads(f.read_text()) if f.exists() else None


def report():
    ctl = control()
    res = {"control": ctl, "control_name": NAMES[ctl], "gain_bar": GAIN, "other_head_limit": [OTHER_POINT, OTHER_UPPER],
           "stop_rule_bar": STOP_RULE, "rule_sets": [k for k, _, _ in RULE_SETS], "g1": g1(), "rule": {},
           "report_only": {}}
    md = ["# SM210 read-out (sm210_report.py)", "", f"Rule control: {NAMES[ctl]}",
          f"G1: {(res['g1'] or {}).get('verdict', 'not run')}", ""]
    pending = False
    for arm in ARMS:
        sets = comparison(arm, ctl)
        v, detail, head = verdict(sets)
        pending = pending or v == "PENDING"
        entry = {"arm": NAMES[arm], "control": NAMES[ctl], "verdict": v, "detail": detail, "sets": sets}
        if head:
            entry["counts_for_stopping_rule"] = sets["732_ref"][head]["pct"] <= STOP_RULE
        res["rule"][arm] = entry
        tag = f" (counts for the stopping rule: {entry['counts_for_stopping_rule']})" if head else ""
        md += [f"**{arm}: {NAMES[arm]} vs {NAMES[ctl]}: {v}{tag}**", ""] + table(sets) + [""]
    md += ["## Report only", ""]
    for arm, c in EXTRA:
        sets = comparison(arm, c)
        res["report_only"][f"{arm}_vs_{c}"] = {"arm": NAMES[arm], "control": NAMES[c], "sets": sets}
        md.append(f"- {NAMES[arm]} vs {NAMES[c]}: " + "; ".join(
            f"{key} " + ", ".join(f"{h} {fmt(x[h])}" for h in HEADS if h in x) for key, x in sets.items()))
    fc = {}
    for who in ("x2", "sth", "sm185th"):   # format cost F6 vs REF (732 set)
        r = compare(model_sets(who, "732", F6), model_sets(who, "732", REF), MIN_USERS["732"])
        fc[who] = {h: r[h] for h in HEADS if h in r}
    res["format_cost_f6_vs_ref"] = fc
    md.append("- format cost F6 vs REF (732 set): " + "; ".join(
        f"{w} " + ", ".join(f"{h} {fmt(x)}" for h, x in v.items()) for w, v in fc.items() if v))
    res["training"], res["gpu_minutes"] = training(), gpu_minutes()
    md += ["", "Training: " + json.dumps(res["training"]), "", f"GPU minutes: {res['gpu_minutes']}"]
    (OUT / "sm210-result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "sm210-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(line for line in md if line.startswith("**")))
    return 2 if pending else 0


def selftest():
    near = lambda x, y: abs(x - y) < 0.0006  # noqa: E731
    t = comparison("sth", "sm185th")
    a, d, f = t["732_ref"], t["decisive_ref"], t["732_f6"]
    ok1 = (a.get("rule_users") == 723 and near(a["instant"]["pct"], -0.167) and near(a["instant"]["ci"][0], -0.206)
           and near(a["instant"]["ci"][1], -0.133) and near(a["curve"]["pct"], -0.018) and near(a["curve"]["ci"][0], -0.060)
           and near(a["curve"]["ci"][1], 0.030) and d.get("rule_users") == 761 and near(d["instant"]["pct"], -0.155)
           and near(d["instant"]["ci"][0], -0.197) and near(d["instant"]["ci"][1], -0.123)
           and f.get("rule_users") == 723 and near(f["instant"]["pct"], -0.165))
    v, _, head = verdict(t)
    ok2 = v == "GO (instant)" and head == "instant"
    cell = lambda ip, iu, cp, cu: {"pending": False, "rule_users": 723, "instant": {"pct": ip, "ci": [ip - 0.03, iu]},  # noqa: E731
                                   "curve": {"pct": cp, "ci": [cp - 0.03, cu]}}
    cases = {  # SM209's verdict cases: (cells) -> expected
        "go_instant": ([cell(-0.09, -0.06, -0.003, 0.015)] * 3, "GO (instant)"),
        "curve_point_over": ([cell(-0.09, -0.06, 0.0225, 0.0531)] * 3, "NO GO (instant gains, curve worse than the limit)"),
        "curve_upper_over": ([cell(-0.09, -0.06, 0.014, 0.0510)] * 3, "NO GO (instant gains, curve worse than the limit)"),
        "go_curve": ([cell(0.012, 0.016, -0.03, -0.01)] * 3, "GO (curve)"),
        "small_gain": ([cell(-0.019, -0.01, 0.0, 0.01)] * 3, "NO GO"),
        "one_set_fails": ([cell(-0.09, -0.06, 0.0, 0.01)] * 2 + [cell(-0.09, 0.001, 0.0, 0.01)], "NO GO"),
    }
    syn = {k: verdict(dict(zip(("732_ref", "732_f6", "decisive_ref"), cells)))[0] for k, (cells, _) in cases.items()}
    ok3 = all(syn[k] == want for k, (_, want) in cases.items())
    pick = lambda x: {"users": x.get("rule_users"), **{h: [x[h]["pct"], x[h]["ci"]] for h in HEADS if h in x}}  # noqa: E731
    out = {"ok": bool(ok1 and ok2 and ok3), "sth_vs_sm185th": {k: pick(x) for k, x in t.items()},
           "sth_vs_sm185th_verdict": v, "synthetic_verdicts": syn,
           "expected": "SM197 RESULT.md (sth, post hoc): 732 REF instant -0.167% [-0.206, -0.133], curve -0.018% "
                       "[-0.060, +0.030]; decisive instant -0.155% [-0.197, -0.123]; 732 F6 instant -0.165%; under this "
                       "rule: GO (instant)"}
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

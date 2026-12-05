"""SM203 read-out (design.md "Rule"):
  python sm203_report.py report    ->  sm203-result.json / sm203-result.md; exit 0 decided, 2 pending
  python sm203_report.py near      ->  prints the second seed due ("lo" = the labels-only cool-down and its extra pass,
                                       "lo1" = the extra pass only) and exits 0, exit 1 if none is due, 2 if pending
  python sm203_report.py selftest  ->  SM197's committed rows (tth-ctl vs sm183-th-ses) through compare(): SM197's
                                       -0.135% [-0.171, -0.102] instant / -0.010% curve on the 732 set at REF
  python sm203_report.py stream    ->  the labels-only passes' update logs vs SM183's (same data stream, other loss)

Statistic (SM183 / SM197 / SM202): per head, % = 100 x (sum over users of LogLoss x reviews of the arm / the same of
the control - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0), 95% percentile CI, on the
rule users (a finite row on both heads for every model, equal benchmark sizes). With two seeds of an arm, each user's
LogLoss x reviews is the mean over the arm's seeds (the seed-mean model); the controls are single committed models.
Heads: instant ("instant") and curve ("ahead").
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM203_REPORT_G", HERE / "gpu"))
OUT = HERE if "SM203_REPORT_G" not in os.environ else G
REPO = "C:/Users/jonat/workspace/anki-rwkv"
RS = Path("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model")
TRAIN = Path("C:/Users/jonat/workspace/wt/sm203/work/sm203-train")
TRACK = "E89-F65e-F77a"
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
HEADS = {"instant": "instant", "curve": "ahead"}
MIN_USERS = {"732": 720, "decisive": 743}
BAR, NEAR = -0.02, 0.03                 # free change (D-1202-01 / D-1202-07); near-bar band +-0.03%
CURVE_POINT, CURVE_UPPER = 0.02, 0.05   # curve no worse than +0.02% (point), CI upper bound <= +0.05%
RULE_SETS = (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF))
COMMITTED = {   # (set, format): {control tag: branch:path}
    "sm183": {("732", REF): "sm183:artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl",
              ("decisive", REF): "sm183:artifacts/small-model/sm183/gpu/sm183-rows-decisive.jsonl",
              ("732", T24): "sm186:artifacts/small-model/sm186/gpu/sm186-rows-732.jsonl"},
    "sm197": {("732", REF): "sm197:artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl",
              ("decisive", REF): "sm197:artifacts/small-model/sm197/gpu/sm197-rows-decisive.jsonl",
              ("732", T24): "sm197:artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl"},
}
CONTROL_TAG = {"sm183": "sm183-th-ses", "sm197": "tth-ctl"}
NAMES = {
    "lo": "six-layer Tiny two-head with session inputs, labels-only cool-down (SM203)",
    "lo1": "six-layer Tiny two-head with session inputs, labels-only cool-down + one extra pass (SM203)",
    "sm183": "six-layer Tiny two-head with session inputs (SM183), teacher cool-down",
    "sm197": "six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197), teacher cool-down + pass",
}
# rule comparisons (pre-registered): name: (arm prefix, control)
RULE = {"A": ("lo", "sm183"), "D": ("lo1", "sm197")}
# report only: (arm prefix or committed control, control prefix or committed control)
EXTRA = {"lo_vs_sm197": ("lo", "sm197"), "lo1_vs_lo": ("lo1", "lo"), "lo1_vs_sm183": ("lo1", "sm183")}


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


def local(s):
    p = G / f"sm203-rows-{s}.jsonl"
    return parse(p.read_text(encoding="utf-8")) if p.exists() else {}


_cache = {}


def committed(branch_path):
    if branch_path not in _cache:
        raw = subprocess.run(["git", "-C", REPO, "show", branch_path], capture_output=True, check=True).stdout
        _cache[branch_path] = parse(raw.decode("utf-8"))
    return _cache[branch_path]


def ll_n(r, head):
    b = r["benchmark"][HEADS[head]]
    return b["LogLoss"], b["size"]


def finite(r):
    return all(ll_n(r, h)[0] is not None and math.isfinite(ll_n(r, h)[0]) and ll_n(r, h)[1] > 0 for h in HEADS)


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(arm_sets, ctl_sets, need):
    every = arm_sets + ctl_sets
    common = set.intersection(*(set(s) for s in every)) if every and all(every) else set()
    sizes_ok = lambda u: all(len({ll_n(s[u], h)[1] for s in every}) == 1 for h in HEADS)  # noqa: E731
    users = sorted(u for u in common if all(finite(s[u]) for s in every) and sizes_ok(u))
    nonfinite = sorted({u for s in every for u in s if not finite(s[u])})
    out = {"seeds": len(arm_sets), "rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < need or bool(nonfinite)}
    if not users:
        return out
    for head in HEADS:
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


def model_sets(who, s, label, seeds):
    """{user: row} per seed of a local arm prefix, or the single committed control."""
    if who in COMMITTED:
        return [committed(COMMITTED[who][(s, label)]).get(f"{CONTROL_TAG[who]}/{label}", {})]
    rows = local(s)
    return [rows.get(f"{who}{suf}/{label}", {}) for suf in seeds]


def seeds_of(prefix):
    rows = {**local("732"), **local("decisive")}
    return [""] + (["-s2"] if any(k.startswith(prefix + "-s2/") for k in rows) else [])


def comparison(arm, ctl, seeds_arm=None, seeds_ctl=None):
    sa = seeds_arm if seeds_arm is not None else ([""] if arm in COMMITTED else seeds_of(arm))
    sc = seeds_ctl if seeds_ctl is not None else ([""] if ctl in COMMITTED else seeds_of(ctl))
    return {key: compare(model_sets(arm, s, label, sa), model_sets(ctl, s, label, sc), MIN_USERS[s])
            for key, s, label in RULE_SETS}


def verdict(sets):
    if any(c["pending"] for c in sets.values()):
        return "PENDING", {k: c["rule_users"] for k, c in sets.items()}
    inst = {k: c["instant"]["pct"] <= BAR and c["instant"]["ci"][1] < 0 for k, c in sets.items()}
    curve = {k: c["curve"]["pct"] <= CURVE_POINT and c["curve"]["ci"][1] <= CURVE_UPPER for k, c in sets.items()}
    if all(inst.values()) and all(curve.values()):
        v = "GO"
    elif all(inst.values()):
        v = "NO GO (instant passes, curve worse than the limit)"
    else:
        v = "NO GO"
    return v, {"instant_passes": inst, "curve_ok": curve}


def training():
    out = {}
    for f, src in (("sm203-th-lo-p1", "sm183-th-ses-p1"), ("sm203-th-lo-p2", "sm183-th-ses-p2"),
                   ("sm203-th-lo-s2-p1", None), ("sm203-th-lo-s2-p2", None)):
        p = RS / f / "expertium" / TRACK / "result.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        row = {k: r.get(k) for k in ("status", "review_presentations", "training_seconds", "reviews_per_second",
                                      "peak_allocated_mib", "updates", "update_offset_end")}
        row["teacher_in_result"] = "distillation" in (r.get("expertium_catch_up") or {})
        if src:
            q = json.loads((RS / src / "expertium" / TRACK / "result.json").read_text())
            row["teacher_run"] = {k: q.get(k) for k in ("training_seconds", "reviews_per_second", "peak_allocated_mib")}
            row["speed_ratio_vs_teacher"] = round(r["reviews_per_second"] / q["reviews_per_second"], 4) \
                if r.get("reviews_per_second") else None
        out[f] = row
    for f in sorted(TRAIN.glob("*/result.json")):
        r = json.loads(f.read_text())
        out[f.parent.name] = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds",
                                                     "reviews_per_second", "peak_allocated_mib", "commit")}
    sm197 = Path("C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197/gpu/train-sm197-tth-ctl-result.json")
    if sm197.exists():
        q = json.loads(sm197.read_text())
        out["sm197-tth-ctl (teacher cool-down + pass, SM197)"] = {k: q.get(k) for k in (
            "reviews", "training_seconds", "reviews_per_second", "peak_allocated_mib")}
    return out


UPDATE_SAME = ("step", "user_id", "offset", "reviews", "seed", "curve_labels", "instant_labels", "lr")


def stream():
    """Labels-only passes vs SM183's passes, update by update: the same data stream (user, offset, reviews, seed,
    labels, learning rate) and another loss (no teacher term)."""
    out = {}
    for p in (1, 2):
        a = RS / f"sm203-th-lo-p{p}" / "expertium" / TRACK / "updates.jsonl"
        b = RS / f"sm183-th-ses-p{p}" / "expertium" / TRACK / "updates.jsonl"
        if not a.exists():
            continue
        if (RS / f"sm203-th-lo-p{p}" / "resume.json").exists():
            out[f"p{p}"] = {"note": "resumed from a snapshot: the per-update log is split across attempts; not compared"}
            continue
        ua = [json.loads(line) for line in a.read_text(encoding="utf-8").splitlines() if line.strip()]
        ub = [json.loads(line) for line in b.read_text(encoding="utf-8").splitlines() if line.strip()]
        same = sum(all(x.get(k) == y.get(k) for k in UPDATE_SAME) for x, y in zip(ua, ub))
        loss_diff = [abs(x["loss"] - y["loss"]) for x, y in zip(ua, ub)]
        out[f"p{p}"] = {"updates": [len(ua), len(ub)], "same_stream_updates": same,
                        "same_stream_all": same == len(ua) == len(ub),
                        "loss_differs_updates": int(sum(d > 0 for d in loss_diff)),
                        "mean_loss": [float(np.mean([x["loss"] for x in ua])), float(np.mean([y["loss"] for y in ub]))]}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(line)["minutes"] for line in f.read_text().splitlines() if line.strip()), 1) \
        if f.exists() else 0


def near():
    first = {k: comparison(*RULE[k], seeds_arm=[""]) for k in RULE}
    if any(c["pending"] for sets in first.values() for c in sets.values()):
        print("pending: " + json.dumps({k: {s: c["rule_users"] for s, c in v.items()} for k, v in first.items()}))
        return 2
    hits = {k: {s: c["instant"]["pct"] for s, c in v.items() if BAR - NEAR <= c["instant"]["pct"] <= BAR + NEAR}
            for k, v in first.items()}
    due = "lo" if hits["A"] else ("lo1" if hits["D"] else "")
    print(json.dumps({"first_seed": {k: {s: [c["instant"]["pct"], c["instant"]["ci"]] for s, c in v.items()}
                                     for k, v in first.items()}, "near_bar": hits, "second_seed": due}))
    print(f"SECOND_SEED={due}")
    return 0 if due else 1


def fmt(h):
    return f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def report():
    res = {"bar_instant": BAR, "curve_limit": [CURVE_POINT, CURVE_UPPER], "rule": {}, "report_only": {}}
    md = ["# SM203 read-out (sm203_report.py)", ""]
    pending = False
    for k, (arm, ctl) in RULE.items():
        sets = comparison(arm, ctl)
        v, detail = verdict(sets)
        pending = pending or v == "PENDING"
        res["rule"][k] = {"arm": NAMES[arm], "control": NAMES[ctl], "verdict": v, "detail": detail, "sets": sets}
        md += [f"**{k}: {NAMES[arm]} vs {NAMES[ctl]}: {v}**", "",
               "| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for key, c in sets.items():
            for head in HEADS:
                if head not in c:
                    md.append(f"| {key} | {c['rule_users']} | {c['seeds']} | {head} | - | - | - | - | - | - |")
                    continue
                h = c[head]
                l128 = h.get("answers_128_plus")
                md.append(f"| {key} | {c['rule_users']} | {c['seeds']} | {head} | {h['control_logloss']:.6f} | "
                          f"{h['arm_logloss']:.6f} | {h['pct']:+.4f}% | [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}] | "
                          f"{h['users_better']} / {h['users_worse']} | {fmt(l128) if l128 else '-'} |")
        md.append("")
        if any(c["seeds"] == 2 for c in sets.values()):   # each seed alone (report only)
            res["rule"][k]["seed_alone"] = {suf or "s1": comparison(arm, ctl, seeds_arm=[suf]) for suf in ("", "-s2")}
    md += ["## Report only", ""]
    for k, (arm, ctl) in EXTRA.items():
        sets = comparison(arm, ctl)
        res["report_only"][k] = {"arm": NAMES[arm], "control": NAMES[ctl], "sets": sets}
        md.append(f"- {NAMES[arm]} vs {NAMES[ctl]}: " + "; ".join(
            f"{key} instant {fmt(c['instant'])}, curve {fmt(c['curve'])}" for key, c in sets.items() if "instant" in c))
    fc = {}
    for who in ("lo", "lo1", "sm183", "sm197"):   # format cost T24 vs REF on the 732 set
        a = model_sets(who, "732", T24, [""] if who in COMMITTED else seeds_of(who))
        c = model_sets(who, "732", REF, [""] if who in COMMITTED else seeds_of(who))
        r = compare(a, c, MIN_USERS["732"])
        fc[who] = {h: r[h] for h in HEADS if h in r}
    res["format_cost_t24_vs_ref"] = fc
    md.append("- format cost T24 vs REF (732 set): " + "; ".join(
        f"{w} instant {fmt(v['instant'])}" for w, v in fc.items() if "instant" in v))
    res["training"], res["stream"], res["gpu_minutes"] = training(), stream(), gpu_minutes()
    md += ["", "Training: " + json.dumps(res["training"]), "", "Update stream vs SM183: " + json.dumps(res["stream"]), "",
           f"GPU minutes: {res['gpu_minutes']}"]
    (OUT / "sm203-result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "sm203-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(line for line in md if line.startswith("**")))
    return 2 if pending else 0


def selftest():
    sets = comparison("sm197", "sm183")
    c = sets["732_ref"]
    ok = (c.get("rule_users") == 723 and abs(c["instant"]["pct"] - (-0.135)) < 0.0006
          and abs(c["instant"]["ci"][0] - (-0.171)) < 0.0006 and abs(c["instant"]["ci"][1] - (-0.102)) < 0.0006
          and abs(c["curve"]["pct"] - (-0.010)) < 0.0006)
    out = {"ok": bool(ok), "732_ref": {"users": c.get("rule_users"), "instant": c.get("instant", {}).get("pct"),
                                       "instant_ci": c.get("instant", {}).get("ci"), "curve": c.get("curve", {}).get("pct"),
                                       "curve_ci": c.get("curve", {}).get("ci")},
           "decisive_ref": {k: sets["decisive_ref"].get(k, {}).get("pct") for k in HEADS},
           "732_t24": {k: sets["732_t24"].get(k, {}).get("pct") for k in HEADS},
           "expected (SM197 RESULT.md)": "732 REF instant -0.135% [-0.171, -0.102], curve -0.010%; decisive -0.121% / "
                                         "-0.001%; T24 -0.133% / -0.007%"}
    print(json.dumps(out))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["near"]:
        sys.exit(near())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    if cmd == ["stream"]:
        print(json.dumps(stream(), indent=1))
        sys.exit(0)
    raise SystemExit(__doc__)

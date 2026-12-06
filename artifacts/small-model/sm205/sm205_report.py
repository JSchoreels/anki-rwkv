"""SM205 read-out (design.md "Rule"):
  python sm205_report.py report    ->  sm205-result.json / sm205-result.md; exit 0 decided, 2 pending
  python sm205_report.py near      ->  prints SECOND_SEED=io-lo (or empty) and exits 0 if a second seed is due, 1 if
                                       none, 2 if pending
  python sm205_report.py selftest  ->  committed rows: SM197's Small Instant-Only + extra pass (sio-ctl) vs SM185's Small
                                       Instant-Only with session inputs: -0.186% [-0.224, -0.155] (732 REF), -0.185%
                                       [-0.223, -0.154] (732 F6), -0.168% [-0.206, -0.139] (decisive REF); SM185's
                                       session arm vs its matched control: -0.619% [-0.743, -0.505] (732 REF)
  python sm205_report.py stream    ->  the arm's update logs vs SM185's (same data stream, other loss)

Statistic (SM183 / SM197 / SM203 / SM204): % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the
control - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0), 95% percentile CI, on the rule
users (a finite row on every head the comparison reads, for every model, equal benchmark sizes). The arm (an
Instant-Only model) reads the instant head only. With two seeds, each user's LogLoss x reviews is the mean over the
arm's seeds; the control is the single committed model.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM205_REPORT_G", HERE / "gpu"))
OUT = HERE if "SM205_REPORT_G" not in os.environ else G
REPO = "C:/Users/jonat/workspace/anki-rwkv"
W = Path("C:/Users/jonat/workspace/wt")
TREE = {"io": W / "sm179-run/artifacts/small-model"}
SM185 = W / "sm179-run/artifacts/small-model"
TRACK = "E89-F65e-F77a"
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"   # F6 = the Small's shipped state format
HEADS = {"instant": "instant", "curve": "ahead"}
MIN_USERS = {"732": 720, "decisive": 743}
BAR, NEAR = -0.02, 0.03                 # free change (D-1202-01 / D-1202-07); near-bar band +-0.03%
CURVE_POINT, CURVE_UPPER = 0.02, 0.05   # curve no worse than +0.02% (point), CI upper bound <= +0.05%
RULE_SETS = (("732_ref", "732", REF), ("732_f6", "732", F6), ("decisive_ref", "decisive", REF))
C = lambda b, s: f"{b}:artifacts/small-model/{b}/gpu/{b}-rows-{s}.jsonl"  # noqa: E731
COMMITTED = {   # committed model: {(set, format): (branch:path, row tag)}
    "sm185io": {("732", REF): (C("sm185", "732"), "sm185-io-ses"), ("732", F6): (C("sm197", "732"), "start-sm185-io"),
                ("decisive", REF): (C("sm185", "decisive"), "sm185-io-ses")},
    "sm197sio": {(s, f): (C("sm197", s), "sio-ctl") for s, f in (("732", REF), ("732", F6), ("decisive", REF))},
    # selftest only: SM185's matched control without session inputs
    "sm185ioctl": {("732", REF): (C("sm185", "732"), "sm185-io-ctl")},
}
NAMES = {
    "io-lo": "Small Instant-Only with session inputs, labels-only cool-down (SM205)",
    "sm185io": "Small Instant-Only with session inputs (SM185), teacher cool-down",
    "sm197sio": "Small Instant-Only with session inputs + one extra pass (SM185, SM197; next family, sm197sio)",
    "sm185ioctl": "Small Instant-Only without session inputs, SM185's matched control",
}
# rule comparison (pre-registered): name: (arm, control, heads read)
RULE = {"S": ("io-lo", "sm185io", ("instant",))}
# report only
EXTRA = {"io-lo_vs_sm197sio": ("io-lo", "sm197sio", ("instant",))}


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
    p = G / f"sm205-rows-{s}.jsonl"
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


def compare(arm_sets, ctl_sets, need, heads):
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


def model_sets(who, s, label, seeds):
    """[{user: row}] per seed of a local arm, or the single committed model."""
    if who in COMMITTED:
        bp, tag = COMMITTED[who][(s, label)]
        return [committed(bp).get(f"{tag}/{label}", {})]
    rows = local(s)
    return [rows.get(f"{who}{suf}/{label}", {}) for suf in seeds]


def seeds_of(prefix):
    rows = {**local("732"), **local("decisive")}
    return [""] + (["-s2"] if any(k.startswith(prefix + "-s2/") for k in rows) else [])


def comparison(arm, ctl, heads, seeds_arm=None, seeds_ctl=None):
    sa = seeds_arm if seeds_arm is not None else ([""] if arm in COMMITTED else seeds_of(arm))
    sc = seeds_ctl if seeds_ctl is not None else ([""] if ctl in COMMITTED else seeds_of(ctl))
    return {key: compare(model_sets(arm, s, label, sa), model_sets(ctl, s, label, sc), MIN_USERS[s], heads)
            for key, s, label in RULE_SETS}


def verdict(sets, heads):
    if any(c["pending"] for c in sets.values()):
        return "PENDING", {k: c["rule_users"] for k, c in sets.items()}
    inst = {k: c["instant"]["pct"] <= BAR and c["instant"]["ci"][1] < 0 for k, c in sets.items()}
    if "curve" not in heads:
        return ("GO" if all(inst.values()) else "NO GO"), {"instant_passes": inst}
    curve = {k: c["curve"]["pct"] <= CURVE_POINT and c["curve"]["ci"][1] <= CURVE_UPPER for k, c in sets.items()}
    if all(inst.values()) and all(curve.values()):
        v = "GO"
    elif all(inst.values()):
        v = "NO GO (instant passes, curve worse than the limit)"
    else:
        v = "NO GO"
    return v, {"instant_passes": inst, "curve_ok": curve}


def near_due(sets, heads):
    """Second seed due for an arm (pre-registered): some head on some rule set lies in its near band (instant within
    0.03% of -0.02%: [-0.05, +0.01]; curve within 0.03% of +0.02%: [-0.01, +0.05]) and no head on any set is a clear
    fail beyond its band (instant > +0.01%, curve > +0.05%), so a second seed could change the verdict."""
    hits, clear_fail = [], []
    for k, c in sets.items():
        x = c["instant"]["pct"]
        if BAR - NEAR <= x <= BAR + NEAR:
            hits.append(f"{k} instant {x:+.4f}")
        if x > BAR + NEAR:
            clear_fail.append(f"{k} instant {x:+.4f}")
        if "curve" in heads:
            y = c["curve"]["pct"]
            if CURVE_POINT - NEAR <= y <= CURVE_POINT + NEAR:
                hits.append(f"{k} curve {y:+.4f}")
            if y > CURVE_POINT + NEAR:
                clear_fail.append(f"{k} curve {y:+.4f}")
    return bool(hits) and not clear_fail, {"near": hits, "clear_fail": clear_fail}


def training():
    out = {}
    for suf in ("", "-s2"):
        for p in (1, 2):
            f = f"sm205-io-lo{suf}-p{p}"
            q = TREE["io"] / f / "expertium" / TRACK / "result.json"
            if not q.exists():
                continue
            r = json.loads(q.read_text())
            row = {k: r.get(k) for k in ("status", "review_presentations", "training_seconds", "reviews_per_second",
                                          "peak_allocated_mib", "updates", "update_offset_end")}
            row["teacher_in_result"] = (r.get("expertium_catch_up") or {}).get("distillation")
            src = json.loads((SM185 / f"sm185-io-ses-p{p}" / "expertium" / TRACK / "result.json").read_text())
            row["sm185_run"] = {k: src.get(k) for k in ("training_seconds", "reviews_per_second", "peak_allocated_mib")}
            row["speed_ratio_vs_sm185"] = round(r["reviews_per_second"] / src["reviews_per_second"], 4) \
                if r.get("reviews_per_second") else None
            out[f] = row
    return out


UPDATE_SAME = ("step", "user_id", "offset", "reviews", "seed", "curve_labels", "instant_labels", "lr")


def stream():
    """The arm's passes vs SM185's passes, update by update: the same data stream (user, offset, reviews, seed,
    labels, learning rate) and another loss."""
    out = {}
    for p in (1, 2):
        a = TREE["io"] / f"sm205-io-lo-p{p}" / "expertium" / TRACK / "updates.jsonl"
        b = SM185 / f"sm185-io-ses-p{p}" / "expertium" / TRACK / "updates.jsonl"
        key = f"io-lo-p{p}"
        if not a.exists():
            continue
        if (TREE["io"] / f"sm205-io-lo-p{p}" / "resume.json").exists():
            out[key] = {"note": "resumed from a snapshot: the per-update log is split across attempts; not compared"}
            continue
        ua = [json.loads(line) for line in a.read_text(encoding="utf-8").splitlines() if line.strip()]
        ub = [json.loads(line) for line in b.read_text(encoding="utf-8").splitlines() if line.strip()]
        same = sum(all(x.get(k) == y.get(k) for k in UPDATE_SAME) for x, y in zip(ua, ub))
        out[key] = {"updates": [len(ua), len(ub)], "same_stream_updates": same,
                    "same_stream_all": same == len(ua) == len(ub),
                    "loss_differs_updates": int(sum(abs(x["loss"] - y["loss"]) > 0 for x, y in zip(ua, ub))),
                    "mean_loss_arm_vs_sm185": [float(np.mean([x["loss"] for x in ua])), float(np.mean([y["loss"] for y in ub]))]}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(line)["minutes"] for line in f.read_text().splitlines() if line.strip()), 1) \
        if f.exists() else 0


def near():
    due, info, pending = [], {}, False
    for k, (arm, ctl, heads) in RULE.items():
        sets = comparison(arm, ctl, heads, seeds_arm=[""])
        if any(c["pending"] for c in sets.values()):
            info[k] = {"pending": {s: c["rule_users"] for s, c in sets.items()}}
            pending = True
            continue
        d, why = near_due(sets, heads)
        info[k] = {"first_seed": {s: {h: [c[h]["pct"], c[h]["ci"]] for h in heads} for s, c in sets.items()}, **why,
                   "second_seed_due": d}
        if d:
            due.append(arm)
    print(json.dumps(info))
    print(f"SECOND_SEED={','.join(due)}")
    if pending and not due:
        return 2
    return 0 if due else 1


def fmt(h):
    return f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def table(sets, heads):
    md = ["| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in sets.items():
        for head in heads:
            if head not in c:
                md.append(f"| {key} | {c['rule_users']} | {c['seeds']} | {head} | - | - | - | - | - | - |")
                continue
            h = c[head]
            l128 = h.get("answers_128_plus")
            md.append(f"| {key} | {c['rule_users']} | {c['seeds']} | {head} | {h['control_logloss']:.6f} | "
                      f"{h['arm_logloss']:.6f} | {h['pct']:+.4f}% | [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}] | "
                      f"{h['users_better']} / {h['users_worse']} | {fmt(l128) if l128 else '-'} |")
    return md


def report():
    res = {"bar_instant": BAR, "curve_limit": [CURVE_POINT, CURVE_UPPER], "rule": {}, "report_only": {}}
    md = ["# SM205 read-out (sm205_report.py)", ""]
    pending = False
    for k, (arm, ctl, heads) in RULE.items():
        sets = comparison(arm, ctl, heads)
        v, detail = verdict(sets, heads)
        pending = pending or v == "PENDING"
        res["rule"][k] = {"arm": NAMES[arm], "control": NAMES[ctl], "heads": list(heads), "verdict": v,
                          "detail": detail, "sets": sets}
        md += [f"**{k}: {NAMES[arm]} vs {NAMES[ctl]}: {v}**", ""] + table(sets, heads) + [""]
        if any(c["seeds"] == 2 for c in sets.values()):   # each seed alone (report only)
            res["rule"][k]["seed_alone"] = {suf or "s1": comparison(arm, ctl, heads, seeds_arm=[suf]) for suf in ("", "-s2")}
    md += ["## Report only", ""]
    for k, (arm, ctl, heads) in EXTRA.items():
        sets = comparison(arm, ctl, heads)
        res["report_only"][k] = {"arm": NAMES[arm], "control": NAMES[ctl], "sets": sets}
        md.append(f"- {NAMES[arm]} vs {NAMES[ctl]}: " + "; ".join(
            f"{key} " + ", ".join(f"{h} {fmt(c[h])}" for h in heads) for key, c in sets.items() if "instant" in c))
    fc = {}
    for who in ("io-lo", "sm185io", "sm197sio"):   # format cost F6 vs REF (732 set)
        sd = [""] if who in COMMITTED else seeds_of(who)
        r = compare(model_sets(who, "732", F6, sd), model_sets(who, "732", REF, sd), MIN_USERS["732"], ("instant",))
        fc[who] = {h: r[h] for h in ("instant",) if h in r}
    res["format_cost_f6_vs_ref"] = fc
    md.append("- format cost F6 vs REF (732 set): " + "; ".join(
        f"{w} " + ", ".join(f"{h} {fmt(x)}" for h, x in v.items()) for w, v in fc.items() if v))
    res["training"], res["stream"], res["gpu_minutes"] = training(), stream(), gpu_minutes()
    md += ["", "Training: " + json.dumps(res["training"]), "", "Update stream vs SM185: " + json.dumps(res["stream"]), "",
           f"GPU minutes: {res['gpu_minutes']}"]
    (OUT / "sm205-result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "sm205-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(line for line in md if line.startswith("**")))
    return 2 if pending else 0


def selftest():
    expect = {"732_ref": (-0.186, -0.224, -0.155), "732_f6": (-0.185, -0.223, -0.154), "decisive_ref": (-0.168, -0.206, -0.139)}
    sets = comparison("sm197sio", "sm185io", ("instant",))
    got1, ok1 = {}, True
    for k, (pt, lo, hi) in expect.items():
        c = sets[k]
        got1[k] = {"users": c.get("rule_users"), "instant": c.get("instant", {}).get("pct"), "ci": c.get("instant", {}).get("ci")}
        ok1 = ok1 and c.get("rule_users") == {"decisive_ref": 761}.get(k, 723) and "instant" in c \
            and abs(c["instant"]["pct"] - pt) < 0.0006 and abs(c["instant"]["ci"][0] - lo) < 0.0006 \
            and abs(c["instant"]["ci"][1] - hi) < 0.0006
    b = compare(model_sets("sm185io", "732", REF, [""]), model_sets("sm185ioctl", "732", REF, [""]), 720, ("instant",))
    ok2 = (b.get("rule_users") == 723 and abs(b["instant"]["pct"] - (-0.619)) < 0.0006
           and abs(b["instant"]["ci"][0] - (-0.743)) < 0.0006 and abs(b["instant"]["ci"][1] - (-0.505)) < 0.0006)
    out = {"ok": bool(ok1 and ok2), "sm197sio_vs_sm185io": got1,
           "sm185io_vs_sm185ioctl_732_ref": {"users": b.get("rule_users"), "instant": b.get("instant", {}).get("pct"),
                                             "instant_ci": b.get("instant", {}).get("ci")},
           "expected": "SM197 RESULT.md (Small Instant-Only + one extra pass): -0.186% [-0.224, -0.155] 732 REF, "
                       "-0.185% [-0.223, -0.154] 732 F6, -0.168% [-0.206, -0.139] decisive REF; SM185 RESULT.md "
                       "(Instant-Only session arm vs matched control): -0.619% [-0.743, -0.505] 732 REF"}
    print(json.dumps(out))
    return 0 if out["ok"] else 1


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

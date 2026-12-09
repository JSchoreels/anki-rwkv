"""SM209 read-out (design.md "Rule"):
  python sm209_report.py report    ->  sm209-result.json / sm209-result.md; exit 0 decided, 2 pending (an arm not scored
                                       yet counts as pending; the other arms' verdicts are still written)
  python sm209_report.py selftest  ->  SM207's local rows + SM197's committed rows: arm T (two seeds) vs sm197tth on the
                                       732 set at REF = -0.0823% [-0.1114, -0.0570] instant, +0.0225% [-0.0033, +0.0531]
                                       curve; SM197 vs SM183 = -0.135% [-0.171, -0.102] instant, -0.010% curve

Statistic (SM183 / SM197 / SM203 / SM204 / SM207, unchanged): per head, % = 100 x (sum over users of LogLoss x reviews
of the arm / the same of the control - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0),
95% percentile CI, on the rule users (a finite row on both heads for every model, equal benchmark sizes). With two
seeds of a model, each user's LogLoss x reviews is the mean over its seeds.

Rule control CTL: the next-family Tiny two-head (SM183 + SM197's extra pass, sm197tth). G1 retrains it in this run
(arm c1). If c1's master is bit-identical to sm197tth, the committed sm197tth rows are the control; otherwise c1 is
scored and is the control (gpu/control holds "c1" or "sm197tth").
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM209_REPORT_G", HERE / "gpu"))
OUT = HERE if "SM209_REPORT_G" not in os.environ else G
REPO = "C:/Users/jonat/workspace/anki-rwkv"
W = Path("C:/Users/jonat/workspace/wt")
SM207_ROWS = W / "sm207/artifacts/small-model/sm207/gpu"   # SM207's rows (not committed on origin/sm207); sha256 pinned
SM207_SHA = {"732": "41304fd534989af9076098c67fd4fd536dc3034c9e94f85d422fa66b5868b293",
             "decisive": "62207de3724ab53b6494d5aa90ee9e9d29517cd7af738fd5456dbbd2b5e9e72d"}
TR = W / "sm209/work/sm209-train"
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
HEADS = {"instant": "instant", "curve": "ahead"}
MIN_USERS = {"732": 720, "decisive": 743}
GAIN = -0.02                            # free change (D-1202-01 / D-1202-07)
OTHER_POINT, OTHER_UPPER = 0.02, 0.05   # the other head: no worse than +0.02% (point), CI upper bound <= +0.05%
STOP_RULE = -0.05                       # D-1207-01: a go counts for the stopping rule at >= 0.05% (732 set, REF)
RULE_SETS = (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF))
C = lambda b, s: f"origin/{b}:artifacts/small-model/{b}/gpu/{b}-rows-{s}.jsonl"  # noqa: E731
COMMITTED = {   # committed model: {(set, format): (source, row tags)}
    "sm183th": {("732", REF): (C("sm183", "732"), ("sm183-th-ses",)), ("732", T24): (C("sm186", "732"), ("sm183-th-ses",)),
                ("decisive", REF): (C("sm183", "decisive"), ("sm183-th-ses",))},
    "sm197tth": {(s, f): (C("sm197", s), ("tth-ctl",)) for s, f in (("732", REF), ("732", T24), ("decisive", REF))},
    "sm207t": {(s, f): (f"local:{s}", ("th-t187", "th-t187-s2")) for s, f in (("732", REF), ("732", T24), ("decisive", REF))},
    "sm207t1": {(s, f): (f"local:{s}", ("th-t187",)) for s, f in (("732", REF), ("732", T24), ("decisive", REF))},
    "sm207t2": {(s, f): (f"local:{s}", ("th-t187-s2",)) for s, f in (("732", REF), ("732", T24), ("decisive", REF))},
}
LOCAL = {"c1": ("c1",), "x1": ("x1", "x1-s2"), "x2": ("x2", "x2-s2"), "c2": ("c2",),
         "x1a": ("x1",), "x1b": ("x1-s2",), "x2a": ("x2",), "x2b": ("x2-s2",)}
NAMES = {
    "sm183th": "six-layer Tiny two-head with session inputs (SM183), teacher the show-time big model (SM91s2)",
    "sm197tth": "next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth)",
    "c1": "next-family Tiny two-head retrained in this run (SM183 + SM197's extra pass, seed 2025; SM209 G1)",
    "sm207t": "Tiny two-head cooled down with the session-aware teacher Big with session inputs (SM187) (SM207 arm T, two seeds)",
    "sm207t1": "SM207 arm T, seed 2025", "sm207t2": "SM207 arm T, seed 2026",
    "x1": "SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds)",
    "x2": "SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds)",
    "c2": "SM183 + SM197's extra pass with curve weight 2 (SM209 arm C2, one seed)",
    "x1a": "SM209 arm X1 on SM207 seed 2025", "x1b": "SM209 arm X1 on SM207 seed 2026",
    "x2a": "SM209 arm X2 on SM207 seed 2025", "x2b": "SM209 arm X2 on SM207 seed 2026",
}
ARMS = ("x2", "x1", "c2")   # rule arms (pre-registered), all against CTL, both heads
EXTRA = (("x1", "sm207t"), ("x2", "sm207t"), ("x2", "x1"), ("x1", "sm183th"), ("x2", "sm183th"), ("c2", "sm183th"),
         ("c1", "sm197tth"), ("x1", "sm197tth"), ("x2", "sm197tth"), ("c2", "sm197tth"))


def control():
    f = G / "control"
    return f.read_text().strip() if f.exists() else "sm197tth"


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
        if src.startswith("local:"):
            s = src.split(":", 1)[1]
            p = SM207_ROWS / f"sm207-rows-{s}.jsonl"
            import hashlib
            raw = p.read_bytes()
            if hashlib.sha256(raw).hexdigest() != SM207_SHA[s]:
                raise SystemExit(f"{p} changed (sha256 pinned in sm209_report.py)")
            _cache[src] = parse(raw.decode("utf-8"))
        else:
            raw = subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True).stdout
            _cache[src] = parse(raw.decode("utf-8"))
    return _cache[src]


def local(s):
    p = G / f"sm209-rows-{s}.jsonl"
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
    worse on all three (<= +0.02%, CI upper <= +0.05%)."""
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
    md = ["| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |",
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
    return md


def training():
    out = {}
    ref = {"sm197tth": {"training_seconds": 2727.4, "reviews_per_second": 81589, "peak_allocated_mib": 8066}}
    for name in ("c1", "x1", "x1-s2", "x2", "x2-s2", "c2"):
        q = TR / f"sm209-{name}" / "result.json"
        if not q.exists():
            continue
        r = json.loads(q.read_text())
        row = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds", "reviews_per_second",
                                      "peak_allocated_mib", "master_sha256", "base_sha256", "curve_loss_weight")}
        row["speed_ratio_vs_sm197tth"] = round(r["reviews_per_second"] / ref["sm197tth"]["reviews_per_second"], 4) \
            if r.get("reviews_per_second") else None
        out[name] = row
    out["sm197tth_reference"] = ref["sm197tth"]
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(line)["minutes"] for line in f.read_text().splitlines() if line.strip()), 1) \
        if f.exists() else 0


def report(only=None):
    ctl = control()
    res = {"control": ctl, "control_name": NAMES[ctl], "gain_bar": GAIN, "other_head_limit": [OTHER_POINT, OTHER_UPPER],
           "stop_rule_bar": STOP_RULE, "rule": {}, "report_only": {}}
    md = ["# SM209 read-out (sm209_report.py)", "", f"Rule control: {NAMES[ctl]}", ""]
    pending = False
    gos = []
    for arm in (only or ARMS):
        sets = comparison(arm, ctl)
        v, detail, head = verdict(sets)
        pending = pending or v == "PENDING"
        entry = {"arm": NAMES[arm], "control": NAMES[ctl], "verdict": v, "detail": detail, "sets": sets}
        if head:
            g = sets["732_ref"][head]["pct"]
            entry["counts_for_stopping_rule"] = g <= STOP_RULE
            gos.append((sets["732_ref"]["instant"]["pct"] + sets["732_ref"]["curve"]["pct"], arm))
        if arm in ("x1", "x2"):
            entry["seed_alone"] = {s: comparison(f"{arm}{s}", ctl) for s in ("a", "b")}
        res["rule"][arm] = entry
        tag = f" (counts for the stopping rule: {entry['counts_for_stopping_rule']})" if head else ""
        md += [f"**{arm}: {NAMES[arm]} vs {NAMES[ctl]}: {v}{tag}**", ""] + table(sets) + [""]
    if gos:   # pre-registered pick: best instant + curve sum on the 732 set at REF; a tie goes to X1 (simpler)
        best = sorted(gos, key=lambda t: (round(t[0], 4), 0 if t[1] == "x1" else 1))[0][1]
        res["candidate"] = best
        md += [f"**Candidate for the next family: {NAMES[best]}**", ""]
    md += ["## Report only", ""]
    for arm, c in EXTRA:
        if arm == "c1" and ctl != "c1":
            continue
        sets = comparison(arm, c)
        res["report_only"][f"{arm}_vs_{c}"] = {"arm": NAMES[arm], "control": NAMES[c], "sets": sets}
        md.append(f"- {NAMES[arm]} vs {NAMES[c]}: " + "; ".join(
            f"{key} " + ", ".join(f"{h} {fmt(x[h])}" for h in HEADS if h in x) for key, x in sets.items()))
    fc = {}
    for who in ("x1", "x2", "c2", "sm197tth"):   # format cost T24 vs REF (732 set)
        r = compare(model_sets(who, "732", T24), model_sets(who, "732", REF), MIN_USERS["732"])
        fc[who] = {h: r[h] for h in HEADS if h in r}
    res["format_cost_t24_vs_ref"] = fc
    md.append("- format cost T24 vs REF (732 set): " + "; ".join(
        f"{w} " + ", ".join(f"{h} {fmt(x)}" for h, x in v.items()) for w, v in fc.items() if v))
    res["training"], res["gpu_minutes"] = training(), gpu_minutes()
    md += ["", "Training: " + json.dumps(res["training"]), "", f"GPU minutes: {res['gpu_minutes']}"]
    name = "sm209-result" if not only else "sm209-interim"
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(line for line in md if line.startswith("**")))
    return 2 if pending else 0


def selftest():
    near = lambda x, y: abs(x - y) < 0.0006  # noqa: E731
    t = comparison("sm207t", "sm197tth")
    a, d = t["732_ref"], t["decisive_ref"]
    ok1 = (a.get("rule_users") == 723 and a["seeds"] == 2 and near(a["instant"]["pct"], -0.0823)
           and near(a["instant"]["ci"][0], -0.1114) and near(a["instant"]["ci"][1], -0.0570)
           and near(a["curve"]["pct"], 0.0225) and near(a["curve"]["ci"][1], 0.0531)
           and d.get("rule_users") == 761 and near(d["curve"]["pct"], 0.0222) and near(d["curve"]["ci"][0], 0.0024))
    s = comparison("sm197tth", "sm183th")["732_ref"]
    ok2 = (s.get("rule_users") == 723 and near(s["instant"]["pct"], -0.135) and near(s["instant"]["ci"][0], -0.171)
           and near(s["instant"]["ci"][1], -0.102) and near(s["curve"]["pct"], -0.010))
    v, _, head = verdict(t)
    ok3 = v == "NO GO (instant gains, curve worse than the limit)" and head is None
    pick = lambda x: {"users": x.get("rule_users"), "seeds": x.get("seeds"), **{h: [x[h]["pct"], x[h]["ci"]] for h in HEADS if h in x}}  # noqa: E731
    out = {"ok": bool(ok1 and ok2 and ok3), "sm207t_vs_sm197tth_732_ref": pick(a), "sm207t_vs_sm197tth_decisive_ref": pick(d),
           "sm197tth_vs_sm183th_732_ref": pick(s), "sm207t_vs_sm197tth_verdict": v,
           "expected": "SM207 RESULT.md: arm T vs sm197tth 732 REF instant -0.0823% [-0.1114, -0.0570], curve +0.0225% "
                       "[-0.0033, +0.0531]; decisive curve +0.0222% [+0.0024, +0.0462]; SM197: -0.135% [-0.171, -0.102] "
                       "instant, -0.010% curve; verdict under this rule: NO GO (instant gains, curve worse than the limit)"}
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["interim"]:   # interim read-out of the listed arms (e.g. interim x2)
        sys.exit(report(only=tuple(sys.argv[2:]) or None))
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

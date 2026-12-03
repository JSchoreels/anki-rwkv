"""SM197 read-out (design.md "Rule"): python sm197_report.py report  ->  sm197-result.json / sm197-result.md
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings).

Same statistic as Part 1 (sm197_part1.compare): continued model vs its own starting model, per head, review-weighted
LogLoss ratio, paired user bootstrap (2,000 draws, default_rng(0), 95% CI). Part 2 rows are this run's working files
(gpu/sm197-rows-732.jsonl, gpu/sm197-rows-decisive.jsonl); the starting models' rows are committed rows (git show) or
start-side scorings of this run (labels start-*).
"""
import json
import sys
from pathlib import Path

import sm197_part1 as p1

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
REF, F6, T24 = p1.REF, p1.F6, p1.T24
MIN_USERS = {"732": 720, "decisive": 743}
BAR = p1.BAR
p1.SRC.update({"sm197-732": ("local", str(G / "sm197-rows-732.jsonl")),
               "sm197-dec": ("local", str(G / "sm197-rows-decisive.jsonl"))})

ARMS = {   # arm: (name, two_head, shipped format, {set/format: (continued, start)}, pre-registered)
    "sio": ("Small Instant-Only with session inputs (SM185)", False, "F6", {
        ("732", "REF"): (("sm197-732", "sio-ctl/" + REF), ("sm185-732", "sm185-io-ses/" + REF)),
        ("decisive", "REF"): (("sm197-dec", "sio-ctl/" + REF), ("sm185-dec", "sm185-io-ses/" + REF)),
        ("732", "F6"): (("sm197-732", "sio-ctl/" + F6), ("sm197-732", "start-sm185-io/" + F6)),
    }, True),
    "tth": ("six-layer Tiny two-head with session inputs (SM183)", True, "T24", {
        ("732", "REF"): (("sm197-732", "tth-ctl/" + REF), ("sm183-732", "sm183-th-ses/" + REF)),
        ("decisive", "REF"): (("sm197-dec", "tth-ctl/" + REF), ("sm183-dec", "sm183-th-ses/" + REF)),
        ("732", "T24"): (("sm197-732", "tth-ctl/" + T24), ("sm186-732", "sm183-th-ses/" + T24)),
    }, True),
    "sth": ("Small two-head with session inputs (SM185)", True, "F6", {
        ("732", "REF"): (("sm195-732", "th-ctl/" + REF), ("sm185-732", "sm185-th-ses/" + REF)),
        ("decisive", "REF"): (("sm195-dec", "th-ctl/" + REF), ("sm185-dec", "sm185-th-ses/" + REF)),
        ("732", "F6"): (("sm195-732", "th-ctl/" + F6), ("sm186-732", "sm185-th-ses/" + F6)),
    }, False),
    "tio": ("six-layer Tiny Instant-Only with session inputs (SM183)", False, "T24", {
        ("732", "REF"): (("sm189-732", "b-ctl/" + REF), ("sm183-732", "sm183-io-ses/" + REF)),
        ("decisive", "REF"): (("sm189-dec", "b-ctl/" + REF), ("sm197-dec", "start-sm183-io/" + REF)),
        ("732", "T24"): (("sm189-732", "b-ctl/" + T24), ("sm186-732", "sm183-io-ses/" + T24)),
    }, False),
}


def passes(h):
    return h is not None and h["pct"] <= -BAR and h["ci"][1] < 0


def verdict(arm, res):
    name, two_head, fmt, keys, _ = ARMS[arm]
    pend = [f"{s} {f}" for (s, f), c in res.items() if c.get("rule_users", 0) < MIN_USERS[s] or c.get("nonfinite_any")]
    if pend:
        return "PENDING (" + ", ".join(pend) + ")", None, True
    p732, pdec, pfmt = (passes(res[("732", "REF")]["instant"]), passes(res[("decisive", "REF")]["instant"]),
                        passes(res[("732", fmt)]["instant"]))
    curve = None
    if two_head:
        ok = all(res[(s, "REF")]["curve"]["ci"][1] <= BAR for s in ("732", "decisive"))
        curve = "curve not worse" if ok else "curve worse"
    if p732 and pdec and pfmt and curve != "curve worse":
        v = "GO"
    elif p732 and pdec and not pfmt:
        v = "PARTIAL (not kept)"
    elif p732 and pdec:
        v = "PARTIAL (curve worse)"
    elif p732 or pdec:
        v = "PARTIAL"
    else:
        v = "NO GO"
    return v, curve, False


def training():
    out = {}
    for f in sorted(G.glob("train-sm197-*-result.json")):
        r = json.loads(f.read_text())
        out[f.stem.replace("train-", "").replace("-result", "")] = {
            k: r.get(k) for k in ("status", "reviews", "training_seconds", "reviews_per_second", "peak_allocated_mib")}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []
    return {"total": round(sum(r["minutes"] for r in rows), 1), "tickets": rows}


def report():
    out, md, pending = {"arms": {}}, ["# SM197 read-out (sm197_report.py)", ""], False
    for arm, (name, two_head, fmt, keys, pre) in ARMS.items():
        res = {k: p1.compare(*v) for k, v in keys.items()}
        if arm == "tth" and not any(c.get("continued", {}).get("users") for c in res.values()):
            out["arms"][arm] = {"name": name, "verdict": "NOT RUN"}
            md.append(f"**{name}: NOT RUN** (no rows)")
            continue
        v, curve, pend = verdict(arm, res)
        pending = pending or (pend and pre)
        tag = "pre-registered" if pre else "post hoc (Part 1, not pre-registered)"
        out["arms"][arm] = {"name": name, "pre_registered": pre, "verdict": v, "curve_label": curve,
                            "sets": {f"{s} {f}": {k: c[k] for k in c if k != "users"} for (s, f), c in res.items()}}
        md += [f"**{name} + one extra pass: {v}**{' (' + curve + ')' if curve else ''} [{tag}]", "",
               "| set / format | users | head | start LogLoss | continued LogLoss | change | 95% CI |",
               "|---|---|---|---|---|---|---|"]
        for (s, f), c in res.items():
            for head in ("instant", "curve"):
                if head not in c:
                    md.append(f"| {s} {f} | {c.get('rule_users', 0)} | {head} | - | - | - | - |")
                    continue
                h = c[head]
                md.append(f"| {s} {f} | {c['rule_users']} | {head} | {h['start_logloss']:.6f} | "
                          f"{h['continued_logloss']:.6f} | {h['pct']:+.3f}% | [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}] |")
        md.append("")
    out["training"], out["gpu_minutes"] = training(), gpu_minutes()
    md += ["Training: " + json.dumps(out["training"]), "", f"GPU minutes: {out['gpu_minutes']['total']}"]
    (HERE / "sm197-result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "sm197-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(line for line in md if line.startswith("**")))
    return 2 if pending else 0


if __name__ == "__main__":
    if sys.argv[1:2] != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report())

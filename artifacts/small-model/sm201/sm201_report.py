"""SM201 read-out (design.md "Rule", pre-registered):
  python sm201_report.py select   -> gpu/selected-arm (g1 / g2) from the Tiny arms on the 732 set at REF; exit 2 = pending
  python sm201_report.py report   -> sm201-result.json / sm201-result.md; exit 0 decided, 2 pending

Costs: per head, % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the reference - 1), benchmark
rows, paired user bootstrap 2,000 draws (numpy default_rng(0)), 95% CI, rule users = a finite row for both models on
both heads and equal benchmark sizes. Reference = the current candidate: Small two-head + pass (SM195 th-ctl), six-layer
Tiny two-head + pass (SM197 tth-ctl), committed rows (git show).
Order: review-weighted over users (weight = the user's review count) shares of the probed reviews (2,000 per user, or all
reviews of shorter users) at desired retention 0.90, max interval 36,500 days (the app's defaults), from
scripts/sm201_measure.py (the fork's interval logic). Primary: "pooling changes a displayed interval" (any of the four
buttons shows a different number of days with the app's grade-order pooling than without it).
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
W = Path("C:/Users/jonat/workspace/wt/sm201/work")
R = Path("C:/Users/jonat/workspace/wt/sm201-run")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
REF, F6, T24 = "w8+s8hx8", "w8+lr2.16.4q6x8", "w8+lr2.16.4q8x8"
HEADS = {"instant": "instant", "curve": "ahead"}
MIN_USERS = {"732": 720, "decisive": 743}
# pre-registered thresholds (design.md)
CURVE_MAX, CURVE_CI_MAX, INSTANT_CI_MAX = 0.15, 0.25, 0.05
NEAR_ZERO, SM33_LEVEL = 0.10, 1.0          # % of reviews where the pooling changes a displayed interval
SELECT_TIE = 0.05                           # % (absolute) within which the cheaper-curve arm is selected
SRC = {"sm195-732": ("sm195", "artifacts/small-model/sm195/gpu/sm195-rows-732.jsonl"),
       "sm195-dec": ("sm195", "artifacts/small-model/sm195/gpu/sm195-rows-decisive.jsonl"),
       "sm197-732": ("sm197", "artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl"),
       "sm197-dec": ("sm197", "artifacts/small-model/sm197/gpu/sm197-rows-decisive.jsonl"),
       "sm201-732": ("local", str(G / "sm201-rows-732.jsonl")),
       "sm201-dec": ("local", str(G / "sm201-rows-decisive.jsonl"))}
SIZES = {"tiny": {"name": "six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197)",
                  "ref": ("sm197", "tth-ctl"), "fmt": ("T24", T24), "measure_ref": "ref-tth"},
         "small": {"name": "Small two-head with session inputs + one extra pass (SM185, SM195)",
                   "ref": ("sm195", "th-ctl"), "fmt": ("F6", F6), "measure_ref": "ref-sth"}}
ARMS = json.loads((HERE / "arms.json").read_text())["arms"]


def git_show(branch, path):
    return subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout


def load(name, cache={}):
    if name not in cache:
        branch, path = SRC[name]
        raw = (Path(path).read_bytes() if Path(path).exists() else b"") if branch == "local" else git_show(branch, path)
        rows = {}
        for line in raw.decode("utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "benchmark" in r:
                rows.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
        cache[name] = (rows, {"source": f"{branch}:{path}", "sha256": hashlib.sha256(raw).hexdigest()})
    return cache[name]


def ll_n(r, head):
    b = r["benchmark"][HEADS[head]]
    return b["LogLoss"], b["size"]


def finite(r):
    return all(ll_n(r, h)[0] is not None and math.isfinite(ll_n(r, h)[0]) and ll_n(r, h)[1] > 0 for h in HEADS)


def boot(a, c):
    a, c = np.asarray(a, float), np.asarray(c, float)
    point = 100 * (a.sum() / c.sum() - 1)
    idx = np.random.default_rng(0).integers(0, len(a), size=(2000, len(a)))
    d = 100 * (a[idx].sum(1) / c[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(arm, ref):
    (A, sa), (C, sc) = load(arm[0]), load(ref[0])
    A, C = A.get(arm[1], {}), C.get(ref[1], {})
    common = set(A) & set(C)
    mism = sorted(u for u in common if any(ll_n(A[u], h)[1] != ll_n(C[u], h)[1] for h in HEADS))
    users = sorted(u for u in common if finite(A[u]) and finite(C[u]) and u not in mism)
    out = {"arm": {"label": arm[1], **sa, "users": len(A)}, "reference": {"label": ref[1], **sc, "users": len(C)},
           "rule_users": len(users), "size_mismatch_users": mism,
           "nonfinite_any": sorted(u for u in set(A) | set(C) if (u in A and not finite(A[u]))
                                   or (u in C and not finite(C[u])))}
    for head in HEADS:
        if not users:
            break
        a = [ll_n(A[u], head)[0] * ll_n(A[u], head)[1] for u in users]
        c = [ll_n(C[u], head)[0] * ll_n(C[u], head)[1] for u in users]
        n = sum(ll_n(A[u], head)[1] for u in users)
        h = boot(a, c)
        h["arm_logloss"], h["reference_logloss"] = round(sum(a) / n, 6), round(sum(c) / n, 6)
        out[head] = h
    return out


def cost_ok(c):
    return ("curve" in c and c["curve"]["pct"] <= CURVE_MAX and c["curve"]["ci"][1] <= CURVE_CI_MAX
            and c["instant"]["ci"][1] <= INSTANT_CI_MAX)


# ---------------------------------------------------------------- order
def order(set_name, tag, label):
    sys.path.insert(0, str(R))
    from scripts import sm201_measure as sm
    return sm.summarize(W / f"measure-{set_name}", f"{tag}/{label}@e2s-query")


ORDER_KEYS = ("pool_changed_any_90", "display_broken_90", "shown_broken_90", "pool_changed_good_90", "raw_broken_90",
              "pool_changed_any_80", "pool_changed_any_95", "curve_inverted_any")


def order_summary(per):
    if not per:
        return {"users": 0}
    w = np.array([v["reviews"] for v in per.values()], float)
    out = {"users": len(per), "probes": int(sum(v["probes"] for v in per.values()))}
    for k in ORDER_KEYS:
        out[k] = round(100 * float(np.sum(w * np.array([v[k] for v in per.values()])) / w.sum()), 4)
    by_t = np.array([v["curve_inverted_by_time"] for v in per.values()])
    out["curve_inverted_by_time_max"] = round(100 * float((w[:, None] * by_t).sum(0).max() / w.sum()), 4)
    return out


def order_delta(arm, ref, key="pool_changed_any_90"):
    users = sorted(set(arm) & set(ref))
    if not users:
        return None
    w = np.array([arm[u]["reviews"] for u in users], float)
    a = np.array([arm[u][key] for u in users]) * w
    c = np.array([ref[u][key] for u in users]) * w
    idx = np.random.default_rng(0).integers(0, len(users), size=(2000, len(users)))
    d = 100 * (a[idx].sum(1) - c[idx].sum(1)) / w[idx].sum(1)
    return {"users": len(users), "delta": round(100 * float((a.sum() - c.sum()) / w.sum()), 4),
            "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "better_users": int(np.sum(a < c)), "worse_users": int(np.sum(a > c))}


# ---------------------------------------------------------------- arms
def arm_tag(size, arm):
    return ("tg" if size == "tiny" else "sg") + arm[1:]


def evaluate(size, arm, sets):
    """{(set, fmt): {"cost": compare, "order": summary, "order_ref": summary, "order_delta": ...}}"""
    cfg = SIZES[size]
    tag = arm_tag(size, arm)
    out = {}
    for s, (fname, flabel) in sets:
        src = "sm201-732" if s == "732" else "sm201-dec"
        rsrc = f"{cfg['ref'][0]}-{'732' if s == '732' else 'dec'}"
        cost = compare((src, f"{tag}/{flabel}"), (rsrc, f"{cfg['ref'][1]}/{flabel}"))
        oa, orf = order(s, tag, flabel), order(s, cfg["measure_ref"], flabel)
        out[(s, fname)] = {"cost": cost, "order": order_summary(oa), "order_ref": order_summary(orf),
                           "order_delta": order_delta(oa, orf)}
    return out


def pending(res):
    miss = []
    for (s, f), c in res.items():
        if c["cost"]["rule_users"] < MIN_USERS[s] or c["cost"]["nonfinite_any"]:
            miss.append(f"{s} {f} rows")
        if c["order"]["users"] < MIN_USERS[s] or c["order_ref"]["users"] < MIN_USERS[s]:
            miss.append(f"{s} {f} order")
    return miss


def verdict(res):
    miss = pending(res)
    if miss:
        return "PENDING (" + ", ".join(miss) + ")"
    if any(c["order"]["shown_broken_90"] != 0 for c in res.values()):
        return "BUG (shown order broken with the pooling)"
    if not all(cost_ok(c["cost"]) for c in res.values()):
        return "NO GO (cost)"
    worst = max(c["order"]["pool_changed_any_90"] for c in res.values())
    if worst <= NEAR_ZERO:
        return "GO (near zero)"
    if worst <= SM33_LEVEL:
        return "GO (SM33 level)"
    return "NO GO (order)"


def select():
    res = {arm: evaluate("tiny", arm, [("732", ("REF", REF))]) for arm in ARMS}
    info = {}
    for arm, r in res.items():
        c = r[("732", "REF")]
        info[arm] = {"pending": pending(r), "cost_ok": cost_ok(c["cost"]),
                     "curve": c["cost"].get("curve"), "instant": c["cost"].get("instant"),
                     "pool_changed_any_90": c["order"].get("pool_changed_any_90")}
    if any(v["pending"] for v in info.values()):
        print("PENDING", json.dumps(info, default=str))
        return 2
    ok = [a for a in info if info[a]["cost_ok"]]
    if len(ok) == 2:
        a, b = sorted(ok, key=lambda x: info[x]["pool_changed_any_90"])
        if info[b]["pool_changed_any_90"] - info[a]["pool_changed_any_90"] < SELECT_TIE:
            a = min(ok, key=lambda x: info[x]["curve"]["pct"])
        chosen, why = a, "both within budget"
    elif ok:
        chosen, why = ok[0], "the only arm within budget"
    else:
        chosen, why = min(info, key=lambda x: info[x]["curve"]["pct"]), "no arm within budget: the cheaper curve"
    (G / "selected-arm").write_text(chosen)
    (G / "selection.json").write_text(json.dumps({"chosen": chosen, "why": why, "arms": info}, indent=1, default=str))
    print(f"selected {chosen} ({why}): " + json.dumps(info, default=str))
    return 0


def fmt_cost(h):
    return f"{h['pct']:+.3f}% [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}]"


def report():
    out, md, pend = {"sizes": {}}, ["# SM201 read-out (sm201_report.py)", ""], False
    chosen = (G / "selected-arm").read_text().strip() if (G / "selected-arm").exists() else None
    plan = [("tiny", a) for a in ARMS] + ([("small", chosen)] if chosen else [])
    for size, arm in plan:
        cfg = SIZES[size]
        full = size == "small" or arm == chosen
        sets = [("732", ("REF", REF))] + ([("732", cfg["fmt"]), ("decisive", ("REF", REF))] if full else [])
        res = evaluate(size, arm, sets)
        v = verdict(res) if full else "TUNING ARM (732 REF only)"
        if full and v.startswith("PENDING"):
            pend = True
        key = f"{size}-{arm}"
        out["sizes"][key] = {"name": cfg["name"], "arm": arm, "spec": ARMS[arm], "verdict": v,
                             "sets": {f"{s} {f}": {k: (c[k] if k != "cost" else {x: y for x, y in c[k].items()})
                                                   for k in c} for (s, f), c in res.items()}}
        md += [f"**{cfg['name']}, arm {arm} ({ARMS[arm]['label']}): {v}**", "",
               "| set / format | rule users | instant change | curve change | pooling changes a button: arm / reference "
               "| display order broken: arm / reference | Good changed: arm / reference |",
               "|---|---|---|---|---|---|---|"]
        for (s, f), c in res.items():
            co, o, orf = c["cost"], c["order"], c["order_ref"]
            ins = fmt_cost(co["instant"]) if "instant" in co else "-"
            cur = fmt_cost(co["curve"]) if "curve" in co else "-"
            g = lambda d, k: f"{d[k]:.3f}%" if k in d else "-"   # noqa: E731
            md.append(f"| {s} {f} | {co['rule_users']} | {ins} | {cur} | {g(o, 'pool_changed_any_90')} / "
                      f"{g(orf, 'pool_changed_any_90')} | {g(o, 'display_broken_90')} / {g(orf, 'display_broken_90')} | "
                      f"{g(o, 'pool_changed_good_90')} / {g(orf, 'pool_changed_good_90')} |")
        md.append("")
    out["training"] = {f.stem.replace("train-", "").replace("-result", ""): {
        k: json.loads(f.read_text()).get(k) for k in ("status", "reviews", "training_seconds", "reviews_per_second",
                                                       "peak_allocated_mib", "grade_order")}
        for f in sorted(G.glob("train-sm201-*-result.json"))}
    f = G / "gpu-minutes.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []
    out["gpu_minutes"] = round(sum(r["minutes"] for r in rows), 1)
    out["selection"] = json.loads((G / "selection.json").read_text()) if (G / "selection.json").exists() else None
    md += [f"Selected arm for Small: {chosen}", "", "Training: " + json.dumps(out["training"]), "",
           f"GPU minutes: {out['gpu_minutes']}"]
    (HERE / "sm201-result.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    (HERE / "sm201-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(line for line in md if line.startswith("**")))
    return 2 if pend else 0


if __name__ == "__main__":
    sys.exit({"select": select, "report": report}[sys.argv[1]]())

"""Does Big read the review type (SM206): read-out (design.md "Read-out"; report only, no go rule).

  python sm206_report.py report    ->  sm206-result.json / sm206-result.md; exit 0 complete, 2 pending
  python sm206_report.py selftest  ->  the committed rows give SM187's -0.610% [-0.739, -0.496] instant / -0.018% curve
                                       and SM188's -0.785% [-0.951, -0.639] instant (716 users, 732 set, REF)

Statistic (SM204's sm204_report.py, unchanged): per head, % = 100 x (sum over users of LogLoss x reviews of the
zeroed model / the same of the unchanged model - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy
default_rng(0), 95% percentile CI, on the users with a finite row on every read head for both, equal benchmark sizes.
Big with session inputs (SM187) reads both heads; Big Instant-Only with session inputs (SM188) the instant head (its
curve is listed, report only: an Instant-Only cool-down does not train the curve head).
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
REPO = "C:/Users/jonat/workspace/anki-rwkv"
REF = "w8+s8hx8"
HEADS = {"instant": "instant", "curve": "ahead"}
MIN_USERS = 716   # the 732 set's 723 fit users minus the 7 longest, which do not fit in GPU memory with Big (SM187)
C187 = "origin/sm187:artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl"
C188 = "origin/sm188:artifacts/small-model/sm188/gpu/sm188-rows-732.jsonl"
NAMES = {"sm187": "Big with session inputs (SM187)", "sm188": "Big Instant-Only with session inputs (SM188)",
         "sm91s2": "the show-time big model (SM91s2)", "sm99": "the Big Instant-Only model (SM99)"}
# comparison: (zeroed rows (local tag) or committed, unchanged committed, heads read, heads report only)
COMPARE = {"sm187": (("local", "sm187z22"), (C187, "sm187-big-ses"), ("instant", "curve"), ()),
           "sm188": (("local", "sm188z22"), (C188, "sm188-big-ses"), ("instant",), ("curve",))}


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


def rows(src, tag):
    if src == "local":
        p = G / "sm206-rows-732.jsonl"
        got = parse(p.read_text(encoding="utf-8")) if p.exists() else {}
    else:
        if src not in _cache:
            _cache[src] = parse(subprocess.run(["git", "-C", REPO, "show", src], capture_output=True,
                                               check=True).stdout.decode("utf-8"))
        got = _cache[src]
    return got.get(f"{tag}/{REF}", {})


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


def compare(arm, ctl, heads):
    common = set(arm) & set(ctl)
    users = sorted(u for u in common if finite(arm[u], heads) and finite(ctl[u], heads)
                   and all(ll_n(arm[u], h)[1] == ll_n(ctl[u], h)[1] for h in heads))
    nonfinite = sorted({u for s in (arm, ctl) for u in s if not finite(s[u], heads)})
    out = {"rule_users": len(users), "nonfinite_users": nonfinite, "pending": len(users) < MIN_USERS or bool(nonfinite)}
    for head in heads if users else ():
        a = [ll_n(arm[u], head)[0] * ll_n(arm[u], head)[1] for u in users]
        c = [ll_n(ctl[u], head)[0] * ll_n(ctl[u], head)[1] for u in users]
        n = sum(ll_n(arm[u], head)[1] for u in users)
        h = boot(a, c)
        h["arm_logloss"], h["control_logloss"] = round(float(sum(a) / n), 6), round(float(sum(c) / n), 6)
        h["users_better"], h["users_worse"] = int(sum(x < y for x, y in zip(a, c))), int(sum(x > y for x, y in zip(a, c)))
        try:   # cards with 128+ earlier answers (prior buckets of the benchmark reviews)
            def ll128(r):
                pb = r["prior_buckets"]
                return sum(pb["benchmark"][HEADS[head]]["ll"][k] for k, e in enumerate(pb["edges"]) if e >= 128)
            ea, ec = [ll128(arm[u]) for u in users], [ll128(ctl[u]) for u in users]
            h["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
        except (KeyError, TypeError):
            h["answers_128_plus"] = None
        out[head] = h
    return out


def fmt(h):
    return f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(line)["minutes"] for line in f.read_text().splitlines() if line.strip()), 1) \
        if f.exists() else 0


def report():
    res, pending = {"comparisons": {}}, False
    md = ["# SM206 read-out (sm206_report.py): input 22 (the review type) zeroed at evaluation only, vs unchanged", "",
          "| model | users | head | unchanged LogLoss | zeroed LogLoss | change | 95% CI | users better / worse | 128+ answers |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, (a, c, heads, extra) in COMPARE.items():
        r = compare(rows(*a), rows(*c), heads + extra)
        pending |= r["pending"]
        res["comparisons"][k] = {"model": NAMES[k], "heads_read": list(heads), "report_only_heads": list(extra), **r}
        for h in heads + extra:
            if h not in r:
                continue
            x = r[h]
            md.append(f"| {NAMES[k]} | {r['rule_users']} | {h}{' (report only)' if h in extra else ''} | "
                      f"{x['control_logloss']:.6f} | {x['arm_logloss']:.6f} | {x['pct']:+.4f}% | "
                      f"[{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}] | {x['users_better']} / {x['users_worse']} | "
                      f"{fmt(x['answers_128_plus']) if x.get('answers_128_plus') else '-'} |")
    res["gpu_minutes"] = gpu_minutes()
    md += ["", f"GPU minutes: {res['gpu_minutes']}", f"Status: {'PENDING' if pending else 'complete'}"]
    (HERE / "sm206-result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (HERE / "sm206-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 2 if pending else 0


def selftest():
    a = compare(rows(C187, "sm187-big-ses"), rows(C187, "sm91s2-big-release"), ("instant", "curve"))
    b = compare(rows(C188, "sm188-big-ses"), rows(C188, "sm99-big-inst-release"), ("instant",))
    near = lambda x, y: abs(x - y) < 0.0006  # noqa: E731
    ok1 = (a["rule_users"] == 716 and near(a["instant"]["pct"], -0.610) and near(a["instant"]["ci"][0], -0.739)
           and near(a["instant"]["ci"][1], -0.496) and near(a["curve"]["pct"], -0.018))
    ok2 = (b["rule_users"] == 716 and near(b["instant"]["pct"], -0.785) and near(b["instant"]["ci"][0], -0.951)
           and near(b["instant"]["ci"][1], -0.639))
    out = {"ok": bool(ok1 and ok2),
           "sm187_vs_sm91s2": {"users": a["rule_users"], "instant": a.get("instant"), "curve": a.get("curve", {}).get("pct")},
           "sm188_vs_sm99": {"users": b["rule_users"], "instant": b.get("instant")},
           "expected": "SM187 RESULT.md: -0.610% [-0.739, -0.496] instant, -0.018% curve; SM188 (D-1201-01): "
                       "-0.785% [-0.951, -0.639] instant; 716 users each"}
    for v in (out["sm187_vs_sm91s2"], out["sm188_vs_sm99"]):
        v["instant"] = {k: v["instant"][k] for k in ("pct", "ci")} if v.get("instant") else None
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

"""SM216 read-out (design.md "Rule"):
  python sm216_report.py report         ->  sm216-result.json / sm216-result.md; exit 0 decided, 2 pending
  python sm216_report.py interim tiny   ->  prints "SMALL=run" or "SMALL=skip" (pre-registered gate for the Small part)
  python sm216_report.py selftest       ->  committed rows: SM205 (sm205sio) vs SM185 Instant-Only = -0.253%
                                            [-0.304, -0.208] and SM204 arm I (sm204tio) vs SM183 Instant-Only = -0.199%
                                            [-0.254, -0.148] instant, 732 set at REF (D-1206-01 / D-1206-02)

Statistic (SM203-SM210's, unchanged): instant head, % = 100 x (sum over users of LogLoss x reviews of the arm / the
same of the control - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0), 95% percentile CI,
on the rule users (a finite row for every compared model, equal benchmark sizes).
Grade-distribution guard: the 4-class cross-entropy of the instant head (row field instant_rating_cross_entropy x
instant_labels, all labelled query rows) on the 732 set at REF, same users, point change vs the shipped model.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM216_REPORT_G", HERE / "gpu"))
OUT = HERE if "SM216_REPORT_G" not in os.environ else G
REPO = "C:/Users/jonat/workspace/anki-rwkv"
TR = Path("C:/Users/jonat/workspace/wt/sm216/work/sm216-train")
REF, T24, F6 = "w8+s8hx8", "w8+lr2.16.4q8x8", "w8+lr2.16.4q6x8"
MIN_USERS = {"732": 720, "decisive": 743}
GAIN = -0.02            # free change (D-1202-01 / D-1202-07)
GUARD = 0.5             # grade-distribution guard: 4-class CE no worse than +0.5% vs the shipped model (732 REF)
STOP_RULE = -0.05       # D-1207-01: a go counts for the stopping rule at >= 0.05% vs the shipped model (732 REF)
INTERIM = -0.01         # Small runs only if a Tiny comparison reaches this on the 732 set at REF
SETS = {"tiny": (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF)),
        "small": (("732_ref", "732", REF), ("732_f6", "732", F6), ("decisive_ref", "decisive", REF))}
C = lambda b, s: f"origin/{b}:artifacts/small-model/{b}/gpu/{b}-rows-{s}.jsonl"  # noqa: E731
COMMITTED = {"sm204tio": ("sm204", "io-lo"), "sm205sio": ("sm205", "io-lo"),
             "sm183io": ("sm183", "sm183-io-ses"), "sm185io": ("sm185", "sm185-io-ses")}
SHIPPED = {"tiny": "sm204tio", "small": "sm205sio"}
LOCAL = {"tiny": ("tc", "tk5", "tk2"), "small": ("sc", "sk5", "sk2")}
KAPPA = {"tc": 1.0, "tk5": 0.5, "tk2": 0.2, "sc": 1.0, "sk5": 0.5, "sk2": 0.2}
NAMES = {
    "sm204tio": "next-family Tiny Instant-Only (SM204 arm I, sm204tio)",
    "sm205sio": "next-family Small Instant-Only (SM205, sm205sio)",
    "tc": "sm204tio + SM197's extra pass, stock loss (SM216 Tiny control)",
    "tk5": "sm204tio + SM197's extra pass, recall-weighted loss kappa 0.5 (SM216 arm Tiny k5)",
    "tk2": "sm204tio + SM197's extra pass, recall-weighted loss kappa 0.2 (SM216 arm Tiny k2)",
    "sc": "sm205sio + SM197's extra pass, stock loss (SM216 Small control)",
    "sk5": "sm205sio + SM197's extra pass, recall-weighted loss kappa 0.5 (SM216 arm Small k5)",
    "sk2": "sm205sio + SM197's extra pass, recall-weighted loss kappa 0.2 (SM216 arm Small k2)",
}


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
    p = G / f"sm216-rows-{s}.jsonl"
    return parse(p.read_text(encoding="utf-8")) if p.exists() else {}


def rows(who, s, label):
    if who in COMMITTED:
        b, tag = COMMITTED[who]
        return source(C(b, s)).get(f"{tag}/{label}", {})
    return local(s).get(f"{who}/{label}", {})


def ll_n(r):
    b = r["benchmark"]["instant"]
    return b["LogLoss"], b["size"]


def finite(r):
    v, n = ll_n(r)
    return v is not None and math.isfinite(v) and n > 0


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(arm, ctl, s, label):
    a_rows, c_rows = rows(arm, s, label), rows(ctl, s, label)
    common = set(a_rows) & set(c_rows)
    users = sorted(u for u in common if finite(a_rows[u]) and finite(c_rows[u])
                   and ll_n(a_rows[u])[1] == ll_n(c_rows[u])[1])
    nonfinite = sorted({u for d in (a_rows, c_rows) for u in d if not finite(d[u])})
    out = {"rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < MIN_USERS[s] or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(a_rows[u])[0] * ll_n(a_rows[u])[1] for u in users]
    c = [ll_n(c_rows[u])[0] * ll_n(c_rows[u])[1] for u in users]
    n = sum(ll_n(a_rows[u])[1] for u in users)
    out.update(boot(a, c))
    out["arm_logloss"], out["control_logloss"] = round(float(sum(a) / n), 6), round(float(sum(c) / n), 6)
    out["users_better"] = int(sum(x < y for x, y in zip(a, c)))
    out["users_worse"] = int(sum(x > y for x, y in zip(a, c)))
    try:   # report only: cards with 128+ earlier answers (prior buckets of the benchmark reviews)
        def ll128(r):
            pb = r["prior_buckets"]
            return sum(pb["benchmark"]["instant"]["ll"][k] for k, e in enumerate(pb["edges"]) if e >= 128)
        ea, ec = [ll128(a_rows[u]) for u in users], [ll128(c_rows[u]) for u in users]
        out["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
    except (KeyError, TypeError):
        out["answers_128_plus"] = None
    try:   # the 4-class cross-entropy (grade distribution), all labelled query rows
        ra = [a_rows[u]["instant_rating_cross_entropy"] * a_rows[u]["instant_labels"] for u in users]
        rc = [c_rows[u]["instant_rating_cross_entropy"] * c_rows[u]["instant_labels"] for u in users]
        bl = [a_rows[u]["instant_log_loss"] * a_rows[u]["instant_labels"] for u in users]
        bc = [c_rows[u]["instant_log_loss"] * c_rows[u]["instant_labels"] for u in users]
        out["rating_ce4"] = boot(ra, rc)
        # grade-given-pass part = CE4 - binary LogLoss on the same rows
        out["grade_given_pass"] = boot(np.subtract(ra, bl), np.subtract(rc, bc))
    except (KeyError, TypeError):
        out["rating_ce4"] = out["grade_given_pass"] = None
    return out


def comparison(arm, ctl, size):
    return {key: compare(arm, ctl, s, label) for key, s, label in SETS[size]}


def gains(sets):
    return {k: c.get("pct") is not None and c["pct"] <= GAIN and c["ci"][1] < 0 for k, c in sets.items()}


def pending(sets):
    return any(c["pending"] for c in sets.values())


def guard_value(vs_shipped):
    g = vs_shipped["732_ref"].get("rating_ce4")
    return None if g is None else g["pct"]


def verdict(arm, size, vs_ctl, vs_shipped):
    """Arm k: GO if it gains on all three sets vs the matched control AND vs the shipped model, and the 4-class CE is
    no worse than +0.5% vs the shipped model (732 REF). Control c: GO ("extra pass alone") if it gains on all three
    sets vs the shipped model (same guard)."""
    if pending(vs_shipped) or (vs_ctl is not None and pending(vs_ctl)):
        return "PENDING"
    g_ship = all(gains(vs_shipped).values())
    g_ctl = True if vs_ctl is None else all(gains(vs_ctl).values())
    gv = guard_value(vs_shipped)
    guard_ok = gv is not None and gv <= GUARD
    if g_ship and g_ctl and guard_ok:
        return "GO"
    if g_ship and g_ctl:
        return "NO GO (grade distribution worse than the guard)"
    if g_ship and not g_ctl:
        return "NO GO (gain comes from the extra pass, not the loss)"
    return "NO GO"


def size_block(size):
    ship = SHIPPED[size]
    ctl = LOCAL[size][0]
    block = {"shipped": ship, "control": ctl, "models": {}}
    for m in LOCAL[size]:
        vs_ship = comparison(m, ship, size)
        vs_ctl = None if m == ctl else comparison(m, ctl, size)
        v = verdict(m, size, vs_ctl, vs_ship)
        flag = None
        if v == "GO":
            flag = vs_ship["732_ref"]["pct"] <= STOP_RULE
        r = {}
        f = TR / f"sm216-{m}" / "result.json"
        if f.exists():
            rr = json.loads(f.read_text())
            r = {k: rr.get(k) for k in ("status", "kappa", "users", "steps", "reviews", "training_seconds",
                                        "reviews_per_second", "peak_allocated_mib", "instant_ce4_mean",
                                        "instant_bce_mean", "master_sha256", "commit", "dirty")}
        block["models"][m] = {"name": NAMES[m], "kappa": KAPPA[m], "verdict": v, "counts_for_stopping_rule": flag,
                              "vs_shipped": vs_ship, "vs_control": vs_ctl, "training": r}
    gos = [m for m, b in block["models"].items() if b["verdict"] == "GO"]
    if gos:
        best = min(gos, key=lambda m: (round(block["models"][m]["vs_shipped"]["732_ref"]["pct"], 3), -KAPPA[m]))
        block["pick"] = best
    else:
        block["pick"] = None
    ctl_speed = block["models"][ctl]["training"].get("reviews_per_second")
    for m, b in block["models"].items():
        s = b["training"].get("reviews_per_second")
        b["training"]["speed_vs_control"] = round(s / ctl_speed, 4) if s and ctl_speed else None
    block["format_cost"] = {}
    fmt_label = T24 if size == "tiny" else F6
    for m in (ship,) + LOCAL[size]:
        a, c = rows(m, "732", fmt_label), rows(m, "732", REF)
        users = sorted(u for u in set(a) & set(c) if finite(a[u]) and finite(c[u]))
        if users:
            block["format_cost"][m] = boot([ll_n(a[u])[0] * ll_n(a[u])[1] for u in users],
                                           [ll_n(c[u])[0] * ll_n(c[u])[1] for u in users])
    return block


def fmt(h):
    return "-" if not h or h.get("pct") is None else f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def markdown(res):
    out = ["# Recall-weighted instant loss (SM216): read-out (generated by sm216_report.py)", ""]
    for size in ("tiny", "small"):
        b = res.get(size)
        if not b:
            out += [f"## {size.title()}: not run", ""]
            continue
        out += [f"## {size.title()} (shipped: {NAMES[b['shipped']]})", ""]
        for m, x in b["models"].items():
            flag = "" if x["counts_for_stopping_rule"] is None else \
                f" (counts for the stopping rule: {'yes' if x['counts_for_stopping_rule'] else 'no'})"
            out.append(f"**{x['name']}: {x['verdict']}**{flag}")
        out += ["", f"Pick: {NAMES[b['pick']] if b['pick'] else 'none'}", "",
                "| model | vs | set | LogLoss (model / ref) | change [95% CI] | better / worse | 4-class CE | grade given pass |",
                "|---|---|---|---|---|---|---|---|"]
        for m, x in b["models"].items():
            for vs_name, comp in (("shipped", x["vs_shipped"]), ("control", x["vs_control"])):
                if comp is None:
                    continue
                for k, c in comp.items():
                    out.append(f"| {m} | {vs_name} | {k} | {c.get('arm_logloss', '-')} / {c.get('control_logloss', '-')}"
                               f" | {fmt(c)} | {c.get('users_better', '-')} / {c.get('users_worse', '-')} | "
                               f"{fmt(c.get('rating_ce4'))} | {fmt(c.get('grade_given_pass'))} |")
        out += ["", "| model | reviews/s | vs control | minutes | train CE4 | train BCE |", "|---|---|---|---|---|---|"]
        for m, x in b["models"].items():
            t = x["training"]
            mins = round(t["training_seconds"] / 60, 1) if t.get("training_seconds") else "-"
            out.append(f"| {m} | {t.get('reviews_per_second', '-')} | {t.get('speed_vs_control', '-')} | {mins} | "
                       f"{t.get('instant_ce4_mean', '-')} | {t.get('instant_bce_mean', '-')} |")
        out += ["", "Format cost (shipped format vs REF, 732 set): " + "; ".join(
            f"{m} {fmt(v)}" for m, v in b["format_cost"].items()), ""]
    return "\n".join(out) + "\n"


def report():
    res = {"rule": {"gain": GAIN, "guard_rating_ce4_pct": GUARD, "stop_rule": STOP_RULE, "interim": INTERIM}}
    res["tiny"] = size_block("tiny")
    small_rows = any(rows(m, "732", REF) for m in LOCAL["small"])
    skip = (G / "small-skipped").exists()
    res["small"] = size_block("small") if small_rows or not skip else None
    res["small_skipped_by_interim_gate"] = skip
    any_pending = any(x["verdict"] == "PENDING" for size in ("tiny", "small") if res.get(size)
                      for x in res[size]["models"].values())
    (OUT / "sm216-result.json").write_text(json.dumps(res, indent=1))
    (OUT / "sm216-result.md").write_text(markdown(res), encoding="utf-8")
    for size in ("tiny", "small"):
        if res.get(size):
            for m, x in res[size]["models"].items():
                print(f"{size} {m}: {x['verdict']} vs shipped 732 REF {fmt(x['vs_shipped']['732_ref'])}")
    return 2 if any_pending else 0


def interim():
    checks = {"tc_vs_shipped": compare("tc", "sm204tio", "732", REF), "tk5_vs_tc": compare("tk5", "tc", "732", REF),
              "tk2_vs_tc": compare("tk2", "tc", "732", REF)}
    hit = {k: c.get("pct") is not None and c["pct"] <= INTERIM for k, c in checks.items()}
    decision = "run" if any(hit.values()) else "skip"
    (G / "interim-tiny.json").write_text(json.dumps({"decision": decision, "hit": hit, "checks": checks}, indent=1))
    print(f"SMALL={decision} " + json.dumps({k: c.get("pct") for k, c in checks.items()}))
    return 0


def selftest():
    a = compare("sm205sio", "sm185io", "732", REF)
    b = compare("sm204tio", "sm183io", "732", REF)
    ok = (abs(a["pct"] - (-0.253)) <= 0.0015 and abs(b["pct"] - (-0.199)) <= 0.0015
          and abs(a["ci"][0] - (-0.304)) <= 0.0015 and abs(a["ci"][1] - (-0.208)) <= 0.0015
          and abs(b["ci"][0] - (-0.254)) <= 0.0015 and abs(b["ci"][1] - (-0.148)) <= 0.0015
          and a["rule_users"] >= 720 and b["rule_users"] >= 720 and a["rating_ce4"] is not None)
    v = verdict("x", "small", None, {k: compare("sm205sio", "sm185io", s, l) for k, s, l in
                                     (("732_ref", "732", REF), ("decisive_ref", "decisive", REF))})
    print(json.dumps({"ok": bool(ok), "sm205sio_vs_sm185io": a, "sm204tio_vs_sm183io": b,
                      "verdict_on_two_sets": v}))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["interim"]:
        sys.exit(interim())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

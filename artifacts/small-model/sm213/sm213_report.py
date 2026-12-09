"""Big app curve scoring (SM213): read-out. CPU, about a minute.

For each Big model and set, three curves from the same scorer rows (sm213_score.py):
  published  = benchmark.ahead / curve_log_loss            (the residual curve the scorer reports)
  app today  = benchmark.ahead_raw / curve_raw_log_loss    (the mixture alone: the fork before 2026-12-09)
  app fixed  = benchmark.ahead_app / curve_app_log_loss    (residual + the monotone rule from 1 day: fork big-app-curve)
Benchmark = the published metric (FSRS benchmark test reviews, sum(LogLoss x size) / sum(size)); all labels = every
curve label the scorer predicts (curve_labels weights). Paired user bootstrap of the relative change, 2,000 draws,
seed 0. Reproduction check: the published fields against SM187's rows for the same users and label (bitwise
expected: same scorer tree, same model, GPU, deterministic).

usage: sm213_report.py [report | smoke ROWS | cpu ROWS]
  report  writes sm213-result.md / sm213-result.json next to this file
  smoke   the launcher's GPU smoke check (exit 0 = ok)
  cpu     the CPU smoke check (rows of sm213_score.py --device cpu with SM213_SELFTEST=1): writes check-cpu-sm213.json
          (aggregates only), which the launcher requires"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
SM187 = Path(r"C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu")
LABEL = "{tag}/w8+s8hx8@e2s-query"
MODELS = (("sm91s2-big-release", "Shipped show-time big model (SM91s2)"),
          ("sm187-big-ses", "Big with session inputs (SM187)"))
SETS = (("732", "732 set", "sm213-rows-732.jsonl", "sm187-rows-732.jsonl"),
        ("decisive", "765 decisive users", "sm213-rows-decisive.jsonl", "sm187-rows-decisive.jsonl"))
CURVES = (("published", "ahead", "curve_log_loss"), ("app today", "ahead_raw", "curve_raw_log_loss"),
          ("app fixed", "ahead_app", "curve_app_log_loss"))


def load(path, label):
    rows = {}
    if not Path(path).exists():
        return rows
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("label") == label and "benchmark" in r and "ahead" in r["benchmark"]:
            rows[r["user_id"]] = r   # the last row of a user wins (retry passes only add missing users)
    return rows


def sums(rows, users):
    out = {}
    for name, bkey, akey in CURVES:
        size = np.array([rows[u]["benchmark"].get(bkey, {}).get("size", 0) for u in users], float)
        ll = np.array([rows[u]["benchmark"].get(bkey, {}).get("LogLoss", np.nan) for u in users], float)
        n = np.array([rows[u]["curve_labels"] for u in users], float)
        al = np.array([rows[u].get(akey, np.nan) for u in users], float)
        out[name] = {"bench": ll * size, "bench_n": size, "all": al * n, "all_n": n}
    return out


def change(a, b, draws):
    """relative change of total a vs total b in %, with the 95% paired user bootstrap interval."""
    point = (a.sum() / b.sum() - 1) * 100
    bs = np.array([(a[ix].sum() / b[ix].sum() - 1) * 100 for ix in draws])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"pct": round(float(point), 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}


def fmt(c):
    return f"{c['pct']:+.3f}% [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"


def reproduction(rows, ref):
    common = sorted(set(rows) & set(ref))
    if not common:
        return {"users": 0, "status": "no common users"}
    diffs = []
    for u in common:
        a, b = rows[u], ref[u]
        diffs.append(abs(a["benchmark"]["ahead"]["LogLoss"] - b["benchmark"]["ahead"]["LogLoss"]))
        diffs.append(abs(a["benchmark"]["instant"]["LogLoss"] - b["benchmark"]["instant"]["LogLoss"]))
        for k in ("curve_log_loss", "curve_raw_log_loss", "instant_log_loss"):
            diffs.append(abs(a[k] - b[k]))
    m = max(diffs)
    status = "bitwise" if m == 0 else ("near" if m <= 1e-5 else "fail")
    return {"users": len(common), "max_abs_diff": m, "status": status}


def table(set_key, set_name, rows_file, ref_file):
    out = []
    for tag, name in MODELS:
        label = LABEL.format(tag=tag)
        rows = load(G / rows_file, label)
        users = sorted(u for u, r in rows.items() if all(c[1] in r["benchmark"] for c in CURVES[1:])
                       and r.get("curve_app_log_loss") is not None)
        if not users:
            out.append({"model": name, "tag": tag, "set": set_name, "users": 0})
            continue
        s = sums(rows, users)
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, len(users), len(users)) for _ in range(2000)]
        res = {"model": name, "tag": tag, "set": set_name, "users": len(users),
               "benchmark_reviews": int(s["published"]["bench_n"].sum()),
               "curve_labels": int(s["published"]["all_n"].sum()),
               "changed_labels": int(sum(rows[u].get("curve_app_changed_labels", 0) for u in users)),
               "reproduction_vs_sm187": reproduction(rows, load(SM187 / ref_file, label))}
        for scope in ("bench", "all"):
            res[scope] = {c: float(s[c][scope].sum() / s[c][scope + "_n"].sum()) for c, _, _ in CURVES}
            res[scope + "_change"] = {
                "app today vs published": change(s["app today"][scope], s["published"][scope], draws),
                "app fixed vs published": change(s["app fixed"][scope], s["published"][scope], draws),
                "app fixed vs app today": change(s["app fixed"][scope], s["app today"][scope], draws)}
            per_user = s["app fixed"][scope] / np.maximum(s["app fixed"][scope + "_n"], 1)
            per_user_today = s["app today"][scope] / np.maximum(s["app today"][scope + "_n"], 1)
            res[scope + "_users_better_after_fix"] = int((per_user < per_user_today).sum())
        out.append(res)
    return out


def report():
    results = []
    for set_key, set_name, rows_file, ref_file in SETS:
        results.extend(table(set_key, set_name, rows_file, ref_file))
    lines = ["# Big app curve scoring (SM213): result", "",
             "Curve LogLoss of the two Big two-head models, three curves from one scorer pass (REF w8+s8hx8, show-time "
             "inputs, leak-free, deleted cards: neighbour): **published** = the residual curve the scorer reports, "
             "**app today** = the mixture alone (the Anki fork before 2026-12-09), **app fixed** = the residual curve "
             "with the monotone rule from 1 day (fork branch `big-app-curve`). Paired user bootstrap, 2,000 draws, "
             "95% interval.", ""]
    for scope, title in (("bench", "Benchmark reviews (the published curve metric)"), ("all", "All curve labels")):
        lines += [f"## {title}", "",
                  "| Model | Set | Users | Published | App today | App fixed | App today vs published | "
                  "App fixed vs published | App fixed vs app today | Users better after the fix |",
                  "|---|---|---:|---:|---:|---:|---|---|---|---:|"]
        for r in results:
            if not r["users"]:
                lines.append(f"| {r['model']} | {r['set']} | 0 | | | | | | | |")
                continue
            v, c = r[scope], r[scope + "_change"]
            lines.append(f"| {r['model']} | {r['set']} | {r['users']} | {v['published']:.6f} | {v['app today']:.6f} "
                         f"| {v['app fixed']:.6f} | {fmt(c['app today vs published'])} | "
                         f"{fmt(c['app fixed vs published'])} | {fmt(c['app fixed vs app today'])} | "
                         f"{r[scope + '_users_better_after_fix']} |")
        lines.append("")
    lines += ["## Checks", ""]
    for r in results:
        if r["users"]:
            rp = r["reproduction_vs_sm187"]
            lines.append(f"- {r['model']}, {r['set']}: {r['benchmark_reviews']:,} benchmark reviews, "
                         f"{r['curve_labels']:,} curve labels, {r['changed_labels']:,} changed by the rule; published "
                         f"fields vs SM187's rows: {rp['status']} ({rp.get('users', 0)} users, max abs diff "
                         f"{rp.get('max_abs_diff', float('nan')):.2e})")
    (HERE / "sm213-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "sm213-result.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("\n".join(lines))
    complete = all(r["users"] for r in results)
    return 0 if complete else 2


def smoke(path):
    """GPU smoke: the wrapper's rows reproduce SM187's published fields; the app fields exist and are finite."""
    ok = True
    for tag, _ in MODELS:
        label = LABEL.format(tag=tag)
        rows = load(path, label)
        if not rows:
            continue
        rp = reproduction(rows, load(SM187 / "sm187-rows-732.jsonl", label))
        finite = all(np.isfinite(r.get("curve_app_log_loss", np.nan)) and "ahead_app" in r["benchmark"]
                     and "ahead_raw" in r["benchmark"] for r in rows.values())
        check = all(abs(r["sm213_curve_check"] - r["curve_log_loss"]) <= 1e-6 for r in rows.values())
        print(f"SM213 smoke {tag}: {len(rows)} users, reproduction {rp['status']} (max {rp.get('max_abs_diff')}), "
              f"app fields finite {finite}, recomputed full curve = scorer's {check}")
        # gate: bitwise expected on GPU; up to 2e-4 (the CPU path's distance) still lets the scoring run
        ok = ok and rp.get("max_abs_diff", 1) <= 2e-4 and finite and check
    print("SMOKE OK" if ok else "SMOKE FAILED")
    return 0 if ok else 1


def cpu(path):
    """CPU smoke: three curves present and finite, the recomputed full curve equals the scorer's, the torch rule equals
    app_curve.py on numpy (float32 vs float64 analysis form: <= 1e-3 logits), published fields near SM187's GPU rows."""
    label = LABEL.format(tag="sm91s2-big-release")
    rows = load(path, label)
    ref = load(SM187 / "sm187-rows-732.jsonl", label)
    rp = reproduction(rows, ref)
    selftest = max(r.get("sm213_selftest_max_abs_logit_diff", np.inf) for r in rows.values())
    check = max(abs(r["sm213_curve_check"] - r["curve_log_loss"]) for r in rows.values())
    finite = all(np.isfinite([r["curve_app_log_loss"], r["benchmark"]["ahead_app"]["LogLoss"],
                              r["benchmark"]["ahead_raw"]["LogLoss"]]).all() for r in rows.values())
    changed = sum(r["curve_app_changed_labels"] for r in rows.values())
    labels = sum(r["curve_labels"] for r in rows.values())
    out = {"what": "SM213 CPU smoke: sm213_score.py on the 8 smallest 732-set users (<= 5,000 reviews), show-time big "
                   "model (SM91s2), --device cpu, SM213_SELFTEST=1",
           "users": len(rows), "curve_labels": labels, "labels_changed_by_rule": changed,
           "recomputed_full_curve_max_abs_diff": check, "torch_vs_numpy_rule_max_abs_logit_diff": selftest,
           "three_curves_finite": bool(finite),
           "published_vs_sm187_gpu_rows": {"users": rp.get("users"), "max_abs_diff": rp.get("max_abs_diff")},
           "ok": bool(len(rows) >= 5 and finite and check <= 1e-6 and selftest <= 1e-3
                      and rp.get("max_abs_diff", 1) <= 2e-4)}
    (HERE / "check-cpu-sm213.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        sys.exit(smoke(sys.argv[2]))
    if len(sys.argv) > 1 and sys.argv[1] == "cpu":
        sys.exit(cpu(sys.argv[2]))
    sys.exit(report())

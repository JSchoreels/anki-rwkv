"""SM202 read-out (design.md "Rule"):
  python sm202_report.py report   ->  sm202-result.json / sm202-result.md; exit 0 decided, 2 pending
  python sm202_report.py near     ->  exit 0 if the second seed is due (a first-seed effect within 0.03% of the 0.05%
                                      bar on a rule set, i.e. in [-0.08%, -0.02%]), 1 if not, 2 if pending
  python sm202_report.py selftest ->  SM189's committed rows (b-wb vs b-ctl) through compare(): -0.x% as SM189 reported

Statistic (SM183 / SM189 / SM197): % = 100 x (sum over users of instant LogLoss x reviews of the arm / the same of the
control - 1), paired user bootstrap, 2,000 draws, numpy default_rng(0), 95% percentile CI, on the rule users (a finite
row for both, equal benchmark sizes). With two seeds, each user's LogLoss x reviews is the mean over the two seeds of
each arm (the seed-mean model), then the same bootstrap.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM202_REPORT_G", HERE / "gpu"))
OUT = HERE if "SM202_REPORT_G" not in os.environ else G
TRAIN = Path("C:/Users/jonat/workspace/wt/sm202/work/sm202-train")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
NAME = "six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189)"
MIN_USERS = {"732": 720, "decisive": 743}
BAR, NEAR = -0.05, 0.03
RULE_SETS = (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF))


def rows_of(path):
    out = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" in r:
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
    return out


def committed_rows(branch_path):
    raw = subprocess.run(["git", "-C", REPO, "show", branch_path], capture_output=True, check=True).stdout
    out = {}
    for line in raw.decode("utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" in r:
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
    return out


def ll_n(r):
    b = r["benchmark"]["instant"]
    return b["LogLoss"], b["size"]


def finite(r):
    ll, n = ll_n(r)
    return ll is not None and math.isfinite(ll) and n > 0


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(arm_sets, ctl_sets, need):
    """arm_sets / ctl_sets: lists of {user: row} (one per seed); the rule users have a finite row of equal size in all."""
    every = arm_sets + ctl_sets
    common = set.intersection(*(set(s) for s in every)) if every and all(every) else set()
    sizes_ok = lambda u: len({ll_n(s[u])[1] for s in every}) == 1
    users = sorted(u for u in common if all(finite(s[u]) for s in every) and sizes_ok(u))
    nonfinite = sorted({u for s in every for u in s if not finite(s[u])})
    out = {"seeds": len(arm_sets), "rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < need or bool(nonfinite)}
    if not users:
        return out
    a = [np.mean([ll_n(s[u])[0] * ll_n(s[u])[1] for s in arm_sets]) for u in users]
    c = [np.mean([ll_n(s[u])[0] * ll_n(s[u])[1] for s in ctl_sets]) for u in users]
    n = sum(ll_n(arm_sets[0][u])[1] for u in users)
    out.update(boot(a, c))
    out["arm_logloss"], out["control_logloss"] = round(float(sum(a) / n), 6), round(float(sum(c) / n), 6)
    out["users_better"] = int(sum(x < y for x, y in zip(a, c)))
    try:   # report only: cards with 128+ earlier answers (prior buckets, every predicted review)
        ea, ec = [], []
        for u in users:
            def ll128(s):
                pb = s[u]["prior_buckets"]
                ks = [k for k, e in enumerate(pb["edges"]) if e >= 128]
                return sum(pb["all"]["instant"]["ll"][k] for k in ks)
            ea.append(np.mean([ll128(s) for s in arm_sets]))
            ec.append(np.mean([ll128(s) for s in ctl_sets]))
        out["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
    except (KeyError, TypeError):
        out["answers_128_plus"] = None
    return out


def passes(c):
    return c.get("pct") is not None and c["pct"] <= BAR and c["ci"][1] < 0


def tables():
    r = {"732": rows_of(G / "sm202-rows-732.jsonl"), "decisive": rows_of(G / "sm202-rows-decisive.jsonl")}
    return r


def seed_tags(rows, prefix):
    tags = [prefix] + ([prefix + "-s2"] if any(k.startswith(prefix + "-s2/") for s in rows.values() for k in s) else [])
    return tags


def rule_comparisons(r, seeds):
    out = {}
    for key, s, label in RULE_SETS:
        arms = [r[s].get(f"r16{suf}/{label}", {}) for suf in seeds]
        ctls = [r[s].get(f"ctl{suf}/{label}", {}) for suf in seeds]
        out[key] = compare(arms, ctls, MIN_USERS[s])
    return out


def near():
    r = tables()
    first = rule_comparisons(r, [""])
    if any(c["pending"] for c in first.values()):
        print("pending: " + json.dumps({k: c["rule_users"] for k, c in first.items()}))
        return 2
    hits = {k: c["pct"] for k, c in first.items() if BAR - NEAR <= c["pct"] <= BAR + NEAR}
    print(json.dumps({"first_seed": {k: [c["pct"], c["ci"]] for k, c in first.items()}, "near_bar": hits}))
    return 0 if hits else 1


def training():
    out = {}
    for f in sorted(TRAIN.glob("*/result.json")):
        r = json.loads(f.read_text())
        out[f.parent.name] = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds",
                                                     "reviews_per_second", "peak_allocated_mib", "commit",
                                                     "trunk_parameters", "master_sha256", "lora")}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(l)["minutes"] for l in f.read_text().splitlines() if l.strip())) if f.exists() else 0


def report():
    r = tables()
    seeds = [""] + (["-s2"] if r["732"].get(f"r16-s2/{REF}") or r["732"].get(f"ctl-s2/{REF}") else [])
    res = {"seeds": len(seeds), "rule": rule_comparisons(r, seeds), "training": training(), "gpu_minutes": gpu_minutes()}
    if len(seeds) == 2:
        res["first_seed_only"] = rule_comparisons(r, [""])
        res["second_seed_only"] = {}
        for key, s, label in RULE_SETS:
            res["second_seed_only"][key] = compare([r[s].get(f"r16-s2/{label}", {})], [r[s].get(f"ctl-s2/{label}", {})],
                                                   MIN_USERS[s])
    # report only: format cost (T24 vs REF) of each first-seed model; the retrained control vs SM189's b-ctl
    res["format_cost"] = {t: compare([r["732"].get(f"{t}/{T24}", {})], [r["732"].get(f"{t}/{REF}", {})], 720)
                          for t in ("ctl", "r16")}
    try:
        old = {"732": committed_rows("origin/sm189:artifacts/small-model/sm189/gpu/sm189-rows-732.jsonl"),
               "decisive": committed_rows("origin/sm189:artifacts/small-model/sm189/gpu/sm189-rows-decisive.jsonl")}
        res["control_vs_sm189_bctl"] = {key: compare([r[s].get(f"ctl/{label}", {})], [old[s].get(f"b-ctl/{label}", {})],
                                                     MIN_USERS[s]) for key, s, label in RULE_SETS}
    except subprocess.CalledProcessError:
        res["control_vs_sm189_bctl"] = None
    tr = res["training"]
    if tr.get("sm202-ctl", {}).get("reviews_per_second") and tr.get("sm202-r16", {}).get("reviews_per_second"):
        res["training_speed_ratio_r16_vs_ctl"] = round(tr["sm202-r16"]["reviews_per_second"]
                                                       / tr["sm202-ctl"]["reviews_per_second"], 3)
    try:
        cpu = json.loads((HERE / "check-cpu-sm202.json").read_text())["K2_K4_model"]
        res["cost"] = {"parameters": cpu["parameters"], "int8_model_bytes": {k: (v["total"] if isinstance(v, dict) else v)
                                                                           for k, v in cpu["int8_model_bytes"].items()},
                       "weight_macs_per_row": cpu["weight_macs_per_row"], "state_bytes_per_card_and_note": 0}
    except (FileNotFoundError, KeyError):
        res["cost"] = None
    pend = any(c["pending"] for c in res["rule"].values())
    ok = {k: passes(c) for k, c in res["rule"].items()}
    verdict = "PENDING" if pend else ("GO" if all(ok.values()) else "NO GO")
    res["passes"], res["verdict"] = ok, verdict
    (OUT / "sm202-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM202 verdict (wider card and note adapters, rank 16, on {NAME}): {verdict}**"
             + ("" if len(seeds) == 1 else " (two seeds)"), "",
             "| set / format | seeds | users | control LogLoss | rank-16 LogLoss | instant change | 95% CI | passes | "
             "128+ answers |", "|---|---|---|---|---|---|---|---|---|"]
    for key, c in res["rule"].items():
        if c.get("pct") is None:
            lines.append(f"| {key} | {c['seeds']} | {c['rule_users']} | - | - | - | - | - | - |")
            continue
        l128 = c.get("answers_128_plus")
        lines.append(f"| {key} | {c['seeds']} | {c['rule_users']} | {c['control_logloss']} | {c['arm_logloss']} | "
                     f"{c['pct']:+.3f}% | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {'yes' if ok[key] else 'no'} | "
                     f"{'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    lines += ["", f"Training speed rank-16 / control: {res.get('training_speed_ratio_r16_vs_ctl')} (budget >= 0.8)",
              f"GPU minutes: {res['gpu_minutes']}", "", "```",
              json.dumps({k: res.get(k) for k in ("format_cost", "control_vs_sm189_bctl", "cost", "first_seed_only",
                                                   "second_seed_only")}, indent=1),
              json.dumps(res["training"], indent=1), "```"]
    (OUT / "sm202-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[0])
    return 2 if pend else 0


def selftest():
    old = committed_rows("origin/sm189:artifacts/small-model/sm189/gpu/sm189-rows-732.jsonl")
    c = compare([old[f"b-wb/{REF}"]], [old[f"b-ctl/{REF}"]], 720)
    two = compare([old[f"b-wb/{REF}"], old[f"b-wb/{REF}"]], [old[f"b-ctl/{REF}"], old[f"b-ctl/{REF}"]], 720)
    print(json.dumps({"b-wb vs b-ctl 732 REF": {k: c[k] for k in ("rule_users", "pct", "ci", "arm_logloss",
                                                                   "control_logloss")},
                      "same rows as two seeds": {k: two[k] for k in ("rule_users", "pct", "ci")}}))
    return 0 if (c["pct"], c["ci"]) == (two["pct"], two["ci"]) else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("report", "near", "selftest"):
        raise SystemExit(__doc__)
    sys.exit({"report": report, "near": near, "selftest": selftest}[cmd]())

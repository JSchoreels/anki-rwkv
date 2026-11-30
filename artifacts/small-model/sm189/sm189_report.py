"""SM189 read-out (design.md "Rules"): python sm189_report.py report [--no-dumps]  ->  sm189-result.json / .md
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM189_REPORT_G", HERE / "gpu"))   # selftest: a scratch folder
OUT = HERE if "SM189_REPORT_G" not in os.environ else G
DUMP = Path("C:/Users/jonat/workspace/wt/sm189/work/sm189-dump")
TRAIN = Path("C:/Users/jonat/workspace/wt/sm189/work/sm189-train")
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011")
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
NAMES = {"b": "six-layer Tiny Instant-Only with session inputs (SM183)", "a": "six-layer Tiny Instant-Only (SM130)"}
MIN_USERS = {"732": 720, "decisive": 743}
GAP_BINS = [("gap 1-15", 1, 16), ("gap 16-63", 16, 64), ("gap 64-511", 64, 512), ("gap 512-4095", 512, 4096),
            ("gap 4096+", 4096, 10**12)]


def rows_of(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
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
    """% = 100 (sum arm / sum control - 1), paired user bootstrap (2,000 draws, default_rng(0), 95% CI)."""
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(rows, arm, ctl, need):
    A, C = rows.get(arm, {}), rows.get(ctl, {})
    users = sorted(u for u in set(A) & set(C) if finite(A[u]) and finite(C[u]) and ll_n(A[u])[1] == ll_n(C[u])[1])
    nonfinite = sorted(u for u in set(A) | set(C) if (u in A and not finite(A[u])) or (u in C and not finite(C[u])))
    out = {"arm": arm, "control": ctl, "rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < need or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(A[u])[0] * ll_n(A[u])[1] for u in users]
    c = [ll_n(C[u])[0] * ll_n(C[u])[1] for u in users]
    n = sum(ll_n(A[u])[1] for u in users)
    out.update(boot(a, c))
    out["arm_logloss"], out["control_logloss"] = round(sum(a) / n, 6), round(sum(c) / n, 6)
    # cards with 128+ earlier answers ("all" scope of the prior buckets: outside the benchmark set)
    try:
        ea, ec = [], []
        for u in users:
            pa, pc = A[u]["prior_buckets"], C[u]["prior_buckets"]
            edges = pa["edges"]
            ks = [k for k, e in enumerate(edges) if e >= 128]
            ea.append(sum(pa["all"]["instant"]["ll"][k] for k in ks))
            ec.append(sum(pc["all"]["instant"]["ll"][k] for k in ks))
        out["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
    except (KeyError, TypeError):
        out["answers_128_plus"] = None
    out["users"] = users
    return out


def gaps_and_auc(set_name, arm, ctl, label, users):
    """Report only: instant LogLoss by gap (answers of the user since the card's previous answer, Logic's bins) and
    within-user AUC, from the --dump-scope all dumps (every predicted review) and the revlog card ids / ratings."""
    import pandas as pd
    from sklearn.metrics import log_loss, roc_auc_score
    sums = {b[0]: [[], []] for b in GAP_BINS}
    auc_a, auc_c, used = [], [], 0
    for u in users:
        fa = DUMP / set_name / f"{u}_{arm}_{label}.npz"
        fc = DUMP / set_name / f"{u}_{ctl}_{label}.npz"
        if not (fa.exists() and fc.exists()):
            continue
        da, dc = np.load(fa), np.load(fc)
        if not np.array_equal(da["instant_th"], dc["instant_th"]):
            continue
        rev = pd.read_parquet(DATA / "revlogs" / f"user_id={u}", columns=["card_id", "rating"])
        cid = rev["card_id"].to_numpy()
        pos = np.arange(len(cid))
        prev = pd.Series(pos).groupby(cid).shift(1).to_numpy()
        gap = np.where(np.isnan(prev), 0, pos - np.nan_to_num(prev)).astype(np.int64)
        th = da["instant_th"]
        y = (rev["rating"].to_numpy()[th - 1] > 1).astype(int)
        g = gap[th - 1]
        pa, pc = np.clip(da["instant_p"], 1e-5, 1 - 1e-5), np.clip(dc["instant_p"], 1e-5, 1 - 1e-5)
        for name, lo, hi in GAP_BINS:
            m = (g >= lo) & (g < hi)
            sums[name][0].append(float(log_loss(y[m], pa[m], labels=[0, 1], normalize=False)) if m.any() else 0.0)
            sums[name][1].append(float(log_loss(y[m], pc[m], labels=[0, 1], normalize=False)) if m.any() else 0.0)
        if 0 < y.sum() < len(y):
            auc_a.append(roc_auc_score(y, pa))
            auc_c.append(roc_auc_score(y, pc))
        used += 1
    out = {"users": used, "gap": {k: (boot(*v) if sum(v[1]) > 0 else None) for k, v in sums.items()}}
    if auc_a:
        d = 100 * (np.asarray(auc_a) / np.asarray(auc_c) - 1)
        out["within_user_auc"] = {"arm": round(float(np.mean(auc_a)), 5), "control": round(float(np.mean(auc_c)), 5),
                                  "pct": round(float(d.mean()), 4)}
    return out


def passes(c):
    return c.get("pct") is not None and c["pct"] <= -0.05 and c["ci"][1] < 0


def training():
    out = {}
    for f in sorted(TRAIN.glob("*/result.json")):
        r = json.loads(f.read_text())
        out[f.parent.name] = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds",
                                                     "reviews_per_second", "peak_allocated_mib", "commit",
                                                     "writer_parameters", "trunk_parameters")}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(l)["minutes"] for l in f.read_text().splitlines() if l.strip())) if f.exists() else 0


def report(no_dumps=False):
    r732, rdec = rows_of(G / "sm189-rows-732.jsonl"), rows_of(G / "sm189-rows-decisive.jsonl")
    res = {"sets": {}, "training": training(), "gpu_minutes": gpu_minutes()}
    B = {"732_ref": compare(r732, f"b-wb/{REF}", f"b-ctl/{REF}", MIN_USERS["732"]),
         "decisive_ref": compare(rdec, f"b-wb/{REF}", f"b-ctl/{REF}", MIN_USERS["decisive"]),
         "732_t24": compare(r732, f"b-wb/{T24}", f"b-ctl/{T24}", MIN_USERS["732"]),
         "format_cost_wb": compare(r732, f"b-wb/{T24}", f"b-wb/{REF}", MIN_USERS["732"]),
         "format_cost_ctl": compare(r732, f"b-ctl/{T24}", f"b-ctl/{REF}", MIN_USERS["732"])}
    A = {"732_ref": compare(r732, f"a-wb/{REF}", f"a-ctl/{REF}", MIN_USERS["732"]),
         "732_t24": compare(r732, f"a-wb/{T24}", f"a-ctl/{T24}", MIN_USERS["732"])}
    k4 = rows_of(G / "sm189-rows-732-k4.jsonl").get(f"b-wb/{REF}", {})
    if k4:
        k3 = r732.get(f"b-wb/{REF}", {})
        common = [u for u in k4 if u in k3 and finite(k4[u]) and finite(k3[u])]
        res["picard_k4_vs_k3"] = {"users": len(common),
                                  "max_abs_logloss": max((abs(ll_n(k4[u])[0] - ll_n(k3[u])[0]) for u in common),
                                                         default=None)}
    if not no_dumps:
        for name, (s, arm, ctl) in {"b_732": ("732", "b-wb", "b-ctl"), "b_decisive": ("decisive", "b-wb", "b-ctl"),
                                    "a_732": ("732", "a-wb", "a-ctl")}.items():
            rows = r732 if s == "732" else rdec
            src = (B["732_ref"] if name == "b_732" else B["decisive_ref"] if name == "b_decisive" else A["732_ref"])
            if src.get("users"):
                res.setdefault("report_only", {})[name] = gaps_and_auc(s, arm, ctl, REF + "@e2s-query", src["users"])
    for d in (B, A):
        for c in d.values():
            c.pop("users", None)
    res["sets"] = {"b": B, "a": A}
    pend = B["732_ref"]["pending"] or B["decisive_ref"]["pending"] or B["732_t24"]["pending"]
    p732, pdec, pt24 = passes(B["732_ref"]), passes(B["decisive_ref"]), passes(B["732_t24"])
    if pend:
        verdict = "PENDING"
    elif p732 and pdec and pt24:
        verdict = "GO"
    elif p732 or pdec:
        verdict = "PARTIAL" + ("" if pt24 else " (not kept at T24)")
    else:
        verdict = "NO GO"
    res["verdict_b"] = verdict
    res["reproduction_a"] = (None if A["732_ref"].get("pct") is None else
                             ("reproduced" if passes(A["732_ref"]) else "not reproduced"))
    (OUT / "sm189-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM189 verdict (decision arm, {NAMES['b']}): {verdict}**",
             f"**Reproduction on the release ({NAMES['a']}): {res['reproduction_a']}**", "",
             "| arm | set / format | users | control LogLoss | arm LogLoss | instant change | 95% CI | 128+ answers |",
             "|---|---|---|---|---|---|---|---|"]
    for key, d in (("b", B), ("a", A)):
        for name, c in d.items():
            if c.get("pct") is None:
                continue
            l128 = c.get("answers_128_plus")
            lines.append(f"| {key} | {name} | {c['rule_users']} | {c['control_logloss']} | {c['arm_logloss']} | "
                         f"{c['pct']:+.3f}% | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | "
                         f"{'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    lines += ["", f"GPU minutes: {res['gpu_minutes']}", "", "```", json.dumps(res.get("report_only", {}), indent=1),
              json.dumps(res["training"], indent=1), json.dumps(res.get("picard_k4_vs_k3"), indent=1), "```"]
    (OUT / "sm189-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[0])
    return 2 if pend else 0


if __name__ == "__main__":
    if sys.argv[1:2] != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report("--no-dumps" in sys.argv))

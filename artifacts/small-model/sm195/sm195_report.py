"""SM195 read-out (design.md "Rules"): python sm195_report.py report [--no-dumps]  ->  sm195-result.json / .md
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings).

SM189's statistic (sm189_report.py on branch sm189) per head: % = 100 x (sum over users of LogLoss x reviews of the
arm / the same of its matched control - 1), benchmark rows, paired user bootstrap (2,000 draws, default_rng(0), 95% CI).
Heads: instant ("instant") and curve ("ahead" in the rows).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM195_REPORT_G", HERE / "gpu"))   # selftest: a scratch folder
OUT = HERE if "SM195_REPORT_G" not in os.environ else G
DUMP = Path("C:/Users/jonat/workspace/wt/sm195/work/sm195-dump")
TRAIN = Path("C:/Users/jonat/workspace/wt/sm195/work/sm195-train")
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011")
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
NAMES = {"th": "Small two-head with session inputs (SM185)", "io": "Small Instant-Only with session inputs (SM185)"}
MIN_USERS = {"732": 720, "decisive": 743}
HEADS = {"instant": "instant", "curve": "ahead"}
GAP_BINS = [("gap 1-15", 1, 16), ("gap 16-63", 16, 64), ("gap 64-511", 64, 512), ("gap 512-4095", 512, 4096),
            ("gap 4096+", 4096, 10**12)]
BAR = 0.05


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


def compare(rows, arm, ctl, need):
    A, C = rows.get(arm, {}), rows.get(ctl, {})
    users = sorted(u for u in set(A) & set(C) if finite(A[u]) and finite(C[u])
                   and ll_n(A[u], "instant")[1] == ll_n(C[u], "instant")[1])
    nonfinite = sorted(u for u in set(A) | set(C) if (u in A and not finite(A[u])) or (u in C and not finite(C[u])))
    out = {"arm": arm, "control": ctl, "rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < need or bool(nonfinite)}
    if not users:
        return out
    for head in HEADS:
        a = [ll_n(A[u], head)[0] * ll_n(A[u], head)[1] for u in users]
        c = [ll_n(C[u], head)[0] * ll_n(C[u], head)[1] for u in users]
        n = sum(ll_n(A[u], head)[1] for u in users)
        h = boot(a, c)
        h["arm_logloss"], h["control_logloss"] = round(sum(a) / n, 6), round(sum(c) / n, 6)
        try:   # cards with 128+ earlier answers (the "all" scope of the prior buckets: outside the benchmark set)
            ea, ec = [], []
            for u in users:
                pa, pc = A[u]["prior_buckets"], C[u]["prior_buckets"]
                ks = [k for k, e in enumerate(pa["edges"]) if e >= 128]
                ea.append(sum(pa["all"][HEADS[head]]["ll"][k] for k in ks))
                ec.append(sum(pc["all"][HEADS[head]]["ll"][k] for k in ks))
            h["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
        except (KeyError, TypeError):
            h["answers_128_plus"] = None
        out[head] = h
    out["users"] = users
    return out


def gaps_and_auc(set_name, arm, ctl, label, users):
    """Report only, per head: LogLoss by gap (answers of the user since the card's previous answer, Logic's bins) and
    within-user AUC, from the --dump-scope all dumps and the revlog card ids / ratings."""
    import pandas as pd
    from sklearn.metrics import log_loss, roc_auc_score
    res = {}
    for head, key in HEADS.items():
        sums = {b[0]: [[], []] for b in GAP_BINS}
        auc_a, auc_c, used = [], [], 0
        for u in users:
            fa = DUMP / set_name / f"{u}_{arm}_{label}.npz"
            fc = DUMP / set_name / f"{u}_{ctl}_{label}.npz"
            if not (fa.exists() and fc.exists()):
                continue
            da, dc = np.load(fa), np.load(fc)
            if not np.array_equal(da[f"{key}_th"], dc[f"{key}_th"]) or not len(da[f"{key}_th"]):
                continue
            rev = pd.read_parquet(DATA / "revlogs" / f"user_id={u}", columns=["card_id", "rating"])
            cid = rev["card_id"].to_numpy()
            pos = np.arange(len(cid))
            prev = pd.Series(pos).groupby(cid).shift(1).to_numpy()
            gap = np.where(np.isnan(prev), 0, pos - np.nan_to_num(prev)).astype(np.int64)
            th = da[f"{key}_th"]
            y = (rev["rating"].to_numpy()[th - 1] > 1).astype(int)
            g = gap[th - 1]
            pa, pc = np.clip(da[f"{key}_p"], 1e-5, 1 - 1e-5), np.clip(dc[f"{key}_p"], 1e-5, 1 - 1e-5)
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
            out["within_user_auc"] = {"arm": round(float(np.mean(auc_a)), 5),
                                      "control": round(float(np.mean(auc_c)), 5), "pct": round(float(d.mean()), 4)}
        res[head] = out
    return res


def passes(h):
    """The instant bar (a costed change): at most -0.05% with the CI upper bound below 0."""
    return h is not None and h.get("pct") is not None and h["pct"] <= -BAR and h["ci"][1] < 0


def curve_label(h):
    if h is None or h.get("pct") is None:
        return None
    if h["pct"] <= -BAR and h["ci"][1] < 0:
        return "curve helps"
    if h["ci"][1] <= BAR:
        return "curve not worse"
    return "curve worse"


def training():
    out = {}
    for f in sorted(TRAIN.glob("*/result.json")):
        r = json.loads(f.read_text())
        out[f.parent.name] = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds",
                                                     "reviews_per_second", "peak_allocated_mib", "commit", "loss",
                                                     "source", "writer_parameters", "trunk_parameters")}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(l)["minutes"] for l in f.read_text().splitlines() if l.strip())) if f.exists() else 0


def arm_sets(r732, rdec, arm):
    return {"732_ref": compare(r732, f"{arm}-wb/{REF}", f"{arm}-ctl/{REF}", MIN_USERS["732"]),
            "decisive_ref": compare(rdec, f"{arm}-wb/{REF}", f"{arm}-ctl/{REF}", MIN_USERS["decisive"]),
            "732_f6": compare(r732, f"{arm}-wb/{F6}", f"{arm}-ctl/{F6}", MIN_USERS["732"]),
            "format_cost_wb": compare(r732, f"{arm}-wb/{F6}", f"{arm}-wb/{REF}", MIN_USERS["732"]),
            "format_cost_ctl": compare(r732, f"{arm}-ctl/{F6}", f"{arm}-ctl/{REF}", MIN_USERS["732"])}


def verdict(S, two_head):
    """Instant: GO = passes on the 732 set and the decisive users at REF and is kept at F6 (the same on the 732 set at
    F6); PARTIAL = passes on one REF set, or on both but not kept at F6; NO GO otherwise. Two-head only: the curve label
    on both REF sets; a GO needs "curve not worse" or better on both (else PARTIAL (curve worse))."""
    if not any(S[k]["rule_users"] for k in ("732_ref", "decisive_ref", "732_f6")):
        return None, None   # the arm was not run
    pend = S["732_ref"]["pending"] or S["decisive_ref"]["pending"] or S["732_f6"]["pending"]
    curve = None
    if two_head and not (S["732_ref"]["pending"] or S["decisive_ref"]["pending"]):
        labels = [curve_label(S[k].get("curve")) for k in ("732_ref", "decisive_ref")]
        curve = ("curve helps" if all(l == "curve helps" for l in labels) else
                 "curve not worse" if all(l in ("curve helps", "curve not worse") for l in labels) else "curve worse")
    if pend:
        return "PENDING", curve
    p732, pdec, pf6 = (passes(S[k].get("instant")) for k in ("732_ref", "decisive_ref", "732_f6"))
    if p732 and pdec and pf6:
        v = "GO"
    elif p732 or pdec:
        v = "PARTIAL" + ("" if pf6 else " (not kept at F6)")
    else:
        v = "NO GO"
    if two_head and v == "GO" and curve == "curve worse":
        v = "PARTIAL (curve worse)"
    return v, curve


def report(no_dumps=False):
    r732, rdec = rows_of(G / "sm195-rows-732.jsonl"), rows_of(G / "sm195-rows-decisive.jsonl")
    res = {"sets": {}, "training": training(), "gpu_minutes": gpu_minutes()}
    TH, IO = arm_sets(r732, rdec, "th"), arm_sets(r732, rdec, "io")
    if not no_dumps:
        for name, (s, arm, src) in {"th_732": ("732", "th", TH["732_ref"]), "th_decisive": ("decisive", "th",
                                    TH["decisive_ref"]), "io_732": ("732", "io", IO["732_ref"])}.items():
            if src.get("users"):
                res.setdefault("report_only", {})[name] = gaps_and_auc(s, f"{arm}-wb", f"{arm}-ctl",
                                                                       REF + "@e2s-query", src["users"])
    for d in (TH, IO):
        for c in d.values():
            c.pop("users", None)
    res["sets"] = {"th": TH, "io": IO}
    res["verdict_th"], res["curve_th"] = verdict(TH, True)
    res["verdict_io"], _ = verdict(IO, False)
    res["curve_labels_th"] = {k: curve_label(TH[k].get("curve")) for k in ("732_ref", "decisive_ref", "732_f6")}
    (OUT / "sm195-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM195 verdict, {NAMES['th']} + write-back: {res['verdict_th']}; curve head: {res['curve_th']}**",
             f"**SM195 verdict, {NAMES['io']} + write-back: {res['verdict_io'] or 'not run'}**", "",
             "| arm | set / format | users | head | control LogLoss | arm LogLoss | change | 95% CI | 128+ answers |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, d in (("th", TH), ("io", IO)):
        for name, c in d.items():
            for head in HEADS:
                h = c.get(head)
                if not h or h.get("pct") is None or (key == "io" and head == "curve"):
                    continue
                l128 = h.get("answers_128_plus")
                lines.append(f"| {key} | {name} | {c['rule_users']} | {head} | {h['control_logloss']} | "
                             f"{h['arm_logloss']} | {h['pct']:+.3f}% | [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}] | "
                             f"{'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    lines += ["", f"Curve labels (two-head): {json.dumps(res['curve_labels_th'])}", "",
              f"GPU minutes: {res['gpu_minutes']}", "", "```", json.dumps(res.get("report_only", {}), indent=1),
              json.dumps(res["training"], indent=1), "```"]
    (OUT / "sm195-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[0])
    th_pend = res["verdict_th"] in (None, "PENDING")
    return 2 if th_pend else 0


def selftest():
    """SM185's two-head rows relabelled (arm = sm185-th-ses, control = the release sm118-th-release, REF on the 732
    set) must give SM185's numbers: instant -0.549% [-0.650, -0.453], curve -0.034% [-0.060, -0.014]."""
    src = Path("C:/Users/jonat/workspace/wt/sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl")
    rows = rows_of(src)
    c = compare(rows, "sm185-th-ses/" + REF, "sm118-th-release/" + REF, MIN_USERS["732"])
    got = {h: (c[h]["pct"], c[h]["ci"]) for h in HEADS}
    ok = (round(got["instant"][0], 3) == -0.549 and round(got["curve"][0], 3) == -0.034)
    print(json.dumps({"rule_users": c["rule_users"], **got, "ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        sys.exit(selftest())
    if sys.argv[1:2] != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report("--no-dumps" in sys.argv))

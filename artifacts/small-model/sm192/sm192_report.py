"""ID-leak audit (SM192): read-out with the rule pre-registered in design.md -> sm192-result.json / sm192-result.md.

  python sm192_report.py report      (exit 0 decided, 2 pending)

Rows: gpu/sm192-rows-732.jsonl (tags b-ctl-T, b-ctl-I, b-ctl-A), gpu/sm192-rows-train.jsonl (b-ctl-T, b-ctl-I, b-ctl-A,
b-ctl-N); the 732 set with the scorer's normal codes is SM189's b-ctl rows (read-only). SM192_G overrides the rows
folder (tests only).
"""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("SM192_G", HERE / "gpu"))
ROWS189 = Path(os.environ.get("SM192_ROWS189",
                              r"C:\Users\jonat\workspace\wt\sm189\artifacts\small-model\sm189\gpu\sm189-rows-732.jsonl"))
LABEL = "w8+s8hx8"
NEED = {"732": 715, "train": 740}
BAR = 0.05
NAMES = {"T": "the training codes (the ID codes and day baselines the base lineage fed for this user in all 27 epochs)",
         "I": "the ID codes redrawn (another user seed), training day baselines",
         "A": "the ID codes and day baselines both redrawn",
         "N": "the scorer's normal codes (what every published number uses)"}
MODEL = ("six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe "
         "(SM189 b-ctl)")


def rows_of(path, keep=None):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" not in r and "nonfinite" not in r:
            continue
        tag, rest = r["label"].split("/", 1)
        if rest.split("@")[0] != LABEL or (keep and tag not in keep):
            continue
        out.setdefault(keep[tag] if keep else tag, {})[r["user_id"]] = r
    return out


def load():
    s732 = rows_of(G / "sm192-rows-732.jsonl", {"b-ctl-T": "T", "b-ctl-I": "I", "b-ctl-A": "A"})
    s732.update(rows_of(ROWS189, {"b-ctl": "N"}))
    train = rows_of(G / "sm192-rows-train.jsonl", {"b-ctl-T": "T", "b-ctl-I": "I", "b-ctl-A": "A", "b-ctl-N": "N"})
    return {"732": s732, "train": train}


def ll_n(r):
    b = r.get("benchmark", {}).get("instant", {})
    return b.get("LogLoss"), b.get("size")


def finite(r):
    ll, n = ll_n(r)
    return ll is not None and math.isfinite(ll) and bool(n)


def paired(rows, arm, ctl):
    A, C = rows.get(arm, {}), rows.get(ctl, {})
    users = sorted(u for u in set(A) & set(C) if finite(A[u]) and finite(C[u]) and ll_n(A[u])[1] == ll_n(C[u])[1])
    nonfinite = sorted(u for u in set(A) | set(C) if (u in A and not finite(A[u])) or (u in C and not finite(C[u])))
    a = np.array([ll_n(A[u])[0] * ll_n(A[u])[1] for u in users], float)
    c = np.array([ll_n(C[u])[0] * ll_n(C[u])[1] for u in users], float)
    n = np.array([ll_n(A[u])[1] for u in users], float)
    return users, nonfinite, a, c, n


def pct(a, c):
    return 100 * (a.sum(-1) / c.sum(-1) - 1)


def ci(draws):
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


def change(rows, arm, ctl, need):
    """% = 100 (sum arm / sum control - 1), paired user bootstrap (2,000 draws, default_rng(0), 95% CI)."""
    users, nonfinite, a, c, n = paired(rows, arm, ctl)
    out = {"arm": arm, "control": ctl, "users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < need or bool(nonfinite)}
    if not users:
        return out, None
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(users), size=(2000, len(users)))
    draws = pct(a[idx], c[idx])
    out.update({"pct": round(float(pct(a, c)), 4), "ci": ci(draws), "arm_logloss": round(a.sum() / n.sum(), 6),
                "control_logloss": round(c.sum() / n.sum(), 6)})
    return out, (a, c)


def difference(train_ac, held_ac):
    """D = (change on training users) - (change on held-out users), independent user bootstraps of the two sets
    (one default_rng(0): 2,000 draws of the training users, then 2,000 of the held-out users)."""
    (ta, tc), (ha, hc) = train_ac, held_ac
    rng = np.random.default_rng(0)
    ti = rng.integers(0, len(ta), size=(2000, len(ta)))
    hi = rng.integers(0, len(ha), size=(2000, len(ha)))
    draws = pct(ta[ti], tc[ti]) - pct(ha[hi], hc[hi])
    return {"pct": round(float(pct(ta, tc) - pct(ha, hc)), 4), "ci": ci(draws)}


def gap(sets, tag):
    """Generalisation gap (report only): mean instant LogLoss of the training users vs the held-out users, same codes
    condition, in % of the held-out LogLoss; independent bootstraps (different users: composition differs)."""
    vals = {}
    for s in ("train", "732"):
        rows = sets[s].get(tag, {})
        users = sorted(u for u in rows if finite(rows[u]))
        vals[s] = (np.array([ll_n(rows[u])[0] * ll_n(rows[u])[1] for u in users]),
                   np.array([ll_n(rows[u])[1] for u in users], float))
    if not len(vals["train"][0]) or not len(vals["732"][0]):
        return None
    rng = np.random.default_rng(0)
    ti = rng.integers(0, len(vals["train"][0]), size=(2000, len(vals["train"][0])))
    hi = rng.integers(0, len(vals["732"][0]), size=(2000, len(vals["732"][0])))
    lt = vals["train"][0][ti].sum(1) / vals["train"][1][ti].sum(1)
    lh = vals["732"][0][hi].sum(1) / vals["732"][1][hi].sum(1)
    point_t = vals["train"][0].sum() / vals["train"][1].sum()
    point_h = vals["732"][0].sum() / vals["732"][1].sum()
    return {"train_logloss": round(float(point_t), 6), "heldout_logloss": round(float(point_h), 6),
            "pct": round(float(100 * (point_t / point_h - 1)), 4), "ci": ci(100 * (lt / lh - 1)),
            "users": [len(vals["train"][0]), len(vals["732"][0])]}


def buckets(sets, arm, ctl):
    """Report only: the I-vs-T change by the card's number of prior answers (benchmark reviews), per set, and D."""
    out = {}
    for s in ("train", "732"):
        users, _, _, _, _ = paired(sets[s], arm, ctl)
        A, C = sets[s][arm], sets[s][ctl]
        edges = None
        la, lc, nn = [], [], []
        for u in users:
            pa, pc = A[u].get("prior_buckets"), C[u].get("prior_buckets")
            if not pa or not pc:
                continue
            edges = pa["edges"]
            la.append(pa["benchmark"]["instant"]["ll"])
            lc.append(pc["benchmark"]["instant"]["ll"])
            nn.append(pa["benchmark"]["instant"]["n"])
        if edges is None:
            return None
        out[s] = (edges, np.array(la), np.array(lc), np.array(nn))
    edges = out["train"][0]
    table = []
    rng = np.random.default_rng(0)
    for k, lo in enumerate(edges):
        hi = edges[k + 1] - 1 if k + 1 < len(edges) else None
        row = {"prior_answers": f"{lo}-{hi}" if hi is not None else f"{lo}+"}
        draws = {}
        for s in ("train", "732"):
            _, la, lc, nn = out[s]
            a, c = la[:, k], lc[:, k]
            row[f"{s}_answers"] = int(nn[:, k].sum())
            if c.sum() <= 0:
                continue
            row[f"{s}_pct"] = round(float(100 * (a.sum() / c.sum() - 1)), 4)
            idx = rng.integers(0, len(a), size=(2000, len(a)))
            draws[s] = 100 * (a[idx].sum(1) / np.maximum(c[idx].sum(1), 1e-12) - 1)
            row[f"{s}_ci"] = ci(draws[s])
        if len(draws) == 2:
            row["D_pct"] = round(row["train_pct"] - row["732_pct"], 4)
            row["D_ci"] = ci(draws["train"] - draws["732"])
        table.append(row)
    return table


def verdict(d, pending):
    if pending:
        return "PENDING"
    if d["ci"][1] <= BAR:
        return "NO MEMORISATION" + (" (a measurable difference below 0.05%)" if d["ci"][0] > 0 else "")
    if d["ci"][0] > 0 and d["pct"] >= BAR:
        return "MEMORISATION"
    return "INCONCLUSIVE"


def fmt(x):
    return "-" if x is None else f"{x:+.3f}%"


def report():
    sets = load()
    res = {"model": MODEL, "conditions": NAMES, "rule": f"no memorisation if the 95% CI upper bound of D <= +{BAR}%",
           "comparisons": {}}
    ac = {}
    for s in ("732", "train"):
        for arm, ctl in (("I", "T"), ("A", "T"), ("N", "T")):
            out, pair = change(sets[s], arm, ctl, NEED[s])
            res["comparisons"][f"{s}:{arm}-vs-{ctl}"] = out
            ac[(s, arm, ctl)] = pair
    primary_pending = any(res["comparisons"][f"{s}:I-vs-T"]["pending"] for s in ("732", "train"))
    for arm in ("I", "A", "N"):
        if ac[("train", arm, "T")] is not None and ac[("732", arm, "T")] is not None:
            res[f"D_{arm}"] = difference(ac[("train", arm, "T")], ac[("732", arm, "T")])
    res["verdict"] = verdict(res["D_I"], primary_pending) if "D_I" in res else "PENDING"
    if "D_A" in res:
        a_pending = any(res["comparisons"][f"{s}:A-vs-T"]["pending"] for s in ("732", "train"))
        res["verdict_all_codes_report_only"] = verdict(res["D_A"], a_pending)
    res["generalisation_gap"] = {tag: gap(sets, tag) for tag in ("T", "N")}
    try:
        res["buckets_I_vs_T"] = buckets(sets, "I", "T")
    except (KeyError, IndexError, ValueError) as e:
        res["buckets_I_vs_T"] = f"unavailable: {e!r}"
    (HERE / "sm192-result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = [f"# ID-leak audit (SM192): result", "",
          f"**Verdict (pre-registered, ID codes redrawn): {res['verdict']}**", "",
          f"**Report only (ID codes and day baselines redrawn): {res.get('verdict_all_codes_report_only', '-')}**", "",
          f"Model: {MODEL}. Instant LogLoss change in % (review-weighted, paired user bootstrap 95% CI, 2,000 draws). "
          f"D = change on training users minus change on held-out users; rule: no memorisation if the CI upper bound "
          f"of D is at most +{BAR}%.", "",
          "| set | comparison | users | control LogLoss | arm LogLoss | change | 95% CI |", "|---|---|---|---|---|---|---|"]
    for key, c in res["comparisons"].items():
        s, comp = key.split(":")
        md.append(f"| {'training users (765)' if s == 'train' else 'held-out 732 set'} | {comp} | {c['users']} | "
                  f"{c.get('control_logloss', '-')} | {c.get('arm_logloss', '-')} | {fmt(c.get('pct'))} | {c.get('ci', '-')} |")
    md += ["", "| D (training minus held-out) | point | 95% CI |", "|---|---|---|"]
    for arm in ("I", "A", "N"):
        if f"D_{arm}" in res:
            md.append(f"| {arm} vs T | {fmt(res[f'D_{arm}']['pct'])} | {res[f'D_{arm}']['ci']} |")
    md += ["", "Generalisation gap (report only; different users): " + json.dumps(res["generalisation_gap"]), ""]
    if isinstance(res["buckets_I_vs_T"], list):
        md += ["| prior answers | training answers | training change | held-out answers | held-out change | D | D 95% CI |",
               "|---|---|---|---|---|---|---|"]
        for b in res["buckets_I_vs_T"]:
            md.append(f"| {b['prior_answers']} | {b['train_answers']} | {fmt(b.get('train_pct'))} | {b['732_answers']} | "
                      f"{fmt(b.get('732_pct'))} | {fmt(b.get('D_pct'))} | {b.get('D_ci', '-')} |")
    md += ["", "Conditions: " + "; ".join(f"{k} = {v}" for k, v in NAMES.items()) + "."]
    (HERE / "sm192-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"verdict {res['verdict']}; D_I {res.get('D_I')}; D_A {res.get('D_A')}")
    return 2 if res["verdict"] == "PENDING" else 0


if __name__ == "__main__":
    if sys.argv[1:] != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report())

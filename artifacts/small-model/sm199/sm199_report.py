"""SM199 read-out (design.md section 4, Option B: the matched from-scratch screen).

  python sm199_report.py report [--no-dumps]  ->  sm199-result.json / sm199-result.md
  python sm199_report.py selftest             the statistic on synthetic rows (no files)
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings, provenance problems).

Models (tags; all from scratch, Instant-Only, session inputs, 5,000 gate users, one pass, the first max-reviews
reviews per user, hard labels, Logic's scratch optimizer; suggested by Logic, Anki RWKV Discord):
  a25 / a26  five-layer Tiny (w64-c1-d1p1u1) + the shared-bottleneck writer on card:0, deck:0, note:0, seeds 2025 / 2026
  b25 / b26  six-layer Tiny (w64-c1-d2p1u1), no writer (the matched control), seeds 2025 / 2026
  c25        six-layer Tiny + the same writer, seed 2025 (report only)
Rule: % = 100 (sum over users of instant LogLoss x benchmark reviews of the arm / the same of the control - 1), paired
user bootstrap (2,000 draws, default_rng(0), 95% CI) on the rule users (a finite row for both, equal benchmark sizes).
A read-out passes if the change is at most -0.05% with the CI upper bound below 0.
  SCREEN PASS  a25 vs b25 passes on the 732 set at REF, the decisive users at REF and the 732 set at T24, AND a26 vs b26
               passes on both REF read-outs
  PARTIAL      every REF read-out of both seeds passes but a25 vs b25 at T24 does not (the main session decides)
  NO GO        otherwise;  PENDING (exit 2): < 720 rule users (732 set) or < 743 (decisive), a non-finite row, a
               missing scoring, or a training / row provenance problem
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
WT = Path("C:/Users/jonat/workspace/wt")
TRAIN = WT / "sm199/work/sm199-train"
DUMPS = WT / "sm199/work/sm199-dump"
RUN_TREE = WT / "sm199-run"
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011")
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
SIX, FIVE = "w64-c1-d2p1u1", "w64-c1-d1p1u1"
MIN_USERS = {"732": 720, "decisive": 743}
ARMS = {"a25": (FIVE, "shared24", 2025), "b25": (SIX, "none", 2025), "c25": (SIX, "shared24", 2025),
        "a26": (FIVE, "shared24", 2026), "b26": (SIX, "none", 2026)}
NAMES = {"a25": "five-layer Tiny + shared-bottleneck writer, seed 2025", "b25": "six-layer Tiny control, seed 2025",
         "c25": "six-layer Tiny + shared-bottleneck writer, seed 2025",
         "a26": "five-layer Tiny + shared-bottleneck writer, seed 2026", "b26": "six-layer Tiny control, seed 2026"}
# sm199_train.py arguments that must match between every arm (all but --arch, --writer, --seed, --out)
RECIPE_KEYS = ("streams", "source", "users", "max_reviews", "accum_users", "muon_lr", "adamw_lr", "warmup",
               "decay_start", "clip", "picard", "unroll", "workers", "memory_fraction", "smoke", "user_list",
               "log_every")
GAP_BINS = [("gap 1-15", 1, 16), ("gap 16-63", 16, 64), ("gap 64-511", 64, 512), ("gap 512-4095", 512, 4096),
            ("gap 4096+", 4096, 10**12)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def verify():
    problems, facts = [], {}
    head = subprocess.run(["git", "-C", str(RUN_TREE), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    facts["run_tree_head"] = head
    cap = (G / "max-reviews").read_text().strip() if (G / "max-reviews").exists() else None
    facts["max_reviews"] = cap
    recipes = {}
    for tag, (arch, writer, seed) in ARMS.items():
        f = TRAIN / f"sm199-{tag}" / "result.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        a = r["args"]
        recipes[tag] = {k: a.get(k) for k in RECIPE_KEYS}
        ok = (r["status"] == "complete" and r["commit"] == head and not r["dirty"] and a["arch"] == arch
              and a["writer"] == writer and a["seed"] == seed and r["sm179_inputs"] == "session"
              and str(a["max_reviews"]) == cap and sha256(f.parent / "master.pth") == r["master_sha256"]
              and (writer == "none" or sha256(f.parent / "writers.pth") == r["writers_sha256"]))
        facts.setdefault("trainings", {})[tag] = {"ok": ok, "status": r["status"]}
        if not ok:
            problems.append(f"training {tag} does not match its arm / commit / cap / checkpoint")
    if len({json.dumps(v, sort_keys=True) for v in recipes.values()}) > 1:
        problems.append(f"recipes differ between arms: {recipes}")
    facts["recipe"] = next(iter(recipes.values()), None)
    for set_name in ("732", "decisive"):
        for lab, got in rows_of(G / f"sm199-rows-{set_name}.jsonl").items():
            tag = lab.split("/")[0]
            arch = ARMS.get(tag, (None,))[0]
            bad = [u for u, r in got.items() if r.get("provenance_commit") != head or r.get("provenance_dirty")
                   or r.get("arch") != arch or r.get("inputs") != "e2s-query" or r.get("deleted_cards") != "neighbour"
                   or r.get("checkpoint") != str(TRAIN / f"sm199-{tag}" / "master.pth").replace("\\", "/")]
            facts[f"rows_{set_name}_{lab}"] = len(got)
            if bad:
                problems.append(f"rows {set_name} {lab}: {len(bad)} users with other provenance")
    return {"ok": not problems, "problems": problems, "facts": facts}


# ------------------------------------------------------------------ statistics (SM189 / SM190's)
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
    out["users_better"] = int(sum(x < y for x, y in zip(a, c)))
    try:
        ea, ec = [], []
        for u in users:
            pa, pc = A[u]["prior_buckets"], C[u]["prior_buckets"]
            ks = [k for k, e in enumerate(pa["edges"]) if e >= 128]
            ea.append(sum(pa["all"]["instant"]["ll"][k] for k in ks))
            ec.append(sum(pc["all"]["instant"]["ll"][k] for k in ks))
        out["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
    except (KeyError, TypeError):
        out["answers_128_plus"] = None
    out["users"] = users
    return out


def gaps_and_auc(set_name, arm, ctl, users):
    """Report only: instant LogLoss by gap bin (reviews since the card's previous review) and within-user AUC, from the
    --dump-scope all dumps of the REF scorings."""
    import pandas as pd
    from sklearn.metrics import log_loss, roc_auc_score
    label = REF + "@e2s-query"
    sums = {b[0]: [[], []] for b in GAP_BINS}
    auc_a, auc_c, used = [], [], 0
    for u in users:
        fa, fc = DUMPS / set_name / f"{u}_{arm}_{label}.npz", DUMPS / set_name / f"{u}_{ctl}_{label}.npz"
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


def passes(c):   # the free-change bar: <= -0.05% with the CI upper bound below 0
    return c.get("pct") is not None and c["pct"] <= -0.05 and c["ci"][1] < 0


def training():
    out = {}
    for f in sorted(TRAIN.glob("sm199-*/result.json")):
        r = json.loads(f.read_text())
        out[f.parent.name] = {k: r.get(k) for k in ("status", "arch", "writer", "seed", "users", "steps", "reviews",
                                                     "training_seconds", "reviews_per_second", "peak_allocated_mib",
                                                     "trunk_parameters", "writer_parameters",
                                                     "writer_gate_means_last_window", "nonfinite_users", "commit")}
        out[f.parent.name]["training_minutes"] = round((r.get("training_seconds") or 0) / 60, 1)
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return round(sum(r["minutes"] for r in rows)), rows


def readouts(r732, rdec, arm, ctl, t24=True):
    out = {"732_ref": compare(r732, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["732"]),
           "decisive_ref": compare(rdec, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["decisive"])}
    if t24:
        out["732_t24"] = compare(r732, f"{arm}/{T24}", f"{ctl}/{T24}", MIN_USERS["732"])
    return out


def verdict_of(p25, p26, ver_ok):
    pend = any(c["pending"] for c in list(p25.values()) + list(p26.values()))
    if not ver_ok or pend:
        return "PENDING"
    ref_all = all(passes(p25[k]) for k in ("732_ref", "decisive_ref")) and all(passes(c) for c in p26.values())
    if ref_all and passes(p25["732_t24"]):
        return "SCREEN PASS"
    if ref_all:
        return "PARTIAL (both seeds pass at REF, seed 2025 not at T24)"
    return "NO GO"


def report(no_dumps=False):
    ver = verify()
    r732, rdec = rows_of(G / "sm199-rows-732.jsonl"), rows_of(G / "sm199-rows-decisive.jsonl")
    total, tickets = gpu_minutes()
    res = {"provenance": ver, "training": training(), "gpu_minutes": total, "gpu_minutes_per_ticket": tickets}
    comp = {"primary seed 2025: a25 vs b25": readouts(r732, rdec, "a25", "b25"),
            "primary seed 2026: a26 vs b26": readouts(r732, rdec, "a26", "b26", t24=False),
            "report only: c25 vs b25 (writer on six layers)": readouts(r732, rdec, "c25", "b25"),
            "report only: a25 vs c25 (removing deck:1 with the writer in)": readouts(r732, rdec, "a25", "c25"),
            "seed spread: b26 vs b25 (control)": readouts(r732, rdec, "b26", "b25", t24=False),
            "seed spread: a26 vs a25 (writer arm)": readouts(r732, rdec, "a26", "a25", t24=False)}
    P25, P26 = comp["primary seed 2025: a25 vs b25"], comp["primary seed 2026: a26 vs b26"]
    spread = {}
    for k in ("732_ref", "decisive_ref"):
        if P25[k].get("pct") is not None and P26[k].get("pct") is not None:
            spread[k] = {"seed_2025": P25[k]["pct"], "seed_2026": P26[k]["pct"],
                         "difference": round(P25[k]["pct"] - P26[k]["pct"], 4),
                         "mean": round((P25[k]["pct"] + P26[k]["pct"]) / 2, 4)}
    res["seed_pair_spread_of_the_effect"] = spread
    if not no_dumps:
        for name, (s, arm, ctl, src) in {
                "a25_vs_b25_732": ("732", "a25", "b25", P25["732_ref"]),
                "a25_vs_b25_decisive": ("decisive", "a25", "b25", P25["decisive_ref"]),
                "a26_vs_b26_732": ("732", "a26", "b26", P26["732_ref"]),
                "c25_vs_b25_732": ("732", "c25", "b25",
                                   comp["report only: c25 vs b25 (writer on six layers)"]["732_ref"])}.items():
            if src.get("users"):
                res.setdefault("report_only", {})[name] = gaps_and_auc(s, arm, ctl, src["users"])
    for d in comp.values():
        for c in d.values():
            c.pop("users", None)
    res["comparisons"] = comp
    verdict = verdict_of(P25, P26, ver["ok"])
    if not ver["ok"]:
        verdict += " (provenance: " + "; ".join(ver["problems"])[:300] + ")"
    res["verdict"] = verdict
    (HERE / "sm199-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM199 verdict (five-layer Tiny + shared-bottleneck writer vs the matched six-layer control, from "
             f"scratch, Option B screen): {verdict}**",
             "**Seed-pair spread of the effect (2025 - 2026): " + "; ".join(
                 f"{k} {v['seed_2025']:+.3f}% / {v['seed_2026']:+.3f}% (difference {v['difference']:+.3f}%)"
                 for k, v in spread.items()) + "**", "",
             "| comparison | set / format | users | control LogLoss | arm LogLoss | instant change | 95% CI | users better"
             " | 128+ answers |", "|---|---|---|---|---|---|---|---|---|"]
    for key, d in comp.items():
        for name, c in d.items():
            if c.get("pct") is None:
                lines.append(f"| {key} | {name} | {c['rule_users']} | | | not scored | | | |")
                continue
            l128 = c.get("answers_128_plus")
            lines.append(f"| {key} | {name} | {c['rule_users']} | {c['control_logloss']} | {c['arm_logloss']} | "
                         f"{c['pct']:+.3f}% | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['users_better']} | "
                         f"{'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    lines += ["", "Models: " + "; ".join(f"{k} = {v}" for k, v in NAMES.items()), "",
              f"GPU minutes (SM199): {total}", "", "```", json.dumps(res.get("report_only", {}), indent=1),
              json.dumps(res["training"], indent=1), json.dumps(ver, indent=1), "```"]
    (HERE / "sm199-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:2]))
    pend = verdict.startswith("PENDING")
    return 2 if pend else 0


def selftest():
    rng = np.random.default_rng(1)
    n = 800
    size = rng.integers(10, 500, n)
    base = rng.uniform(0.2, 0.4, n)

    def rows(tag, mult):
        return {f"{tag}/{REF}": {u: {"benchmark": {"instant": {"LogLoss": float(base[u] * mult[u]),
                                                              "size": int(size[u])}}} for u in range(n)}}
    better = rows("a", 1 - 0.002 + rng.normal(0, 0.0005, n))
    same = rows("a", 1 + rng.normal(0, 0.0005, n))
    ctl = rows("b", np.ones(n))
    c1 = compare({**better, **ctl}, f"a/{REF}", f"b/{REF}", 720)
    c2 = compare({**same, **ctl}, f"a/{REF}", f"b/{REF}", 720)
    ok = passes(c1) and not passes(c2) and -0.25 < c1["pct"] < -0.15 and not c1["pending"]
    p = {"732_ref": c1, "decisive_ref": c1, "732_t24": c2}
    q = {"732_ref": c1, "decisive_ref": c1}
    v1, v2 = verdict_of(p, q, True), verdict_of({**p, "732_t24": c1}, q, True)
    v3 = verdict_of(p, {"732_ref": c2, "decisive_ref": c1}, True)
    ok = ok and v1.startswith("PARTIAL") and v2 == "SCREEN PASS" and v3 == "NO GO"
    print(json.dumps({"better": {k: c1[k] for k in ("pct", "ci")}, "same": {k: c2[k] for k in ("pct", "ci")},
                      "verdicts": [v1, v2, v3], "ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        sys.exit(selftest())
    if sys.argv[1:2] != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report("--no-dumps" in sys.argv))

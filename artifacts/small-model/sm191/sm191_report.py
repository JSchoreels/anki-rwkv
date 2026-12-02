"""SM191 read-out (design.md "Rule").

  python sm191_report.py verify               SM189's b-ctl rows / training are what design.md says (launcher, before any
                                              GPU ticket; exit 1 if not)
  python sm191_report.py selftest             the statistics on SM189's rows: b-wb vs b-ctl must give SM189's -0.090% /
                                              -0.079% / -0.058% (exit 1 if not)
  python sm191_report.py report [--no-dumps]  ->  sm191-result.json / sm191-result.md
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings, identity broken).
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
S189 = WT / "sm189/artifacts/small-model/sm189"
G189 = S189 / "gpu"
TRAIN189 = WT / "sm189/work/sm189-train"
TRAIN191 = WT / "sm191/work/sm191-train"
DUMPS = {"sm189": WT / "sm189/work/sm189-dump", "sm191": WT / "sm191/work/sm191-dump"}
RUN189 = "37b5561bce242e1eecec0bb0b1b01263a087b2db"
RUN_TREE = WT / "sm189-run"
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011")
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
SIX = "w64-c1-d2p1u1"
MIN_USERS = {"732": 720, "decisive": 743}
USERS_DECISIVE_SHA = "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f"
BASE_SHA = "8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19"
RECIPE = {"phase_a_users": 500, "phase_b_users": 5000, "max_reviews": 81920, "accum_users": 2, "lr_new": 0.0015,
          "lr_head": 0.00025, "lr_trunk": 0.00014, "picard": 3, "unroll": 2, "seed": 2025, "workers": 6,
          "memory_fraction": 0.8, "smoke": 0, "users": "", "log_every": 100, "arm": "ctl"}
SEEDS = {"b-ctl": 2025, "b-ctl-s1": 100000, "b-ctl-s2": 200000}
SEED_KEY = {"b-ctl": "orig", "b-ctl-s1": "s1", "b-ctl-s2": "s2"}
PAIRS = [("b-ctl-s1", "b-ctl"), ("b-ctl-s2", "b-ctl"), ("b-ctl-s2", "b-ctl-s1")]
NAMES = {"b-ctl": "six-layer Tiny Instant-Only with session inputs (SM183), SM189 control retrained, seed 2025 (SM189)",
         "b-ctl-s1": "the same, seed 100000 (SM191)", "b-ctl-s2": "the same, seed 200000 (SM191)"}
GAP_BINS = [("gap 1-15", 1, 16), ("gap 16-63", 16, 64), ("gap 64-511", 64, 512), ("gap 512-4095", 512, 4096),
            ("gap 4096+", 4096, 10**12)]
KEEP_BAR, CAP_BAR = 0.010, 0.05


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


def all_rows(set_name):
    rows = {k: v for k, v in rows_of(G189 / f"sm189-rows-{set_name}.jsonl").items() if k.split("/")[0] in SEEDS}
    for k, v in rows_of(G / f"sm191-rows-{set_name}.jsonl").items():
        if k in rows:
            raise SystemExit(f"label {k} in both SM189 and SM191 rows")
        rows[k] = v
    return rows


def ckpt(tag):
    return (f"C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-{tag}/master.pth" if tag == "b-ctl" else
            f"C:/Users/jonat/workspace/wt/sm191/work/sm191-train/sm191-{tag}/master.pth")


# ------------------------------------------------------------------ identity (design.md "Reuse")
def verify(final=False):
    problems, facts = [], {}
    head = subprocess.run(["git", "-C", str(RUN_TREE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(RUN_TREE), "status", "--porcelain", "rwkv", "scripts", "expertium"],
                           capture_output=True, text=True).stdout.strip()
    facts["run_tree_head"], facts["run_tree_dirty"] = head, bool(dirty)
    if head != RUN189 or dirty:
        problems.append("run tree is not SM189's 37b5561b without edits")
    if sha256(HERE / "users-decisive.json") != USERS_DECISIVE_SHA or sha256(S189 / "users-decisive.json") != USERS_DECISIVE_SHA:
        problems.append("users-decisive.json differs from SM189's copy")
    l189 = (S189 / "launch-sm189-gpu.sh").read_text(encoding="utf-8")
    l191 = (HERE / "launch-sm191-gpu.sh").read_text(encoding="utf-8")
    for needle in ("USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json",
                   "EDGES=0,1,3,5,9,16,32,128,300,1000", "REF=w8+s8hx8", "T24=w8+lr2.16.4q8x8",
                   "--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES",
                   "HELDOUT_GPU_MEMORY_FRACTION=$cap", "--time-limit 9000", "expertium:w64-c1-d2p1u1:$pth",
                   "--workers 6 --memory-fraction 0.8 --log-every 100", "-u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START"):
        if needle not in l189 or needle not in l191:
            problems.append(f"setting differs between the SM189 and SM191 launchers: {needle}")
    cpu = json.loads((HERE / "check-cpu-sm191.json").read_text())
    predicted = {k: cpu["C1"]["seeds"][v] for k, v in SEED_KEY.items()}
    trainings = {}
    for tag, seed in SEEDS.items():
        f = Path(ckpt(tag)).parent / "result.json"
        if not f.exists():
            if tag == "b-ctl" or final:
                problems.append(f"missing {f}")
            continue
        r = json.loads(f.read_text())
        want = dict(RECIPE, seed=seed)
        entry = {"status": r["status"], "commit": r["commit"], "dirty": r["dirty"], "seed": r["args"].get("seed"),
                 "args_ok": all(r["args"].get(k) == v for k, v in want.items()),
                 "base_ok": r["base_sha256"] == BASE_SHA, "inputs": r["sm179_inputs"],
                 "master_sha256_ok": sha256(f.parent / "master.pth") == r["master_sha256"],
                 "reviews": r["reviews"], "users": r["users"],
                 "users_as_predicted": r["reviews"] == predicted[tag]["predicted_reviews"]
                 and r["users"] == predicted[tag]["predicted_users"], "master_sha256": r["master_sha256"]}
        trainings[tag] = entry
        if not (r["status"] == "complete" and r["commit"] == RUN189 and not r["dirty"] and entry["args_ok"]
                and entry["base_ok"] and r["sm179_inputs"] == "session" and entry["master_sha256_ok"]
                and entry["users_as_predicted"]):
            problems.append(f"training {tag} does not match the recipe / seed / commit / base / predicted users")
    if len({t["master_sha256"] for t in trainings.values()}) != len(trainings):
        problems.append("two trainings have the same checkpoint")
    facts["trainings"] = trainings
    for set_name, rows in (("732", rows_of(G189 / "sm189-rows-732.jsonl") | rows_of(G / "sm191-rows-732.jsonl")),
                           ("decisive", rows_of(G189 / "sm189-rows-decisive.jsonl")
                            | rows_of(G / "sm191-rows-decisive.jsonl"))):
        for tag in SEEDS:
            for fmt in ((REF, T24) if set_name == "732" else (REF,)):
                lab = f"{tag}/{fmt}"
                got = rows.get(lab, {})
                if tag != "b-ctl" and not final and not got:
                    continue
                bad = [u for u, r in got.items() if r.get("provenance_commit") != RUN189 or r.get("provenance_dirty")
                       or r.get("arch") != SIX or r.get("inputs") != "e2s-query" or r.get("deleted_cards") != "neighbour"
                       or r.get("checkpoint") != ckpt(tag)]
                facts[f"rows_{set_name}_{lab}"] = len(got)
                if len(got) < MIN_USERS[set_name] or bad:
                    problems.append(f"rows {set_name} {lab}: {len(got)} users, {len(bad)} with other provenance")
    return {"ok": not problems, "problems": problems, "facts": facts}


# ------------------------------------------------------------------ statistics (SM189's / SM190's, unchanged)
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


def dump_of(set_name, tag, label, u):
    return DUMPS["sm189" if tag == "b-ctl" else "sm191"] / set_name / f"{u}_{tag}_{label}.npz"


def gaps_and_auc(set_name, arm, ctl, label, users):
    """Report only (SM189's): instant LogLoss by gap bin and within-user AUC from the --dump-scope all dumps."""
    import pandas as pd
    from sklearn.metrics import log_loss, roc_auc_score
    sums = {b[0]: [[], []] for b in GAP_BINS}
    auc_a, auc_c, used = [], [], 0
    for u in users:
        fa, fc = dump_of(set_name, arm, label, u), dump_of(set_name, ctl, label, u)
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


def new_bar(n):
    """design.md "Rule": N <= 0.010% keeps 0.02%; else the smallest multiple of 0.01% at or above 2 N, capped at 0.05%."""
    if n <= KEEP_BAR:
        return 0.02
    return min(CAP_BAR, math.ceil(round(2 * n * 100, 6)) / 100)


def training():
    out = {}
    for tag in SEEDS:
        f = Path(ckpt(tag)).parent / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            out[tag] = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds",
                                               "reviews_per_second", "peak_allocated_mib", "commit")}
            out[tag]["seed"] = r["args"].get("seed")
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(l)["minutes"] for l in f.read_text().splitlines() if l.strip())) if f.exists() else 0


def triple(r732, rdec, arm, ctl):
    return {"732_ref": compare(r732, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["732"]),
            "decisive_ref": compare(rdec, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["decisive"]),
            "732_t24": compare(r732, f"{arm}/{T24}", f"{ctl}/{T24}", MIN_USERS["732"])}


def selftest():
    """The statistics reproduce SM189's published arm B numbers (b-wb vs b-ctl)."""
    r732, rdec = rows_of(G189 / "sm189-rows-732.jsonl"), rows_of(G189 / "sm189-rows-decisive.jsonl")
    t = triple(r732, rdec, "b-wb", "b-ctl")
    got = {k: t[k].get("pct") for k in t}
    want = {"732_ref": -0.090, "decisive_ref": -0.079, "732_t24": -0.058}
    ok = all(got[k] is not None and abs(got[k] - want[k]) < 0.0006 for k in want)
    print(json.dumps({"ok": ok, "got": got, "want": want}))
    return 0 if ok else 1


def report(no_dumps=False):
    ver = verify(final=True)
    r732, rdec = all_rows("732"), all_rows("decisive")
    res = {"identity": ver, "training": training(), "gpu_minutes": gpu_minutes(), "seeds": SEEDS}
    comp = {f"{a} vs {c}": triple(r732, rdec, a, c) for a, c in PAIRS}
    if not no_dumps:
        for a, c in PAIRS:
            for s, key in (("732", "732_ref"), ("decisive", "decisive_ref")):
                src = comp[f"{a} vs {c}"][key]
                if src.get("users"):
                    res.setdefault("report_only", {})[f"{a} vs {c} {s} REF"] = gaps_and_auc(
                        s, a, c, REF + "@e2s-query", src["users"])
    fmt = {tag: compare(r732, f"{tag}/{T24}", f"{tag}/{REF}", MIN_USERS["732"]) for tag in SEEDS}
    for d in list(comp.values()) + [fmt]:
        for c in d.values():
            c.pop("users", None)
    res["comparisons"] = comp
    res["format_cost_t24_vs_ref_732"] = fmt
    allc = [c for d in comp.values() for c in d.values()]
    pend = any(c["pending"] or c.get("pct") is None for c in allc)
    if not ver["ok"] or pend:
        res["verdict"] = "PENDING" + ("" if ver["ok"] else " (identity: " + "; ".join(ver["problems"])[:300] + ")")
        n = bar = ci_max = None
    else:
        n = max(abs(c["pct"]) for c in allc)
        ci_max = max(max(abs(c["ci"][0]), abs(c["ci"][1])) for c in allc)
        bar = new_bar(n)
        res["verdict"] = ("the 0.02% free-change bar stands" if n <= KEEP_BAR else
                          f"the free-change bar becomes {bar:.2f}%")
    res["seed_noise_N_pct"], res["free_change_bar_pct"], res["largest_abs_ci_bound_pct"] = n, bar, ci_max
    if not pend:
        res["mean_abs_difference_pct"] = round(float(np.mean([abs(c["pct"]) for c in allc])), 4)
        l128 = [c["answers_128_plus"]["pct"] for c in allc if c.get("answers_128_plus")]
        res["answers_128_plus_largest_abs_pct"] = max(map(abs, l128)) if l128 else None
    (HERE / "sm191-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM191 verdict (seed-noise check for the free-change bar): {res['verdict']}**",
             f"**Seed noise N (largest absolute instant difference over 9 comparisons): "
             f"{'pending' if n is None else format(n, '.4f') + '%'}; largest absolute CI bound: "
             f"{'pending' if ci_max is None else format(ci_max, '.4f') + '%'}**", "",
             "| comparison | set / format | users | control LogLoss | arm LogLoss | instant difference | 95% CI | 128+ answers |",
             "|---|---|---|---|---|---|---|---|"]
    for key, d in comp.items():
        for name, c in d.items():
            if c.get("pct") is None:
                lines.append(f"| {key} | {name} | {c['rule_users']} | | | pending | | |")
                continue
            l128 = c.get("answers_128_plus")
            lines.append(f"| {key} | {name} | {c['rule_users']} | {c['control_logloss']} | {c['arm_logloss']} | "
                         f"{c['pct']:+.4f}% | [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] | "
                         f"{'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    lines += ["", "| model | T24 vs REF, 732 set | 95% CI |", "|---|---|---|"]
    for tag, c in fmt.items():
        if c.get("pct") is not None:
            lines.append(f"| {tag} | {c['pct']:+.4f}% | [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] |")
    lines += ["", "Models: " + "; ".join(f"{k} = {v}" for k, v in NAMES.items()), "",
              f"GPU minutes (SM191): {res['gpu_minutes']}", "", "```",
              json.dumps(res.get("report_only", {}), indent=1), json.dumps(res["training"], indent=1),
              json.dumps(ver, indent=1), "```"]
    (HERE / "sm191-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:2]))
    return 2 if pend or not ver["ok"] else 0


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["verify"]:
        v = verify()
        print(json.dumps(v, indent=1))
        sys.exit(0 if v["ok"] else 1)
    if cmd == ["selftest"]:
        sys.exit(selftest())
    if cmd != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report("--no-dumps" in sys.argv))

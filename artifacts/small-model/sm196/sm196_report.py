"""SM196 read-out (design.md "Rule"): do donated reviews train as well as the 10k dataset's, review for review?

  python sm196_report.py verify               trees, plan, data and any trainings / rows so far are what design.md
                                              says (exit 1 if not)
  python sm196_report.py report               ->  sm196-result.json / sm196-result.md (aggregates only)
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings, identity broken).
Statistics: SM189's / SM194's (sum-of-LogLoss ratio per read-out, paired user bootstrap, 2,000 draws, default_rng(0)).
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm196_common as C  # noqa: E402

HERE = C.HERE
G = HERE / "gpu"
G189 = C.S189 / "gpu"
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
SIX = "w64-c1-d2p1u1"
MIN_USERS = {"732": 720, "decisive": 743}
USERS_DECISIVE_SHA = "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f"
TAGS = ["a-10k", "d-don"]
BAR = 0.05
NAMES = {"a-10k": "six-layer Tiny Instant-Only with session inputs (SM183), continued by the write-back screen's control "
                  "recipe (SM189) on 2,500 users of the 10k dataset (250 in phase A), seed 2025 (SM196 arm A)",
         "d-don": "the same recipe and steps on donated reviews: each of the 2,500 slots replaced by a size-matched "
                  "donor with the slot's review count (SM196 arm D)",
         "b-ctl": "the same recipe on all 5,000 gate users (SM189's control, reference only)"}
MIN_GROUP = 5   # breakdown groups with fewer donors are not shown (privacy)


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
    rows = rows_of(G / f"sm196-rows-{set_name}.jsonl")
    for k in rows:
        if k.split("/")[0] not in TAGS:
            raise SystemExit(f"unexpected label {k} in SM196 rows")
    rows.update({k: v for k, v in rows_of(G189 / f"sm189-rows-{set_name}.jsonl").items() if k.split("/")[0] == "b-ctl"})
    return rows


def ckpt(tag):
    if tag == "b-ctl":
        return str(C.BCTL / "master.pth").replace("\\", "/")
    return f"C:/Users/jonat/workspace/wt/sm196/work/sm196-train/sm196-{tag}/master.pth"


def git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True).stdout.strip()


def expected_reviews():
    s = json.loads((HERE / "sample.json").read_text())
    return s["reviews_arm_a"] + s["phase_a_reviews"] if "phase_a_reviews" in s else None


# ------------------------------------------------------------------ identity
def verify(final=False):
    problems, facts = [], {}
    head = git(C.R, "rev-parse", "HEAD")
    if head != C.RUN196 or git(C.R, "status", "--porcelain", "rwkv", "scripts", "expertium"):
        problems.append(f"SM196's run tree is not {C.RUN196[:8]} without edits")
    if C.sha256(HERE / "users-decisive.json") != USERS_DECISIVE_SHA:
        problems.append("users-decisive.json differs from SM189's copy")
    sample = json.loads((HERE / "sample.json").read_text())
    cpu = json.loads((HERE / "check-cpu-sm196.json").read_text())
    try:
        psha = C.plan_sha()
    except FileNotFoundError:
        psha = None
    facts["plan_sha256"] = psha
    if psha is None or psha != sample["plan_sha256"] or psha != cpu.get("plan_sha256"):
        problems.append("the donor plan differs from the one sampled and checked")
    if not cpu.get("all_ok"):
        problems.append("CPU proofs not ALL OK")
    total = cpu["C4"]["trainer_reviews_expected"]
    facts["trainer_reviews_expected"] = total
    l189 = (C.S189 / "launch-sm189-gpu.sh").read_text(encoding="utf-8")
    l196 = (HERE / "launch-sm196-gpu.sh").read_text(encoding="utf-8")
    for needle in ("USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json",
                   "EDGES=0,1,3,5,9,16,32,128,300,1000", "REF=w8+s8hx8", "T24=w8+lr2.16.4q8x8",
                   "--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES",
                   "HELDOUT_GPU_MEMORY_FRACTION=$cap", "--time-limit 9000", "expertium:w64-c1-d2p1u1:$pth",
                   "--workers 6 --memory-fraction 0.8 --log-every 100", "-u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START"):
        if needle not in l189 or needle not in l196:
            problems.append(f"setting differs between the SM189 and SM196 launchers: {needle}")
    trainings = {}
    for tag in TAGS:
        f = Path(ckpt(tag)).parent / "result.json"
        if not f.exists():
            if final:
                problems.append(f"missing {f}")
            continue
        r = json.loads(f.read_text())
        entry = {"status": r["status"], "commit": r["commit"], "dirty": r["dirty"],
                 "args_ok": all(r["args"].get(k) == v for k, v in C.RECIPE.items()),
                 "base_ok": r["base_sha256"] == C.BASE_SHA, "inputs": r["sm179_inputs"],
                 "plan_ok": (r.get("sm196_plan_sha256") == psha) if tag == "d-don" else "sm196_plan_sha256" not in r,
                 "master_sha256_ok": C.sha256(f.parent / "master.pth") == r["master_sha256"],
                 "reviews": r["reviews"], "users": r["users"], "steps": r["steps"], "master_sha256": r["master_sha256"]}
        trainings[tag] = entry
        if not (r["status"] == "complete" and r["commit"] == C.RUN196 and not r["dirty"] and entry["args_ok"]
                and entry["base_ok"] and r["sm179_inputs"] == "session" and entry["plan_ok"]
                and not r.get("sm193_inputs") and not r.get("sm194_inputs") and entry["master_sha256_ok"]
                and r["reviews"] == total and r["users"] == C.PHASE_A + C.N_SLOTS):
            problems.append(f"training {tag} does not match the recipe / commit / base / plan / review total")
    if len(trainings) == 2 and trainings["a-10k"]["steps"] != trainings["d-don"]["steps"]:
        problems.append("the two arms took different step counts")
    facts["trainings"] = trainings
    for set_name in ("732", "decisive"):
        rows = rows_of(G / f"sm196-rows-{set_name}.jsonl")
        for tag in TAGS:
            for fmt in ((REF, T24) if set_name == "732" else (REF,)):
                lab = f"{tag}/{fmt}"
                got = rows.get(lab, {})
                if not final and not got:
                    continue
                bad = [u for u, r in got.items() if r.get("provenance_commit") != C.RUN196 or r.get("provenance_dirty")
                       or r.get("arch") != SIX or r.get("inputs") != "e2s-query" or r.get("deleted_cards") != "neighbour"
                       or r.get("checkpoint") != ckpt(tag)]
                facts[f"rows_{set_name}_{lab}"] = len(got)
                if len(got) < MIN_USERS[set_name] or bad:
                    problems.append(f"rows {set_name} {lab}: {len(got)} users, {len(bad)} with other provenance")
    return {"ok": not problems, "problems": problems, "facts": facts}


# ------------------------------------------------------------------ statistics (SM189's / SM194's, unchanged)
def ll_n(r, key="benchmark"):
    b = r[key]["instant"]
    return b["LogLoss"], b["size"]


def finite(r, key="benchmark"):
    ll, n = ll_n(r, key)
    return ll is not None and math.isfinite(ll) and n > 0


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(rows, arm, ctl, need, key="benchmark"):
    A, Cc = rows.get(arm, {}), rows.get(ctl, {})
    nonfinite = sorted(u for u in set(A) | set(Cc) if (u in A and not finite(A[u])) or (u in Cc and not finite(Cc[u])))
    ok_sub = lambda r: key in r and r[key].get("instant") and finite(r, key)   # noqa: E731
    users = sorted(u for u in set(A) & set(Cc) if finite(A[u]) and finite(Cc[u]) and ok_sub(A[u]) and ok_sub(Cc[u])
                   and ll_n(A[u], key)[1] == ll_n(Cc[u], key)[1])
    out = {"arm": arm, "control": ctl, "subset": key, "rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": (len(users) < need and key != "benchmark_deleted") or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(A[u], key)[0] * ll_n(A[u], key)[1] for u in users]
    c = [ll_n(Cc[u], key)[0] * ll_n(Cc[u], key)[1] for u in users]
    n = sum(ll_n(A[u], key)[1] for u in users)
    out.update(boot(a, c))
    out["arm_logloss"], out["control_logloss"] = round(sum(a) / n, 6), round(sum(c) / n, 6)
    if key == "benchmark":
        try:
            ea, ec = [], []
            for u in users:
                pa, pc = A[u]["prior_buckets"], Cc[u]["prior_buckets"]
                ks = [k for k, e in enumerate(pa["edges"]) if e >= 128]
                ea.append(sum(pa["all"]["instant"]["ll"][k] for k in ks))
                ec.append(sum(pc["all"]["instant"]["ll"][k] for k in ks))
            out["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
        except (KeyError, TypeError):
            out["answers_128_plus"] = None
    return out


def classify(c):
    """Pre-registered: 'better' = at most -0.05% with the CI below 0; 'as well' = CI upper bound at most +0.05%;
    'worse' otherwise."""
    if c.get("pct") is None or c["pending"]:
        return "PENDING"
    if c["pct"] <= -BAR and c["ci"][1] < 0:
        return "donations train better"
    if c["ci"][1] <= BAR:
        return "donations train as well"
    return "donations train worse"


# ------------------------------------------------------------------ report-only breakdowns (training losses)
def breakdowns():
    """Each slot's instant cross-entropy before the step that uses it, phase B, slots not in phase A (first sight),
    arm D against arm A on the same slots; groups of donors by source, size and file kind (>= MIN_GROUP donors)."""
    la, ld = C.LOCAL / "users-sm196-a-10k.jsonl", C.LOCAL / "users-sm196-d-don.jsonl"
    if not (la.exists() and ld.exists()):
        return None
    p = C.plan()
    slot_of_donor = {v[0]: int(s) for s, v in p["slots"].items()}
    first_a = set(C.gate_users()[:C.PHASE_A])
    ce_a = {r["user"]: r for r in map(json.loads, la.read_text().splitlines()) if r["phase"] == "B"}
    ce_d = {slot_of_donor[r["user"]]: r for r in map(json.loads, ld.read_text().splitlines()) if r["phase"] == "B"}
    built = {r["user"]: r for r in json.loads((C.LOCAL / "build-results.json").read_text(encoding="utf-8"))}
    slots = [s for s in ce_a if s in ce_d and s not in first_a]

    def agg(sel):
        if len(sel) < MIN_GROUP:
            return None
        wa = sum(ce_a[s]["ce"] * ce_a[s]["query_rows"] for s in sel) / sum(ce_a[s]["query_rows"] for s in sel)
        wd = sum(ce_d[s]["ce"] * ce_d[s]["query_rows"] for s in sel) / sum(ce_d[s]["query_rows"] for s in sel)
        return {"slots": len(sel), "ce_arm_a": round(wa, 5), "ce_arm_d": round(wd, 5),
                "d_vs_a_pct": round(100 * (wd / wa - 1), 3),
                "median_paired_pct": round(float(np.median([100 * (ce_d[s]["ce"] / ce_a[s]["ce"] - 1)
                                                            for s in sel])), 3)}
    donor_of = {int(s): v[0] for s, v in p["slots"].items()}
    out = {"all": agg(slots), "by_source": {}, "by_donor_size": {}, "by_kind": {}, "by_slot_reviews": {}}
    for s in slots:
        b = built[donor_of[s]]
        out["by_source"].setdefault(b["source"], []).append(s)
        rows = b["rows"]
        size = ("< 10k" if rows < 10_000 else "10k-50k" if rows < 50_000 else "50k-200k" if rows < 200_000
                else "200k+")
        out["by_donor_size"].setdefault(size, []).append(s)
        out["by_kind"].setdefault("has a research export (.revlog)" if "revlog" in b["kinds"] else "collections only",
                                  []).append(s)
        cap = p["slots"][str(s)][1]
        out["by_slot_reviews"].setdefault("< 10k" if cap < 10_000 else "10k-40k" if cap < 40_000 else
                                          "40k-81,919" if cap < 81_920 else "81,920 (cap)", []).append(s)
    for k in ("by_source", "by_donor_size", "by_kind", "by_slot_reviews"):
        out[k] = {g: agg(v) for g, v in sorted(out[k].items())}
    return out


def training():
    out = {}
    for tag in TAGS:
        f = Path(ckpt(tag)).parent / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            out[tag] = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds",
                                               "reviews_per_second", "peak_allocated_mib", "commit")}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(x)["minutes"] for x in f.read_text().splitlines() if x.strip())) if f.exists() else 0


def report():
    ver = verify(final=True)
    r732, rdec = all_rows("732"), all_rows("decisive")
    comp = {"732_ref": compare(r732, f"d-don/{REF}", f"a-10k/{REF}", MIN_USERS["732"]),
            "decisive_ref": compare(rdec, f"d-don/{REF}", f"a-10k/{REF}", MIN_USERS["decisive"]),
            "732_t24": compare(r732, f"d-don/{T24}", f"a-10k/{T24}", MIN_USERS["732"])}
    subsets = {k: compare(r732, f"d-don/{REF}", f"a-10k/{REF}", 0, k) for k in ("benchmark_existing",
                                                                                "benchmark_deleted")}
    ctx = {f"{t} vs b-ctl {s}": compare(r, f"{t}/{REF}", f"b-ctl/{REF}", 0)
           for t in TAGS for s, r in (("732 REF", r732), ("decisive REF", rdec))}
    fmt = {t: compare(r732, f"{t}/{T24}", f"{t}/{REF}", 0) for t in TAGS}
    verdicts = {k: classify(c) for k, c in comp.items()}
    order = ["donations train better", "donations train as well", "donations train worse"]
    if not ver["ok"] or "PENDING" in verdicts.values():
        overall = "PENDING"
    else:
        overall = max(verdicts.values(), key=order.index)   # the weakest read-out decides
    res = {"identity": ver, "rule": "D vs A instant LogLoss change per read-out, paired user bootstrap 95% (2,000 "
                                    "draws, seed 0): better = at most -0.05% with the CI below 0; as well = CI upper "
                                    "bound at most +0.05%; worse otherwise. Overall = the weakest read-out.",
           "comparisons": comp, "verdicts": verdicts, "overall": overall,
           "report_only_subsets_732_ref": subsets, "report_only_vs_sm189_b_ctl": ctx,
           "format_cost_t24_vs_ref_732": fmt, "training": training(), "gpu_minutes": gpu_minutes(),
           "report_only_training_loss_breakdowns": breakdowns(),
           "data": {k: v for k, v in json.loads((HERE / "sample.json").read_text()).items() if k != "memory"},
           "leak_check": json.loads((HERE / "overlap.json").read_text())}
    (HERE / "sm196-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM196 overall: {overall}**"] + [f"**{k}: {v}**" for k, v in verdicts.items()]
    lines += ["", "| comparison | users | control LogLoss | arm LogLoss | instant difference | 95% CI | 128+ answers |",
              "|---|---|---|---|---|---|---|"]

    def row(name, c):
        if c.get("pct") is None:
            return f"| {name} | {c['rule_users']} | | | pending | | |"
        l128 = c.get("answers_128_plus")
        return (f"| {name} | {c['rule_users']} | {c['control_logloss']} | {c['arm_logloss']} | {c['pct']:+.4f}% | "
                f"[{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] | {'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    for k, c in comp.items():
        lines.append(row(f"D vs A {k}", c))
    for k, c in subsets.items():
        lines.append(row(f"D vs A 732 REF {k} (report only)", c))
    for k, c in ctx.items():
        lines.append(row(f"{k} (report only)", c))
    for k, c in fmt.items():
        lines.append(row(f"{k} T24 vs REF 732 (report only)", c))
    lines += ["", "Models: " + "; ".join(f"{k} = {v}" for k, v in NAMES.items()), "",
              f"GPU minutes (SM196): {res['gpu_minutes']}", "", "```",
              json.dumps(res["report_only_training_loss_breakdowns"], indent=1),
              json.dumps(res["training"], indent=1), json.dumps(ver, indent=1), "```"]
    (HERE / "sm196-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))
    return 2 if overall == "PENDING" else 0


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["verify"]:
        v = verify()
        print(json.dumps(v, indent=1))
        sys.exit(0 if v["ok"] else 1)
    if cmd != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report())

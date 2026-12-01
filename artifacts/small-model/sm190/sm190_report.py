"""SM190 read-out (design.md "Rules").

  python sm190_report.py verify               the reused six-layer rows of SM189 are what design.md says (launcher, before
                                              any GPU ticket; exit 1 if not)
  python sm190_report.py report [--no-dumps]  ->  sm190-result.json / sm190-result.md
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings), 1 = reuse identity broken.
"""
import hashlib
import json
import math
import os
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
TRAIN190 = WT / "sm190/work/sm190-train"
DUMPS = {"sm189": WT / "sm189/work/sm189-dump", "sm190": WT / "sm190/work/sm190-dump"}
RUN189 = "37b5561bce242e1eecec0bb0b1b01263a087b2db"
RUN_TREE = WT / "sm190-run"
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011")
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
SIX, FIVE = "w64-c1-d2p1u1", "w64-c1-d1p1u1"
MIN_USERS = {"732": 720, "decisive": 743}
USERS_DECISIVE_SHA = "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f"
BASE_SHA = {"b": "8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19",
            "a": "23f037282379199bd113a5297737c920fcbefd702b7b76eecc0095b8a31186a2"}
# the recipe arguments that must match between every SM189 and SM190 training (all of sm189_train.py's arguments but
# the output folder, the arm, the base path and SM190's --arch / --drop)
RECIPE_KEYS = ("phase_a_users", "phase_b_users", "max_reviews", "accum_users", "lr_new", "lr_head", "lr_trunk",
               "picard", "unroll", "seed", "workers", "memory_fraction", "smoke", "users", "log_every")
RECIPE = {"phase_a_users": 500, "phase_b_users": 5000, "max_reviews": 81920, "accum_users": 2, "lr_new": 0.0015,
          "lr_head": 0.00025, "lr_trunk": 0.00014, "picard": 3, "unroll": 2, "seed": 2025, "workers": 6,
          "memory_fraction": 0.8, "smoke": 0, "users": "", "log_every": 100}
NAMES = {"b-ctl": "six-layer, no writers (SM189 control, session base)", "b-wb": "six-layer + writers (SM189, session base)",
         "b5-wb": "five-layer + writers (SM190, session base)", "b5-ctl": "five-layer, no writers (SM190, session base)",
         "a-ctl": "six-layer, no writers (SM189 control, release base)", "a-wb": "six-layer + writers (SM189, release base)",
         "a5-wb": "five-layer + writers (SM190, release base)", "a5-ctl": "five-layer, no writers (SM190, release base)"}
GAP_BINS = [("gap 1-15", 1, 16), ("gap 16-63", 16, 64), ("gap 64-511", 64, 512), ("gap 512-4095", 512, 4096),
            ("gap 4096+", 4096, 10**12)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recipe_hash(args):
    return hashlib.sha256(json.dumps({k: args.get(k) for k in RECIPE_KEYS}, sort_keys=True).encode()).hexdigest()[:16]


def rows_of(path, keep_all=False):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" in r or keep_all:
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
    return out


def all_rows(set_name):
    rows = rows_of(G189 / f"sm189-rows-{set_name}.jsonl")
    for k, v in rows_of(G / f"sm190-rows-{set_name}.jsonl").items():
        if k in rows:
            raise SystemExit(f"label {k} in both SM189 and SM190 rows")
        rows[k] = v
    return rows


# ------------------------------------------------------------------ reuse identity (design.md "Reuse")
def verify(final=False):
    """SM189's six-layer rows may stand in for retrained comparison models only if scorer code, inputs, users, recipe
    and checkpoints match. final=True also checks SM190's own rows and trainings."""
    problems, facts = [], {}
    changed = subprocess.run(["git", "-C", str(RUN_TREE), "diff", "--name-only", RUN189, "HEAD"], capture_output=True,
                             text=True).stdout.split()
    head = subprocess.run(["git", "-C", str(RUN_TREE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    facts["run_tree_head"], facts["changed_since_sm189_run"] = head, changed
    if changed != ["scripts/sm189_train.py"]:
        problems.append(f"run tree differs from SM189's 37b5561b beyond the trainer: {changed}")
    if sha256(HERE / "users-decisive.json") != USERS_DECISIVE_SHA or sha256(S189 / "users-decisive.json") != USERS_DECISIVE_SHA:
        problems.append("users-decisive.json differs from SM189's copy")
    launcher189 = (S189 / "launch-sm189-gpu.sh").read_text(encoding="utf-8")
    launcher190 = (HERE / "launch-sm190-gpu.sh").read_text(encoding="utf-8")
    for needle in ("USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json",
                   "EDGES=0,1,3,5,9,16,32,128,300,1000", "REF=w8+s8hx8", "T24=w8+lr2.16.4q8x8",
                   "--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES",
                   "HELDOUT_GPU_MEMORY_FRACTION=$cap", "SM189_PICARD="):
        if needle not in launcher189 or needle not in launcher190:
            problems.append(f"scorer setting differs between the launchers: {needle}")
    trainings = {}
    for tag in ("b-ctl", "b-wb", "a-ctl", "a-wb"):
        f = TRAIN189 / f"sm189-{tag}" / "result.json"
        if not f.exists():
            problems.append(f"missing {f}")
            continue
        r = json.loads(f.read_text())
        args = r["args"]
        entry = {"status": r["status"], "commit": r["commit"], "dirty": r["dirty"], "recipe_hash": recipe_hash(args),
                 "base_sha256": r["base_sha256"], "sm179_inputs": r["sm179_inputs"],
                 "master_sha256_ok": sha256(f.parent / "master.pth") == r["master_sha256"]}
        if tag.endswith("wb"):
            entry["writers_present"] = (f.parent / "writers.pth").exists()
        trainings[tag] = entry
        if (r["status"] != "complete" or r["commit"] != RUN189 or r["dirty"] or not entry["master_sha256_ok"]
                or any(args.get(k) != RECIPE[k] for k in RECIPE_KEYS) or r["base_sha256"] != BASE_SHA[tag[0]]
                or r["sm179_inputs"] != ("session" if tag[0] == "b" else "") or entry.get("writers_present") is False):
            problems.append(f"SM189 training {tag} does not match the recipe / commit / base / checkpoint")
    facts["sm189_trainings"] = trainings
    facts["recipe_hash"] = recipe_hash(RECIPE)
    for set_name, labels in (("732", [f"{t}/{f}" for t in ("b-ctl", "b-wb", "a-ctl", "a-wb") for f in (REF, T24)]),
                             ("decisive", [f"b-ctl/{REF}", f"b-wb/{REF}"])):
        rows = rows_of(G189 / f"sm189-rows-{set_name}.jsonl")
        for lab in labels:
            got = rows.get(lab, {})
            tag = lab.split("/")[0]
            bad = [u for u, r in got.items() if r.get("provenance_commit") != RUN189 or r.get("provenance_dirty")
                   or r.get("arch") != SIX or r.get("inputs") != "e2s-query" or r.get("deleted_cards") != "neighbour"
                   or r.get("checkpoint") != f"C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-{tag}/master.pth"]
            facts[f"sm189_rows_{set_name}_{lab}"] = len(got)
            if len(got) < MIN_USERS[set_name] or bad:
                problems.append(f"SM189 rows {set_name} {lab}: {len(got)} users, {len(bad)} with other provenance")
    if final:
        for tag in ("b5-wb", "b5-ctl", "a5-wb", "a5-ctl"):
            f = TRAIN190 / f"sm190-{tag}" / "result.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            ok = (r["status"] == "complete" and r["commit"] == head and not r["dirty"] and r.get("arch") == FIVE
                  and recipe_hash(r["args"]) == recipe_hash(RECIPE) and r["base_sha256"] == BASE_SHA[tag[0]]
                  and r["sm179_inputs"] == ("session" if tag[0] == "b" else "")
                  and sha256(f.parent / "master.pth") == r["master_sha256"])
            facts.setdefault("sm190_trainings", {})[tag] = {"ok": ok, "recipe_hash": recipe_hash(r["args"])}
            if not ok:
                problems.append(f"SM190 training {tag} does not match the recipe / commit / base")
        for set_name in ("732", "decisive"):
            for lab, got in rows_of(G / f"sm190-rows-{set_name}.jsonl").items():
                bad = [u for u, r in got.items() if r.get("provenance_commit") != head or r.get("provenance_dirty")
                       or r.get("arch") != FIVE or r.get("inputs") != "e2s-query" or r.get("deleted_cards") != "neighbour"]
                if bad:
                    problems.append(f"SM190 rows {set_name} {lab}: {len(bad)} users with other provenance")
    return {"ok": not problems, "problems": problems, "facts": facts}


# ------------------------------------------------------------------ statistics (SM189's, unchanged)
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
    return DUMPS["sm190" if "5-" in tag else "sm189"] / set_name / f"{u}_{tag}_{label}.npz"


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


def noninferior(c):   # GO rule: CI upper bound <= +0.05% (the minimum effect size, design.md)
    return c.get("pct") is not None and c["ci"][1] <= 0.05


def improves(c):      # SM189's pass rule: <= -0.05% with the CI upper bound below 0
    return c.get("pct") is not None and c["pct"] <= -0.05 and c["ci"][1] < 0


def training():
    out = {}
    for root in (TRAIN189, TRAIN190):
        for f in sorted(root.glob("*/result.json")):
            r = json.loads(f.read_text())
            out[f.parent.name] = {k: r.get(k) for k in ("status", "arch", "users", "steps", "reviews", "training_seconds",
                                                         "reviews_per_second", "peak_allocated_mib", "commit",
                                                         "writer_parameters", "trunk_parameters")}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(l)["minutes"] for l in f.read_text().splitlines() if l.strip())) if f.exists() else 0


def triple(r732, rdec, arm, ctl):
    return {"732_ref": compare(r732, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["732"]),
            "decisive_ref": compare(rdec, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["decisive"]),
            "732_t24": compare(r732, f"{arm}/{T24}", f"{ctl}/{T24}", MIN_USERS["732"])}


def pair(r732, arm, ctl):
    return {"732_ref": compare(r732, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["732"]),
            "732_t24": compare(r732, f"{arm}/{T24}", f"{ctl}/{T24}", MIN_USERS["732"])}


def report(no_dumps=False):
    ver = verify(final=True)
    r732, rdec = all_rows("732"), all_rows("decisive")
    res = {"reuse": ver, "training": training(), "gpu_minutes": gpu_minutes()}
    comp = {"B_primary b5-wb vs b-ctl": triple(r732, rdec, "b5-wb", "b-ctl"),
            "B b5-wb vs b-wb": triple(r732, rdec, "b5-wb", "b-wb"),
            "B b5-ctl vs b-ctl": triple(r732, rdec, "b5-ctl", "b-ctl"),
            "B b5-wb vs b5-ctl": triple(r732, rdec, "b5-wb", "b5-ctl"),
            "A a5-wb vs a-ctl": pair(r732, "a5-wb", "a-ctl"),
            "A a5-wb vs a-wb": pair(r732, "a5-wb", "a-wb"),
            "A a5-ctl vs a-ctl": pair(r732, "a5-ctl", "a-ctl")}
    if not no_dumps:
        for name, (s, arm, ctl, src) in {
                "b5wb_vs_bctl_732": ("732", "b5-wb", "b-ctl", comp["B_primary b5-wb vs b-ctl"]["732_ref"]),
                "b5wb_vs_bctl_decisive": ("decisive", "b5-wb", "b-ctl", comp["B_primary b5-wb vs b-ctl"]["decisive_ref"]),
                "b5wb_vs_bwb_732": ("732", "b5-wb", "b-wb", comp["B b5-wb vs b-wb"]["732_ref"])}.items():
            if src.get("users"):
                res.setdefault("report_only", {})[name] = gaps_and_auc(s, arm, ctl, REF + "@e2s-query", src["users"])
    for d in comp.values():
        for c in d.values():
            c.pop("users", None)
    res["comparisons"] = comp
    P = comp["B_primary b5-wb vs b-ctl"]
    pend = any(c["pending"] for c in P.values())
    if not ver["ok"]:
        verdict = "PENDING (reuse identity broken: " + "; ".join(ver["problems"])[:300] + ")"
    elif pend:
        verdict = "PENDING"
    elif all(noninferior(c) for c in P.values()):
        verdict = "GO" + (" (gain kept)" if all(improves(c) for c in P.values()) else "")
    elif noninferior(P["732_ref"]) and noninferior(P["decisive_ref"]):
        verdict = "PARTIAL (not kept at T24)"
    else:
        verdict = "NO GO"
    res["verdict_b"] = verdict
    Bc = comp["B b5-ctl vs b-ctl"]
    res["five_layer_without_writers_enough"] = (None if any(c["pending"] for c in Bc.values())
                                                else all(noninferior(c) for c in Bc.values()))
    Ac = comp["A a5-wb vs a-ctl"]
    res["release_base_a"] = (None if any(c.get("pct") is None for c in Ac.values()) else
                             ("non-inferior" if all(noninferior(c) for c in Ac.values()) else "worse"))
    (HERE / "sm190-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM190 verdict (five-layer Tiny with write-back vs the six-layer control, session base): {verdict}**",
             f"**Five-layer without writers enough (same rule): {res['five_layer_without_writers_enough']}**",
             f"**Release base (a5-wb vs a-ctl, 732 set): {res['release_base_a']}**", "",
             "| comparison | set / format | users | control LogLoss | arm LogLoss | instant change | 95% CI | 128+ answers |",
             "|---|---|---|---|---|---|---|---|"]
    for key, d in comp.items():
        for name, c in d.items():
            if c.get("pct") is None:
                continue
            l128 = c.get("answers_128_plus")
            lines.append(f"| {key} | {name} | {c['rule_users']} | {c['control_logloss']} | {c['arm_logloss']} | "
                         f"{c['pct']:+.3f}% | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | "
                         f"{'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    lines += ["", "Models: " + "; ".join(f"{k} = {v}" for k, v in NAMES.items()), "",
              f"GPU minutes (SM190): {res['gpu_minutes']}", "", "```",
              json.dumps(res.get("report_only", {}), indent=1), json.dumps(res["training"], indent=1),
              json.dumps(ver, indent=1), "```"]
    (HERE / "sm190-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:3]))
    return 2 if pend or not ver["ok"] else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        v = verify()
        print(json.dumps(v, indent=1))
        sys.exit(0 if v["ok"] else 1)
    if sys.argv[1:2] != ["report"]:
        raise SystemExit(__doc__)
    sys.exit(report("--no-dumps" in sys.argv))

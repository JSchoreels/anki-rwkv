"""SM194 read-out (design.md "Rule"; the free inputs screen's (SM193) report with the existing-cards condition and the
DQ07 scoring check).

  python sm194_report.py verify               SM189's b-ctl rows / training are what design.md says, and any SM194 arm
                                              training / rows present so far are consistent (exit 1 if not)
  python sm194_report.py selftest             the statistics on SM189's rows: b-wb vs b-ctl must give SM189's -0.090% /
                                              -0.079% / -0.058% (exit 1 if not)
  python sm194_report.py report [--no-dumps]  ->  sm194-result.json / sm194-result.md
Exit 0 = decided, 2 = pending (missing users, non-finite rows, missing scorings, identity broken).
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm194_common as C  # noqa: E402

HERE = C.HERE
G = HERE / "gpu"
G189 = C.S189 / "gpu"
DUMPS = {"sm189": C.WT / "sm189/work/sm189-dump", "sm194": C.WORK / "sm194-dump"}
RUN194 = "1ad7cd22bb4185650845429888673bf7c436f9ad"
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011")
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
SIX = "w64-c1-d2p1u1"
MIN_USERS = {"732": 720, "decisive": 743}
USERS_DECISIVE_SHA = "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f"
BCTL_REVIEWS, BCTL_USERS = 222527100, 5500
TAGS = ["b-ctl", "b-create", "b-sib"]
ARMS = ["b-create", "b-sib"]
# pre-registered bar per arm (design.md "Which bar applies"): both free (0.02%)
BAR = {"b-create": 0.02, "b-sib": 0.02}
OBEZAG = {"b-create": "v2-xab + v2-xabdf (batch part)", "b-sib": "v2-xabd"}
NAMES = {"b-ctl": "six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control "
                  "recipe, seed 2025 (SM189)",
         "b-create": "the same with creation-time inputs: delay from card creation to first review, note batch gap and "
                     "flag (SM194, obezag's v2-xab and the batch part of v2-xabdf)",
         "b-sib": "the same with sibling inputs: siblings created so far, creation rank, one-creation-event flag "
                  "(SM194, obezag's v2-xabd)",
         "b-ctl-ids64": "SM189's b-ctl scored with int64 entity ids (DQ07, codes)",
         "b-ctl-notes64": "SM189's b-ctl scored with int64 ids and one note per deleted card (DQ07, notes)"}
DQ07_BAR = 0.02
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


def all_rows(set_name):
    rows = {k: v for k, v in rows_of(G189 / f"sm189-rows-{set_name}.jsonl").items() if k.split("/")[0] == "b-ctl"}
    for k, v in rows_of(G / f"sm194-rows-{set_name}.jsonl").items():
        if k.split("/")[0] not in ("b-create", "b-sib", "b-ctl-ids64", "b-ctl-notes64"):
            raise SystemExit(f"unexpected label {k} in SM194 rows")
        rows[k] = v
    return rows


def ckpt(tag):
    return (f"C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth" if tag.startswith("b-ctl")
            else f"C:/Users/jonat/workspace/wt/sm194/work/sm194-train/sm194-{tag}/master.pth")


def git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ identity
def verify(final=False):
    problems, facts = [], {}
    if git(C.R189, "rev-parse", "HEAD") != C.RUN189 or git(C.R189, "status", "--porcelain", "rwkv", "scripts",
                                                             "expertium"):
        problems.append("SM189's run tree is not 37b5561b without edits")
    head = git(C.R, "rev-parse", "HEAD")
    facts["sm194_run_head"] = head
    if head != RUN194 or git(C.R, "status", "--porcelain", "rwkv", "scripts", "expertium"):
        problems.append(f"SM194's run tree is not {RUN194[:8]} without edits")
    if C.sha256(HERE / "users-decisive.json") != USERS_DECISIVE_SHA or \
            C.sha256(C.S189 / "users-decisive.json") != USERS_DECISIVE_SHA:
        problems.append("users-decisive.json differs from SM189's copy")
    l189 = (C.S189 / "launch-sm189-gpu.sh").read_text(encoding="utf-8")
    l193 = (HERE / "launch-sm194-gpu.sh").read_text(encoding="utf-8")
    for needle in ("USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json",
                   "EDGES=0,1,3,5,9,16,32,128,300,1000", "REF=w8+s8hx8", "T24=w8+lr2.16.4q8x8",
                   "--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES",
                   "HELDOUT_GPU_MEMORY_FRACTION=$cap", "--time-limit 9000", "expertium:w64-c1-d2p1u1:$pth",
                   "--workers 6 --memory-fraction 0.8 --log-every 100", "-u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START"):
        if needle not in l189 or needle not in l193:
            problems.append(f"setting differs between the SM189 and SM194 launchers: {needle}")
    trainings = {}
    for tag in TAGS:
        f = Path(ckpt(tag)).parent / "result.json"
        if not f.exists():
            if tag == "b-ctl" or final:
                problems.append(f"missing {f}")
            continue
        r = json.loads(f.read_text())
        mode = "" if tag == "b-ctl" else C.ARMS[tag]
        commit = C.RUN189 if tag == "b-ctl" else RUN194
        entry = {"status": r["status"], "commit": r["commit"], "dirty": r["dirty"],
                 "args_ok": all(r["args"].get(k) == v for k, v in C.RECIPE.items()),
                 "base_ok": r["base_sha256"] == C.BASE_SHA, "inputs": r["sm179_inputs"],
                 "sm194_inputs": r.get("sm194_inputs", ""),
                 "master_sha256_ok": C.sha256(f.parent / "master.pth") == r["master_sha256"],
                 "reviews": r["reviews"], "users": r["users"], "master_sha256": r["master_sha256"]}
        trainings[tag] = entry
        if not (r["status"] == "complete" and r["commit"] == commit and not r["dirty"] and entry["args_ok"]
                and entry["base_ok"] and r["sm179_inputs"] == "session" and entry["sm194_inputs"] == mode
                and not r.get("sm193_inputs")
                and entry["master_sha256_ok"] and r["reviews"] == BCTL_REVIEWS and r["users"] == BCTL_USERS):
            problems.append(f"training {tag} does not match the recipe / commit / base / inputs / b-ctl's users")
    if len({t["master_sha256"] for t in trainings.values()}) != len(trainings):
        problems.append("two trainings have the same checkpoint")
    facts["trainings"] = trainings
    for set_name in ("732", "decisive"):
        rows = rows_of(G189 / f"sm189-rows-{set_name}.jsonl") | rows_of(G / f"sm194-rows-{set_name}.jsonl")
        for tag in TAGS + (list(C.DQ07) if set_name == "732" else []):
            commit = C.RUN189 if tag == "b-ctl" else RUN194
            for fmt in (((REF,) if tag in C.DQ07 else (REF, T24)) if set_name == "732" else (REF,)):
                lab = f"{tag}/{fmt}"
                got = rows.get(lab, {})
                if tag != "b-ctl" and not final and not got:
                    continue
                bad = [u for u, r in got.items() if r.get("provenance_commit") != commit or r.get("provenance_dirty")
                       or r.get("arch") != SIX or r.get("inputs") != "e2s-query" or r.get("deleted_cards") != "neighbour"
                       or r.get("checkpoint") != ckpt(tag)]
                facts[f"rows_{set_name}_{lab}"] = len(got)
                if len(got) < MIN_USERS[set_name] or bad:
                    problems.append(f"rows {set_name} {lab}: {len(got)} users, {len(bad)} with other provenance")
    return {"ok": not problems, "problems": problems, "facts": facts}


# ------------------------------------------------------------------ statistics (SM189's / SM191's, unchanged)
def ll_n(r, key="benchmark"):
    b = r[key]["instant"]
    return b["LogLoss"], b["size"]


def finite(r, key="benchmark"):
    ll, n = ll_n(r, key)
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


def compare(rows, arm, ctl, need, key="benchmark"):
    """key: benchmark (all reviews), benchmark_existing (cards in the cards table), benchmark_deleted. For the subsets
    a user counts when both rows have a subset of the same size (users without deleted cards drop out of 'deleted');
    the minimum-user rule applies to 'benchmark' and 'benchmark_existing'."""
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
    if key != "benchmark":   # the prior buckets cover all reviews only
        out["answers_128_plus"] = None
        out["users"] = users
        return out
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
    out["users"] = users
    return out


def dump_of(set_name, tag, label, u):
    return DUMPS["sm189" if tag == "b-ctl" else "sm194"] / set_name / f"{u}_{tag}_{label}.npz"


def gap_bins(set_name, arm, ctl, label, users):
    """Report only (SM189's): instant LogLoss by gap bin (reviews since the card's previous review) from the dumps."""
    import pandas as pd
    from sklearn.metrics import log_loss
    sums = {b[0]: [[], []] for b in GAP_BINS}
    used = 0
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
        used += 1
    return {"users": used, "gap": {k: (boot(*v) if sum(v[1]) > 0 else None) for k, v in sums.items()}}


def passes(c, bar):
    return c.get("pct") is not None and c["pct"] <= -bar and c["ci"][1] < 0


def training():
    out = {}
    for tag in TAGS:
        f = Path(ckpt(tag)).parent / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            out[tag] = {k: r.get(k) for k in ("status", "users", "steps", "reviews", "training_seconds",
                                               "reviews_per_second", "peak_allocated_mib", "commit", "sm194_inputs",
                                               "trunk_parameters")}
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    return round(sum(json.loads(l)["minutes"] for l in f.read_text().splitlines() if l.strip())) if f.exists() else 0


def triple(r732, rdec, arm, ctl):
    return {"732_ref": compare(r732, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["732"]),
            "decisive_ref": compare(rdec, f"{arm}/{REF}", f"{ctl}/{REF}", MIN_USERS["decisive"]),
            "732_t24": compare(r732, f"{arm}/{T24}", f"{ctl}/{T24}", MIN_USERS["732"])}


def selftest():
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
    res = {"identity": ver, "training": training(), "gpu_minutes": gpu_minutes(), "bars_pct": BAR}
    comp = {arm: triple(r732, rdec, arm, "b-ctl") for arm in ARMS}
    # pre-registered extra condition: the gain holds on the cards that exist in the cards table (732 set, REF)
    for arm in ARMS:
        comp[arm]["732_ref_existing"] = compare(r732, f"{arm}/{REF}", f"b-ctl/{REF}", MIN_USERS["732"],
                                                "benchmark_existing")
    deleted = {arm: compare(r732, f"{arm}/{REF}", f"b-ctl/{REF}", 0, "benchmark_deleted") for arm in ARMS}
    dq07 = {}
    for tag in C.DQ07:
        dq07[tag] = {k: compare(r732, f"{tag}/{REF}", f"b-ctl/{REF}", MIN_USERS["732"], k)
                     for k in ("benchmark", "benchmark_existing", "benchmark_deleted")}
    if not no_dumps:
        for arm in ARMS:
            for s, key in (("732", "732_ref"), ("decisive", "decisive_ref")):
                src = comp[arm][key]
                if src.get("users"):
                    res.setdefault("report_only_gap_bins", {})[f"{arm} vs b-ctl {s} REF"] = gap_bins(
                        s, arm, "b-ctl", REF + "@e2s-query", src["users"])
    fmt = {tag: compare(r732, f"{tag}/{T24}", f"{tag}/{REF}", MIN_USERS["732"]) for tag in TAGS}
    for d in list(comp.values()) + [fmt, deleted] + list(dq07.values()):
        for c in d.values():
            c.pop("users", None)
    res["comparisons"], res["format_cost_t24_vs_ref_732"] = comp, fmt
    res["report_only_deleted_cards_732_ref"] = deleted
    pend_any = not ver["ok"]
    verdicts = {}
    for arm, d in comp.items():
        pend = any(c["pending"] or c.get("pct") is None for c in d.values())
        pend_any = pend_any or pend
        info = {"bar_pct": BAR[arm], "obezag_id": OBEZAG[arm],
                "passes_0.02": None if pend else all(passes(c, 0.02) for c in d.values()),
                "passes_0.05": None if pend else all(passes(c, 0.05) for c in d.values())}
        if pend or not ver["ok"]:
            info["verdict"] = "PENDING"
        else:
            info["verdict"] = "GO" if all(passes(c, BAR[arm]) for c in d.values()) else "NO GO"
        verdicts[arm] = info
    res["verdicts"] = verdicts
    dq = {}
    for tag, d in dq07.items():
        c = d["benchmark"]
        if c.get("pct") is None or c["pending"]:
            dq[tag] = "PENDING"
        else:
            dq[tag] = ("FIX (beyond -0.02%, CI below 0)" if passes(c, DQ07_BAR) else
                       "WORSE (beyond +0.02%, CI above 0)" if c["pct"] >= DQ07_BAR and c["ci"][0] > 0 else
                       "NO FIX NEEDED (within 0.02%)")
    res["dq07"] = {"comparisons": dq07, "verdicts": dq, "bar_pct": DQ07_BAR}
    (HERE / "sm194-result.json").write_text(json.dumps(res, indent=1))
    lines = [f"**SM194 {arm} ({OBEZAG[arm]}): {v['verdict']} at the {v['bar_pct']:.2f}% bar "
             f"(passes 0.02%: {v['passes_0.02']}, passes 0.05%: {v['passes_0.05']})**" for arm, v in verdicts.items()]
    lines += [f"**DQ07 {tag}: {v}**" for tag, v in dq.items()]
    lines += ["", "| arm | set / format | users | control LogLoss | arm LogLoss | instant difference | 95% CI | "
                  "128+ answers |", "|---|---|---|---|---|---|---|---|"]

    def row(arm, name, c):
        if c.get("pct") is None:
            return f"| {arm} | {name} | {c['rule_users']} | | | pending | | |"
        l128 = c.get("answers_128_plus")
        return (f"| {arm} | {name} | {c['rule_users']} | {c['control_logloss']} | {c['arm_logloss']} | "
                f"{c['pct']:+.4f}% | [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] | "
                f"{'' if not l128 else format(l128['pct'], '+.3f') + '%'} |")
    for arm, d in comp.items():
        for name, c in d.items():
            lines.append(row(arm, name, c))
    for arm, c in deleted.items():
        lines.append(row(arm, "732_ref_deleted (report only)", c))
    lines += ["", "DQ07 (b-ctl rescored, 732 set, REF, against SM189's b-ctl rows):", "",
              "| scoring | subset | users | control LogLoss | rescored LogLoss | difference | 95% CI | 128+ answers |",
              "|---|---|---|---|---|---|---|---|"]
    for tag, d in dq07.items():
        for k, c in d.items():
            lines.append(row(tag, k, c))
    lines += ["", "| model | T24 vs REF, 732 set | 95% CI |", "|---|---|---|"]
    for tag, c in fmt.items():
        if c.get("pct") is not None:
            lines.append(f"| {tag} | {c['pct']:+.4f}% | [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] |")
    lines += ["", "Models: " + "; ".join(f"{k} = {v}" for k, v in NAMES.items()), "",
              f"GPU minutes (SM194): {res['gpu_minutes']}", "", "```",
              json.dumps(res.get("report_only_gap_bins", {}), indent=1), json.dumps(res["training"], indent=1),
              json.dumps(ver, indent=1), "```"]
    (HERE / "sm194-result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))
    return 2 if pend_any else 0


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

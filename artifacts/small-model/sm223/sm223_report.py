"""SM223 read-out (design.md "Rule"):
  python sm223_report.py report     ->  sm223-result.json / sm223-result.md; exit 0 decided, 2 pending
  python sm223_report.py selftest   ->  SM217's committed numbers from SM217's committed rows and dumps:
                                        tk0b vs sm204tio (732 REF) = -0.0453% [-0.0538, -0.0366] and the seed-2026 pair
                                        (tk0b + thk2b) vs (sm204tio + sm209tth) at w 0.66, T24 = -0.0356% [-0.0424, -0.0290]

Single-model statistic (SM203-SM217's, unchanged): % = 100 x (sum over users of LogLoss x reviews of the model / the
same of the reference - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0), 95% percentile
CI, on the users with a finite row for both and equal benchmark sizes. Instant head ("instant").
Rule users ("users the reference run scored"): every user the reference (sm217tio = SM217 tk0b) has a finite row for,
per set and format; PENDING if the arm misses any of them or has a non-finite row.
Ensemble statistic (SM217's): the shipped Tiny RWKV-Instant is E = sigmoid(w logit p_IO + (1 - w) logit p_TH) with
w = 0.68 (SM219, fork fa5418b45; logits of p clipped to [1e-7, 1 - 1e-7]) at T24 (`w8+lr2.16.4q8x8`); per-review dumps;
% of the summed per-review LogLoss of E(rk2x, sm217tth) vs E(sm217tio, sm217tth), same paired user bootstrap, on the
732-set users with a dump for all three models (all the users the shipped pair has dumps for).
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
W = Path("C:/Users/jonat/workspace/wt")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
TR = HERE.parents[2] / "work/sm223-train"
RS = W / "sm221-run/artifacts/small-model"
RS1 = W / "sm179-run/artifacts/small-model"
DUMP_NEW = HERE.parents[2] / "work/sm223-dump/e732"
DUMP_217 = W / "sm217/work/sm217-dump/e732"       # SM217's 732 T24 dumps (tk0b = sm217tio, thk2b = sm217tth)
DUMP_214 = W / "sm214/work/ens/dump/e732"         # SM214's 732 T24 dumps of sm204tio (io-lo) and sm209tth (x2)
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
E2S = "@e2s-query"
TOL_DUMP = 2e-6       # dump-recomputed LogLoss vs the row (rows store 6 decimals)
GAIN = -0.02          # free change (D-1202-01 / D-1202-07)
GUARD_CE4 = 0.5       # 4-class CE no worse than +0.5% vs sm204tio (732 REF, point): SM217's guard, same base
GUARD_GRADE = 1.0     # grade-given-pass part no worse than +1.0% vs sm204tio (732 REF, point)
STOP_RULE = -0.05     # D-1207-01
WEIGHT = 0.68         # the shipped Tiny instant-ensemble weight of (sm217tio, sm217tth) (SM219)
SETS = (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF))
# committed rows: model -> (branch, file stem, tag)
COMMITTED = {"sm217tio": ("sm217", "sm217", "tk0b"), "sm217tth": ("sm217", "sm217", "thk2b"),
             "sm204tio": ("sm204", "sm204", "io-lo"), "sm209tth": ("sm209", "sm209", "x2"),
             "tk0b": ("sm217", "sm217", "tk0b"), "thk2b": ("sm217", "sm217", "thk2b")}
DUMP_TAG = {"sm217tio": (DUMP_217, "tk0b"), "sm217tth": (DUMP_217, "thk2b"), "tk0b": (DUMP_217, "tk0b"),
            "thk2b": (DUMP_217, "thk2b"), "sm204tio": (DUMP_214, "io-lo"), "sm209tth": (DUMP_214, "x2")}
NAMES = {
    "rk2x": "Tiny Instant-Only, mixed-weight cool-down + recall-only extra pass (SM223 arm rk2x)",
    "rk2": "Tiny Instant-Only, mixed-weight cool-down, before the extra pass (SM223 arm rk2, report only)",
    "sm217tio": "shipped next-family Tiny Instant-Only (SM217 tk0b, sm217tio)",
    "sm217tth": "shipped next-family Tiny two-head (SM217 thk2b, sm217tth)",
    "sm204tio": "previous Tiny Instant-Only, stock loss (SM204 arm I, sm204tio)",
}

spec = importlib.util.spec_from_file_location("sm160_report", W / "sm160/artifacts/small-model/sm160/sm160_report.py")
R160 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R160)


# ----------------------------------------------------------------------------------------------------------- rows
def parse(raw):
    out = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" in r and "label" in r:
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r   # the last row wins (OOM retries)
    return out


_cache = {}


def source(src):
    if src not in _cache:
        raw = subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True).stdout
        _cache[src] = parse(raw.decode("utf-8"))
    return _cache[src]


def local(s):
    key = ("local", s)
    if key not in _cache:
        p = G / f"sm223-rows-{s}.jsonl"
        _cache[key] = parse(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _cache[key]


REVISIONS = {"sm217": "d58f58a08b9f69fe5038256b47040399615c8f20",
             "sm204": "d8dc7b5059e310cb003cb201e74a79163e924423",
             "sm209": "17b91ad85e84119c4038c90f42f9bdbeb39d6c8f"}


def rows(who, s, label):
    if who in COMMITTED:
        b, stem, tag = COMMITTED[who]
        return source(f"{REVISIONS[b]}:artifacts/small-model/{b}/gpu/{stem}-rows-{s}.jsonl").get(f"{tag}/{label}", {})
    return local(s).get(f"{who}/{label}", {})


def ll_n(r, head="instant"):
    b = r["benchmark"][head]
    return b["LogLoss"], b["size"]


def finite(r, head="instant"):
    try:
        v, n = ll_n(r, head)
    except (KeyError, TypeError):
        return False
    return v is not None and math.isfinite(v) and n > 0


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    idx = np.random.default_rng(0).integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(arm, ctl, s, label, head="instant", target=None):
    """target: the model whose scored users define the rule users (default: the reference ctl)."""
    a_rows, c_rows = rows(arm, s, label), rows(ctl, s, label)
    t_rows = rows(target or ctl, s, label)
    want = sorted(u for u in t_rows if finite(t_rows[u], head))
    users = sorted(u for u in want if u in a_rows and u in c_rows and finite(a_rows[u], head)
                   and finite(c_rows[u], head) and ll_n(a_rows[u], head)[1] == ll_n(c_rows[u], head)[1])
    nonfinite = sorted(u for u in a_rows if not finite(a_rows[u], head) and u in want)
    out = {"rule_users": len(users), "target_users": len(want), "missing_users": sorted(set(want) - set(users)),
           "nonfinite_users": nonfinite, "pending": len(users) < len(want) or not want or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(a_rows[u], head)[0] * ll_n(a_rows[u], head)[1] for u in users]
    c = [ll_n(c_rows[u], head)[0] * ll_n(c_rows[u], head)[1] for u in users]
    n = sum(ll_n(a_rows[u], head)[1] for u in users)
    out.update(boot(a, c))
    out["mean_user_logloss"] = {m: float(np.mean([ll_n(rr[u], head)[0] for u in users]))
                               for m, rr in [(arm, a_rows), (ctl, c_rows)]}
    out["matched_grade_counts"] = all(a_rows[u].get("instant_labels", 0) > 0 and
                                      a_rows[u]["instant_labels"] == c_rows[u].get("instant_labels")
                                      for u in users)
    out["arm_logloss"], out["control_logloss"] = round(float(sum(a) / n), 6), round(float(sum(c) / n), 6)
    out["users_better"] = int(sum(x < y for x, y in zip(a, c)))
    out["users_worse"] = int(sum(x > y for x, y in zip(a, c)))
    try:   # the 4-class cross-entropy (grade distribution) and its grade-given-pass part, labelled query rows
        ra = [a_rows[u]["instant_rating_cross_entropy"] * a_rows[u]["instant_labels"] for u in users]
        rc = [c_rows[u]["instant_rating_cross_entropy"] * c_rows[u]["instant_labels"] for u in users]
        bl = [a_rows[u]["instant_log_loss"] * a_rows[u]["instant_labels"] for u in users]
        bc = [c_rows[u]["instant_log_loss"] * c_rows[u]["instant_labels"] for u in users]
        out["rating_ce4"] = boot(ra, rc)
        out["grade_given_pass"] = boot(np.subtract(ra, bl), np.subtract(rc, bc))
    except (KeyError, TypeError):
        out["rating_ce4"] = out["grade_given_pass"] = None
    try:   # report only: cards with 128+ earlier answers
        def ll128(r):
            pb = r["prior_buckets"]
            return sum(pb["benchmark"]["instant"]["ll"][k] for k, e in enumerate(pb["edges"]) if e >= 128)
        ea, ec = [ll128(a_rows[u]) for u in users], [ll128(c_rows[u]) for u in users]
        out["answers_128_plus"] = boot(ea, ec) if sum(ec) > 0 else None
    except (KeyError, TypeError):
        out["answers_128_plus"] = None
    return out


def gains(sets):
    return all(c.get("pct") is not None and c["pct"] <= GAIN and c["ci"][1] < 0 for c in sets.values())


def pending(sets):
    return any(c["pending"] for c in sets.values())


# ----------------------------------------------------------------------------------------------------- ensemble
_p = {}


def dump_p(model, user):
    folder, tag = DUMP_TAG.get(model, (DUMP_NEW, model))
    key = (model, user)
    if key not in _p:
        f = R160.dump_file(folder, user, f"{tag}/{T24}{E2S}")
        if not f.exists():
            _p[key] = None
        else:
            z = np.load(f)
            _p[key] = (np.asarray(z["y"], dtype=np.float64), np.asarray(z["p_instant"]), np.asarray(z["review_th"]))
    return _p[key]


def dump_check(model):
    """Per-user dump LogLoss vs the model's T24 row (732 set) within TOL_DUMP."""
    rr = rows(model, "732", T24)
    worst, n, missing = 0.0, 0, []
    for u, r in rr.items():
        if not finite(r):
            continue
        d = dump_p(model, u)
        if d is None:
            missing.append(u)
            continue
        y, p, _ = d
        if not np.isfinite(p).all() or len(y) != r["benchmark"]["instant"]["size"]:
            return {"ok": False, "error": f"dump size != row size, user {u}"}
        worst = max(worst, abs(float(R160.loss_vec(y, p).mean()) - r["benchmark"]["instant"]["LogLoss"]))
        n += 1
    return {"users": n, "missing_dump": missing, "max_abs": worst, "ok": n > 0 and not missing and worst <= TOL_DUMP}


def ens_sums(pairs, w, users=None):
    """Per-user summed per-review LogLoss of E(w) for every (io, th) pair, on the users where every model of every
    pair has a dump with identical review sets; also each model alone."""
    users = users if users is not None else json.loads(USERS732.read_text())["users"]
    models = sorted({m for pr in pairs for m in pr})
    out, kept, alone = {pr: [] for pr in pairs}, [], {m: [] for m in models}
    skipped = []
    for u in users:
        ds = {m: dump_p(m, u) for m in models}
        if any(d is None for d in ds.values()):
            skipped.append(u)
            continue
        ref = next(iter(ds.values()))
        if not all(np.array_equal(d[2], ref[2]) and np.array_equal(d[0], ref[0]) for d in ds.values()):
            raise SystemExit(f"[sm223] review sets differ: user {u}")
        y = ref[0]
        lg = {m: R160.logit(ds[m][1]) for m in models}
        for pr in pairs:
            io, th = pr
            out[pr].append(R160.loss_vec(y, R160.sigmoid(w * lg[io] + (1 - w) * lg[th])).sum())
        for m in models:
            alone[m].append(R160.loss_vec(y, ds[m][1]).sum())
        kept.append(u)
    return kept, skipped, {k: np.asarray(v) for k, v in out.items()}, {k: np.asarray(v) for k, v in alone.items()}


def ensemble_block():
    ship, new = ("sm217tio", "sm217tth"), ("rk2x", "sm217tth")
    users = json.loads(USERS732.read_text())["users"]
    ship_users = [u for u in users if dump_p("sm217tio", u) is not None and dump_p("sm217tth", u) is not None]
    kept, skipped, sums, alone = ens_sums([ship, new], WEIGHT, ship_users)
    res = {"users": len(kept), "target_users": len(ship_users), "missing_users": skipped, "weight": WEIGHT,
           "pending": len(kept) < len(ship_users) or not ship_users}
    if not kept:
        return res
    res["vs_shipped_ensemble"] = boot(sums[new], sums[ship])
    res["new_pair_vs_rk2x_alone"] = boot(sums[new], alone["rk2x"])
    res["shipped_pair_vs_sm217tio_alone"] = boot(sums[ship], alone["sm217tio"])
    res["rk2x_alone_vs_sm217tio_alone_t24_dumps"] = boot(alone["rk2x"], alone["sm217tio"])
    return res


# ------------------------------------------------------------------------------------------------------- report
def training():
    out = {}
    for d in [RS / "sm223-rk2-p1", RS / "sm223-rk2-p2", RS1 / "sm204-io-lo-p1", RS1 / "sm204-io-lo-p2"]:
        f = d / "expertium" / "E89-F65e-F77a" / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            out[d.name] = {k: r.get(k) for k in ("status", "review_presentations", "training_seconds",
                                                 "reviews_per_second", "peak_allocated_mib", "instant_recall_kappa",
                                                 "curve_loss_weight", "update_offset_end")}
    for d in [TR / "sm223-rk2x", W / "sm217/work/sm217-train/sm217-tk0b"]:
        f = d / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            out[d.name] = {k: r.get(k) for k in ("status", "kappa", "users", "steps", "reviews", "training_seconds",
                                                 "reviews_per_second", "peak_allocated_mib", "instant_ce4_mean",
                                                 "instant_bce_mean", "master_sha256")}
            out[d.name]["seed"] = (r.get("args") or {}).get("seed")
    sp = {}
    for tag in ("sm223-rk2-p1", "sm223-rk2-p2"):
        if tag in out:
            recorded = json.loads((RS / tag / "expertium/E89-F65e-F77a/result.json").read_text())
            out[tag]["training_seed"] = recorded["options"]["training_seed"]
            if out[tag]["training_seed"] != 2026:
                raise ValueError(f"{tag} has the wrong confirmation seed")
    for a, b in (("sm223-rk2-p1", "sm204-io-lo-p1"), ("sm223-rk2-p2", "sm204-io-lo-p2"), ("sm223-rk2x", "sm217-tk0b")):
        try:
            sp[a] = round(out[a]["reviews_per_second"] / out[b]["reviews_per_second"], 4)
        except (KeyError, TypeError, ZeroDivisionError):
            sp[a] = None
    out["speed_vs_matched"] = sp
    return out


def report():
    res = {"rule": {"gain": GAIN, "guard_ce4_pct": GUARD_CE4, "guard_grade_given_pass_pct": GUARD_GRADE,
                    "stop_rule": STOP_RULE, "weight": WEIGHT, "reference": "sm217tio (SM217 tk0b)"}}
    vs_ship = {k: compare("rk2x", "sm217tio", s, lab) for k, s, lab in SETS}
    vs_old = {k: compare("rk2x", "sm204tio", s, lab, target="sm217tio") for k, s, lab in SETS}
    c = vs_old["732_ref"]
    ce4 = (c.get("rating_ce4") or {}).get("pct")
    grade = (c.get("grade_given_pass") or {}).get("pct")
    guards = {"vs": "sm204tio, 732 REF", "ce4_pct": ce4, "grade_given_pass_pct": grade,
              "ok": ce4 is not None and grade is not None and ce4 <= GUARD_CE4 and grade <= GUARD_GRADE,
              "shipped_sm217tio_vs_sm204tio": {
                  "ce4_pct": ((compare("sm217tio", "sm204tio", "732", REF).get("rating_ce4")) or {}).get("pct"),
                  "grade_given_pass_pct": ((compare("sm217tio", "sm204tio", "732", REF).get("grade_given_pass")) or {}).get("pct")}}
    dumps = {m: dump_check(m) for m in ("rk2x", "sm217tio", "sm217tth")}
    ens = ensemble_block()
    res.update(members={"rk2x": {"name": NAMES["rk2x"], "vs_shipped": vs_ship, "vs_sm204tio": vs_old, "guards": guards}},
               dumps=dumps, ensemble=ens)
    # report only
    res["report_only"] = {
        "rk2_vs_sm204tio_732_ref": compare("rk2", "sm204tio", "732", REF, target="sm217tio"),
        "rk2_vs_sm217tio_732_ref": compare("rk2", "sm217tio", "732", REF),
        "rk2x_vs_rk2_732_ref (the extra pass)": compare("rk2x", "rk2", "732", REF, target="sm217tio"),
        "sm217tio_vs_sm204tio_732_ref (SM217, reproduced)": compare("sm217tio", "sm204tio", "732", REF),
    }
    counts_ok = all(v["target_users"] == v["rule_users"] == (761 if name == "decisive_ref" else 723)
                    for name, v in vs_ship.items())
    grade_ok = (c.get("matched_grade_counts") and not c["pending"] and c["rule_users"] == 723
                and all(v is not None and math.isfinite(v) for v in (ce4, grade)))
    pend = (pending(vs_ship) or not counts_ok or not grade_ok or ens.get("pending") or ens["users"] != 723
            or not all(d.get("ok") and d.get("users") == 723 for d in dumps.values()))
    res["rule"]["reference_commits"] = REVISIONS
    if pend:
        verdict = "PENDING"
    elif not gains(vs_ship):
        verdict = "NO GO (the Instant-Only alone does not gain 0.02% with CI below 0 on all three sets vs sm217tio)"
    elif not guards["ok"]:
        verdict = "NO GO (grade distribution worse than the guard vs sm204tio)"
    elif not (ens["vs_shipped_ensemble"]["pct"] <= GAIN and ens["vs_shipped_ensemble"]["ci"][1] < 0):
        verdict = "NO GO (the gain does not survive the shipped ensemble)"
    else:
        verdict = "GO (confirmation seed 2026, separate integration review required)"
    counts = (ens["vs_shipped_ensemble"]["pct"] <= STOP_RULE) if verdict.startswith("GO") else None
    res["verdict"], res["counts_for_stopping_rule"] = verdict, counts
    res["training"] = training()
    (HERE / "sm223-result.json").write_text(json.dumps(res, indent=1, default=str))
    (HERE / "sm223-result.md").write_text(markdown(res), encoding="utf-8")
    print(f"verdict {verdict}; ensemble {fmt(ens.get('vs_shipped_ensemble'))}; counts {counts}")
    return 2 if verdict == "PENDING" else 0


def fmt(h):
    return "-" if not h or h.get("pct") is None else f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def markdown(res):
    m = res["members"]["rk2x"]
    e = res["ensemble"]
    out = ["# Mixed-weight Tiny confirmation (SM223): read-out (generated by sm223_report.py)", "",
           f"**Verdict: {res['verdict']}** (counts for the stopping rule: {res['counts_for_stopping_rule']})", "",
           f"## {m['name']} vs the shipped Tiny Instant-Only (sm217tio)", "",
           "| set | rule users (target) | LogLoss (arm / ref) | change [95% CI] | better / worse | 128+ answers |",
           "|---|---|---|---|---|---|"]
    for k, c in m["vs_shipped"].items():
        out.append(f"| {k} | {c['rule_users']} ({c['target_users']}) | {c.get('arm_logloss', '-')} / "
                   f"{c.get('control_logloss', '-')} | {fmt(c)} | {c.get('users_better', '-')} / "
                   f"{c.get('users_worse', '-')} | {fmt(c.get('answers_128_plus'))} |")
    out += ["", f"vs sm204tio (stock loss): " + "; ".join(f"{k} {fmt(c)}" for k, c in m["vs_sm204tio"].items()), "",
            f"Guards vs sm204tio (732 REF): 4-class CE {m['guards']['ce4_pct']}% (limit +{GUARD_CE4}%), grade given pass "
            f"{m['guards']['grade_given_pass_pct']}% (limit +{GUARD_GRADE}%); shipped sm217tio: "
            f"{json.dumps(m['guards']['shipped_sm217tio_vs_sm204tio'])}", "",
            f"## Tiny instant ensemble (w {WEIGHT}, T24, 732 set, {e.get('users')} of {e.get('target_users')} users)", "",
            f"- (rk2x + sm217tth) vs shipped (sm217tio + sm217tth): **{fmt(e.get('vs_shipped_ensemble'))}**",
            f"- new pair vs rk2x alone: {fmt(e.get('new_pair_vs_rk2x_alone'))}; shipped pair vs sm217tio alone: "
            f"{fmt(e.get('shipped_pair_vs_sm217tio_alone'))}",
            f"- rk2x alone vs sm217tio alone (T24 dumps): {fmt(e.get('rk2x_alone_vs_sm217tio_alone_t24_dumps'))}",
            "", "## Report only", ""]
    for k, c in res["report_only"].items():
        out.append(f"- {k}: {fmt(c)} ({c.get('rule_users')} users); grade given pass {fmt(c.get('grade_given_pass'))}")
    out += ["", "## Training", "", "```", json.dumps(res["training"], indent=1), "```", "",
            "Dumps: " + json.dumps({k: (v.get("users"), v.get("max_abs"), v.get("ok")) for k, v in res["dumps"].items()}), ""]
    return "\n".join(out) + "\n"


def selftest():
    c = compare("tk0b", "sm204tio", "732", REF)
    a_ok = c.get("pct") == -0.0453 and c.get("ci") == [-0.0538, -0.0366] and c["rule_users"] >= 720
    kept, skipped, sums, alone = ens_sums([("sm204tio", "sm209tth"), ("tk0b", "thk2b")], 0.66)
    d = boot(sums[("tk0b", "thk2b")], sums[("sm204tio", "sm209tth")])
    b_ok = len(kept) == 723 and d["pct"] == -0.0356 and d["ci"] == [-0.0424, -0.0290]
    ship = ensemble_block_self()
    c_ok = ship["users"] == 723 and ship["self"]["pct"] == 0.0
    ok = bool(a_ok and b_ok and c_ok)
    print(json.dumps({"ok": ok, "tk0b_vs_sm204tio_732_ref": {k: c.get(k) for k in ("pct", "ci", "rule_users")},
                      "sm217_seed_2026_pair_vs_previous_shipped_w066": {**d, "users": len(kept)},
                      "shipped_pair_self": ship}))
    return 0 if ok else 1


def ensemble_block_self():
    users = json.loads(USERS732.read_text())["users"]
    us = [u for u in users if dump_p("sm217tio", u) is not None and dump_p("sm217tth", u) is not None]
    kept, _, sums, alone = ens_sums([("sm217tio", "sm217tth")], WEIGHT, us)
    pr = ("sm217tio", "sm217tth")
    return {"users": len(kept), "self": boot(sums[pr], sums[pr]),
            "vs_sm217tio_alone": boot(sums[pr], alone["sm217tio"])}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    sys.exit({"report": report, "selftest": selftest}[cmd]())

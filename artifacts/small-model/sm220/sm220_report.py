"""SM220 read-out (design.md "Rule"):
  python sm220_report.py report     ->  sm220-result.json / sm220-result.md; exit 0 decided, 2 pending
  python sm220_report.py selftest   ->  SM217's Small arm sk0 (seed 2025) recomputed from origin/sm217's rows equals
                                        SM217's committed read-out (all six comparisons, both guards, verdict "GO (one
                                        seed)"), and the seed-b path run on sk0's own rows (sk0 standing in for sk0b)
                                        gives "GO (seed-checked)"

Statistic (SM203-SM217's, unchanged): % = 100 x (sum over users of LogLoss x reviews of the model / the same of the
reference - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0), 95% percentile CI, on the
users with a finite row for both and equal benchmark sizes. Instant head only (the Small Instant-Only has no curve
head; the Small RWKV-Instant in the fork is the Instant-Only alone: no instant ensemble for Small, fork main
rslib/src/rwkv/runtime.rs instant_ensemble_weight has Tiny pairs only).

Models: sm205sio = next-family Small Instant-Only (origin/sm205 rows, tag io-lo); sc = SM216's matched control (stock
loss, seed 2025; origin/sm216 rows); sk0 = SM217's arm (K 0, seed 2025; origin/sm217 rows); sk0b = this run's seed 2026
of sk0 (gpu/sm220-rows-*.jsonl).
"""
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
TR = W / "sm220/work/sm220-train"
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
SETS = (("732_ref", "732", REF), ("732_f6", "732", F6), ("decisive_ref", "decisive", REF))
MIN_USERS = {"732": 720, "decisive": 743}     # SM217's minimums (the reference run scored 723 / 761)
GAIN = -0.02          # free change (D-1202-01 / D-1202-07): point <= -0.02% and CI upper < 0 on every set
GUARD_CE4 = 0.5       # 4-class CE no worse than +0.5% vs sm205sio (732 REF, point)
GUARD_GRADE = 1.0     # grade-given-pass part no worse than +1.0% vs sm205sio (732 REF, point)
SPEED_MIN = 0.8       # training reviews/s >= 0.8x the matched control's (speed budget 12-05)
STOP_RULE = -0.05     # D-1207-01: mean of the two seeds on 732 F6 (shipped Small format)
# committed rows: model -> (branch, file stem, tag)
COMMITTED = {"sm205sio": ("sm205", "sm205", "io-lo"), "sc": ("sm216", "sm216", "sc"),
             "sk0": ("sm217", "sm217", "sk0")}
NAMES = {
    "sm205sio": "next-family Small Instant-Only (SM205, sm205sio)",
    "sc": "sm205sio + extra pass, stock loss, seed 2025 (SM216 Small control sc)",
    "sk0": "sm205sio + extra pass with the binary recall loss (K 0), seed 2025 (SM217 arm sk0)",
    "sk0b": "sm205sio + extra pass with the binary recall loss (K 0), seed 2026 (SM220 arm sk0b)",
}
SC_RPS = ("sm216", "artifacts/small-model/sm216/gpu/train-sm216-sc-result.json")
SK0_RES = ("sm217", "artifacts/small-model/sm217/gpu/train-sm217-sk0-result.json")
ALIAS = {}            # selftest only: {"sk0b": "sk0"}


def parse(raw):
    out = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" in r and "label" in r:
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r   # last row wins (retry passes)
    return out


_cache = {}


def git_show(src):
    return subprocess.run(["git", "-C", REPO, "show", src], capture_output=True, check=True).stdout.decode("utf-8")


def source(src):
    if src not in _cache:
        _cache[src] = parse(git_show(src))
    return _cache[src]


def local(s):
    key = ("local", s)
    if key not in _cache:
        p = G / f"sm220-rows-{s}.jsonl"
        _cache[key] = parse(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _cache[key]


def rows(who, s, label):
    who = ALIAS.get(who, who)
    if who in COMMITTED:
        b, stem, tag = COMMITTED[who]
        return source(f"origin/{b}:artifacts/small-model/{b}/gpu/{stem}-rows-{s}.jsonl").get(f"{tag}/{label}", {})
    return local(s).get(f"{who}/{label}", {})


def ll_n(r):
    b = r["benchmark"]["instant"]
    return b["LogLoss"], b["size"]


def finite(r):
    try:
        v, n = ll_n(r)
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


def common_users(row_sets):
    users = set.intersection(*(set(r) for r in row_sets))
    return sorted(u for u in users if all(finite(r[u]) for r in row_sets)
                  and len({ll_n(r[u])[1] for r in row_sets}) == 1)


def compare(arm, ctl, s, label):
    a_rows, c_rows = rows(arm, s, label), rows(ctl, s, label)
    users = common_users([a_rows, c_rows])
    nonfinite = sorted({u for d in (a_rows, c_rows) for u in d if not finite(d[u])})
    out = {"rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < MIN_USERS[s] or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(a_rows[u])[0] * ll_n(a_rows[u])[1] for u in users]
    c = [ll_n(c_rows[u])[0] * ll_n(c_rows[u])[1] for u in users]
    n = sum(ll_n(a_rows[u])[1] for u in users)
    out.update(boot(a, c))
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


def comparison(arm, ref):
    return {key: compare(arm, ref, s, label) for key, s, label in SETS}


def gains(sets):
    return all(c.get("pct") is not None and c["pct"] <= GAIN and c["ci"][1] < 0 for c in sets.values())


def pending(sets):
    return any(c["pending"] for c in sets.values())


def guards(vs_shipped):
    c = vs_shipped["732_ref"]
    ce4 = (c.get("rating_ce4") or {}).get("pct")
    grade = (c.get("grade_given_pass") or {}).get("pct")
    return {"ce4_pct": ce4, "grade_given_pass_pct": grade,
            "ok": ce4 is not None and grade is not None and ce4 <= GUARD_CE4 and grade <= GUARD_GRADE}


def seed_a():
    """SM217's Small rule, unchanged: gains on all three sets vs sm205sio AND vs the matched control sc; both guards."""
    vs_ship, vs_ctl = comparison("sk0", "sm205sio"), comparison("sk0", "sc")
    g = guards(vs_ship)
    if pending(vs_ship) or pending(vs_ctl):
        v = "PENDING"
    elif gains(vs_ship) and gains(vs_ctl) and g["ok"]:
        v = "GO (one seed)"
    else:
        v = "NO GO"
    return {"name": NAMES["sk0"], "verdict": v, "guards": g, "vs_shipped": vs_ship, "vs_control": vs_ctl}


def training(name):
    """training result of this run's pass (work/sm220-train/NAME/result.json), else None"""
    f = TR / name / "result.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    out = {k: r.get(k) for k in ("status", "kappa", "users", "steps", "reviews", "training_seconds",
                                 "reviews_per_second", "peak_allocated_mib", "instant_ce4_mean", "instant_bce_mean",
                                 "master_sha256", "commit", "dirty", "base_sha256")}
    out["seed"] = (r.get("args") or {}).get("seed")
    return out


def committed_training(branch_path):
    r = json.loads(git_show(f"origin/{branch_path[0]}:{branch_path[1]}"))
    return {"reviews_per_second": r.get("reviews_per_second"), "training_seconds": r.get("training_seconds"),
            "peak_allocated_mib": r.get("peak_allocated_mib"), "seed": (r.get("args") or {}).get("seed"),
            "kappa": r.get("kappa")}


def seed_b(speed):
    """SM217's seed-b rule: the seed-b member is valid without the control comparison (gains on all three sets vs
    sm205sio, both guards); plus the speed budget (training >= 0.8x the matched control sc)."""
    vs_ship = comparison("sk0b", "sm205sio")
    g = guards(vs_ship)
    if pending(vs_ship):
        v = "PENDING"
    elif not gains(vs_ship):
        v = "NO GO (no gain vs the shipped model)"
    elif not g["ok"]:
        v = "NO GO (grade distribution worse than the guard)"
    elif speed is not None and speed < SPEED_MIN:
        v = "NO GO (training speed under 0.8x)"
    else:
        v = "VALID"
    return {"name": NAMES["sk0b"], "verdict": v, "guards": g, "vs_shipped": vs_ship}


def two_seed_mean(s, label):
    """report only: the two-seed average model, per user (LogLoss sum of sk0 + sk0b) / 2 vs sm205sio, same bootstrap"""
    ra, rb, rs = rows("sk0", s, label), rows("sk0b", s, label), rows("sm205sio", s, label)
    users = common_users([ra, rb, rs])
    if not users:
        return None
    a = [(ll_n(ra[u])[0] + ll_n(rb[u])[0]) / 2 * ll_n(rs[u])[1] for u in users]
    c = [ll_n(rs[u])[0] * ll_n(rs[u])[1] for u in users]
    return {**boot(a, c), "users": len(users)}


def report():
    res = {"rule": {"gain": GAIN, "guard_ce4_pct": GUARD_CE4, "guard_grade_given_pass_pct": GUARD_GRADE,
                    "speed_min": SPEED_MIN, "stop_rule": STOP_RULE, "min_users": MIN_USERS}}
    a = seed_a()
    res["seed_a"] = a
    sc_t = committed_training(SC_RPS)
    sk0_t = committed_training(SK0_RES)
    b_t = training("sm220-sk0b") if not ALIAS else sk0_t
    speed = None
    if b_t and b_t.get("reviews_per_second") and sc_t.get("reviews_per_second"):
        speed = round(b_t["reviews_per_second"] / sc_t["reviews_per_second"], 3)
    res["training"] = {"sk0b (this run)": b_t, "sk0 (SM217)": sk0_t, "sc (SM216 control)": sc_t,
                       "speed_sk0b_vs_sc": speed,
                       "speed_sk0b_vs_sk0": round(b_t["reviews_per_second"] / sk0_t["reviews_per_second"], 3)
                       if b_t and b_t.get("reviews_per_second") else None}
    have_b = bool(rows("sk0b", "732", REF))
    b = seed_b(speed) if have_b else None
    res["seed_b"] = b
    counts = None
    if a["verdict"] == "PENDING":
        verdict = "PENDING (seed a)"
    elif not a["verdict"].startswith("GO"):
        verdict = "NO GO (seed a)"
    elif b is None or (not ALIAS and (b_t is None or b_t.get("status") != "complete")):
        verdict = "PENDING (seed b not trained or not scored)"
    elif b["verdict"] == "PENDING":
        verdict = "PENDING (seed b)"
    elif b["verdict"] == "VALID":
        verdict = "GO (seed-checked)"
    else:
        verdict = "NO GO (seed b fails)"
    if b is not None and not b["verdict"].startswith("PENDING"):
        means = {k: round((a["vs_shipped"][k]["pct"] + b["vs_shipped"][k]["pct"]) / 2, 4) for k, _, _ in SETS}
        res["mean_of_seeds_pct"] = means
        if verdict.startswith("GO"):
            counts = means["732_f6"] <= STOP_RULE
        # report only (NOT the rule): the two-seed average model and the seed-to-seed difference
        res["two_seed_average_model"] = {k: two_seed_mean(s, label) for k, s, label in SETS}
        res["seed_b_vs_seed_a"] = comparison("sk0b", "sk0")
        res["seed_b_vs_sc"] = comparison("sk0b", "sc")
    res["verdict"] = verdict
    res["counts_for_stopping_rule"] = counts
    (HERE / "sm220-result.json").write_text(json.dumps(res, indent=1, default=str))
    (HERE / "sm220-result.md").write_text(markdown(res), encoding="utf-8")
    print(f"verdict {verdict}; seed a {a['verdict']}; seed b {b['verdict'] if b else None}; speed {speed}; "
          f"counts {counts}")
    return 2 if verdict.startswith("PENDING") else 0


def fmt(h):
    return "-" if not h or h.get("pct") is None else f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def table(title, comp):
    out = [f"**{title}**", "", "| set | users | LogLoss (model / ref) | change [95% CI] | better / worse | 4-class CE | "
           "grade given pass | cards 128+ answers |", "|---|---|---|---|---|---|---|---|"]
    for k, c in (comp or {}).items():
        out.append(f"| {k} | {c.get('rule_users')} | {c.get('arm_logloss', '-')} / {c.get('control_logloss', '-')} | "
                   f"{fmt(c)} | {c.get('users_better', '-')} / {c.get('users_worse', '-')} | "
                   f"{fmt(c.get('rating_ce4'))} | {fmt(c.get('grade_given_pass'))} | {fmt(c.get('answers_128_plus'))} |")
    return out + [""]


def markdown(res):
    out = ["# Small recall-weighted seed check (SM220): read-out (generated by sm220_report.py)", "",
           f"**Verdict: {res['verdict']}** (counts for the stopping rule: {res['counts_for_stopping_rule']})", "",
           f"Seed a (SM217 sk0): {res['seed_a']['verdict']}, guards {res['seed_a']['guards']}",
           f"Seed b (SM220 sk0b): {(res['seed_b'] or {}).get('verdict')}, guards {(res['seed_b'] or {}).get('guards')}",
           "", f"Mean of the two seeds vs sm205sio: {res.get('mean_of_seeds_pct')}", ""]
    out += table("sk0 (seed 2025) vs sm205sio", res["seed_a"]["vs_shipped"])
    out += table("sk0 (seed 2025) vs sc (matched control)", res["seed_a"]["vs_control"])
    if res.get("seed_b"):
        out += table("sk0b (seed 2026) vs sm205sio", res["seed_b"]["vs_shipped"])
    if res.get("seed_b_vs_seed_a"):
        out += table("report only: sk0b vs sk0 (seed-to-seed)", res["seed_b_vs_seed_a"])
        out += table("report only: sk0b vs sc (seed 2026 arm vs seed 2025 control)", res["seed_b_vs_sc"])
        out += ["**report only: two-seed average model vs sm205sio**", ""]
        for k, v in (res.get("two_seed_average_model") or {}).items():
            out.append(f"- {k}: {fmt(v)} ({(v or {}).get('users')} users)")
        out.append("")
    out += ["## Training", "", "| run | seed | K | reviews/s | minutes | peak MiB |", "|---|---|---|---|---|---|"]
    for k, t in res["training"].items():
        if isinstance(t, dict):
            mins = round(t["training_seconds"] / 60, 1) if t.get("training_seconds") else "-"
            out.append(f"| {k} | {t.get('seed')} | {t.get('kappa')} | {t.get('reviews_per_second')} | {mins} | "
                       f"{t.get('peak_allocated_mib')} |")
    out += ["", f"Speed sk0b / sc: {res['training']['speed_sk0b_vs_sc']}x (budget >= {SPEED_MIN}x); "
                f"sk0b / sk0: {res['training']['speed_sk0b_vs_sk0']}x", ""]
    return "\n".join(out) + "\n"


def selftest():
    want = {("vs_shipped", "732_ref"): (-0.0264, [-0.033, -0.0204]), ("vs_shipped", "732_f6"): (-0.0248, [-0.0317, -0.0184]),
            ("vs_shipped", "decisive_ref"): (-0.0204, [-0.0263, -0.0147]),
            ("vs_control", "732_ref"): (-0.031, [-0.0357, -0.0267]), ("vs_control", "732_f6"): (-0.0306, [-0.0357, -0.0259]),
            ("vs_control", "decisive_ref"): (-0.0289, [-0.0334, -0.0246])}
    a = seed_a()
    got = {k: (a[k[0]][k[1]]["pct"], a[k[0]][k[1]]["ci"], a[k[0]][k[1]]["rule_users"]) for k in want}
    a_ok = all(abs(got[k][0] - v[0]) <= 1e-9 and got[k][1] == v[1] for k, v in want.items()) \
        and a["verdict"] == "GO (one seed)" and a["guards"]["ce4_pct"] == 0.0666 \
        and a["guards"]["grade_given_pass_pct"] == 0.1732 \
        and [got[k][2] for k in want] == [723, 723, 761, 723, 723, 761]
    # seed-b path on sk0's own rows: must give GO (seed-checked) and the mean = seed a's value
    ALIAS["sk0b"] = "sk0"
    b = seed_b(1.0)
    means_ok = b["verdict"] == "VALID" and abs(two_seed_mean("732", F6)["pct"] - (-0.0248)) <= 1e-9
    ALIAS.clear()
    ok = bool(a_ok and means_ok)
    print(json.dumps({"ok": ok, "seed_a_recomputed": {f"{k[0]} {k[1]}": v for k, v in got.items()},
                      "seed_a_verdict": a["verdict"], "guards": a["guards"], "seed_b_path_on_sk0": b["verdict"],
                      "two_seed_mean_on_sk0_732_f6": means_ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

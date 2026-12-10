"""SM217 read-out (design.md "Rule"):
  python sm217_report.py pick       ->  gpu/pick.json; prints "PICK=<io>,<th>" (the seed-a pick) or "PICK=none"
  python sm217_report.py report     ->  sm217-result.json / sm217-result.md; exit 0 decided, 2 pending
  python sm217_report.py selftest   ->  SM214's Tiny ensemble (sm209tth + sm204tio, w 0.66, T24, 732 set) vs sm204tio
                                        alone = -0.0909% [-0.1004, -0.0813] on 723 users from SM214's dumps, and SM216's
                                        tk2 vs sm204tio (732 REF) = -0.0355% [-0.0431, -0.0281], grade given pass +0.0610%

Single-model statistic (SM203-SM216's, unchanged): % = 100 x (sum over users of LogLoss x reviews of the model / the
same of the reference - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy default_rng(0), 95% percentile
CI, on the users with a finite row for both and equal benchmark sizes. Instant head ("instant"); curve head ("ahead").
Ensemble statistic (SM160 / SM214's): the shipped Tiny RWKV-Instant is E = sigmoid(0.66 logit p_IO + 0.34 logit p_TH)
(logits of p clipped to [1e-7, 1 - 1e-7]) at T24 (`w8+lr2.16.4q8x8`); per-review dumps; % of the summed per-review
LogLoss of E(new pair) vs E(shipped pair = sm204tio + sm209tth), same paired user bootstrap, on the 732 users with a
row and a dump for all four models.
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
G = Path(os.environ.get("SM217_REPORT_G", HERE / "gpu"))
OUT = HERE if "SM217_REPORT_G" not in os.environ else G
W = Path("C:/Users/jonat/workspace/wt")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
TR = W / "sm217/work/sm217-train"
DUMP_NEW = W / "sm217/work/sm217-dump/e732"
DUMP_SHIP = W / "sm214/work/ens/dump/e732"          # SM214's 732 dumps of sm204tio (io-lo) and sm209tth (x2)
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
REF, T24, F6 = "w8+s8hx8", "w8+lr2.16.4q8x8", "w8+lr2.16.4q6x8"
E2S = "@e2s-query"
MIN_USERS = {"732": 720, "decisive": 743}
MIN_ENS = 715
TOL_DUMP = 2e-6       # dump-recomputed LogLoss vs the row (rows store 6 decimals)
TOL_REPRO = 1.5e-6    # tk2's T24 rescoring here vs SM216's committed row
GAIN = -0.02          # free change (D-1202-01 / D-1202-07)
GUARD_CE4 = 0.5       # 4-class CE no worse than +0.5% vs the shipped model of the same kind (732 REF, point)
GUARD_GRADE = 1.0     # grade-given-pass part no worse than +1.0% vs the shipped model of the same kind (732 REF, point)
CURVE_POINT, CURVE_CI = 0.02, 0.05   # the other head (two-head curve) vs sm209tth: point <= +0.02%, CI upper <= +0.05%
STOP_RULE = -0.05     # D-1207-01
WEIGHT = 0.66         # the shipped Tiny instant-ensemble weight for (sm209tth, sm204tio) (D-1210-03)
SETS = {"tiny": (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF)),
        "small": (("732_ref", "732", REF), ("732_f6", "732", F6), ("decisive_ref", "decisive", REF))}
# committed rows: model -> (branch, file stem, tag)
COMMITTED = {"sm204tio": ("sm204", "sm204", "io-lo"), "sm205sio": ("sm205", "sm205", "io-lo"),
             "sm209tth": ("sm209", "sm209", "x2"), "tc": ("sm216", "sm216", "tc"), "tk2": ("sm216", "sm216", "tk2"),
             "sc": ("sm216", "sm216", "sc")}
DUMP_TAG = {"sm204tio": (DUMP_SHIP, "io-lo"), "sm209tth": (DUMP_SHIP, "x2")}   # others: (DUMP_NEW, model)
KAPPA = {"tk2": 0.2, "tk0": 0.0, "thk2": 0.2, "thk0": 0.0, "tk2b": 0.2, "tk0b": 0.0, "thk2b": 0.2, "thk0b": 0.0,
         "thc": 1.0, "tc": 1.0, "sk0": 0.0, "sc": 1.0, "sm204tio": 1.0, "sm209tth": 1.0, "sm205sio": 1.0}
IO_ARMS, TH_ARMS = ("tk2", "tk0"), ("thk2", "thk0")
NAMES = {
    "sm204tio": "next-family Tiny Instant-Only (SM204 arm I, sm204tio)",
    "sm209tth": "next-family Tiny two-head (SM209 arm X2, sm209tth)",
    "sm205sio": "next-family Small Instant-Only (SM205, sm205sio)",
    "tc": "sm204tio + extra pass, stock loss (SM216 Tiny control)",
    "tk2": "sm204tio + recall-weighted extra pass, K 0.2 (SM216 arm Tiny k2)",
    "tk0": "sm204tio + recall-weighted extra pass, K 0 = binary recall loss only (SM217 arm tk0)",
    "thc": "sm209tth + extra pass, stock instant loss, curve weight 2 (SM217 two-head control thc)",
    "thk2": "sm209tth + recall-weighted extra pass, K 0.2, curve weight 2 (SM217 arm thk2)",
    "thk0": "sm209tth + recall-weighted extra pass, K 0, curve weight 2 (SM217 arm thk0)",
    "sc": "sm205sio + extra pass, stock loss (SM216 Small control)",
    "sk0": "sm205sio + recall-weighted extra pass, K 0 (SM217 arm sk0)",
}
for _m in ("tk2", "tk0", "thk2", "thk0"):
    NAMES[_m + "b"] = NAMES[_m].replace("(SM216 arm Tiny k2)", "(SM217 seed b of SM216 arm k2)").replace(
        "(SM217 arm ", "(SM217 seed b of arm ") + ", seed 2026"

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
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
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
        p = G / f"sm217-rows-{s}.jsonl"
        _cache[key] = parse(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _cache[key]


def rows(who, s, label):
    if who in COMMITTED:
        b, stem, tag = COMMITTED[who]
        return source(f"origin/{b}:artifacts/small-model/{b}/gpu/{stem}-rows-{s}.jsonl").get(f"{tag}/{label}", {})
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


def compare(arm, ctl, s, label, head="instant"):
    a_rows, c_rows = rows(arm, s, label), rows(ctl, s, label)
    users = sorted(u for u in set(a_rows) & set(c_rows) if finite(a_rows[u], head) and finite(c_rows[u], head)
                   and ll_n(a_rows[u], head)[1] == ll_n(c_rows[u], head)[1])
    nonfinite = sorted({u for d in (a_rows, c_rows) for u in d if not finite(d[u], head)})
    out = {"rule_users": len(users), "nonfinite_users": nonfinite,
           "pending": len(users) < MIN_USERS[s] or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(a_rows[u], head)[0] * ll_n(a_rows[u], head)[1] for u in users]
    c = [ll_n(c_rows[u], head)[0] * ll_n(c_rows[u], head)[1] for u in users]
    n = sum(ll_n(a_rows[u], head)[1] for u in users)
    out.update(boot(a, c))
    out["arm_logloss"], out["control_logloss"] = round(float(sum(a) / n), 6), round(float(sum(c) / n), 6)
    out["users_better"] = int(sum(x < y for x, y in zip(a, c)))
    out["users_worse"] = int(sum(x > y for x, y in zip(a, c)))
    if head == "instant":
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


def comparison(arm, ref, size, head="instant"):
    return {key: compare(arm, ref, s, label, head) for key, s, label in SETS[size]}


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


# ------------------------------------------------------------------------------------------------------ members
def io_member(m, seed_b=False):
    """Instant-Only member: gains (<= -0.02%, CI upper < 0) on all three sets vs sm204tio and (seed a) vs its matched
    control tc; grade guards vs sm204tio."""
    vs_ship = comparison(m, "sm204tio", "tiny")
    vs_ctl = None if seed_b else comparison(m, "tc", "tiny")
    g = guards(vs_ship)
    if pending(vs_ship) or (vs_ctl is not None and pending(vs_ctl)):
        v = "PENDING"
    elif not gains(vs_ship):
        v = "NO GO (no gain vs the shipped model)"
    elif vs_ctl is not None and not gains(vs_ctl):
        v = "NO GO (gain comes from the extra pass, not the loss)"
    elif not g["ok"]:
        v = "NO GO (grade distribution worse than the guard)"
    else:
        v = "VALID"
    return {"name": NAMES[m], "kind": "Instant-Only", "kappa": KAPPA[m], "verdict": v, "guards": g,
            "vs_shipped": vs_ship, "vs_control": vs_ctl}


def th_member(m, seed_b=False):
    """Two-head member: instant no worse than sm209tth (point <= 0) on all three sets and (seed a) better than its
    matched control thc on the 732 set at REF (point < 0, CI upper < 0); curve vs sm209tth point <= +0.02% and CI upper
    <= +0.05% on all three sets; grade guards vs sm209tth."""
    vs_ship = comparison(m, "sm209tth", "tiny")
    curve = comparison(m, "sm209tth", "tiny", head="ahead")
    vs_ctl = None if seed_b else comparison(m, "thc", "tiny")
    curve_ctl = None if seed_b else comparison(m, "thc", "tiny", head="ahead")
    g = guards(vs_ship)
    inst_ok = all(c.get("pct") is not None and c["pct"] <= 0 for c in vs_ship.values())
    ctl_ok = True if vs_ctl is None else (vs_ctl["732_ref"].get("pct") is not None and vs_ctl["732_ref"]["pct"] < 0
                                          and vs_ctl["732_ref"]["ci"][1] < 0)
    curve_ok = all(c.get("pct") is not None and c["pct"] <= CURVE_POINT and c["ci"][1] <= CURVE_CI
                   for c in curve.values())
    if pending(vs_ship) or pending(curve) or (vs_ctl is not None and pending(vs_ctl)):
        v = "PENDING"
    elif not curve_ok:
        v = "NO GO (curve worse than +0.02% / CI +0.05% vs sm209tth)"
    elif not inst_ok:
        v = "NO GO (instant worse than sm209tth on a set)"
    elif not ctl_ok:
        v = "NO GO (no instant gain vs its matched control thc)"
    elif not g["ok"]:
        v = "NO GO (grade distribution worse than the guard)"
    else:
        v = "VALID"
    return {"name": NAMES[m], "kind": "two-head", "kappa": KAPPA[m], "verdict": v, "guards": g,
            "vs_shipped": vs_ship, "curve_vs_shipped": curve, "vs_control": vs_ctl, "curve_vs_control": curve_ctl}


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
    """New models: per-user dump LogLoss vs the T24 row (732 set) within TOL_DUMP."""
    rr = rows(model, "732", T24) if model not in COMMITTED else local("732").get(f"{model}/{T24}", {})
    worst, n, missing = 0.0, 0, []
    for u, r in rr.items():
        if not finite(r):
            continue
        d = dump_p(model, u)
        if d is None:
            missing.append(u)
            continue
        y, p, _ = d
        if len(y) != r["benchmark"]["instant"]["size"]:
            return {"ok": False, "error": f"dump size != row size, user {u}"}
        worst = max(worst, abs(float(R160.loss_vec(y, p).mean()) - r["benchmark"]["instant"]["LogLoss"]))
        n += 1
    return {"users": n, "missing_dump": missing, "max_abs": worst, "ok": n >= MIN_ENS and worst <= TOL_DUMP}


def ens_sums(pairs, w=WEIGHT, users=None):
    """Per-user summed per-review LogLoss of E(w) for every (io, th) pair, on the users where every model of every pair
    has a dump with identical review sets."""
    users = users if users is not None else json.loads(USERS732.read_text())["users"]
    models = sorted({m for pr in pairs for m in pr})
    out, kept = {pr: [] for pr in pairs}, []
    alone = {m: [] for m in models}
    grid = {pr: [] for pr in pairs}
    for u in users:
        ds = {m: dump_p(m, u) for m in models}
        if any(d is None for d in ds.values()):
            continue
        ref = next(iter(ds.values()))
        if not all(np.array_equal(d[2], ref[2]) and np.array_equal(d[0], ref[0]) for d in ds.values()):
            raise SystemExit(f"[sm217] review sets differ: user {u}")
        y = ref[0]
        lg = {m: R160.logit(ds[m][1]) for m in models}
        for pr in pairs:
            io, th = pr
            out[pr].append(R160.loss_vec(y, R160.sigmoid(w * lg[io] + (1 - w) * lg[th])).sum())
            grid[pr].append([R160.loss_vec(y, R160.sigmoid(v * lg[io] + (1 - v) * lg[th])).sum()
                             for v in R160.GRID[::5]])
        for m in models:
            alone[m].append(R160.loss_vec(y, ds[m][1]).sum())
        kept.append(u)
    return kept, {k: np.asarray(v) for k, v in out.items()}, {k: np.asarray(v) for k, v in alone.items()}, \
        {k: np.asarray(v) for k, v in grid.items()}


def pair_name(pr):
    return f"{pr[0]} + {pr[1]}"


def ensemble_block(pairs, members):
    ship = ("sm204tio", "sm209tth")
    allp = [ship] + [p for p in pairs if p != ship]
    kept, sums, alone, grid = ens_sums(allp)
    res = {"users": len(kept), "weight": WEIGHT, "pairs": {}}
    if len(kept) < MIN_ENS:
        res["pending"] = True
        return res
    res["pending"] = False
    for pr in allp:
        d = boot(sums[pr], sums[ship])
        io_alone = boot(sums[pr], alone[pr[0]])
        o = grid[pr].sum(0)
        w_or = float(R160.GRID[::5][int(np.argmin(o))])
        mem_ok = all(m in ("sm204tio", "sm209tth") or members.get(m, {}).get("verdict") == "VALID" for m in pr)
        go = pr != ship and mem_ok and d["pct"] <= GAIN and d["ci"][1] < 0
        res["pairs"][pair_name(pr)] = {"io": pr[0], "th": pr[1], "vs_shipped_ensemble": d, "vs_its_io_alone": io_alone,
                                       "oracle_w_step_0.05": w_or, "members_valid": mem_ok,
                                       "verdict": None if pr == ship else ("GO" if go else "NO GO"),
                                       "new_members": [m for m in pr if m not in ship]}
    return res


def pick_of(ens):
    gos = [v for v in ens.get("pairs", {}).values() if v["verdict"] == "GO"]
    if not gos:
        return None
    best = min(gos, key=lambda v: (round(v["vs_shipped_ensemble"]["pct"], 3), len(v["new_members"]),
                                   -sum(KAPPA[m] for m in v["new_members"])))
    return best


# ------------------------------------------------------------------------------------------------------- report
def members_seed_a():
    out = {m: io_member(m) for m in IO_ARMS}
    out.update({m: th_member(m) for m in TH_ARMS})
    return out


def all_pairs():
    return [(io, th) for io in ("sm204tio",) + IO_ARMS for th in ("sm209tth",) + TH_ARMS]


def pick_cmd():
    mem = members_seed_a()
    ens = ensemble_block(all_pairs(), mem)
    if ens.get("pending") or any(m["verdict"] == "PENDING" for m in mem.values()):
        out = {"pick": None, "pending": True}
        line = "PICK=pending"
    else:
        best = pick_of(ens)
        out = {"pick": best, "pending": False}
        line = "PICK=" + (f"{best['io']},{best['th']}" if best else "none")
    out["members"] = {m: v["verdict"] for m, v in mem.items()}
    out["pairs"] = {k: (v["verdict"], v["vs_shipped_ensemble"]) for k, v in ens.get("pairs", {}).items()}
    G.mkdir(parents=True, exist_ok=True)
    (G / "pick.json").write_text(json.dumps(out, indent=1))
    print(line + " " + json.dumps({k: v[1]["pct"] for k, v in out["pairs"].items()}))
    return 0


def report():
    res = {"rule": {"gain": GAIN, "guard_ce4_pct": GUARD_CE4, "guard_grade_given_pass_pct": GUARD_GRADE,
                    "curve": [CURVE_POINT, CURVE_CI], "stop_rule": STOP_RULE, "weight": WEIGHT}}
    mem = members_seed_a()
    res["members"] = mem
    res["dumps"] = {m: dump_check(m) for m in ("tk2",) + IO_ARMS[1:] + TH_ARMS + ("thc",)}
    rr, ro = local("732").get(f"tk2/{T24}", {}), rows("tk2", "732", T24)
    common = [u for u in set(rr) & set(ro) if finite(rr[u]) and finite(ro[u])]
    res["tk2_t24_reproduction"] = {"users": len(common), "max_abs": max(
        (abs(rr[u]["benchmark"]["instant"]["LogLoss"] - ro[u]["benchmark"]["instant"]["LogLoss"]) for u in common),
        default=None)}
    res["tk2_t24_reproduction"]["ok"] = len(common) >= MIN_ENS and res["tk2_t24_reproduction"]["max_abs"] <= TOL_REPRO
    ens_a = ensemble_block(all_pairs(), mem)
    res["ensemble_seed_a"] = ens_a
    dumps_ok = res["tk2_t24_reproduction"]["ok"] and all(d["ok"] for d in res["dumps"].values())
    best = pick_of(ens_a) if dumps_ok else None
    res["valid"] = dumps_ok
    res["pick_seed_a"] = best
    pend = ens_a.get("pending") or any(m["verdict"] == "PENDING" for m in mem.values())
    verdict, counts = ("PENDING" if pend else "NO GO"), None
    if best and not pend:
        nb = {m: m + "b" for m in best["new_members"]}
        mem_b = {}
        for m, b in nb.items():
            if rows(b, "732", REF):
                mem_b[b] = io_member(b, seed_b=True) if m in IO_ARMS else th_member(b, seed_b=True)
                res["dumps"][b] = dump_check(b)
        res["members_seed_b"] = mem_b
        if len(mem_b) < len(nb):
            verdict = "PENDING (seed b not scored)"
        else:
            pr_b = (nb.get(best["io"], best["io"]), nb.get(best["th"], best["th"]))
            ens_b = ensemble_block([pr_b], {**mem, **mem_b})
            res["ensemble_seed_b"] = ens_b
            vb = ens_b.get("pairs", {}).get(pair_name(pr_b))
            if ens_b.get("pending") or any(m["verdict"] == "PENDING" for m in mem_b.values()) or not vb:
                verdict = "PENDING (seed b)"
            elif vb["verdict"] == "GO" and all(d["ok"] for d in res["dumps"].values()):
                verdict = "GO (seed-checked)"
                mean = (best["vs_shipped_ensemble"]["pct"] + vb["vs_shipped_ensemble"]["pct"]) / 2
                counts = mean <= STOP_RULE
                res["mean_of_seeds_pct"] = round(mean, 4)
            else:
                verdict = "NO GO (seed b fails)"
    res["verdict"] = verdict
    res["counts_for_stopping_rule"] = counts
    # Small (optional, last): SM216's rule for sk0 with the grade-given-pass guard added
    if rows("sk0", "732", REF):
        vs_ship, vs_ctl = comparison("sk0", "sm205sio", "small"), comparison("sk0", "sc", "small")
        g = guards(vs_ship)
        if pending(vs_ship) or pending(vs_ctl):
            v = "PENDING"
        elif gains(vs_ship) and gains(vs_ctl) and g["ok"]:
            v = "GO (one seed)"
        else:
            v = "NO GO"
        res["small"] = {"name": NAMES["sk0"], "verdict": v, "guards": g, "vs_shipped": vs_ship, "vs_control": vs_ctl,
                        "counts_for_stopping_rule": (vs_ship["732_ref"]["pct"] <= STOP_RULE) if v.startswith("GO")
                        else None}
    else:
        res["small"] = None
    res["training"] = {}
    for d in sorted(TR.glob("sm217-*")):
        f = d / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            res["training"][d.name] = {k: r.get(k) for k in (
                "status", "kappa", "curve_loss_weight", "users", "steps", "reviews", "training_seconds",
                "reviews_per_second", "peak_allocated_mib", "instant_ce4_mean", "instant_bce_mean", "patched_calls",
                "get_loss_calls", "master_sha256", "commit", "dirty")}
            res["training"][d.name]["seed"] = (r.get("args") or {}).get("seed")
    (OUT / "sm217-result.json").write_text(json.dumps(res, indent=1, default=str))
    (OUT / "sm217-result.md").write_text(markdown(res), encoding="utf-8")
    print(f"verdict {verdict}; pick {pair_name((best['io'], best['th'])) if best else None}; counts {counts}")
    return 2 if verdict.startswith("PENDING") or any(
        m["verdict"] == "PENDING" for m in mem.values()) else 0


def fmt(h):
    return "-" if not h or h.get("pct") is None else f"{h['pct']:+.4f}% [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]"


def markdown(res):
    out = ["# Recall-weighted loss on both Tiny instant models (SM217): read-out (generated by sm217_report.py)", "",
           f"**Verdict: {res['verdict']}** (counts for the stopping rule: {res['counts_for_stopping_rule']})", ""]
    b = res.get("pick_seed_a")
    out += [f"Seed-a pick: {pair_name((b['io'], b['th'])) if b else 'none'}", "",
            "## Tiny instant ensemble (w 0.66, T24, 732 set) vs the shipped ensemble (sm204tio + sm209tth)", "",
            "| pair | verdict | vs shipped ensemble | vs its Instant-Only alone | oracle w |", "|---|---|---|---|---|"]
    for key in ("ensemble_seed_a", "ensemble_seed_b"):
        for k, v in (res.get(key) or {}).get("pairs", {}).items():
            out.append(f"| {k} | {v['verdict']} | {fmt(v['vs_shipped_ensemble'])} | {fmt(v['vs_its_io_alone'])} | "
                       f"{v['oracle_w_step_0.05']} |")
    out += ["", "## Members", ""]
    for key in ("members", "members_seed_b"):
        for m, x in (res.get(key) or {}).items():
            out += [f"**{x['name']}: {x['verdict']}** (guards: 4-class CE {x['guards']['ce4_pct']}%, grade given pass "
                    f"{x['guards']['grade_given_pass_pct']}%)", "",
                    "| vs | head | set | LogLoss (model / ref) | change [95% CI] | better / worse | 4-class CE | grade given pass |",
                    "|---|---|---|---|---|---|---|---|"]
            for vs, head, comp in (("shipped", "instant", x["vs_shipped"]), ("control", "instant", x.get("vs_control")),
                                   ("shipped", "curve", x.get("curve_vs_shipped")),
                                   ("control", "curve", x.get("curve_vs_control"))):
                for k, c in (comp or {}).items():
                    out.append(f"| {vs} | {head} | {k} | {c.get('arm_logloss', '-')} / {c.get('control_logloss', '-')} | "
                               f"{fmt(c)} | {c.get('users_better', '-')} / {c.get('users_worse', '-')} | "
                               f"{fmt(c.get('rating_ce4'))} | {fmt(c.get('grade_given_pass'))} |")
            out.append("")
    if res.get("small"):
        s = res["small"]
        out += ["## Small (optional)", "", f"**{s['name']}: {s['verdict']}**", ""]
        for vs, comp in (("shipped", s["vs_shipped"]), ("control", s["vs_control"])):
            for k, c in comp.items():
                out.append(f"- vs {vs}, {k}: {fmt(c)}; 4-class CE {fmt(c.get('rating_ce4'))}; grade given pass "
                           f"{fmt(c.get('grade_given_pass'))}")
        out.append("")
    out += ["## Training", "", "| run | seed | K | curve w | reviews/s | minutes | peak MiB |", "|---|---|---|---|---|---|---|"]
    for k, t in res["training"].items():
        mins = round(t["training_seconds"] / 60, 1) if t.get("training_seconds") else "-"
        out.append(f"| {k} | {t.get('seed')} | {t.get('kappa')} | {t.get('curve_loss_weight', '-')} | "
                   f"{t.get('reviews_per_second')} | {mins} | {t.get('peak_allocated_mib')} |")
    out += ["", "Dumps: " + json.dumps({k: (v.get("users"), v.get("max_abs"), v.get("ok")) for k, v in
                                        res["dumps"].items()}),
            "tk2 T24 reproduction: " + json.dumps(res["tk2_t24_reproduction"]), ""]
    return "\n".join(out) + "\n"


def selftest():
    kept, sums, alone, _ = ens_sums([("sm204tio", "sm209tth")])
    d = boot(sums[("sm204tio", "sm209tth")], alone["sm204tio"])
    a_ok = len(kept) == 723 and abs(d["pct"] - (-0.0909)) <= 0.0005 and abs(d["ci"][0] - (-0.1004)) <= 0.0005 \
        and abs(d["ci"][1] - (-0.0813)) <= 0.0005
    c = compare("tk2", "sm204tio", "732", REF)
    b_ok = abs(c["pct"] - (-0.0355)) <= 0.00005 and c["ci"] == [-0.0431, -0.0281] \
        and abs(c["grade_given_pass"]["pct"] - 0.0610) <= 0.00005 and c["rule_users"] >= 720
    cc = compare("sm209tth", "sm209tth", "732", REF, head="ahead")
    c_ok = cc["pct"] == 0.0 and cc["rule_users"] >= 720
    ok = bool(a_ok and b_ok and c_ok)
    print(json.dumps({"ok": ok, "sm214_ensemble_vs_sm204tio": {**d, "users": len(kept)},
                      "sm216_tk2_vs_sm204tio_732_ref": {k: c[k] for k in ("pct", "ci", "rule_users")},
                      "grade_given_pass": c["grade_given_pass"], "curve_rows_read": cc["rule_users"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["pick"]:
        sys.exit(pick_cmd())
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

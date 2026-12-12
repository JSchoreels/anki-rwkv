"""SM219 (Tiny recall-weighted export prep): the pre-registered verdict (design.md "Pass criteria"), CPU only, run by
the launcher after the final reports and again by the read-out agent.

    python sm219_verdict.py [--selftest]  ->  sm219-verdict.{json,md} next to this file; exit 0 READY, 3 NOT READY,
                                              4 NEAR (main session decides), 2 inputs missing

New keys: sm217tth (two-head, SM217 seed b of arm thk2, tag thk2b) replaces sm209tth; sm217tio (Instant-Only, SM217 seed
b of arm tk0, tag tk0b) replaces sm204tio. For each key:
H1  SM200 gate of the new answer-time head: grade unchanged bitwise AND the head beats both answer-time baselines
                                                                  <- run tree artifacts/small-model/sm219/<key>-gate.json
H2  answer-time LogLoss given the true grade ("cond", all rows) of the new head vs the head it replaces (sm209tth: SM214's;
    sm204tio: SM200LO's), paired per user on the same review set (review_th_sha256), 722 gate users, 2,000 user
    bootstraps seed 0, % = ratio of sums. pass <= 0; near 0 < change <= +0.10%; fail above. Mean |ln error| reported.
H3  the same for the grade-weighted answer-time LogLoss ("marg": sum over grades of the model's own P(grade) x the head's
    time distribution for that grade = how the app weights the per-grade answer times by the button probabilities).
    Same tiers as H2. This is where a degraded grade split (K 0 / K 0.2) would show in the app's answer times.
R1  rolling recalibration go (G1-G4, SM200 rule)                <- run tree sm219-recal/sm219-recal-result.json
Members (fresh rows of the trunks written back by the head training, gpu/sm219-rows-{732,decisive}.jsonl):
M1  reproduction: thk2b at 732 REF, 732 T24, decisive REF and tk0b at 732 T24 equal SM217's committed rows (instant and
    ahead LogLoss within 1.5e-6, >= 720 / 743 users)
C1  two-head curve gate (SM217's rule, kept as an export gate by the main session 12-12): sm217tth curve vs sm209tth
    point <= +0.02% and CI upper <= +0.05% on 732 REF, 732 T24 and decisive REF (fresh rows)
Q1  grade guards (SM217's, restated): 4-class CE <= +0.5% and grade-given-pass part <= +1.0% vs the shipped model of
    the same kind, 732 REF, point (sm217tth fresh rows; sm217tio SM217's committed REF rows, the same trunk by M1)
Ensemble (gpu/ens-result.json, ens/ens_report.py):
E1  valid (rows_ok, coverage_ok, repro vs SM217's T24 rows, no fit user in a training tier)
E2  SM160 go: D(w_fit) <= -0.05% and CI upper < 0 vs sm217tio alone (decides the shipped weight)
E3  the product: the new pair at w_fit vs the shipped ensemble (sm204tio + sm209tth at 0.66) <= -0.02%, CI upper < 0
READY iff every criterion passes. NEAR iff only H2 / H3 are near (main session decides). Otherwise NOT READY.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
RT = Path("C:/Users/jonat/workspace/wt/sm219-run/artifacts/small-model")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
SM217, SM209, SM204 = "d58f58a0", "17b91ad8", "d8dc7b50"      # origin/sm217 (read-out), origin/sm209, origin/sm204
KEYS = {   # key: (tag, kind, replaced key, replaced head rows, replaced gate, replaced recal (ref, path, key))
    "sm217tth": ("thk2b", "two-head", "sm209tth",
                 ("e428739e", "artifacts/small-model/sm214/gpu/sm214-sm209tth-rows.jsonl"),
                 ("e84daa46", "artifacts/small-model/sm214/sm209tth-gate.json"),
                 ("e84daa46", "artifacts/small-model/sm214-recal/sm214-recal-result.json")),
    "sm217tio": ("tk0b", "Instant-Only", "sm204tio",
                 ("26f9ab7c", "artifacts/small-model/sm200lo/gpu/sm200lo-sm204tio-rows.jsonl"),
                 ("26f9ab7c", "artifacts/small-model/sm200lo/sm204tio-gate.json"),
                 ("26f9ab7c", "artifacts/small-model/sm200lo-recal/sm200lo-recal-result.json")),
}
SHIPPED_ROWS = {"sm209tth": (SM209, "sm209", "x2"), "sm204tio": (SM204, "sm204", "io-lo")}
RECAL = RT / "sm219-recal/sm219-recal-result.json"
ENS = G / "ens-result.json"
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
SETS = (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF))
MIN_USERS = {"732": 720, "decisive": 743}
NEAR_PCT, DRAWS, TOL_REPRO = 0.10, 2000, 1.5e-6
CURVE_POINT, CURVE_CI, GUARD_CE4, GUARD_GRADE = 0.02, 0.05, 0.5, 1.0


def git_show(ref, path):
    return subprocess.run(["git", "-C", REPO, "show", f"{ref}:{path}"], capture_output=True, check=True).stdout.decode("utf-8")


# ------------------------------------------------------------------------------------------- answer-time heads (H2, H3)
_POOL = None


def pool():
    """sm117_head.pool_users() of the run tree (the 732 set within Big's rule users: 722), as the gate's evaluate uses."""
    global _POOL
    if _POOL is None:
        sys.path.insert(0, str(RT.parents[1]))
        from scripts.sm117_head import pool_users
        _POOL = set(pool_users())
    return _POOL


def head_rows(text):
    out, keep = {}, pool()
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "time" in r and "error" not in r and r.get("reviews", 0) > 0 and r["user_id"] in keep:   # = sm117_head.evaluate
            out[r["user_id"]] = r
    return out


def paired(new, old, part):
    us = sorted(u for u in set(new) & set(old) if new[u]["review_th_sha256"] == old[u]["review_th_sha256"])
    mismatch = sorted(u for u in set(new) & set(old) if new[u]["review_th_sha256"] != old[u]["review_th_sha256"])
    res = {"part": part, "users": len(us), "review_set_mismatch": mismatch}
    for name, num, den in (("time_logloss", "ll", "n"), ("mae_ln_s", "ae", "n_unc")):
        a = np.array([new[u]["time"]["model"][part][num] for u in us], dtype=np.float64)
        b = np.array([old[u]["time"]["model"][part][num] for u in us], dtype=np.float64)
        n = np.array([old[u]["time"]["model"][part][den] for u in us], dtype=np.float64)
        idx = np.random.default_rng(0).integers(0, len(us), size=(DRAWS, len(us)))
        bs = (a[idx].sum(1) / b[idx].sum(1) - 1) * 100
        res[name] = {"new": float(a.sum() / n.sum()), "old": float(b.sum() / n.sum()),
                     "pct": float((a.sum() / b.sum() - 1) * 100),
                     "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     "users_better": int((a / np.maximum(n, 1) < b / np.maximum(n, 1)).sum())}
    return res


def tier(d):
    return "pass" if d <= 0 else ("near" if d <= NEAR_PCT else "fail")


# ------------------------------------------------------------------------------------------------- members (rows)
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


def committed(ref, branch, s):
    k = (ref, branch, s)
    if k not in _cache:
        _cache[k] = parse(git_show(ref, f"artifacts/small-model/{branch}/gpu/{branch}-rows-{s}.jsonl"))
    return _cache[k]


def fresh(s, gdir=None):
    p = Path(gdir or G) / f"sm219-rows-{s}.jsonl"
    return parse(p.read_text(encoding="utf-8")) if p.exists() else {}


def ll_n(r, head):
    b = r["benchmark"][head]
    return b["LogLoss"], b["size"]


def finite(r, head):
    try:
        v, n = ll_n(r, head)
    except (KeyError, TypeError):
        return False
    return v is not None and math.isfinite(v) and n > 0


def boot(a_sum, c_sum):   # = sm217_report.boot (SM203-SM217's single-model statistic)
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    idx = np.random.default_rng(0).integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def compare(a_rows, c_rows, s, head):   # = sm217_report.compare (instant extras: 4-class CE, grade given pass)
    users = sorted(u for u in set(a_rows) & set(c_rows) if finite(a_rows[u], head) and finite(c_rows[u], head)
                   and ll_n(a_rows[u], head)[1] == ll_n(c_rows[u], head)[1])
    nonfinite = sorted({u for d in (a_rows, c_rows) for u in d if not finite(d[u], head)})
    out = {"rule_users": len(users), "nonfinite_users": nonfinite, "pending": len(users) < MIN_USERS[s] or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(a_rows[u], head)[0] * ll_n(a_rows[u], head)[1] for u in users]
    c = [ll_n(c_rows[u], head)[0] * ll_n(c_rows[u], head)[1] for u in users]
    out.update(boot(a, c))
    if head == "instant":
        try:
            ra = [a_rows[u]["instant_rating_cross_entropy"] * a_rows[u]["instant_labels"] for u in users]
            rc = [c_rows[u]["instant_rating_cross_entropy"] * c_rows[u]["instant_labels"] for u in users]
            bl = [a_rows[u]["instant_log_loss"] * a_rows[u]["instant_labels"] for u in users]
            bc = [c_rows[u]["instant_log_loss"] * c_rows[u]["instant_labels"] for u in users]
            out["rating_ce4"] = boot(ra, rc)
            out["grade_given_pass"] = boot(np.subtract(ra, bl), np.subtract(rc, bc))
        except (KeyError, TypeError):
            out["rating_ce4"] = out["grade_given_pass"] = None
    return out


def repro(a_rows, c_rows, s):
    us = [u for u in set(a_rows) & set(c_rows) if "benchmark" in a_rows[u] and "benchmark" in c_rows[u]]
    worst = max((abs(a_rows[u]["benchmark"][h]["LogLoss"] - c_rows[u]["benchmark"][h]["LogLoss"])
                 for u in us for h in ("instant", "ahead")), default=None)
    return {"users": len(us), "max_abs": worst, "ok": len(us) >= MIN_USERS[s] and worst is not None and worst <= TOL_REPRO}


def members(gdir=None):
    """M1 / C1 / Q1 from the fresh rows (gdir: a stand-in folder for the selftest)."""
    th, io = "thk2b", "tk0b"
    m1 = {}
    for key, s, label in SETS:
        m1[f"thk2b_{key}"] = repro(fresh(s, gdir).get(f"{th}/{label}", {}), committed(SM217, "sm217", s).get(f"{th}/{label}", {}), s)
    m1["tk0b_732_t24"] = repro(fresh("732", gdir).get(f"{io}/{T24}", {}), committed(SM217, "sm217", "732").get(f"{io}/{T24}", {}), "732")
    curve = {key: compare(fresh(s, gdir).get(f"{th}/{label}", {}), committed(SM209, "sm209", s).get(f"x2/{label}", {}), s, "ahead")
             for key, s, label in SETS}
    inst_th = {key: compare(fresh(s, gdir).get(f"{th}/{label}", {}), committed(SM209, "sm209", s).get(f"x2/{label}", {}), s, "instant")
               for key, s, label in SETS}
    inst_io = compare(committed(SM217, "sm217", "732").get(f"{io}/{REF}", {}), committed(SM204, "sm204", "732").get(f"io-lo/{REF}", {}),
                      "732", "instant")
    inst_io_t24 = compare(fresh("732", gdir).get(f"{io}/{T24}", {}), committed(SM204, "sm204", "732").get(f"io-lo/{T24}", {}),
                          "732", "instant")
    c1 = all(c.get("pct") is not None and not c["pending"] and c["pct"] <= CURVE_POINT and c["ci"][1] <= CURVE_CI
             for c in curve.values())

    def guard(c):
        ce4, gr = (c.get("rating_ce4") or {}).get("pct"), (c.get("grade_given_pass") or {}).get("pct")
        return {"ce4_pct": ce4, "grade_given_pass_pct": gr,
                "ok": ce4 is not None and gr is not None and ce4 <= GUARD_CE4 and gr <= GUARD_GRADE}
    q1 = {"sm217tth": guard(inst_th["732_ref"]), "sm217tio": guard(inst_io)}
    return {"M1": m1, "M1_ok": all(v["ok"] for v in m1.values()), "C1_curve_vs_sm209tth": curve, "C1_ok": bool(c1),
            "Q1": q1, "Q1_ok": all(v["ok"] for v in q1.values()),
            "report_instant_sm217tth_vs_sm209tth": inst_th, "report_instant_sm217tio_vs_sm204tio_732_ref": inst_io,
            "report_instant_sm217tio_vs_sm204tio_732_t24": inst_io_t24}


# ------------------------------------------------------------------------------------------------------- selftest
def selftest():
    ok = True
    for key, (tag, kind, old, rows_ref, gate_ref, _) in KEYS.items():
        o = head_rows(git_show(*rows_ref))
        gate = json.loads(git_show(*gate_ref))
        c, m = paired(o, o, "cond"), paired(o, o, "marg")
        a = gate["time"]["all"]
        good = (c["users"] == gate["users"] and abs(c["time_logloss"]["new"] - a["time_logloss"]["model"]) < 5e-6
                and abs(c["mae_ln_s"]["new"] - a["mae_ln_s"]["model"]) < 5e-6 and c["time_logloss"]["pct"] == 0.0
                and abs(m["time_logloss"]["new"] - a["time_logloss_grade_mixed"]["model"]) < 5e-6)
        ok &= good
        print(f"[sm219-verdict] selftest {old} head: {c['users']} users, cond {c['time_logloss']['new']:.5f} (gate "
              f"{a['time_logloss']['model']}), marg {m['time_logloss']['new']:.5f} (gate grade-mixed "
              f"{a['time_logloss_grade_mixed']['model']}) -> {'OK' if good else 'FAIL'}")
    # members on SM217's committed rows as stand-ins for the fresh rows: SM217's own numbers come back
    tmp = HERE.parents[2] / "work" / "sm219-verdict-selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    for s in ("732", "decisive"):
        (tmp / f"sm219-rows-{s}.jsonl").write_text(git_show(SM217, f"artifacts/small-model/sm217/gpu/sm217-rows-{s}.jsonl"), encoding="utf-8")
    mb = members(tmp)
    cv, q = mb["C1_curve_vs_sm209tth"], mb["Q1"]
    want = {"732_ref": (-0.0226, [-0.0413, -0.0056]), "732_t24": (-0.0239, [-0.0430, -0.0065]),
            "decisive_ref": (0.0014, [-0.0097, 0.0125])}
    good = (all(cv[k]["pct"] == v[0] and cv[k]["ci"] == v[1] for k, v in want.items())
            and q["sm217tth"]["ce4_pct"] == 0.0209 and q["sm217tth"]["grade_given_pass_pct"] == 0.055
            and q["sm217tio"]["ce4_pct"] == 0.1737 and q["sm217tio"]["grade_given_pass_pct"] == 0.4155
            and mb["M1_ok"] and all(v["max_abs"] == 0.0 for v in mb["M1"].values()) and mb["C1_ok"] and mb["Q1_ok"])
    ok &= good
    print(f"[sm219-verdict] selftest members on SM217's rows: curve {[(k, cv[k]['pct'], cv[k]['ci']) for k in cv]}, guards {q}, "
          f"M1 {mb['M1_ok']} -> {'OK' if good else 'FAIL'}")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------- main
def main():
    if "--selftest" in sys.argv:
        return selftest()
    need = [RECAL, ENS, G / "sm219-rows-732.jsonl", G / "sm219-rows-decisive.jsonl"]
    for key in KEYS:
        need += [G / f"sm219-{key}-rows.jsonl", RT / f"sm219/{key}-gate.json"]
    missing = [str(f) for f in need if not f.exists()]
    if missing:
        print(f"[sm219-verdict] inputs missing: {missing}")
        return 2
    recal_all = json.loads(RECAL.read_text())["models"]
    v = {"keys": {}, "near": [], "fail": []}
    for key, (tag, kind, old, rows_ref, gate_ref, recal_ref) in KEYS.items():
        gate = json.loads((RT / f"sm219/{key}-gate.json").read_text())
        new = head_rows((G / f"sm219-{key}-rows.jsonl").read_text(encoding="utf-8"))
        oldr = head_rows(git_show(*rows_ref))
        h2, h3 = paired(new, oldr, "cond"), paired(new, oldr, "marg")
        recal = recal_all[key]["rules"]
        old_recal = json.loads(git_show(*recal_ref))["models"][old]["rules"]
        k = {"tag": tag, "kind": kind, "replaces": old,
             "H1_gate_pass": bool(gate["gate"]["pass"]), "H1_detail": gate["gate"],
             "H2": tier(h2["time_logloss"]["pct"]), "H2_vs_replaced_head": h2,
             "H3": tier(h3["time_logloss"]["pct"]), "H3_grade_weighted_vs_replaced_head": h3,
             "R1_recal_go": bool(recal["go"]), "R1_detail": {x: recal[x] for x in recal if x != "G3_worse_cells"},
             "replaced_recal": {x: old_recal[x] for x in old_recal if x != "G3_worse_cells"}}
        v["keys"][key] = k
        for name, ok in (("H1", k["H1_gate_pass"]), ("R1", k["R1_recal_go"])):
            if not ok:
                v["fail"].append(f"{key} {name}")
        for name in ("H2", "H3"):
            if k[name] == "near":
                v["near"].append(f"{key} {name}")
            elif k[name] == "fail":
                v["fail"].append(f"{key} {name}")
    mb = members()
    v["members"] = mb
    for name in ("M1", "C1", "Q1"):
        if not mb[f"{name}_ok"]:
            v["fail"].append(name)
    ens = json.loads(ENS.read_text())
    e, sh = ens["e732"], ens.get("vs_shipped_ensemble") or {}
    v["E1_ensemble_valid"], v["E2_ensemble_go"], v["E3_product_go"] = bool(ens["valid"]), bool(e.get("go")), bool(sh.get("E3_go"))
    for name in ("E1_ensemble_valid", "E2_ensemble_go", "E3_product_go"):
        if not v[name]:
            v["fail"].append(name.split("_")[0])
    v["ensemble"] = {"w_fit": e.get("w_fit"), "w_oracle": e.get("w_oracle"), "w_prob_fit": e.get("w_prob_fit"),
                     "users": e.get("users"), "D_fit_vs_io_alone": e.get("D_fit"), "D_oracle": e.get("D_oracle"),
                     "D_w_066": e.get("D_w_066"), "D_w_070": e.get("D_w_070"), "TH_vs_IO": e.get("TH_vs_IO"),
                     "vs_shipped": sh, "repro": ens.get("repro_vs_committed_rows"), "train_fit": ens.get("wfit")}
    v["verdict"] = "NOT READY" if v["fail"] else ("NEAR" if v["near"] else "READY")
    v["fork_ensemble_weight"] = e.get("w_fit") if v["verdict"] != "NOT READY" else None
    (HERE / "sm219-verdict.json").write_text(json.dumps(v, indent=1, default=float) + "\n")
    f4 = lambda x: "n/a" if not x else f"{x['value']:+.4f}% [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
    md = ["# SM219 verdict (pre-registered, design.md)", "",
          f"**{v['verdict']}** (fork ensemble weight for sm217tth + sm217tio: {v['fork_ensemble_weight']}; near: {v['near']}; "
          f"fail: {v['fail']})", "", "| criterion | result | detail |", "|---|---|---|"]
    for key, k in v["keys"].items():
        md.append(f"| H1 SM200 gate, {key} | {'pass' if k['H1_gate_pass'] else 'FAIL'} | {k['H1_detail']} |")
        for name, part in (("H2", "H2_vs_replaced_head"), ("H3", "H3_grade_weighted_vs_replaced_head")):
            t, m = k[part]["time_logloss"], k[part]["mae_ln_s"]
            what = "given the true grade" if name == "H2" else "grade-weighted (the app's button-probability mix)"
            md.append(f"| {name} {key} head vs the {k['replaces']} head, {what} | {k[name]} | time LogLoss {t['new']:.5f} vs "
                      f"{t['old']:.5f}: {t['pct']:+.3f}% [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}], {k[part]['users']} users; mean abs "
                      f"ln error {m['new']:.5f} vs {m['old']:.5f} ({m['pct']:+.3f}%) |")
        r, o = k["R1_detail"], k["replaced_recal"]
        md.append(f"| R1 recalibration go, {key} | {'go' if k['R1_recal_go'] else 'NO GO'} | cells reliable raw / recalibrated "
                  f"{r['cells_reliable_raw']} / {r['cells_reliable_cal']} ({k['replaces']} {o['cells_reliable_raw']} / "
                  f"{o['cells_reliable_cal']}) |")
    cv = mb["C1_curve_vs_sm209tth"]
    md.append(f"| M1 fresh rows = SM217's committed rows | {mb['M1_ok']} | "
              + "; ".join(f"{x} {y['users']} users max {y['max_abs']}" for x, y in mb["M1"].items()) + " |")
    md.append(f"| C1 sm217tth curve vs sm209tth (<= +0.02%, CI upper <= +0.05%) | {'pass' if mb['C1_ok'] else 'FAIL'} | "
              + "; ".join(f"{x} {c.get('pct')}% {c.get('ci')}" for x, c in cv.items()) + " |")
    md.append(f"| Q1 grade guards (4-class CE <= +0.5%, grade given pass <= +1.0%) | {'pass' if mb['Q1_ok'] else 'FAIL'} | "
              + "; ".join(f"{x}: CE4 {g['ce4_pct']}%, grade given pass {g['grade_given_pass_pct']}%" for x, g in mb["Q1"].items()) + " |")
    md.append(f"| E1 ensemble result valid | {v['E1_ensemble_valid']} | repro {ens.get('repro_vs_committed_rows')} |")
    md.append(f"| E2 ensemble go vs sm217tio alone (weight shipped) | {v['E2_ensemble_go']} | w_fit {e.get('w_fit')} (oracle "
              f"{e.get('w_oracle')}), {f4(e.get('D_fit'))}, {e.get('users')} users; at 0.66 {f4(e.get('D_w_066'))} |")
    md.append(f"| E3 new pair at w_fit vs the shipped ensemble (sm204tio + sm209tth at 0.66) | {v['E3_product_go']} | "
              f"{f4(sh.get('new_at_w_fit_vs_shipped'))}; at 0.66 {f4(sh.get('new_at_0.66_vs_shipped'))}; two-head alone vs "
              f"sm209tth alone {f4(sh.get('new_th_alone_vs_sm209tth_alone'))} |")
    (HERE / "sm219-verdict.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[sm219-verdict] {v['verdict']}: near {v['near']}, fail {v['fail']}; "
          + "; ".join(f"{key} H2 {k['H2']} ({k['H2_vs_replaced_head']['time_logloss']['pct']:+.3f}%) H3 {k['H3']} "
                      f"({k['H3_grade_weighted_vs_replaced_head']['time_logloss']['pct']:+.3f}%)" for key, k in v["keys"].items())
          + f"; C1 {mb['C1_ok']} (decisive {cv['decisive_ref'].get('pct')}%); w_fit {e.get('w_fit')} D {f4(e.get('D_fit'))}; "
          f"vs shipped ensemble {f4(sh.get('new_at_w_fit_vs_shipped'))}")
    return {"READY": 0, "NEAR": 4}.get(v["verdict"], 3)


if __name__ == "__main__":
    sys.exit(main())

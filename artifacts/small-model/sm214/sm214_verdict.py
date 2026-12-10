"""SM214 (Tiny export prep): the pre-registered verdict (design.md "Pass criteria"), CPU only, run by the launcher after
the final reports and again by the read-out agent.

    python sm214_verdict.py [--selftest]  ->  sm214-verdict.{json,md} next to this file; exit 0 READY, 3 NOT READY,
                                              4 NEAR (main session decides), 2 inputs missing

H1  SM200 gate of the new answer-time head (sm209tth): grade unchanged bitwise AND the head beats both answer-time
    baselines (CI below 0)                                       <- run tree artifacts/small-model/sm214/sm209tth-gate.json
H2  at least as good as the head it replaces (SM200's sm197tth head): pooled answer-time LogLoss (all rows) of the new
    head <= the replaced head's on the same users (paired per user, same review set by review_th_sha256; 2,000 user
    bootstraps, seed 0, % = ratio of sums). pass if change <= 0; NEAR if 0 < change <= +0.10% (main session decides);
    fail above +0.10%. Mean |ln error| reported.
R1  rolling recalibration go (G1-G4, SM200 rule)              <- run tree sm214-recal/sm214-recal-result.json
E1  the Tiny instant-ensemble result is valid (rows_ok, coverage_ok, 732 rows reproduce SM209 x2 / SM204 io-lo within
    1.5e-6, no fit user in a training tier)                      <- gpu/ens-result.json
E2  (decides the shipped weight, not readiness) SM160 go: D(w_fit) <= -0.05% and CI upper < 0 vs sm204tio alone. go ->
    the fork gets w_fit for (sm209tth, sm204tio); no go -> no ensemble for the pair (None), stated in the export.
READY iff H1, H2 pass, R1, E1. NEAR iff H2 is NEAR and everything else holds.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
RT = Path("C:/Users/jonat/workspace/wt/sm214-run/artifacts/small-model")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
KEY, OLD = "sm209tth", "sm197tth"
NEW_ROWS = G / f"sm214-{KEY}-rows.jsonl"
GATE = RT / f"sm214/{KEY}-gate.json"
RECAL = RT / "sm214-recal/sm214-recal-result.json"
ENS = G / "ens-result.json"
OLD_ROWS = ("origin/sm200", f"artifacts/small-model/sm200/gpu/sm200-{OLD}-rows.jsonl")
OLD_GATE = ("origin/sm200", f"artifacts/small-model/sm200/{OLD}-gate.json")
OLD_RECAL = ("origin/sm200", "artifacts/small-model/sm200-recal/sm200-recal-result.json")
NEAR_PCT = 0.10
DRAWS = 2000


def git_show(ref):
    return subprocess.run(["git", "-C", REPO, "show", f"{ref[0]}:{ref[1]}"], capture_output=True, check=True).stdout.decode("utf-8")


_POOL = None


def pool():
    """sm117_head.pool_users() of the run tree (the 732 set within Big's rule users: 722), as the gate's evaluate uses."""
    global _POOL
    if _POOL is None:
        sys.path.insert(0, str(RT.parents[1]))
        from scripts.sm117_head import pool_users
        _POOL = set(pool_users())
    return _POOL


def rows_of(text):
    out, keep = {}, pool()
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "time" in r and "error" not in r and r.get("reviews", 0) > 0 and r["user_id"] in keep:   # = sm117_head.evaluate
            out[r["user_id"]] = r
    return out


def paired(new, old):
    us = sorted(u for u in set(new) & set(old) if new[u]["review_th_sha256"] == old[u]["review_th_sha256"])
    mismatch = sorted(u for u in set(new) & set(old) if new[u]["review_th_sha256"] != old[u]["review_th_sha256"])
    res = {"users": len(us), "review_set_mismatch": mismatch}
    for name, num, den in (("time_logloss", "ll", "n"), ("mae_ln_s", "ae", "n_unc")):
        a = np.array([new[u]["time"]["model"]["cond"][num] for u in us], dtype=np.float64)
        b = np.array([old[u]["time"]["model"]["cond"][num] for u in us], dtype=np.float64)
        n = np.array([old[u]["time"]["model"]["cond"][den] for u in us], dtype=np.float64)
        idx = np.random.default_rng(0).integers(0, len(us), size=(DRAWS, len(us)))
        bs = (a[idx].sum(1) / b[idx].sum(1) - 1) * 100
        res[name] = {"new": float(a.sum() / n.sum()), "old": float(b.sum() / n.sum()),
                     "pct": float((a.sum() / b.sum() - 1) * 100),
                     "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     "users_better": int((a / np.maximum(n, 1) < b / np.maximum(n, 1)).sum())}
    return res


def selftest():
    old = rows_of(git_show(OLD_ROWS))
    gate = json.loads(git_show(OLD_GATE))
    p = paired(old, old)
    want = gate["time"]["all"]["time_logloss"]["model"]
    ok = p["users"] == gate["users"] and abs(p["time_logloss"]["new"] - want) < 5e-6 and p["time_logloss"]["pct"] == 0.0 \
        and abs(p["mae_ln_s"]["new"] - gate["time"]["all"]["mae_ln_s"]["model"]) < 5e-6
    print(f"[sm214-verdict] selftest: {p['users']} users, pooled time LogLoss {p['time_logloss']['new']:.5f} (gate {want}), "
          f"mae {p['mae_ln_s']['new']:.5f} (gate {gate['time']['all']['mae_ln_s']['model']}) -> {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    missing = [str(f) for f in (NEW_ROWS, GATE, RECAL, ENS) if not f.exists()]
    if missing:
        print(f"[sm214-verdict] inputs missing: {missing}")
        return 2
    gate = json.loads(GATE.read_text())
    old_gate = json.loads(git_show(OLD_GATE))
    recal = json.loads(RECAL.read_text())["models"][KEY]["rules"]
    old_recal = json.loads(git_show(OLD_RECAL))["models"][OLD]["rules"]
    ens = json.loads(ENS.read_text())
    cmp = paired(rows_of(NEW_ROWS.read_text(encoding="utf-8")), rows_of(git_show(OLD_ROWS)))
    d = cmp["time_logloss"]["pct"]
    h2 = "pass" if d <= 0 else ("near" if d <= NEAR_PCT else "fail")
    e = ens["e732"]
    v = {"H1_gate_pass": bool(gate["gate"]["pass"]), "H1_detail": gate["gate"],
         "H2": h2, "H2_vs_replaced_head": cmp,
         "R1_recal_go": bool(recal["go"]), "R1_detail": {k: recal[k] for k in recal if k != "G3_worse_cells"},
         "E1_ensemble_valid": bool(ens["valid"]),
         "E2_ensemble_go": bool(e.get("go")),
         "ensemble": {"w_fit": e.get("w_fit"), "w_oracle": e.get("w_oracle"), "w_prob_fit": e.get("w_prob_fit"),
                      "users": e.get("users"), "D_fit_vs_io_alone": e.get("D_fit"), "D_oracle": e.get("D_oracle"),
                      "D_old_w_070": e.get("D_old_w_070"), "TH_vs_IO": e.get("TH_vs_IO"),
                      "report_only_vs_current": ens.get("report_only_vs_current"), "repro": ens.get("repro_vs_committed_rows"),
                      "train_fit": ens.get("wfit")},
         "replaced": {"gate_time_logloss": old_gate["time"]["all"]["time_logloss"]["model"],
                      "recal": {k: old_recal[k] for k in old_recal if k != "G3_worse_cells"}}}
    core = v["H1_gate_pass"] and v["R1_recal_go"] and v["E1_ensemble_valid"]
    v["verdict"] = "READY" if core and h2 == "pass" else ("NEAR" if core and h2 == "near" else "NOT READY")
    v["fork_ensemble_weight"] = e.get("w_fit") if (v["E1_ensemble_valid"] and v["E2_ensemble_go"]) else None
    (HERE / "sm214-verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    t, m = cmp["time_logloss"], cmp["mae_ln_s"]
    cur = (ens.get("report_only_vs_current") or {}).get("new_ensemble_vs_current_ensemble") or {}
    f = lambda x: "n/a" if not x else f"{x['value']:+.4f}% [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
    md = ["# SM214 verdict (pre-registered, design.md)", "",
          f"**{v['verdict']}** (fork ensemble weight for sm209tth + sm204tio: {v['fork_ensemble_weight']})", "",
          "| criterion | result | detail |", "|---|---|---|",
          f"| H1 SM200 gate of the new head | {'pass' if v['H1_gate_pass'] else 'FAIL'} | {gate['gate']} |",
          f"| H2 head at least as good as the replaced sm197tth head | {h2} | time LogLoss {t['new']:.5f} vs {t['old']:.5f}: "
          f"{t['pct']:+.3f}% [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}], {cmp['users']} users; mean abs ln error {m['new']:.5f} vs "
          f"{m['old']:.5f} ({m['pct']:+.3f}%) |",
          f"| R1 recalibration go | {'go' if v['R1_recal_go'] else 'NO GO'} | cells reliable raw / recalibrated "
          f"{recal['cells_reliable_raw']} / {recal['cells_reliable_cal']} (sm197tth {old_recal['cells_reliable_raw']} / "
          f"{old_recal['cells_reliable_cal']}); Good or Easy within 4 s reliable raw / recalibrated {recal['GE4_reliable_raw']} / "
          f"{recal['GE4_reliable_cal']} |",
          f"| E1 ensemble result valid | {v['E1_ensemble_valid']} | repro {ens.get('repro_vs_committed_rows')} |",
          f"| E2 ensemble go (weight shipped) | {v['E2_ensemble_go']} | w_fit {e.get('w_fit')} (oracle {e.get('w_oracle')}), "
          f"{f(e.get('D_fit'))} vs sm204tio alone, {e.get('users')} users; current 0.70 on the new pair {f(e.get('D_old_w_070'))} |",
          f"| report only | | new ensemble vs current next-family Tiny ensemble (sm197tth + sm204tio at 0.70): {f(cur)} |"]
    (HERE / "sm214-verdict.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[sm214-verdict] {v['verdict']}: H1 {v['H1_gate_pass']}, H2 {h2} ({t['pct']:+.3f}%), R1 {v['R1_recal_go']}, "
          f"E1 {v['E1_ensemble_valid']}, E2 {v['E2_ensemble_go']} (w_fit {e.get('w_fit')}, D {f(e.get('D_fit'))}); "
          f"vs current ensemble {f(cur)}")
    return {"READY": 0, "NEAR": 4}.get(v["verdict"], 3)


if __name__ == "__main__":
    sys.exit(main())

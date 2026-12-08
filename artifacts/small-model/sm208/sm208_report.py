#!/usr/bin/env python
"""Big cool-down without the review type (SM208): read-out (design.md "Rule"). CPU only, numpy; seconds, < 2 GB.

  python sm208_report.py report     -> sm208-result.json, sm208-result.md; exit 0 decided, 2 pending
  python sm208_report.py near       the second-seed check after the first seed: prints SECOND_SEED=z22 and exits 0 when
                                    a second seed is due, exits 1 when not, 2 when pending
  python sm208_report.py selftest   the statistic on committed rows reproduces SM187's and SM206's results

Statistic (SM187's / SM205's): % = 100 x (sum over users of LogLoss x reviews of the arm / the same sum of the control
- 1), per head (curve = "ahead", instant), show-time inputs, paired user bootstrap (2,000 draws, numpy
default_rng(0), users sorted), 95% percentile CI, on the rule users of each cell (a finite row for both models on both
heads, equal benchmark sizes per head).

Arm: z22 = Big two-head with session inputs (SM187)'s epoch with input 22 zeroed in training (and at scoring:
SM206_ZERO_INPUTS=22). Control: the committed SM187 model (sm187-big-ses) when the control reproduction check G1
passed (gpu/check-ctl-sm208.json); its REF rows are SM187's committed rows, its T24 / F6 rows are scored here.
If G1 failed, the matched control arm `ctl` (SM187's epoch retrained in this run) is the control on every cell.
Cells (all four are rule cells): 732 set at REF, T24 and F6; the Big decisive users at REF.
A cell passes when, on BOTH heads, the change is <= +0.02% and its CI upper bound <= +0.05%.
GO: every cell passes. NO GO: any cell fails. PENDING (exit 2): a missing cell, fewer than 715 rule users on the 732 set
or 740 on the decisive users, or a non-finite row.
Second seed (`near`): due when the tightest margin over all cells and heads, min(+0.02 - change, +0.05 - upper), lies
in [-0.03, +0.02] (near the bar on either side); the arm is then the seed mean (per user, the mean of the two seeds'
LogLoss x reviews) against the single control.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
G = HERE / "gpu"
ROWS = {"732": G / "sm208-rows-732.jsonl", "decisive": G / "sm208-rows-decisive.jsonl"}
SM187_ROWS = {"732": ("origin/sm187", "artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl"),
              "decisive": ("origin/sm187", "artifacts/small-model/sm187/gpu/sm187-rows-decisive.jsonl")}
SM206_ROWS = ("origin/sm206", "artifacts/small-model/sm206/gpu/sm206-rows-732.jsonl")
CHECK_G1 = G / "check-ctl-sm208.json"
RS = W / "sm179-run/artifacts/small-model"
LABELS = {"REF": "w8+s8hx8", "T24": "w8+lr2.16.4q8x8", "F6": "w8+lr2.16.4q6x8"}
CELLS = [("732", "REF"), ("732", "T24"), ("732", "F6"), ("decisive", "REF")]
HEADS = {"curve": "ahead", "instant": "instant"}
POINT_BAR, UPPER_BAR = 0.02, 0.05
NEAR = (-0.03, 0.02)
DRAWS = 2000
MIN_USERS = {"732": 715, "decisive": 740}
ARM, ARM2, SM187, CTL = "z22", "z22s2", "sm187-big-ses", "ctl"
TRACK = "big-showtime"
SPEED_SM187 = {"reviews_per_second": 14855, "minutes": 415.5}


def label(tag, fmt):
    return f"{tag}/{LABELS[fmt]}@e2s-query"


def parse(lines, rows, bad):
    for raw in lines:
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        if "error" in r:
            continue
        if "benchmark" in r:
            rows.setdefault(r["label"], {})[r["user_id"]] = r
        elif "nonfinite" in r:
            bad.setdefault(r["label"], set()).add(r["user_id"])


def committed(branch, path):
    raw = subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout
    return raw.decode("utf-8", errors="replace").splitlines()


def load(set_name):
    rows, bad = {}, {}
    parse(committed(*SM187_ROWS[set_name]), rows, bad)
    if set_name == "732":
        parse(committed(*SM206_ROWS), rows, bad)
    if ROWS[set_name].exists():
        parse(open(ROWS[set_name], encoding="utf-8", errors="replace"), rows, bad)
    return rows, bad


def finite(r):
    return all(math.isfinite(r["benchmark"][h]["LogLoss"]) for h in HEADS.values())


def weighted(r, head):
    b = r["benchmark"][HEADS[head]]
    return b["LogLoss"] * b["size"]


def compare(rows, bad, arm_labels, ctl_label, min_users):
    """arm_labels: one label, or two (seed mean)."""
    arms = [rows.get(a, {}) for a in arm_labels]
    ctl = rows.get(ctl_label, {})
    common = set(ctl).intersection(*[set(a) for a in arms]) if arms else set()
    nonfinite = sorted(set().union(*[bad.get(x, set()) for x in list(arm_labels) + [ctl_label]])
                       | {u for u in common if not (finite(ctl[u]) and all(finite(a[u]) for a in arms))})
    users = sorted(u for u in common if u not in nonfinite and all(
        a[u]["benchmark"][h]["size"] == ctl[u]["benchmark"][h]["size"] for a in arms for h in HEADS.values()))
    out = {"arm": list(arm_labels), "control": ctl_label, "rule_users": len(users),
           "users_per_label": {**{a: len(x) for a, x in zip(arm_labels, arms)}, ctl_label: len(ctl)},
           "nonfinite_users": nonfinite, "min_users": min_users}
    out["pending"] = len(users) < min_users or bool(nonfinite)
    if not users:
        return out
    idx = np.random.default_rng(0).integers(0, len(users), size=(DRAWS, len(users)))
    for head in HEADS:
        a = np.mean([np.array([weighted(x[u], head) for u in users]) for x in arms], axis=0)
        c = np.array([weighted(ctl[u], head) for u in users])
        n = np.array([ctl[u]["benchmark"][HEADS[head]]["size"] for u in users], dtype=float)
        value = (a.sum() / c.sum() - 1) * 100
        boot = (a[idx].sum(1) / c[idx].sum(1) - 1) * 100
        per_user = a / n - c / n
        out[head] = {"value": float(value), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "arm_logloss": float(a.sum() / n.sum()), "control_logloss": float(c.sum() / n.sum()),
                     "users_better": int((per_user < 0).sum()), "users_worse": int((per_user > 0).sum())}
    return out


def g1():
    return json.loads(CHECK_G1.read_text()) if CHECK_G1.exists() else None


def control_tag():
    return SM187 if (g1() or {}).get("ok") else CTL


def margin(c):
    if c.get("pending") or "instant" not in c:
        return None
    return min(min(POINT_BAR - c[h]["value"], UPPER_BAR - c[h]["ci"][1]) for h in HEADS)


def cell_passes(c):
    return all(c[h]["value"] <= POINT_BAR and c[h]["ci"][1] <= UPPER_BAR for h in HEADS)


def evaluate(arm_labels_of):
    ctl_tag = control_tag()
    cells, data = {}, {}
    for s, fmt in CELLS:
        if s not in data:
            data[s] = load(s)
        rows, bad = data[s]
        arm_labels = [label(t, fmt) for t in arm_labels_of]
        if any(a not in rows for a in arm_labels) or label(ctl_tag, fmt) not in rows:
            cells[f"{s} {fmt}"] = {"pending": True, "missing": [x for x in arm_labels + [label(ctl_tag, fmt)] if x not in rows]}
            continue
        c = compare(rows, bad, arm_labels, label(ctl_tag, fmt), MIN_USERS[s])
        if not c["pending"]:
            c["passes"] = cell_passes(c)
            c["margin"] = margin(c)
        cells[f"{s} {fmt}"] = c
    pending = any(c.get("pending") for c in cells.values())
    verdict = "PENDING" if pending else ("GO" if all(c["passes"] for c in cells.values()) else "NO GO")
    return {"control": ctl_tag, "arm": arm_labels_of, "cells": cells, "verdict": verdict}, data


def speed(folder):
    p = RS / folder / "expertium" / TRACK / "result.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return {k: r.get(k) for k in ("status", "review_presentations", "training_seconds", "reviews_per_second",
                                   "peak_allocated_mib", "peak_reserved_mib", "updates", "update_offset_end")}


def report_only(data, ctl_tag, arm_tags):
    out = {}
    rows732, bad732 = data["732"]
    for tag in [*arm_tags, ctl_tag]:
        for fmt in ("T24", "F6"):
            if label(tag, fmt) in rows732 and label(tag, "REF") in rows732:
                c = compare(rows732, bad732, [label(tag, fmt)], label(tag, "REF"), 0)
                out[f"format cost {tag} {fmt} vs REF (732)"] = {h: c.get(h) for h in HEADS} | {"users": c["rule_users"]}
    if label("sm187z22", "REF") in rows732:
        c = compare(rows732, bad732, [label("sm187z22", "REF")], label(SM187, "REF"), 0)
        out["SM206: SM187 with input 22 zeroed at evaluation only vs SM187 (732 REF)"] = {h: c.get(h) for h in HEADS} | {"users": c["rule_users"]}
    if len(arm_tags) == 2:
        for t in arm_tags:
            out[f"seed alone: {t}"] = {k: {h: v.get(h) for h in HEADS} for k, v in evaluate([t])[0]["cells"].items()
                                      if not v.get("pending")}
    sp = {"sm187-big-ses (SM187)": speed("sm187-big-ses"), **{f"sm208-big-{t}": speed(f"sm208-big-{t}") for t in (*arm_tags, CTL)}}
    for k, v in sp.items():
        if v and v.get("reviews_per_second") and sp["sm187-big-ses (SM187)"]:
            v["speed_ratio_vs_sm187"] = v["reviews_per_second"] / sp["sm187-big-ses (SM187)"]["reviews_per_second"]
    out["training"] = {k: v for k, v in sp.items() if v}
    gm = G / "gpu-minutes.jsonl"
    if gm.exists():
        out["gpu_minutes"] = round(sum(json.loads(x)["minutes"] for x in open(gm) if x.strip()), 1)
    out["g1"] = {k: (g1() or {}).get(k) for k in ("ok", "problems", "snapshot", "master_tensors", "optimizer_tensors", "updates_compared")}
    return out


def fmt_cell(c, h):
    x = c.get(h)
    if not x:
        return "-"
    return f"{x['value']:+.4f}% [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"


def report(args):
    arm_tags = [ARM]
    first, data = evaluate([ARM])
    if all(label(ARM2, fmt) in data[s][0] for s, fmt in CELLS):
        arm_tags = [ARM, ARM2]
    res, data = evaluate(arm_tags) if len(arm_tags) == 2 else (first, data)
    res["first_seed"] = first if len(arm_tags) == 2 else None
    res["report_only"] = report_only(data, res["control"], arm_tags)
    res["rule"] = (f"every cell ({', '.join(f'{s} {f}' for s, f in CELLS)}), both heads: change <= +{POINT_BAR}% and "
                   f"CI upper <= +{UPPER_BAR}%")
    (HERE / "sm208-result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = [f"# SM208 read-out (generated by sm208_report.py)", "",
          f"**Verdict: {res['verdict']}** (arm {' + '.join(arm_tags)} {'seed mean ' if len(arm_tags) == 2 else ''}vs control "
          f"{res['control']}; G1 ok: {(g1() or {}).get('ok')})", "",
          "| cell | rule users | control LogLoss curve / instant | curve change [95% CI] | instant change [95% CI] | "
          "instant better / worse | passes |", "|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        if c.get("pending") and "instant" not in c:
            md.append(f"| {k} | pending ({c.get('missing') or c.get('rule_users')}) | | | | | |")
            continue
        md.append(f"| {k} | {c['rule_users']} | {c['curve']['control_logloss']:.6f} / {c['instant']['control_logloss']:.6f} | "
                  f"{fmt_cell(c, 'curve')} | {fmt_cell(c, 'instant')} | {c['instant']['users_better']} / "
                  f"{c['instant']['users_worse']} | {c.get('passes', 'pending')} |")
    md += ["", "Report only:", "", "```", json.dumps(res["report_only"], indent=1), "```"]
    (HERE / "sm208-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:4 + len(res["cells"]) + 2]))
    return 2 if res["verdict"] == "PENDING" else 0


def near(args):
    res, _ = evaluate([ARM])
    if res["verdict"] == "PENDING":
        print(json.dumps({"pending": True}))
        return 2
    m = min(c["margin"] for c in res["cells"].values())
    due = NEAR[0] <= m <= NEAR[1]
    print(json.dumps({"verdict_first_seed": res["verdict"], "tightest_margin": m, "near_window": NEAR, "due": due}))
    print(f"SECOND_SEED={'z22' if due else 'none'}")
    return 0 if due else 1


def selftest(args):
    """SM187's session arm vs SM91s2 (REF, both sets) and SM206's eval-only zero vs SM187 (732 REF) through compare()."""
    want = {("732", "sm187-big-ses", "sm91s2-big-release"): {"curve": -0.018476991546056976, "instant": -0.6097353308557651,
                                                             "ci_instant": [-0.7386006031232689, -0.495756068433717], "users": 716},
            ("decisive", "sm187-big-ses", "sm91s2-big-release"): {"curve": -0.03196675306094132, "instant": -0.4489834781256308,
                                                                  "ci_instant": [-0.5168686361234694, -0.3828852013868165], "users": 765},
            ("732", "sm187z22", "sm187-big-ses"): {"curve": 6.9036, "instant": 3.0285, "ci_instant": [2.8558, 3.2106], "users": 716}}
    out, ok = {}, True
    for (s, arm, ctl), w in want.items():
        rows, bad = load(s)
        c = compare(rows, bad, [label(arm, "REF")], label(ctl, "REF"), 0)
        tol = 1e-9 if arm != "sm187z22" else 5e-5   # SM206's result is rounded to 4 decimals
        good = (c["rule_users"] == w["users"] and abs(c["curve"]["value"] - w["curve"]) <= tol
                and abs(c["instant"]["value"] - w["instant"]) <= tol
                and all(abs(x - y) <= tol for x, y in zip(c["instant"]["ci"], w["ci_instant"])))
        out[f"{arm} vs {ctl} ({s} REF)"] = {"ok": good, "got": {h: c[h]["value"] for h in HEADS} | {"ci_instant": c["instant"]["ci"],
                                                                                                   "users": c["rule_users"]},
                                           "want": w}
        ok &= good
    print(json.dumps({"selftest_ok": ok, "cases": out}, indent=1))
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("report", "near", "selftest"))
    args = p.parse_args()
    return {"report": report, "near": near, "selftest": selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

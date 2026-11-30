#!/usr/bin/env python
"""Big Instant-Only cool-down with session inputs (SM188): read-out (design.md "Rules"). CPU only, numpy; about a minute,
< 2 GB. sm187_report.py with the chain Big Instant-Only (the show-time instant-only big model (SM99)) and SM185's
Instant-Only rule (the curve head is not trained: reported only).

  python sm188_report.py report [--no-auc]   -> sm188-result.json, sm188-result.md; exit 0 decided, 2 pending
  python sm188_report.py selftest            the statistic on SM185's committed Instant-Only rows relabelled reproduces
                                             sm185-result.json's Instant-Only LogLoss changes and verdicts exactly

Statistic (as SM179 / SM181 / SM183 / SM185 / SM187): % = 100 x (sum over users of LogLoss x reviews of the arm / the
same sum of the control - 1), per head (curve = "ahead", instant), REF label w8+s8hx8 on show-time inputs, paired user
bootstrap, 2,000 draws, numpy default_rng(0), 95% CI, on the rule users of each set (a finite row for both models,
equal benchmark sizes).

The session arm sm188-big-ses (SM99's two instant-only epochs from the show-time big model (SM91s2) with the six session
inputs) vs the control = SM99 itself when the control reproduction check G0 passed, otherwise the matched control arm
sm188-big-ctl (pre-approved).
Passes on a set: instant change <= -0.05% with the CI upper bound below 0 (the curve head is not trained: reported).
Verdict: GO (passes on the 732 set and on the Big decisive users), PARTIAL (one set; the main session decides), NO GO.
Pending (exit 2): fewer than 715 rule users on the 732 set or 740 on the Big decisive users (of 765), a non-finite row,
or an integrity check fails (732 set: the control's benchmark sizes equal SM139's REF rows of SM99, at least 600 common
users; the Big decisive users have no earlier Big Instant-Only rows, so only the rule's size equality applies there).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
G = HERE / "gpu"
ROWS = {"732": G / "sm188-rows-732.jsonl", "decisive": G / "sm188-rows-decisive.jsonl"}
SEL = {"732": W / "sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl",
       "decisive": W / "sm185/artifacts/small-model/sm185/gpu/sm185-rows-decisive.jsonl"}
REF_ROWS = {("big", "732"): W / "best-rescore-run/artifacts/small-model/sm139/gpu/sm139-rows-732.jsonl"}
REF_LABEL = {("big", "732"): "sm99-big-inst-e2/w8+s8hx8@e2s-query"}
DECISIVE = HERE / "users-decisive-big.json"   # 765 users of the 2,225 pool outside the 732 pool, ids < 5000 (Big-unseen)
RUN = W / "sm179-run/artifacts/small-model"
SOURCES = {"sm99-big-inst-e1 (release epoch 1)": W / "sm99/artifacts/small-model/sm99-big-inst-e1",
           "sm99-big-inst-e2 (release epoch 2)": W / "sm99/artifacts/small-model/sm99-big-inst-e2"}
CHECK_G0 = {"big": HERE / "check-ctl-sm188.json"}
LABEL = "w8+s8hx8@e2s-query"
HEADS = {"curve": "ahead", "instant": "instant"}
GAIN = -0.05
GUARD = 0.05
DRAWS = 2000
MIN_USERS = {"732": 715, "decisive": 740}
CHAINS = {"big": "Big Instant-Only (SM99)"}
TRACK = "big-inst"
DUMPS = W / "sm188/work/sm188-dump"
BINS = 16384
LOGIT_RANGE = 12.0
AUC_CHUNK = 250
ARGS = None


def g0(chain):
    return json.loads(CHECK_G0[chain].read_text()) if CHECK_G0[chain].exists() else None


def control_tag(chain):
    if not (g0(chain) or {}).get("ok"):
        return f"sm188-{chain}-ctl"
    return "sm99-big-inst-release"


def read_rows(path):
    rows, bad = {}, {}
    if Path(path).exists():
        for raw in open(path, "rb"):
            try:
                r = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if "error" in r:
                continue
            if "benchmark" in r:
                rows.setdefault(r["label"], {})[r["user_id"]] = r
            elif "nonfinite" in r:
                bad.setdefault(r["label"], set()).add(r["user_id"])
    return rows, bad


def finite(r):
    return all(math.isfinite(r["benchmark"][h]["LogLoss"]) for h in HEADS.values())


def sums(rows, users, head):
    h = HEADS[head]
    return np.array([rows[u]["benchmark"][h]["LogLoss"] * rows[u]["benchmark"][h]["size"] for u in users])


def change(a, b, idx):
    value = (a.sum() / b.sum() - 1) * 100
    boot = (a[idx].sum(1) / b[idx].sum(1) - 1) * 100
    return {"value": float(value), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def buckets(rows, users, head):
    out = {}
    for u in users:
        pb = rows[u].get("prior_buckets")
        if not pb or HEADS[head] not in pb["all"]:
            continue
        h = pb["all"][HEADS[head]]
        for i, e in enumerate(pb["edges"]):
            o = out.setdefault(e, [0, 0.0])
            o[0] += h["n"][i]
            o[1] += h["ll"][i]
    return out


def draws_for(n):
    return np.random.default_rng(0).integers(0, n, size=(DRAWS, n))


def auc_exact(y, p):
    from scipy.stats import rankdata
    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_dump(folder, user, tag):
    path = folder / f"{user}_{tag}_{LABEL}.npz"
    if not path.exists():
        return None
    d = np.load(path)
    return d["y"] > 0.5, {"curve": d["p_ahead"].astype(np.float64), "instant": d["p_instant"].astype(np.float64)}


def hist(y, p):
    z = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1))
    b = np.clip(((z + LOGIT_RANGE) / (2 * LOGIT_RANGE) * BINS).astype(np.int64), 0, BINS - 1)
    return (np.bincount(b[y], minlength=BINS).astype(np.float32), np.bincount(b[~y], minlength=BINS).astype(np.float32))


def auc_from_hist(pos, neg):
    below = np.cumsum(neg, 1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def auc_metrics(set_name, ctl_tag, arm_tag, users, idx):
    """Secondary metric (report only): overall (pooled) AUC and within-user AUC per head, arm minus control (SM181's)."""
    folder = DUMPS / set_name
    tags = {"control": ctl_tag, "arm": arm_tag}
    keep, data = [], {}
    for i, u in enumerate(users):
        got = {k: load_dump(folder, u, t) for k, t in tags.items()}
        if any(v is None for v in got.values()):
            continue
        if not np.array_equal(got["control"][0], got["arm"][0]):
            raise SystemExit(f"{set_name}: user {u}: the two dumps have different labels")
        keep.append(i)
        data[u] = got
    if not keep:
        return {"users_with_dumps": 0}
    out = {"users_with_dumps": len(keep), "users_rule": len(users), "bins": BINS, "heads": {}}
    draws = idx if len(keep) == len(users) else draws_for(len(keep))
    us = [users[i] for i in keep]
    for head in HEADS:
        res, per_user, H = {}, {}, {}
        for k in tags:
            ys = [data[u][k][0] for u in us]
            ps = [data[u][k][1][head] for u in us]
            per_user[k] = np.array([auc_exact(y, p) for y, p in zip(ys, ps)])
            hs = [hist(y, p) for y, p in zip(ys, ps)]
            H[k] = (np.stack([h[0] for h in hs]), np.stack([h[1] for h in hs]))
            res[f"{k}_overall_exact"] = auc_exact(np.concatenate(ys), np.concatenate(ps))
            res[f"{k}_within_user"] = float(np.nanmean(per_user[k]))
        res["within_user_users"] = int(np.isfinite(per_user["control"]).sum())
        boot_o, boot_w = [], []
        for s in range(0, DRAWS, AUC_CHUNK):
            d = draws[s:s + AUC_CHUNK]
            counts = np.zeros((len(d), len(us)), dtype=np.float32)
            for j, row in enumerate(d):
                np.add.at(counts[j], row, 1)
            o = {k: auc_from_hist(counts @ H[k][0], counts @ H[k][1]) for k in tags}
            boot_o.append(o["arm"] - o["control"])
            boot_w.append(np.nanmean(per_user["arm"][d], 1) - np.nanmean(per_user["control"][d], 1))
        boot_o, boot_w = np.concatenate(boot_o), np.concatenate(boot_w)
        diff_o = res["arm_overall_exact"] - res["control_overall_exact"]
        diff_w = res["arm_within_user"] - res["control_within_user"]
        res["overall_change"] = {"value": float(diff_o), "ci": [float(np.percentile(boot_o, 2.5)), float(np.percentile(boot_o, 97.5))],
                                 "relative_pct": float(diff_o / res["control_overall_exact"] * 100)}
        res["within_user_change"] = {"value": float(diff_w), "ci": [float(np.percentile(boot_w, 2.5)), float(np.percentile(boot_w, 97.5))],
                                     "relative_pct": float(diff_w / res["control_within_user"] * 100)}
        out["heads"][head] = res
    return out


def one_set(chain, set_name):
    rows, bad = read_rows(ROWS[set_name])
    ctl_tag, arm_tag = control_tag(chain), f"sm188-{chain}-ses"
    lc, la = f"{ctl_tag}/{LABEL}", f"{arm_tag}/{LABEL}"
    ctl, arm = rows.get(lc, {}), rows.get(la, {})
    if not ctl and not arm:
        return None
    common = set(ctl) & set(arm)
    if set_name == "decisive":
        common &= set(json.loads(DECISIVE.read_text())["users"])
    nonfinite = sorted((bad.get(lc, set()) | bad.get(la, set())) | {u for u in common if not (finite(ctl[u]) and finite(arm[u]))})
    users = sorted(u for u in common if u not in nonfinite and all(
        arm[u]["benchmark"][h]["size"] == ctl[u]["benchmark"][h]["size"] for h in HEADS.values()))
    if (chain, set_name) not in REF_ROWS:   # the Big decisive users: no earlier Big rows on them
        integrity = {"what": "no earlier Big rows on these users; the rule's arm-control size equality applies", "ok": True}
        ref, both = {}, []
    else:
        ref, _ = read_rows(REF_ROWS[(chain, set_name)])
        ref = ref.get(REF_LABEL[(chain, set_name)], {})
        both = [u for u in ctl if u in ref]
        bad_size = [u for u in both if any(ctl[u]["benchmark"][h]["size"] != ref[u]["benchmark"][h]["size"] for h in HEADS.values())]
        integrity = {"what": f"control benchmark sizes equal {REF_ROWS[(chain, set_name)].name} ({REF_LABEL[(chain, set_name)]})",
                     "common_users": len(both), "size_mismatch_users": bad_size[:20], "ok": len(both) >= 600 and not bad_size}
    if both and ctl_tag.endswith("-release") and REF_LABEL[(chain, set_name)].endswith(LABEL):   # same model and label: report
        integrity["max_abs_logloss_diff_same_label"] = max((abs(ctl[u]["benchmark"][h]["LogLoss"] - ref[u]["benchmark"][h]["LogLoss"])
                                                            for u in both for h in HEADS.values()), default=None)
    out = {"set": set_name, "control": ctl_tag, "arm": arm_tag, "rule_users": len(users),
           "users_per_label": {"control": len(ctl), "arm": len(arm)}, "nonfinite_users": nonfinite,
           "integrity": integrity, "min_users": MIN_USERS[set_name]}
    out["pending"] = len(users) < MIN_USERS[set_name] or bool(nonfinite) or not integrity["ok"]
    if users:
        idx = draws_for(len(users))
        for h in HEADS:
            out[h] = change(sums(arm, users, h), sums(ctl, users, h), idx)
        out["passes"] = bool(out["instant"]["value"] <= GAIN and out["instant"]["ci"][1] < 0)   # curve: reported only
        out["control_logloss"] = {h: float(sums(ctl, users, h).sum() / sum(ctl[u]["benchmark"][HEADS[h]]["size"] for u in users))
                                  for h in HEADS}
        out["arm_logloss"] = {h: float(sums(arm, users, h).sum() / sum(arm[u]["benchmark"][HEADS[h]]["size"] for u in users))
                              for h in HEADS}
        bc = {}
        for h in HEADS:
            x, c = buckets(arm, users, h), buckets(ctl, users, h)
            bc[h] = {str(e): {"reviews": c[e][0], "change_pct": (x[e][1] / c[e][1] - 1) * 100 if c[e][1] else None}
                     for e in sorted(c) if e in x}
        out["buckets_all_predicted"] = bc
        if not getattr(ARGS, "no_auc", False):
            out["auc_secondary"] = auc_metrics(set_name, ctl_tag, arm_tag, users, idx)
    return out


def training(folder):
    p = folder / "expertium" / TRACK / "result.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return {k: r.get(k) for k in ("review_presentations", "training_seconds", "reviews_per_second", "peak_allocated_mib",
                                  "peak_reserved_mib", "update_offset_end")} | {"resumed": (folder / "resume.json").exists()}


def report(args):
    out = {"label": LABEL, "chains": {}, "g0": {c: g0(c) for c in CHAINS}}
    for chain in CHAINS:
        sets = {s: one_set(chain, s) for s in ROWS}
        sets = {s: v for s, v in sets.items() if v is not None}
        if not sets:
            continue
        c = {"what": CHAINS[chain], "sets": sets}
        c["pending"] = "732" not in sets or any(v["pending"] for v in sets.values())
        passed = [s for s, v in sets.items() if v.get("passes")]
        if "decisive" in sets:
            v = "GO" if len(passed) == 2 else "PARTIAL" if passed else "NO GO"
        else:
            v = ("GO" if passed else "NO GO") + " (732 set only; decisive users not scored)"
        c["verdict"] = v if not c["pending"] else f"pending ({v} on the users so far)"
        tr = {}
        for tag, folder in [(f"sm188-{chain}-{a}-e{e}", RUN / f"sm188-{chain}-{a}-e{e}") for a in ("ses", "ctl") for e in (1, 2)] + list(SOURCES.items()):
            t = training(folder)
            if t:
                tr[tag] = t
        c["training"] = tr
        out["chains"][chain] = c
    pend = [k for k, c in out["chains"].items() if c["pending"]] or ([] if out["chains"] else ["all"])
    out["status"] = "pending" if pend else "decided"
    (HERE / "sm188-result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    f = lambda r: f"{r['value']:+.3f}% [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"  # noqa: E731
    gs = "; ".join(f"{c}: " + ("PASS (the show-time instant-only big model (SM99) is the control)" if (v or {}).get("ok") else "not run" if v is None else "FAIL")
                   for c, v in out["g0"].items())
    md = ["# Big Instant-Only cool-down with session inputs (SM188): result tables", "",
          f"Status: {out['status']}; label REF {LABEL}; control reproduction checks (G0): {gs}.", ""]
    for chain, c in out["chains"].items():
        md.append(f"**{c['what']}: {c['verdict']}**")
    md += ["", "| model | set | control | rule users | curve vs control (reported only) | instant vs control | passes | integrity |",
           "|---|---|---|---|---|---|---|---|"]
    for chain, c in out["chains"].items():
        for s, a in c["sets"].items():
            if "instant" in a:
                md.append(f"| {c['what']} | {s} | {a['control']} | {a['rule_users']} | {f(a['curve'])} | {f(a['instant'])} | "
                          f"{'yes' if a['passes'] else 'no'} | {'OK' if a['integrity']['ok'] else 'FAIL'} |")
            else:
                md.append(f"| {c['what']} | {s} | {a['control']} | 0 | - | - | - | {'OK' if a['integrity']['ok'] else 'FAIL'} |")
    g = lambda r: f"{r['value']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] ({r['relative_pct']:+.3f}%)"  # noqa: E731
    md += ["", "Secondary metric, report only (not part of the rule): AUC, arm minus control, paired user bootstrap.", "",
           "| model | set | head | users | overall AUC control -> arm | overall change | within-user AUC control -> arm | within-user change |",
           "|---|---|---|---|---|---|---|---|"]
    for chain, c in out["chains"].items():
        for s, a in c["sets"].items():
            au = a.get("auc_secondary") or {}
            for h, r in au.get("heads", {}).items():
                md.append(f"| {c['what']} | {s} | {h} | {au['users_with_dumps']} (within-user {r['within_user_users']}) | "
                          f"{r['control_overall_exact']:.4f} -> {r['arm_overall_exact']:.4f} | {g(r['overall_change'])} | "
                          f"{r['control_within_user']:.4f} -> {r['arm_within_user']:.4f} | {g(r['within_user_change'])} |")
    md += ["", "| training folder | reviews | reviews/s | minutes | peak allocated / reserved MiB | update offset end | resumed |",
           "|---|---|---|---|---|---|---|"]
    for chain, c in out["chains"].items():
        for t, r in c["training"].items():
            md.append(f"| {t} | {r['review_presentations'] or 0:,} | {r['reviews_per_second'] or 0:,.0f} | "
                      f"{(r['training_seconds'] or 0) / 60:.1f} | {r['peak_allocated_mib'] or 0:,.0f} / {r['peak_reserved_mib'] or 0:,.0f} | "
                      f"{r['update_offset_end']} | {'yes' if r['resumed'] else 'no'} |")
    (HERE / "sm188-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for line in md[2:2 + 1 + len(out["chains"]) + 1]:
        if line:
            print(line)
    return 2 if pend else 0


def selftest(args):
    """SM185's committed Instant-Only rows relabelled (sm185-io-ctl -> sm99-big-inst-release, sm185-io-ses ->
    sm188-big-ses) through one_set's statistic with SM185's decisive user list; the LogLoss changes, rule users and
    pass flags must equal sm185-result.json's Instant-Only chain exactly. Writes nothing here."""
    import tempfile
    global ROWS, REF_ROWS, CHECK_G0, ARGS, DECISIVE
    ARGS = argparse.Namespace(no_auc=True)
    want = json.loads((W / "sm185/artifacts/small-model/sm185/sm185-result.json").read_text())["chains"]["io"]
    tmp = Path(tempfile.mkdtemp(prefix="sm188-selftest-"))
    names = {"sm185-io-ctl": "sm99-big-inst-release", "sm185-io-ses": "sm188-big-ses"}
    rows = {}
    for set_name, path in SEL.items():
        rows[set_name] = tmp / path.name
        with open(path, encoding="utf-8", errors="replace") as fi, open(rows[set_name], "w", encoding="utf-8") as fo:
            for line in fi:
                for x, y in names.items():
                    line = line.replace(f'"{x}/', f'"{y}/')
                fo.write(line)
    g = tmp / "g0.json"
    g.write_text(json.dumps({"ok": True}))
    ROWS, CHECK_G0, DECISIVE = rows, {"big": g}, W / "sm185/artifacts/small-model/sm185/users-decisive.json"
    REF_ROWS = {("big", "732"): rows["732"]}   # the integrity check is not part of the statistic
    problems, n = [], 0
    for set_name, a in want["sets"].items():
        got = one_set("big", set_name)
        for h in HEADS:
            n += 1
            if got[h] != a[h] or got["rule_users"] != a["rule_users"] or got["passes"] != a["passes"]:
                problems.append(f"{set_name} {h}: {got[h]} vs {a[h]}")
    print(json.dumps({"selftest_ok": not problems and n > 0, "compared": n, "problems": problems}))
    return 0 if not problems and n else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--no-auc", action="store_true", help="skip the AUC (dumps) for a quick look")
    sub.add_parser("selftest")
    global ARGS
    ARGS = p.parse_args()
    return report(ARGS) if ARGS.cmd == "report" else selftest(ARGS)


if __name__ == "__main__":
    sys.exit(main())

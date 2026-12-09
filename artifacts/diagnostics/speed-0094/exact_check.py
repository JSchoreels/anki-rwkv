#!/usr/bin/env python
"""Speed checks 0094 (F22 longer exactness check): the bit-for-bit comparison and the read-out (CPU only).

  python exact_check.py report      -> speed0094-result.json + speed0094-result.md (whatever has finished; exit 0 when
                                       every planned F22 run is present, 2 when some are missing; never invents numbers)
  python exact_check.py selftest    -> the comparators on known cases (exit 0 = all as expected)

Per model, an F22 run (arm N) PASSES when, against its exact reference:
  - every update of the comparison stretch is identical (step, user, offset, reviews, seed, loss, gradient norm,
    curve/instant labels, learning rate; floats compared as exact values), and the run has exactly that many updates
    up to the comparison point;
  - every master.pth tensor and every optimizer.pth tensor/value at the comparison point is identical (torch.equal,
    same dtype and shape), and so are the intermediate snapshots both runs share and their counters / done users.
References: Tiny = the recorded SM183 pass 2 (users-01200 snapshot, first 3,199 updates); Small = the recorded SM185
pass 2 (users-00400, 954 updates) and the exact arm C of this check; Big = SM208's G1 reproduction (sm208-big-ctlcheck,
deterministic) and SM187's epoch (users-00400, 1,958 updates; plus the users-00050..00350 snapshots).
Speed: reviews/s from the update logs over the same updates for both sides (sum of the reviews of updates 1..K-1
divided by the host time between the starts of update 1 and update K), plus result.json reviews/s for complete runs.
"""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exact_run import MODELS, RS179, case, folder, state  # noqa: E402

UPDATE_KEYS = ("step", "user_id", "offset", "reviews", "seed", "loss", "gradient_norm", "curve_labels", "instant_labels", "lr")
SNAP_KEYS = ("progress_users", "updates", "update_offset_end", "review_presentations", "done_users")
NAMES = {"tiny": "six-layer Tiny two-head with session inputs (SM183 recipe)",
         "small": "Small two-head with session inputs (SM185 recipe)",
         "big": "Big two-head with session inputs (SM187 recipe)"}
EPOCH_REVIEWS = {"tiny": 581942724, "small": 581942724, "big": 370292439}   # one pass (8k users) / one Big epoch
REF = {"tiny": RS179 / "sm183-th-ses-p2/expertium/E89-F65e-F77a",
       "small": RS179 / "sm185-th-ses-p2/expertium/E89-F65e-F77a",
       "big": RS179 / "sm208-big-ctlcheck/expertium/big-showtime"}
SM187 = RS179 / "sm187-big-ses/expertium/big-showtime"


def read_updates(c, k=None):
    out = []
    with open(Path(c) / "updates.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if k is not None and len(out) >= k:
                    break
    return out


def cmp_updates(a, b, k):
    """First k updates of a and b, field by field (exact)."""
    n = min(len(a), len(b), k)
    first = None
    for i in range(n):
        fields = [f for f in UPDATE_KEYS if a[i].get(f) != b[i].get(f)]
        if fields:
            first = {"index": i + 1, "step": a[i].get("step"), "user_id": a[i].get("user_id"), "fields": fields,
                     "values": {f: [a[i].get(f), b[i].get(f)] for f in fields}}
            break
    return {"compared": n, "wanted": k, "lengths": [len(a), len(b)],
            "identical": first is None and n == k, "first_difference": first}


def walk(x, y, path, bad, count):
    import torch
    if torch.is_tensor(y):
        count[0] += 1
        if not (torch.is_tensor(x) and x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)):
            bad.append(path)
    elif isinstance(y, dict):
        if not isinstance(x, dict) or set(x) != set(y):
            bad.append(path + " (keys)")
            return
        for k in y:
            walk(x[k], y[k], f"{path}/{k}", bad, count)
    elif isinstance(y, (list, tuple)):
        if not isinstance(x, (list, tuple)) or len(x) != len(y):
            bad.append(path + " (length)")
            return
        for i, (p, q) in enumerate(zip(x, y)):
            walk(p, q, f"{path}[{i}]", bad, count)
    elif x != y and not (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
        bad.append(path)


def cmp_weights(da, db):
    """master.pth + optimizer.pth of two folders (a checkpoint folder or a case folder), tensor by tensor."""
    import torch
    out = {"a": str(da), "b": str(db)}
    for name, kw in (("master", {"weights_only": True}), ("optimizer", {"weights_only": False})):
        pa, pb = Path(da) / f"{name}.pth", Path(db) / f"{name}.pth"
        if not (pa.exists() and pb.exists()):
            out[name] = {"missing": [str(p) for p in (pa, pb) if not p.exists()], "identical": False}
            continue
        x, y = (torch.load(p, map_location="cpu", **kw) for p in (pa, pb))
        bad, count = [], [0]
        walk(x, y, name, bad, count)
        out[name] = {"tensors": count[0], "differing": len(bad), "first": bad[:3], "identical": not bad and count[0] > 0}
        del x, y
    out["identical"] = out["master"]["identical"] and out["optimizer"]["identical"]
    return out


def cmp_snapshot_meta(sa, sb):
    a, b = (json.loads((Path(s) / "snapshot.json").read_text()) for s in (sa, sb))
    diff = [k for k in SNAP_KEYS if a.get(k) != b.get(k)]
    return {"identical": not diff, "differing": diff, "progress_users": b.get("progress_users"), "updates": b.get("updates")}


def log_rate(ups, k):
    """Reviews of updates 1..k-1 over the host time from the start of update 1 to the start of update k."""
    k = min(k, len(ups))
    if k < 2:
        return None
    return sum(u["reviews"] for u in ups[:k - 1]) / (ups[k - 1]["host_started_s"] - ups[0]["host_started_s"])


def result_of(c):
    p = Path(c) / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def compare_run(model, arm, ref, ref_name, extra_snaps=()):
    """One run of this check vs one reference case folder."""
    m = MODELS[model]
    c = case(model, arm)
    k = m["updates"]
    ups = read_updates(c)
    rups = read_updates(ref, k)
    out = {"run": str(c), "reference": ref_name, "reference_folder": str(ref), "updates_in_run": len(ups)}
    out["updates"] = cmp_updates(ups, rups, k)
    target = Path(ref) / "snapshots" / m["target"]
    if m["kind"] == "prefix":
        out["run_has_exact_count"] = len(ups) == k
        res = result_of(c) or {}
        meta = json.loads((target / "snapshot.json").read_text()) if (target / "snapshot.json").exists() else {}
        # a prefix run ends where the reference snapshotted; its final master/optimizer are the comparison point
        out["counters"] = {"identical": res.get("review_presentations") == meta.get("review_presentations")
                           and res.get("update_offset_end") == meta.get("update_offset_end") and res.get("updates") == meta.get("updates"),
                           "run": [res.get("updates"), res.get("update_offset_end"), res.get("review_presentations")],
                           "reference": [meta.get("updates"), meta.get("update_offset_end"), meta.get("review_presentations")]}
        out["final_weights"] = cmp_weights(c, target)
    else:
        mine = c / "snapshots" / m["target"]
        out["run_has_exact_count"] = len(ups) >= k   # the run goes a few updates past the stop point
        out["counters"] = cmp_snapshot_meta(mine, target)
        out["final_weights"] = cmp_weights(mine, target)
    snaps = {}
    for s in extra_snaps:
        a, b = c / "snapshots" / s, Path(ref) / "snapshots" / s
        if (b / "snapshot.json").exists():
            if not (a / "snapshot.json").exists():
                snaps[s] = {"identical": False, "missing": str(a)}
            else:
                w = cmp_weights(a, b)
                meta = cmp_snapshot_meta(a, b)
                snaps[s] = {"identical": w["identical"] and meta["identical"], "weights": w, "counters": meta}
    out["intermediate_snapshots"] = snaps
    out["identical"] = (out["updates"]["identical"] and out["run_has_exact_count"] and out["counters"]["identical"]
                        and out["final_weights"]["identical"] and all(v["identical"] for v in snaps.values()))
    rr = log_rate(rups if len(rups) >= k else read_updates(ref), k)
    out["speed"] = {"run_reviews_per_second_log": log_rate(ups, k), "reference_reviews_per_second_log": rr,
                    "reference_started_utc": (result_of(ref) or {}).get("started_utc"),
                    "run_started_utc": (result_of(c) or {}).get("started_utc")}
    sp = out["speed"]
    if sp["run_reviews_per_second_log"] and rr:
        sp["change_percent"] = 100 * (sp["run_reviews_per_second_log"] / rr - 1)
    return out


def describe_fail(cmpd):
    u = cmpd["updates"]
    if not u["identical"]:
        if u["first_difference"]:
            d = u["first_difference"]
            return f"first differing update {d['index']} (step {d['step']}, user {d['user_id']}, fields {', '.join(d['fields'])})"
        return f"only {u['compared']} of {u['wanted']} updates present"
    for what in ("counters", "final_weights"):
        if not cmpd[what]["identical"]:
            return f"{what} differ ({json.dumps(cmpd[what])[:300]})"
    for s, v in cmpd["intermediate_snapshots"].items():
        if not v["identical"]:
            return f"snapshot {s} differs"
    if not cmpd["run_has_exact_count"]:
        return f"the run has {cmpd['updates_in_run']} updates, expected {MODELS[cmpd.get('model', 'tiny')]['updates']}"
    return "unknown"


def report():
    res = {"models": {}, "missing": []}
    md = ["# Speed checks 0094: F22 longer exactness check", "",
          "F22 = `\"nondeterministic\": true` (`torch.use_deterministic_algorithms(False)`), run tree `wt/speed-run` "
          "(`cd220759`, unchanged). PASS = every update of the stretch (loss, gradient norm, labels, LR, user, offset, "
          "seed) and every master/optimizer tensor at the comparison point identical to the exact reference. "
          "See `design.md`.", "",
          "| Model | Stretch | F22 vs reference | Verdict | First differing update | F22 reviews/s | Reference reviews/s | Change |",
          "|---|---|---|---|---|---|---|---|"]
    snaps_of = {"tiny": ("users-00400", "users-00800"), "small": (), "big": tuple(f"users-{u:05d}" for u in range(50, 400, 50))}
    for model in ("big", "tiny", "small"):
        m = MODELS[model]
        entry = {"name": NAMES[model], "stretch": {"users": m["users"], "updates": m["updates"], "point": m["target"]}, "arms": {}}
        for arm in ("C", "N"):
            entry["arms"][arm] = {"state": state(model, arm)}
        if entry["arms"]["N"]["state"] != "done":
            res["missing"].append(f"{model}-N")
            entry["verdict"] = "NOT RUN" if entry["arms"]["N"]["state"] == "none" else "INCOMPLETE"
            md.append(f"| {NAMES[model]} | {m['users']:,} users, {m['updates']:,} updates | — | {entry['verdict']} | — | — | — | — |")
            res["models"][model] = entry
            continue
        comps = {"N_vs_recorded": compare_run(model, "N", REF[model], "recorded" if model != "big" else "SM208 G1 (sm208-big-ctlcheck)", snaps_of[model])}
        if model == "big":
            comps["N_vs_SM187"] = compare_run(model, "N", SM187, "SM187 epoch", snaps_of[model])
        if entry["arms"]["C"]["state"] == "done":
            comps["C_vs_recorded"] = compare_run(model, "C", REF[model], "recorded", snaps_of[model])
            if m["kind"] == "prefix":
                rc, rn = result_of(case(model, "C")), result_of(case(model, "N"))
                uc, un = read_updates(case(model, "C")), read_updates(case(model, "N"))
                comps["N_vs_C"] = {"updates": cmp_updates(un, uc, m["updates"]),
                                   "same_trained_hash": rc["trained_parameter_sha256"] == rn["trained_parameter_sha256"],
                                   "final_weights": cmp_weights(case(model, "N"), case(model, "C")),
                                   "speed": {"N_result_rps": rn.get("reviews_per_second"), "C_result_rps": rc.get("reviews_per_second"),
                                             "change_percent": 100 * (rn["reviews_per_second"] / rc["reviews_per_second"] - 1),
                                             "N_log_rps": log_rate(un, m["updates"]), "C_log_rps": log_rate(uc, m["updates"])}}
                comps["N_vs_C"]["identical"] = (comps["N_vs_C"]["updates"]["identical"] and comps["N_vs_C"]["same_trained_hash"]
                                                and comps["N_vs_C"]["final_weights"]["identical"])
        for v in comps.values():
            v.setdefault("model", model)
        n_ok = all(v["identical"] for k, v in comps.items() if k.startswith("N_"))
        entry["comparisons"] = comps
        entry["verdict"] = "PASS" if n_ok else "FAIL"
        bad = next((v for k, v in comps.items() if k.startswith("N_") and not v["identical"]), None)
        entry["first_failure"] = None if bad is None else (describe_fail(bad) if "speed" in bad and "counters" in bad else "N vs C differ")
        rn = result_of(case(model, "N")) or {}
        entry["arms"]["N"].update(result_reviews_per_second=rn.get("reviews_per_second"), peak_allocated_mib=rn.get("peak_allocated_mib"),
                                  started_utc=rn.get("started_utc"))
        if entry["arms"]["C"]["state"] == "done":
            rc = result_of(case(model, "C")) or {}
            entry["arms"]["C"].update(result_reviews_per_second=rc.get("reviews_per_second"), peak_allocated_mib=rc.get("peak_allocated_mib"))
        # speed: same-session exact arm when there is one, else the reference's own log over the same updates
        if "N_vs_C" in comps:
            s = comps["N_vs_C"]["speed"]
            fast, slow, ch, ref_label = s["N_result_rps"], s["C_result_rps"], s["change_percent"], "exact arm, same session"
        else:
            s = comps["N_vs_recorded"]["speed"]
            fast, slow, ch = s["run_reviews_per_second_log"], s["reference_reviews_per_second_log"], s.get("change_percent")
            ref_label = f"reference run of {str(s.get('reference_started_utc'))[:10]}, update log"
        entry["speed"] = {"f22_reviews_per_second": fast, "reference_reviews_per_second": slow, "change_percent": ch,
                          "reference": ref_label,
                          "f22_one_epoch_hours": EPOCH_REVIEWS[model] / fast / 3600 if fast else None,
                          "reference_one_epoch_hours": EPOCH_REVIEWS[model] / slow / 3600 if slow else None}
        refs = ", ".join(f"{k.replace('_', ' ')}: {'identical' if v['identical'] else 'DIFFERENT'}" for k, v in comps.items())
        md.append(f"| {NAMES[model]} | {m['users']:,} users, {m['updates']:,} updates | {refs} | **{entry['verdict']}** | "
                  f"{entry['first_failure'] or '—'} | {fast:,.0f} | {slow:,.0f} ({ref_label}) | {ch:+.2f}% |")
        res["models"][model] = entry
    md += ["", "One-epoch time at these speeds (Tiny/Small: one 8k-user pass of 581.9M reviews; Big: one epoch of 370.3M reviews):", ""]
    for model, e in res["models"].items():
        s = e.get("speed")
        if s and s["f22_one_epoch_hours"]:
            md.append(f"- {NAMES[model]}: F22 {s['f22_one_epoch_hours']:.1f} h vs {s['reference_one_epoch_hours']:.1f} h; "
                      f"10 epochs {10 * s['f22_one_epoch_hours']:.1f} h vs {10 * s['reference_one_epoch_hours']:.1f} h.")
    if res["missing"]:
        md += ["", f"Missing F22 runs: {', '.join(res['missing'])}"]
    (HERE / "speed0094-result.json").write_text(json.dumps(res, indent=1) + "\n")
    (HERE / "speed0094-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    for model, e in res["models"].items():
        print(f"SPEED0094 {model}: {e['verdict']}" + (f" ({e['first_failure']})" if e.get("first_failure") else "")
              + (f", F22 {e['speed']['f22_reviews_per_second']:,.0f} vs {e['speed']['reference_reviews_per_second']:,.0f} reviews/s "
                 f"({e['speed']['change_percent']:+.2f}%, {e['speed']['reference']})" if e.get("speed") else ""))
    return 0 if not res["missing"] else 2


def selftest():
    """Known answers: SM208's G1 (pass) at every shared Big snapshot; speed-0093's 100-user prefix runs (F22 and
    exact: identical to SM183's first 251 updates; TF32: differs from update 1); different snapshots differ."""
    out = {}
    snaps = [f"users-{u:05d}" for u in range(50, 450, 50)]
    w = {s: cmp_weights(REF["big"] / "snapshots" / s, SM187 / "snapshots" / s)["identical"] for s in snaps}
    meta = {s: cmp_snapshot_meta(REF["big"] / "snapshots" / s, SM187 / "snapshots" / s)["identical"] for s in snaps}
    u = cmp_updates(read_updates(REF["big"]), read_updates(SM187, 1958), 1958)
    out["big_g1_reproduces"] = {"weights": w, "counters": meta, "updates": u["identical"],
                                "ok": all(w.values()) and all(meta.values()) and u["identical"]}
    rec = read_updates(REF["tiny"], 300)
    s93 = Path("C:/Users/jonat/workspace/wt/speed-run/artifacts/small-model")
    res = {}
    for arm, track, want in (("N", "E89-F65e-F77a-F22", True), ("C", "E89-F65e-F77a", True), ("T", "E89-F65e-F77a-TF32", False)):
        ups = read_updates(s93 / f"speed0093-tiny-{arm}-b1/expertium/{track}")
        c = cmp_updates(ups, rec, len(ups))
        res[arm] = {"updates": len(ups), "identical": c["identical"], "first_difference": c["first_difference"],
                    "ok": c["identical"] == want and (want or c["first_difference"]["index"] == 1)}
    out["prefix_runs_vs_recorded"] = res
    neg = cmp_weights(REF["tiny"] / "snapshots/users-00400", REF["tiny"] / "snapshots/users-00800")
    out["different_snapshots_differ"] = {"master_differing": neg["master"]["differing"], "ok": not neg["identical"]}
    out["log_rate"] = {"tiny_recorded_3199": log_rate(read_updates(REF["tiny"], 3199), 3199),
                       "small_recorded_954": log_rate(read_updates(REF["small"], 954), 954),
                       "big_g1_1958": log_rate(read_updates(REF["big"]), 1958),
                       "big_sm187_1958": log_rate(read_updates(SM187, 1958), 1958)}
    out["all_ok"] = out["big_g1_reproduces"]["ok"] and all(v["ok"] for v in res.values()) and out["different_snapshots_differ"]["ok"]
    (HERE / "selftest-speed0094.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"all_ok": out["all_ok"], "big_g1": out["big_g1_reproduces"]["ok"],
                      "prefix": {k: v["ok"] for k, v in res.items()}, "negative": out["different_snapshots_differ"]["ok"],
                      "log_rate": {k: round(v) for k, v in out["log_rate"].items()}}))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

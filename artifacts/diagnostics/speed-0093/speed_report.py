#!/usr/bin/env python
"""Speed checks 0093 read-out (CPU only): exactness, timing blocks, memory, power, losses -> speed0093-result.{json,md}.

  python speed_report.py            (whatever has finished; missing runs are listed, never invented)
Timing: scripts/r01_replicate_stats.analyse of the main checkout (R01 replicated-block method: per block the trimmed
5-MAD per-update gain of the candidate over the control run of the same block, calibrated SD 1.01%, one-sided 95% lower
bound; "promote" there would only mean "faster", none of these arms is exact except where stated).
"""
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
MAIN = Path("C:/Users/jonat/workspace/anki-rwkv")
sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(HERE))
from speed_run import ARMS, SOURCES, TRACK, folder  # noqa: E402

BLOCKS = {"tiny": int(os.environ.get("TINY_BLOCKS", "6")), "small": int(os.environ.get("SMALL_BLOCKS", "4"))}
NAMES = {"tiny": "six-layer Tiny two-head with session inputs (SM183 recipe)",
         "small": "Small two-head with session inputs (SM185 recipe)"}
ARM_NAMES = {"C": "exact control", "T": "TF32 allowed", "A": "BF16 autocast", "N": "ordinary execution (F22)"}
EPOCH_REVIEWS = 581942724   # one 8k-user epoch (final tier)
ROWS = HERE / "gpu"


def case(model, arm, block):
    return folder(model, arm, block) / "expertium" / ARMS[arm]


def result(c):
    p = c / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def updates(c):
    return [json.loads(l) for l in (c / "updates.jsonl").read_text().splitlines() if l.strip()]


def complete(model, arm, block):
    r = result(case(model, arm, block))
    return r is not None and r.get("status") == "complete"


def power(c):
    s = c / "power_summary.json"
    out = {"mean_power_watts": json.loads(s.read_text()).get("mean_power_watts") if s.exists() else None}
    p = c / "gpu_power.jsonl"
    if p.exists():
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        busy = [r for r in rows if r.get("utilization.gpu", 0) >= 20]
        if busy:
            out["busy_median_watts"] = statistics.median(r["power.draw"] for r in busy)
            out["busy_median_utilization"] = statistics.median(r["utilization.gpu"] for r in busy)
    return out


def train_loss(ups):
    w = [u["curve_labels"] + u["instant_labels"] for u in ups]
    tail = ups[-max(1, len(ups) // 5):]
    tw = [u["curve_labels"] + u["instant_labels"] for u in tail]
    return {"label_weighted_mean": sum(u["loss"] * x for u, x in zip(ups, w)) / sum(w),
            "last_fifth_label_weighted_mean": sum(u["loss"] * x for u, x in zip(tail, tw)) / sum(tw),
            "final_update_loss": ups[-1]["loss"]}


def same_updates(a, b, fields=("user_id", "offset", "reviews", "seed", "loss", "gradient_norm", "curve_labels",
                                "instant_labels", "lr")):
    n = min(len(a), len(b))
    first = next((i for i in range(n) if any(a[i].get(f) != b[i].get(f) for f in fields)), None)
    return {"compared": n, "lengths": [len(a), len(b)], "identical": first is None and len(a) == len(b),
            "first_difference_step": None if first is None else first + 1}


def heldout(model):
    path = ROWS / f"speed0093-heldout-{model}.jsonl"
    if not path.exists():
        return None
    by = {}
    for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        if "benchmark" in r and r.get("benchmark"):
            by.setdefault(r["label"].split("/")[0].rsplit("-", 1)[1], {})[r["user_id"]] = r["benchmark"]
    if "C" not in by:
        return {"note": "control not scored"}
    out = {"users_control": len(by["C"])}
    rng = random.Random(0)
    for arm, rows in by.items():
        users = sorted(set(rows) & set(by["C"]))
        entry = {"users": len(users)}
        for head, key in (("ahead", "curve"), ("instant", "instant")):
            def wmean(src, us):
                s = sum(src[u][head]["LogLoss"] * src[u][head]["size"] for u in us)
                return s / sum(src[u][head]["size"] for u in us)
            c, x = wmean(by["C"], users), wmean(rows, users)
            boots = []
            for _ in range(1000):
                us = [rng.choice(users) for _ in users]
                boots.append(100 * (wmean(rows, us) / wmean(by["C"], us) - 1))
            boots.sort()
            entry[key] = {"control_logloss": c, "arm_logloss": x, "change_percent": 100 * (x / c - 1),
                          "bootstrap_ci95_percent": [boots[25], boots[974]]}
        out[arm] = entry
    return out


def main():
    from scripts.r01_replicate_stats import analyse
    report = {"models": {}, "missing": []}
    md = ["# Speed checks 0093: results", "",
          "Production cool-down path (run tree `wt/speed-run` = `cd220759`), first 100 users of the source pass-2 order, "
          "every arm from the same start weights, optimizer state, LR position, seeds and KD replay targets. "
          "Timing: R01 replicated blocks (trimmed 5-MAD per-update gain vs the control run of the same block, "
          "calibrated SD 1.01%, one-sided 95% lower bound). See `design.md`.", ""]
    for model in ("tiny", "small"):
        src = SOURCES[model]
        src_updates = updates(src / "expertium" / TRACK)
        m = {"name": NAMES[model], "source": str(src), "arms": {}}
        ctl = [b for b in range(1, BLOCKS[model] + 1) if complete(model, "C", b)]
        for arm in ARMS:
            for b in range(1, BLOCKS[model] + 1):
                if not complete(model, arm, b):
                    report["missing"].append(f"{model}-{arm}-b{b}")
        if not ctl:
            report["models"][model] = m
            continue
        c1 = updates(case(model, "C", ctl[0]))
        hashes = {result(case(model, "C", b))["trained_parameter_sha256"] for b in ctl}
        m["control_exactness"] = {
            "control_runs": len(ctl), "distinct_trained_hashes": len(hashes),
            "replicas_identical_updates": all(same_updates(c1, updates(case(model, "C", b)))["identical"] for b in ctl[1:]),
            "anchor_vs_source_first_updates": same_updates(c1, src_updates[:len(c1)])}
        md += [f"## {NAMES[model]}", "",
               f"- Control exactness: {len(ctl)} control runs, {len(hashes)} distinct final weight hash(es); "
               f"replica updates identical: {m['control_exactness']['replicas_identical_updates']}; "
               f"first {len(c1)} updates vs the source run (loss, gradient norm, labels, LR): "
               f"{'identical' if m['control_exactness']['anchor_vs_source_first_updates']['identical'] else 'DIFFERENT at step ' + str(m['control_exactness']['anchor_vs_source_first_updates']['first_difference_step'])}.",
               "", "| Arm | Runs | Reviews/s (geo mean) | Gain vs control, mean [95% t CI] | One-sided lower | Same weights as control | First differing update | Train loss vs control | Peak allocated / reserved MiB | GPU power mean / busy median W |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        cres = result(case(model, "C", ctl[0]))
        closs = train_loss(c1)
        for arm in ARMS:
            done = [b for b in range(1, BLOCKS[model] + 1) if complete(model, arm, b)]
            fail = (HERE / "gpu" / f"fail-{model}-{arm}").exists()
            if not done:
                m["arms"][arm] = {"runs": 0, "failed": fail}
                md.append(f"| {ARM_NAMES[arm]} ({arm}) | 0{' (failed, see gpu/fail-' + model + '-' + arm + ')' if fail else ''} | — | — | — | — | — | — | — | — |")
                continue
            rs = [result(case(model, arm, b)) for b in done]
            ups = updates(case(model, arm, done[0]))
            e = {"runs": len(done), "failed": fail,
                 "reviews_per_second": [r["reviews_per_second"] for r in rs],
                 "geo_mean_reviews_per_second": math.exp(statistics.fmean(math.log(r["reviews_per_second"]) for r in rs)),
                 "peak_allocated_mib": max(r["peak_allocated_mib"] for r in rs),
                 "peak_reserved_mib": max(r["peak_reserved_mib"] for r in rs),
                 "power_block1": power(case(model, arm, done[0])),
                 "float32_matmul_precision": rs[0].get("float32_matmul_precision"),
                 "cuda_matmul_allow_tf32": rs[0].get("cuda_matmul_allow_tf32"),
                 "trained_hashes": sorted({r["trained_parameter_sha256"] for r in rs}),
                 "train_loss": train_loss(ups),
                 "vs_control_updates": same_updates(c1, ups, fields=("user_id", "offset", "reviews", "seed", "loss", "gradient_norm")),
                 "max_abs_loss_difference": max(abs(a["loss"] - b["loss"]) for a, b in zip(c1, ups)),
                 "eta_hours_8k_10_epochs": 10 * EPOCH_REVIEWS / math.exp(statistics.fmean(math.log(r["reviews_per_second"]) for r in rs)) / 3600}
            e["train_loss_change_percent"] = 100 * (e["train_loss"]["label_weighted_mean"] / closs["label_weighted_mean"] - 1)
            e["same_weights_as_control"] = e["trained_hashes"] == [cres["trained_parameter_sha256"]]
            if arm != "C":
                pairs = [b for b in done if b in ctl]
                cases = [case(model, "C", b) for b in pairs] + [case(model, arm, b) for b in pairs]
                if len(pairs) >= 1:
                    e["blocks"] = analyse(cases, reference_track=TRACK, calibrated_sd_percent=1.01).get("blocks")
            m["arms"][arm] = e
            b = e.get("blocks") or {}
            ci = b.get("t_ci95_percent") or [None, None]
            f = lambda v: "—" if v is None else f"{v:+.2f}%"
            md.append(f"| {ARM_NAMES[arm]} ({arm}) | {len(done)} | {e['geo_mean_reviews_per_second']:,.0f} | "
                      + ("(reference)" if arm == "C" else f"{f(b.get('mean_gain_percent'))} [{f(ci[0])}, {f(ci[1])}]")
                      + f" | {'—' if arm == 'C' else f(b.get('one_sided_95_lower_percent'))} | {'yes' if e['same_weights_as_control'] else 'no'} | "
                      f"{e['vs_control_updates']['first_difference_step'] or '—'} | {e['train_loss_change_percent']:+.4f}% | "
                      f"{e['peak_allocated_mib']:,.0f} / {e['peak_reserved_mib']:,.0f} | "
                      f"{e['power_block1'].get('mean_power_watts') or 0:.0f} / {e['power_block1'].get('busy_median_watts') or 0:.0f} |")
        h = heldout(model)
        m["heldout_150_users"] = h
        if h and "C" in h:
            md += ["", "Quick held-out (150 users of the 732 set, fp32, show-time inputs; block-1 checkpoints; review-weighted benchmark LogLoss, change vs the exact control with a user bootstrap 95% CI):", ""]
            for arm in ("T", "A", "N"):
                if arm in h:
                    md.append(f"- {ARM_NAMES[arm]} ({arm}), {h[arm]['users']} users: curve {h[arm]['curve']['change_percent']:+.3f}% "
                              f"[{h[arm]['curve']['bootstrap_ci95_percent'][0]:+.3f}, {h[arm]['curve']['bootstrap_ci95_percent'][1]:+.3f}], "
                              f"instant {h[arm]['instant']['change_percent']:+.3f}% [{h[arm]['instant']['bootstrap_ci95_percent'][0]:+.3f}, "
                              f"{h[arm]['instant']['bootstrap_ci95_percent'][1]:+.3f}]")
        md.append("")
        report["models"][model] = m
    if report["missing"]:
        md += [f"Missing runs: {', '.join(report['missing'])}", ""]
    (HERE / "speed0093-result.json").write_text(json.dumps(report, indent=1) + "\n")
    (HERE / "speed0093-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0 if not report["missing"] else 2


if __name__ == "__main__":
    sys.exit(main())

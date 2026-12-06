"""Instant-ensemble weight for the next-family Tiny pair with the labels-only Tiny Instant-Only (sm204tio), fitted exactly
as rc-next-family/work/ens/ens_report.py fitted 0.72 for (sm197tth, sm189tio) and SM160 / SM170 fitted 0.69 on SM130
(export-instant-lo; only the Instant-Only model, its tag and the data folder changed).

Imports SM160's own report module (wt/sm160/.../sm160_report.py, unedited) and swaps only the models:
  two-head = six-layer Tiny two-head with session inputs (SM183) + one extra pass, SM197 tag `tth-ctl` (fork key sm197tth)
  Instant-Only = six-layer Tiny Instant-Only with session inputs cooled down without the teacher, SM204 arm I tag
  `io-lo` (fork key sm204tio)
Label T24 (w8+lr2.16.4q8x8@e2s-query, the shipped Tiny format). Fit: grid 0.00..1.00 step 0.01, minimum summed
per-review instant LogLoss of E(w) = sigmoid(w logit p_IO + (1-w) logit p_TH) on the 100 training users of
users-wfit.json (held out from every Tiny training tier: checked below). Evaluation: the 732 fit list (723 users),
D = % of E(w_fit) vs the Instant-Only model alone, paired user bootstrap 2,000 draws seed 0; SM160's go rule
(D <= -0.05% and CI upper < 0, >= 715 users, dumps reproduce rows within 2e-6).
Extra checks: the new 732 rows reproduce SM197's tth-ctl and SM204's io-lo T24 rows (instant and ahead benchmark
LogLoss within 1.5e-6); D of the old weights 0.69 (SM170) and 0.72 (the sm189tio pair) on the new pair (report only).
Usage: python ens_report.py fit | report
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np

import os
HERE = Path(os.environ.get("ENS_DIR", "C:/Users/jonat/workspace/rc-instant-lo/work/ens"))   # data (dumps are dataset-derived: outside the repo)
SRC = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
spec = importlib.util.spec_from_file_location("sm160_report", W / "sm160/artifacts/small-model/sm160/sm160_report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
R.SIZES = {"Tiny": ("tth-ctl", "io-lo")}
R.NAMES = {"tth-ctl": "six-layer Tiny two-head with session inputs (SM183) + one extra pass (sm197tth)",
           "io-lo": "six-layer Tiny Instant-Only with session inputs cooled down without the teacher (SM204 arm I, sm204tio)"}
NAME = "T24"
DUMP = HERE / "dump"
ROWS_WFIT, ROWS_732 = HERE / "rows-wfit.jsonl", HERE / "rows-732.jsonl"
WFIT_JSON = HERE / "wfit-T24.json"
USERS_WFIT = json.loads((SRC / "users-wfit.json").read_text())["users"]
USERS_732 = json.loads(R.USERS732.read_text())["users"]
REFROWS = {"tth-ctl": W / "sm197/artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl",
           "io-lo": W / "sm204/artifacts/small-model/sm204/gpu/sm204-rows-732.jsonl"}
OLD_W = 0.69


def heldout_check():
    t = json.load(open("C:/Users/jonat/workspace/anki-rwkv/artifacts/accuracy/tiers.json"))["tiers"]
    train = set()
    for tier in t.values():
        train |= set(tier.get("train_users", []))
    return {"wfit_users": len(USERS_WFIT), "in_any_train_tier": len(set(USERS_WFIT) & train),
            "in_732": len(set(USERS_WFIT) & set(USERS_732)),
            "in_final_test": len(set(USERS_WFIT) & set(t["final"]["final_test_users"]))}


def repro_check():
    new = R.read_rows(ROWS_732)
    out = {}
    for tag, path in REFROWS.items():
        lab = R.lab(NAME, tag)
        old = R.read_rows(path).get(lab, {})
        a = new.get(lab, {})
        worst, n = 0.0, 0
        for u in set(a) & set(old):
            if "benchmark" in a[u] and "benchmark" in old[u]:
                for h in ("instant", "ahead"):
                    worst = max(worst, abs(a[u]["benchmark"][h]["LogLoss"] - old[u]["benchmark"][h]["LogLoss"]))
                n += 1
        out[tag] = {"users_compared": n, "max_abs_diff": worst, "ok": n >= 715 and worst <= 1.5e-6}
    return out


def fit():
    rc = R.fit_cmd(NAME, folder=DUMP / "wfit", rows_path=ROWS_WFIT, users=USERS_WFIT, out=WFIT_JSON)
    return rc


def report():
    wfit = json.loads(WFIT_JSON.read_text())
    res = R.evaluate(NAME, wfit["sizes"], folder=DUMP / "e732", rows_path=ROWS_732, users=USERS_732)["Tiny"]
    # the old SM170 weight on the new pair (report only)
    rows = R.read_rows(ROWS_732)
    sums, *_ = R.collect(DUMP / "e732", rows, USERS_732, NAME, "Tiny")
    us = sorted(sums)
    if us:
        k = int(round(OLD_W * 100))
        res["D_old_w_069"] = R.boot([sums[u]["logit"][k] for u in us], [sums[u]["io"] for u in us])
        res["D_old_w_072"] = R.boot([sums[u]["logit"][72] for u in us], [sums[u]["io"] for u in us])
        io = sum(sums[u]["io"] for u in us)
        n = sum(sums[u]["n"] for u in us)
        kl = int(round(res["w_fit"] * 100))
        res["logloss"] = {"io_alone": io / n, "th_alone": sum(sums[u]["th"] for u in us) / n,
                          "ensemble_w_fit": sum(sums[u]["logit"][kl] for u in us) / n,
                          "ensemble_w_069": sum(sums[u]["logit"][k] for u in us) / n}
    doc = {"label": R.lab(NAME, "<tag>"), "models": R.NAMES, "wfit": wfit["sizes"]["Tiny"], "e732": res,
           "heldout": heldout_check(), "repro_vs_committed_rows": repro_check(),
           "valid": None}
    doc["valid"] = bool(res.get("rows_ok") and res.get("coverage_ok") and all(v["ok"] for v in doc["repro_vs_committed_rows"].values())
                        and doc["heldout"]["in_any_train_tier"] == 0)
    (HERE / "ens-result.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    d = res.get("D_fit", {})
    print(f"[ens] Tiny next pair (sm197tth + sm204tio): w_fit {res.get('w_fit')} (oracle {res.get('w_oracle')}), D vs Instant-Only alone "
          f"{d.get('value', float('nan')):+.4f}% CI {d.get('ci')} on {res.get('users')} users; go={res.get('go')}; valid={doc['valid']}")
    return 0 if doc["valid"] else 3


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "heldout":
        print(json.dumps(heldout_check())); sys.exit(0)
    sys.exit({"fit": fit, "report": report}[cmd]())

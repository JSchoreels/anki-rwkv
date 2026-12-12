"""SM219: instant-ensemble weight for the new Tiny pair (the SM217 recall-weighted models: two-head `sm217tth` = SM217
seed b of arm thk2, tag thk2b; Instant-Only `sm217tio` = SM217 seed b of arm tk0, tag tk0b), fitted exactly as
wt/sm214 ens/ens_report.py fitted 0.66 for (sm209tth, sm204tio) (D-1210-03) and export-instant-lo fitted 0.70 for
(sm197tth, sm204tio) (D-1208-02). Only the two models, their tags, the data folder, the row sources and the comparison
with the shipped ensemble changed.

Imports SM160's own report module (wt/sm160/.../sm160_report.py, unedited) and swaps only the models.
Label T24 (w8+lr2.16.4q8x8@e2s-query, the shipped Tiny format). Fit: grid 0.00..1.00 step 0.01, minimum summed
per-review instant LogLoss of E(w) = sigmoid(w logit p_IO + (1-w) logit p_TH) on the 100 training users of
users-wfit.json (= SM160's; held out from every Tiny training tier: checked below), before any 732 ensemble row.
Evaluation: the 732 fit list (723 users), D = % of E(w_fit) vs the Instant-Only model alone, paired user bootstrap 2,000
draws seed 0; SM160's go rule (D <= -0.05% and CI upper < 0, >= 715 users, dumps reproduce rows within 2e-6) = E2.
E1 validity: rows_ok, coverage_ok, no wfit user in a training tier, and the 732 T24 rows of this run (the trunks written
back by the head training) reproduce SM217's committed T24 rows of thk2b / tk0b (instant and ahead LogLoss within
1.5e-6, >= 715 users).
E3 (the product): the new ensemble at w_fit vs the SHIPPED Tiny RWKV-Instant ensemble (sm204tio + sm209tth at 0.66,
SM214's 732 T24 dumps in wt/sm214/work/ens), per-review sums on the users where all four dumps exist with identical
review sets and labels; same bootstrap. Report only: the new pair at 0.66 and 0.70, the oracle w, the new two-head
alone vs sm209tth alone.
Usage: python ens_report.py fit | report | heldout | selftest
"""
import importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(os.environ.get("ENS_DIR", "C:/Users/jonat/workspace/wt/sm219/work/ens"))   # data (dumps: dataset-derived, never committed)
SRC = Path(__file__).resolve().parent
G = SRC.parent / "gpu"
W = Path("C:/Users/jonat/workspace/wt")
REPO = "C:/Users/jonat/workspace/anki-rwkv"
spec = importlib.util.spec_from_file_location("sm160_report", W / "sm160/artifacts/small-model/sm160/sm160_report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
TH_TAG, IO_TAG = "thk2b", "tk0b"
R.SIZES = {"Tiny": (TH_TAG, IO_TAG)}
R.NAMES = {TH_TAG: "six-layer Tiny two-head sm209tth + recall-weighted extra pass K 0.2, curve weight 2, seed 2026 "
                   "(SM217 seed b of arm thk2, sm217tth)",
           IO_TAG: "six-layer Tiny Instant-Only sm204tio + binary-recall-loss extra pass K 0, seed 2026 "
                   "(SM217 seed b of arm tk0, sm217tio)"}
NAME = "T24"
DUMP = HERE / "dump"
DUMP_732 = Path(os.environ.get("ENS_DUMP_732", DUMP / "e732"))
ROWS_WFIT = HERE / "rows-wfit.jsonl"
ROWS_732 = Path(os.environ.get("ENS_ROWS_732", G / "sm219-rows-732.jsonl"))
WFIT_JSON = HERE / "wfit-T24.json"
USERS_WFIT = json.loads((SRC / "users-wfit.json").read_text())["users"]
USERS_732 = json.loads(R.USERS732.read_text())["users"]
SM217 = "d58f58a0"                                   # origin/sm217 at the SM217 read-out (committed rows of thk2b, tk0b)
REFROWS = f"{SM217}:artifacts/small-model/sm217/gpu/sm217-rows-732.jsonl"
# the shipped Tiny RWKV-Instant ensemble (D-1210-03): sm209tth (x2) + sm204tio (io-lo) at 0.66, SM214's 732 T24 dumps
SHIP_DIR = W / "sm214/work/ens/dump/e732"
SHIP_TH, SHIP_IO, SHIP_W = "x2", "io-lo", 0.66
MIN_ENS, TOL_REPRO, GAIN = 715, 1.5e-6, -0.02


def git_rows(ref):
    raw = subprocess.run(["git", "-C", REPO, "show", ref], capture_output=True, check=True).stdout.decode("utf-8")
    out = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "label" in r and "user_id" in r:
            out.setdefault(r["label"], {})[r["user_id"]] = r
    return out


def heldout_check():
    t = json.load(open("C:/Users/jonat/workspace/anki-rwkv/artifacts/accuracy/tiers.json"))["tiers"]
    train = set()
    for tier in t.values():
        train |= set(tier.get("train_users", []))
    return {"wfit_users": len(USERS_WFIT), "in_any_train_tier": len(set(USERS_WFIT) & train),
            "in_732": len(set(USERS_WFIT) & set(USERS_732)),
            "in_final_test": len(set(USERS_WFIT) & set(t["final"]["final_test_users"]))}


def repro_check(rows_path=None):
    new = R.read_rows(rows_path or ROWS_732)
    old_all = git_rows(REFROWS)
    out = {}
    for tag in (TH_TAG, IO_TAG):
        lab = R.lab(NAME, tag)
        old, a = old_all.get(lab, {}), new.get(lab, {})
        worst, n = 0.0, 0
        for u in set(a) & set(old):
            if "benchmark" in a[u] and "benchmark" in old[u]:
                for h in ("instant", "ahead"):
                    worst = max(worst, abs(a[u]["benchmark"][h]["LogLoss"] - old[u]["benchmark"][h]["LogLoss"]))
                n += 1
        out[tag] = {"users_compared": n, "max_abs_diff": worst, "ok": n >= MIN_ENS and worst <= TOL_REPRO,
                    "source": f"{REFROWS} {lab}"}
    return out


def fit():
    return R.fit_cmd(NAME, folder=DUMP / "wfit", rows_path=ROWS_WFIT, users=USERS_WFIT, out=WFIT_JSON)


def _load(folder, user, tag):
    f = R.dump_file(folder, user, R.lab(NAME, tag))
    if not f.exists():
        return None
    z = np.load(f)
    return np.asarray(z["y"], dtype=np.float64), np.asarray(z["p_instant"]), np.asarray(z["review_th"])


def vs_shipped(w_new, new_dir=None):
    """E3: the new pair at w_new (and, report only, at 0.66 / 0.70) vs the shipped pair at 0.66; per-user summed
    per-review LogLoss on the users with all four dumps (identical review sets and labels)."""
    new_dir = Path(new_dir or DUMP_732)
    ws = sorted({round(w_new, 2), 0.66, 0.70})
    kept, ship, ship_io, new, th_new, th_ship = [], [], [], {w: [] for w in ws}, [], []
    for u in USERS_732:
        ds = [_load(new_dir, u, TH_TAG), _load(new_dir, u, IO_TAG), _load(SHIP_DIR, u, SHIP_TH), _load(SHIP_DIR, u, SHIP_IO)]
        if any(d is None for d in ds):
            continue
        if not all(np.array_equal(d[2], ds[0][2]) and np.array_equal(d[0], ds[0][0]) for d in ds):
            raise SystemExit(f"[sm219-ens] review sets differ: user {u}")
        y = ds[0][0]
        lt, li, st, si = (R.logit(d[1]) for d in ds)
        ship.append(R.loss_vec(y, R.sigmoid(SHIP_W * si + (1 - SHIP_W) * st)).sum())
        ship_io.append(R.loss_vec(y, ds[3][1]).sum())
        for w in ws:
            new[w].append(R.loss_vec(y, R.sigmoid(w * li + (1 - w) * lt)).sum())
        th_new.append(R.loss_vec(y, ds[0][1]).sum())
        th_ship.append(R.loss_vec(y, ds[2][1]).sum())
        kept.append(u)
    if len(kept) < MIN_ENS:
        return {"available": False, "users": len(kept)}
    res = {"available": True, "users": len(kept), "w_new": round(w_new, 2), "shipped_w": SHIP_W,
           "new_at_w_fit_vs_shipped": R.boot(new[round(w_new, 2)], ship),
           "new_at_0.66_vs_shipped": R.boot(new[0.66], ship), "new_at_0.70_vs_shipped": R.boot(new[0.70], ship),
           "shipped_vs_sm204tio_alone": R.boot(ship, ship_io),
           "new_th_alone_vs_sm209tth_alone": R.boot(th_new, th_ship)}
    d = res["new_at_w_fit_vs_shipped"]
    res["E3_go"] = bool(d["value"] <= GAIN and d["ci"][1] < 0)
    return res


def report():
    wfit = json.loads(WFIT_JSON.read_text())
    res = R.evaluate(NAME, wfit["sizes"], folder=DUMP_732, rows_path=ROWS_732, users=USERS_732)["Tiny"]
    rows = R.read_rows(ROWS_732)
    sums, *_ = R.collect(DUMP_732, rows, USERS_732, NAME, "Tiny")
    us = sorted(sums)
    ship = {"available": False}
    if us:
        res["D_w_066"] = R.boot([sums[u]["logit"][66] for u in us], [sums[u]["io"] for u in us])
        res["D_w_070"] = R.boot([sums[u]["logit"][70] for u in us], [sums[u]["io"] for u in us])
        io = sum(sums[u]["io"] for u in us)
        n = sum(sums[u]["n"] for u in us)
        kl = int(round(res["w_fit"] * 100))
        res["logloss"] = {"io_alone": io / n, "th_alone": sum(sums[u]["th"] for u in us) / n,
                          "ensemble_w_fit": sum(sums[u]["logit"][kl] for u in us) / n,
                          "ensemble_w_066": sum(sums[u]["logit"][66] for u in us) / n}
        ship = vs_shipped(res["w_fit"])
    doc = {"label": R.lab(NAME, "<tag>"), "models": R.NAMES, "wfit": wfit["sizes"]["Tiny"], "e732": res,
           "heldout": heldout_check(), "repro_vs_committed_rows": repro_check(), "vs_shipped_ensemble": ship,
           "valid": None}
    doc["valid"] = bool(res.get("rows_ok") and res.get("coverage_ok") and all(v["ok"] for v in doc["repro_vs_committed_rows"].values())
                        and doc["heldout"]["in_any_train_tier"] == 0)
    (HERE / "ens-result.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    d = res.get("D_fit", {})
    c = ship.get("new_at_w_fit_vs_shipped", {})
    print(f"[ens] Tiny new pair (sm217tth + sm217tio): w_fit {res.get('w_fit')} (oracle {res.get('w_oracle')}), D vs Instant-Only alone "
          f"{d.get('value', float('nan')):+.4f}% CI {d.get('ci')} on {res.get('users')} users; E2 go={res.get('go')}; valid={doc['valid']}; "
          f"vs the shipped ensemble {c.get('value', float('nan')):+.4f}% CI {c.get('ci')} (E3 go={ship.get('E3_go')})")
    return 0 if doc["valid"] else 3


def selftest():
    """CPU, before launch: on SM217's own 732 T24 dumps and committed rows (stand-ins for this run's), the E3 code gives
    SM217's tk0b + thk2b vs the shipped ensemble at 0.66 (-0.0356% [-0.0424, -0.0290], 723 users), the shipped pair vs
    sm204tio alone gives SM214's -0.0909%, and the reproduction check of the committed rows against themselves is 0."""
    s = vs_shipped(0.66, new_dir=W / "sm217/work/sm217-dump/e732")
    d, b = s["new_at_0.66_vs_shipped"], s["shipped_vs_sm204tio_alone"]
    rep = {}
    tmp = HERE / "selftest-rows-732.jsonl"
    HERE.mkdir(parents=True, exist_ok=True)
    raw = subprocess.run(["git", "-C", REPO, "show", REFROWS], capture_output=True, check=True).stdout
    tmp.write_bytes(raw)
    rep = repro_check(tmp)
    tmp.unlink()
    ok = (s["users"] == 723 and abs(d["value"] - -0.0356) < 6e-5 and abs(d["ci"][0] - -0.0424) < 6e-5
          and abs(d["ci"][1] - -0.0290) < 6e-5 and abs(b["value"] - -0.0909) < 6e-5
          and all(v["ok"] and v["max_abs_diff"] == 0.0 and v["users_compared"] == 723 for v in rep.values()))
    out = {"ok": ok, "users": s["users"], "sm217_pair_vs_shipped_at_066": d, "shipped_vs_sm204tio": b,
           "new_th_alone_vs_sm209tth_alone": s["new_th_alone_vs_sm209tth_alone"], "repro_self": rep}
    print(json.dumps(out, default=float))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "heldout":
        print(json.dumps(heldout_check())); sys.exit(0)
    sys.exit({"fit": fit, "report": report, "selftest": selftest}[cmd]())

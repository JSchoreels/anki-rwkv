"""Paired Tiny filtered recipe report. Read design.md for the registered tests."""
import importlib.util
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
TR = HERE.parents[2] / "work/sm226-train"
RS = W / "sm226-run/artifacts/small-model"
RS1 = W / "sm179-run/artifacts/small-model"
DUMP_NEW = HERE.parents[2] / "work/sm226-dump/e732"
DUMP_217 = W / "sm217/work/sm217-dump/e732"       # SM217's 732 T24 dumps (tk0b = sm217tio, thk2b = sm217tth)
DUMP_214 = W / "sm214/work/ens/dump/e732"         # SM214's 732 T24 dumps of sm204tio (io-lo) and sm209tth (x2)
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
E2S = "@e2s-query"
TOL_DUMP = 2e-6       # dump-recomputed LogLoss vs the row (rows store 6 decimals)
GAIN = -0.02          # free change (D-1202-01 / D-1202-07)
GUARD_CE4 = 0.5       # 4-class CE no worse than +0.5% vs sm204tio (732 REF, point): SM217's guard, same base
GUARD_GRADE = 1.0     # grade-given-pass part no worse than +1.0% vs sm204tio (732 REF, point)
STOP_RULE = -0.05     # D-1207-01
WEIGHT = 0.68         # the shipped Tiny instant-ensemble weight of (sm217tio, sm217tth) (SM219)
SETS = (("732_ref", "732", REF), ("732_t24", "732", T24), ("decisive_ref", "decisive", REF))
# committed rows: model -> (branch, file stem, tag)
COMMITTED = {"sm217tio": ("sm217", "sm217", "tk0b"), "sm217tth": ("sm217", "sm217", "thk2b"),
             "sm204tio": ("sm204", "sm204", "io-lo"), "sm209tth": ("sm209", "sm209", "x2"),
             "tk0b": ("sm217", "sm217", "tk0b"), "thk2b": ("sm217", "sm217", "thk2b")}
DUMP_TAG = {"sm217tio": (DUMP_217, "tk0b"), "sm217tth": (DUMP_217, "thk2b"), "tk0b": (DUMP_217, "tk0b"),
            "thk2b": (DUMP_217, "thk2b"), "sm204tio": (DUMP_214, "io-lo"), "sm209tth": (DUMP_214, "x2")}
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
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r   # the last row wins (OOM retries)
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
        p = G / f"sm226-rows-{s}.jsonl"
        _cache[key] = parse(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _cache[key]


REVISIONS = {"sm217": "d58f58a08b9f69fe5038256b47040399615c8f20",
             "sm204": "d8dc7b5059e310cb003cb201e74a79163e924423",
             "sm209": "17b91ad85e84119c4038c90f42f9bdbeb39d6c8f"}


def rows(who, s, label):
    if who in COMMITTED:
        b, stem, tag = COMMITTED[who]
        return source(f"{REVISIONS[b]}:artifacts/small-model/{b}/gpu/{stem}-rows-{s}.jsonl").get(f"{tag}/{label}", {})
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


def compare(arm, ctl, s, label, head="instant", target=None):
    """target: the model whose scored users define the rule users (default: the reference ctl)."""
    a_rows, c_rows = rows(arm, s, label), rows(ctl, s, label)
    t_rows = rows(target or ctl, s, label)
    want = sorted(u for u in t_rows if finite(t_rows[u], head))
    users = sorted(u for u in want if u in a_rows and u in c_rows and finite(a_rows[u], head)
                   and finite(c_rows[u], head) and ll_n(a_rows[u], head)[1] == ll_n(c_rows[u], head)[1])
    nonfinite = sorted(u for u in a_rows if not finite(a_rows[u], head) and u in want)
    out = {"rule_users": len(users), "target_users": len(want), "missing_users": sorted(set(want) - set(users)),
           "nonfinite_users": nonfinite, "pending": len(users) < len(want) or not want or bool(nonfinite)}
    if not users:
        return out
    a = [ll_n(a_rows[u], head)[0] * ll_n(a_rows[u], head)[1] for u in users]
    c = [ll_n(c_rows[u], head)[0] * ll_n(c_rows[u], head)[1] for u in users]
    n = sum(ll_n(a_rows[u], head)[1] for u in users)
    out.update(boot(a, c))
    out["mean_user_logloss"] = {m: float(np.mean([ll_n(rr[u], head)[0] for u in users]))
                               for m, rr in [(arm, a_rows), (ctl, c_rows)]}
    out["matched_grade_counts"] = all(a_rows[u].get("instant_labels", 0) > 0 and
                                      a_rows[u]["instant_labels"] == c_rows[u].get("instant_labels")
                                      for u in users)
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


def gains(sets):
    return all(c.get("pct") is not None and c["pct"] <= GAIN and c["ci"][1] < 0 for c in sets.values())


def pending(sets):
    return any(c["pending"] for c in sets.values())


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
    """Per-user dump LogLoss vs the model's T24 row (732 set) within TOL_DUMP."""
    rr = rows(model, "732", T24)
    worst, n, missing = 0.0, 0, []
    for u, r in rr.items():
        if not finite(r):
            continue
        d = dump_p(model, u)
        if d is None:
            missing.append(u)
            continue
        y, p, _ = d
        if not np.isfinite(p).all() or len(y) != r["benchmark"]["instant"]["size"]:
            return {"ok": False, "error": f"dump size != row size, user {u}"}
        worst = max(worst, abs(float(R160.loss_vec(y, p).mean()) - r["benchmark"]["instant"]["LogLoss"]))
        n += 1
    return {"users": n, "missing_dump": missing, "max_abs": worst, "ok": n > 0 and not missing and worst <= TOL_DUMP}


def ens_sums(pairs, w, users=None):
    """Per-user summed per-review LogLoss of E(w) for every (io, th) pair, on the users where every model of every
    pair has a dump with identical review sets; also each model alone."""
    users = users if users is not None else json.loads(USERS732.read_text())["users"]
    models = sorted({m for pr in pairs for m in pr})
    out, kept, alone = {pr: [] for pr in pairs}, [], {m: [] for m in models}
    skipped = []
    for u in users:
        ds = {m: dump_p(m, u) for m in models}
        if any(d is None for d in ds.values()):
            skipped.append(u)
            continue
        ref = next(iter(ds.values()))
        if not all(np.array_equal(d[2], ref[2]) and np.array_equal(d[0], ref[0]) for d in ds.values()):
            raise SystemExit(f"[sm226] review sets differ: user {u}")
        y = ref[0]
        lg = {m: R160.logit(ds[m][1]) for m in models}
        for pr in pairs:
            io, th = pr
            out[pr].append(R160.loss_vec(y, R160.sigmoid(w * lg[io] + (1 - w) * lg[th])).sum())
        for m in models:
            alone[m].append(R160.loss_vec(y, ds[m][1]).sum())
        kept.append(u)
    return kept, skipped, {k: np.asarray(v) for k, v in out.items()}, {k: np.asarray(v) for k, v in alone.items()}


COMMITTED["confirmation"]=("sm223","sm223","rk2x")
REVISIONS["sm223"]="d53c532f88f1822eee3ca47d1ac58976c3ea56a1"
DUMP_TAG["confirmation"]=(Path("C:/Users/jonat/.codex/worktrees/sm223/anki-rwkv/work/sm223-dump/e732"),"rk2x")

def compare_all(a,b):
    data={}
    for key,s,label in SETS:
        c=compare(a,b,s,label,target="sm217tio")
        assert not c["pending"] and c["matched_grade_counts"] and c["rule_users"]==(761 if s=="decisive" else 723)
        data[key]=c
    return data

def report():
    models=["mixx","stockx","sm217tio","confirmation"]
    checks={m:dump_check(m) for m in models+["sm217tth"]}
    assert all(r["ok"] and r["users"]>=723 for r in checks.values())
    pairs=[(m,"sm217tth") for m in models]
    users=[u for u,r in rows("sm217tio","732",T24).items() if finite(r)]
    kept,miss,sums,_=ens_sums(pairs,WEIGHT,sorted(users))
    assert len(kept)==723 and not miss
    sizes=np.array([len(dump_p("sm217tio",u)[0]) for u in kept])
    def metrics(a,b):
        data=compare_all(a,b)
        x,y=sums[a,"sm217tth"],sums[b,"sm217tth"]
        data["pair"]=dict(boot(x,y),users=len(kept),weight=WEIGHT,mean_user_logloss=[float((v/sizes).mean()) for v in (x,y)],
                          weighted_logloss=[float(v.sum()/sizes.sum()) for v in (x,y)])
        return data
    matched=metrics("mixx","stockx")
    grades=matched["732_ref"]
    before=compare("mix","stock","732",REF,target="sm217tio")
    assert not before["pending"] and before["rule_users"]==723 and before["matched_grade_counts"]
    def guards(arm):
        stock=compare(arm,"sm204tio","732",REF,target="sm217tio")
        assert not stock["pending"] and stock["matched_grade_counts"] and stock["rule_users"]==723
        ref=metrics(arm,"sm217tio")
        ok=gains(ref) and stock["rating_ce4"]["pct"]<=.5 and stock["grade_given_pass"]["pct"]<=1
        return dict(ok=ok,stock=stock,reference=ref)
    controls={a:guards(a) for a in ("stockx","mixx")}
    grade_control=compare("mixx","stock","732",REF,target="sm217tio")
    assert not grade_control["pending"] and grade_control["matched_grade_counts"] and grade_control["rule_users"]==723
    grade_ok=grade_control["rating_ce4"]["pct"]<=GUARD_CE4 and grade_control["grade_given_pass"]["pct"]<=GUARD_GRADE
    best=boot(sums["mixx","sm217tth"],sums["confirmation","sm217tth"])
    passed=gains(matched) and grade_ok and controls["mixx"]["ok"]
    extra={}
    train={}
    for a in ["stock","mix"]:
        e=compare(a+"x",a,"732",REF,target="sm217tio")
        assert e["rule_users"]==723 and e["matched_grade_counts"] and not e["pending"]
        extra[a]=e
        for tag in [f"sm226-{a}-p1",f"sm226-{a}-p2",f"sm226-{a}x"]:
            d=TR/tag if tag.endswith("x") else RS/tag/"expertium/E89-F65e-F77a"
            r=json.loads((d/"result.json").read_text())
            train[tag]={k:r[k] for k in ("reviews_per_second","training_seconds","peak_allocated_mib","status")}
            train[tag]["reviews"]=r.get("reviews",r.get("review_presentations"))
    minutes=[json.loads(line) for line in (G/"gpu-minutes.jsonl").read_text().splitlines()]
    result=dict(verdict="PASS for review" if passed else "NO GO",matched=matched,before=before,extra=extra,
                absolute=controls,grade_control=grade_control,grade_ok=grade_ok,matched_ok=gains(matched),vs_confirmation_pair=best,dumps=checks,training=train,
                gpu_minutes=sum(t["minutes"] for t in minutes),minutes_by_step=minutes)
    (G/"readout-sm226.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result["verdict"])

if __name__=="__main__":
    report()

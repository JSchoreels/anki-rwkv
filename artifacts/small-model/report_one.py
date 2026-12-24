"""Read-out for SM242 (small) and SM243 (tiny): the arm against its control and, for Small, the app's model (SM113).
Usage: report_one.py small|small-b|tiny|nearby [arm folder tag]. Pooled = equal weight per answer; 95% paired user bootstrap."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; D = Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/factory-page/codex/approved")
size = sys.argv[1]; second = size.endswith("-b"); near = size == "nearby"; size = "small" if near else size.replace("-b", "")
ctl, arm = {"small": ((D / "SM238-SCORE", "SM238-NONE"), (H / "sm242/score", "SM242-MIX")), "tiny": ((D / "SM239-SCORE", "SM239-NONE"), (H / "sm243/score", "SM243-MIX"))}[size]
if near: ctl, arm = arm, (H / "sm244/score", "SM244-NEARBY")            # SM244: control = SM242-MIX
if second: arm = (H / "sm242/score-b", "SM242-MIXB") if size == "small" else (H / "sm243/score-b", "SM243-MIXB")
if len(sys.argv) > 2: arm = (Path(sys.argv[2]), sys.argv[3])          # self-test on another scored model
P = Path("C:/Users/jonat/.codex/worktrees/sm231/anki-rwkv/artifacts/small-model/sm231/gpu")
CLK = {"question": "all_live", "controlled": "controlled", "previous": "previous"}


def ll(y, p): p = np.clip(p, 1e-12, 1 - 1e-12); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()


def one(i):
    A, C = (np.load(d / f"{i:04d}-{t}.npz") for d, t in (arm, ctl)); out = {}
    for k in ("allkeys", "allgrades", "keys", "grades", "cards", "ms"): assert np.array_equal(A[k], C[k]), (i, k)
    app = np.load(P / f"prior-{i}.npz") if size == "small" else None
    for c, k in CLK.items():
        y = (A["allgrades" if c == "question" else "grades"] > 1).astype(float); ps = [A[k], C[k]]
        if app is not None:                                              # SM113 was saved after 1,000 answers only
            assert np.array_equal(app["keys"], A["keys"]); cut = A["allkeys"] > 1000 if c == "question" else slice(None)
            y2 = y[cut]; q = app[{"question": "stock", "controlled": "live", "previous": "boundary"}[c]]
            out[c, "app"] = (len(y2), ll(y2, A[k][cut]), ll(y2, q), *np.bincount(np.minimum((q * 10).astype(int), 9), q - y2, 10))
        out[c] = (len(y), *[ll(y, p) for p in ps], *np.concatenate([np.bincount(np.minimum((p * 10).astype(int), 9), p - y, 10) for p in ps]))
    for n, z in (("arm", A), ("ctl", C)):
        due = z["pool"][:-2] < .82; m = due.sum(1); out[n, "idle"] = (int(np.ptp(m) > 0), int((due[1:] != due[:-1]).any()), int(np.ptp(m)))
    return out


def cost(where):
    d, t = where; r = [json.loads(l) for l in open(d / "raw.jsonl", encoding="utf-8")]
    return {x["user_id"]: x for x in r if x["tag"] == t and "benchmark" in x}


with ThreadPoolExecutor(8) as ex: R = list(ex.map(one, range(723)))
idx = np.random.default_rng(0).integers(0, 723, (10000, 723)); res = {}


def change(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = 100 * (a[idx].sum(1) / b[idx].sum(1) - 1)
    return [float(x) for x in (100 * (a.sum() / b.sum() - 1), *np.percentile(d, [2.5, 97.5]))]


show = lambda v: f"{v[0]:+.4f}% [{v[1]:+.4f}, {v[2]:+.4f}]"
for c in CLK:
    x = np.array([r[c] for r in R]); n = x[:, 0]; v = change(x[:, 1], x[:, 2]); bins = x[:, 3:].sum(0).reshape(2, 10) / n.sum()
    res[c] = dict(answers=int(n.sum()), vs_control=v, equal_user=100 * ((x[:, 1] / n).mean() / (x[:, 2] / n).mean() - 1), better=int((x[:, 1] < x[:, 2]).sum()), bias=bins.sum(1).tolist(), ece=abs(bins).sum(1).tolist())
    print(f"{c:10} {int(n.sum())} answers | vs control {show(v)} equal-user {res[c]['equal_user']:+.4f}% better {res[c]['better']}/723 | bias {bins[0].sum():+.5f} vs {bins[1].sum():+.5f} | ECE {abs(bins[0]).sum():.5f} vs {abs(bins[1]).sum():.5f}")
    if size == "small":
        z = np.array([r[c, "app"] for r in R]); v = change(z[:, 1], z[:, 2]); g = z[:, 3:].sum(0) / z[:, 0].sum(); res[c]["vs_app"] = v; res[c]["app_bias_ece"] = [g.sum(), abs(g).sum()]
        print(f"{'':10} vs app Small (SM113) {show(v)} better {int((z[:, 1] < z[:, 2]).sum())}/723 | app bias {g.sum():+.5f} ECE {abs(g).sum():.5f}")
A, C = cost(arm), cost(ctl); us = sorted(set(A) & set(C)); assert len(us) == 723
ce, bi = ([np.array([r[u][k] * r[u]["instant_labels"] for u in us]) for r in (A, C)] for k in ("instant_rating_cross_entropy", "instant_log_loss"))
res["four_grade"], res["grade_given_pass"] = change(*ce), change(ce[0] - bi[0], ce[1] - bi[1]); print("four-grade", show(res["four_grade"]), "| grade given pass", show(res["grade_given_pass"]))
if size == "tiny":                                                       # question time only: the app's Tiny Instant (SM130io) on its saved rows
    lab = "sm130-io-dec2ep32k-t99/w8+lr2.16.4q8x8@e2s-query"
    O = {r["user_id"]: r["benchmark"] for r in map(json.loads, open("C:/Users/jonat/workspace/wt/best-rescore-run/artifacts/small-model/sm148/gpu/sm148-rows-732.jsonl", encoding="utf-8")) if r.get("label") == lab and "benchmark" in r}
    assert len(O) == 723 and all(O[u]["size"] == A[u]["benchmark"]["size"] for u in us)
    t = [np.array([b[u]["instant"]["LogLoss"] * b[u]["size"] for u in us]) for b in ({u: A[u]["benchmark"] for u in us}, O, {u: C[u]["benchmark"] for u in us})]
    res["question"]["vs_app"] = change(t[0], t[1]); print("question   vs app Tiny Instant (SM130io)", show(res["question"]["vs_app"]), "| control vs app", show(change(t[2], t[1])))
idle = {n: np.array([r[n, "idle"] for r in R]).sum(0).tolist() for n in ("arm", "ctl")}; res["idle"] = idle; print("idle 0-600 s at 82%: users with a changed count / changed cards / sum of ranges", idle)
b = lambda c, k: abs(res[c][k][0]) - abs(res[c][k][1]); q, p = res["question"], res["previous"]
gates = {"question vs control": q["vs_control"][0] <= -.05 and q["vs_control"][2] < 0, "four-grade": res["four_grade"][0] < .5, "grade given pass": res["grade_given_pass"][0] < 1,
         "calibration": all(b(c, k) <= 5e-4 for c in ("question", "previous") for k in ("bias", "ece")), "idle counts": idle["arm"][0] <= 1.1 * idle["ctl"][0]}
if size == "small": gates.update({"question vs app": q["vs_app"][0] <= -.05 and q["vs_app"][2] < 0, "previous vs app": p["vs_app"][0] <= 0 and p["vs_app"][2] <= .02})
else: gates["previous vs control"] = p["vs_control"][0] <= -.05 and p["vs_control"][2] < 0
if near:                                                                 # sm244/design.md: the previous answer is judged against the control
    del gates["question vs app"], gates["previous vs app"]; gates["previous vs control"] = p["vs_control"][0] <= 0 and p["vs_control"][2] <= .02
res["gates"] = {k: bool(v) for k, v in gates.items()}; print("gates", res["gates"], "PASS" if all(gates.values()) else "FAIL")
if len(sys.argv) == 2: (arm[0] / "readout.json").write_text(json.dumps(res, indent=1))

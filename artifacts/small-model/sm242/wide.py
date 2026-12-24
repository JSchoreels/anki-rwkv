"""Decisive set for SM242 (design-confirm.md, step 1). score = GPU; report = read-out, exit 0 only on a pass."""
import json, os, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sm234-read"))
import run_read as R
G = H / "gpu"; ROWS = G / "rows-decisive.jsonl"; REF = R.REF; W = R.W
R.S, R.G = H, G; R.CAP_MIN = 90
SRC = {"mix": R.RS / "sm242-mix-p2" / R.END, "none": R.RS / "sm238-none-p2" / R.END, "app": W / "sm113/artifacts/small-model/sm113-inst-e35st-st-dec2ep32k-t99-p2" / R.END}
if sys.argv[1] == "score":
    import hashlib, subprocess, torch
    assert hashlib.sha256(SRC["app"].read_bytes()).hexdigest().startswith("e4574e2aa8b2cfe6")
    for t in ("mix", "none"):                       # the plain scorer has no input mask, so the masked columns' weights are set to 0 in a copy
        w = torch.load(SRC[t], map_location="cpu", weights_only=True); w["features2card.0.weight"][:, [22, 24, 25, 26, 27, 28, 29]] = 0
        SRC[t] = G / f"{t}-masked.pth"; torch.save(w, SRC[t])
    call = subprocess.call

    def patched(cmd, **kw):
        cmd = list(cmd); cmd[cmd.index("--pool") + 1] = "1500"; k = cmd.index("--purpose") + 1; cmd[cmd.index("--owner") + 1] = "sm242"
        cmd[k] = f"Small without session inputs, 20% grade weight: decisive set (SM242), {tag}"
        if tag == "app": kw["env"] = {a: b for a, b in kw["env"].items() if a != "SM179_INPUTS"}       # SM113 has no session columns
        return call(cmd, **kw)
    R.subprocess.call = patched
    for tag in SRC:
        R.MODELS[tag] = (R.SMALL, SRC[tag]); key = f"{tag}/{REF}@e2s-query"
        for cap in (0.8, 0.92, 0.92):
            n = len(R.load(ROWS).get(key, {}))
            if n >= 761: break
            R.score(tag, REF, R.Path(H.parent / "sm234-read/users-decisive.json"), ROWS, 18 if n == 0 else 3, cap, dump=False)
        R.log(f"{key}: {len(R.load(ROWS).get(key, {}))} of 761 users")
    sys.exit(0)
rows = R.load(ROWS); D = {t: rows[f"{t}/{REF}@e2s-query"] for t in SRC}; us = sorted(set.intersection(*map(set, D.values()))); assert len(us) == 761, len(us)
assert all(len({D[t][u]["benchmark"]["size"] for t in D}) == 1 and len({D[t][u]["instant_labels"] for t in D}) == 1 for u in us)
idx = np.random.default_rng(0).integers(0, 761, (10000, 761))
B = {t: np.array([D[t][u]["benchmark"]["instant"]["LogLoss"] * D[t][u]["benchmark"]["size"] for u in us]) for t in D}
CE, BI = ({t: np.array([D[t][u][k] * D[t][u]["instant_labels"] for u in us]) for t in D} for k in ("instant_rating_cross_entropy", "instant_log_loss"))


def change(a, b): d = 100 * (a[idx].sum(1) / b[idx].sum(1) - 1); return [round(float(x), 4) for x in (100 * (a.sum() / b.sum() - 1), *np.percentile(d, [2.5, 97.5]))]


res = {f"{a}-{b}": dict(logloss=change(B[a], B[b]), better=int((B[a] < B[b]).sum()), four_grade=change(CE[a], CE[b]), grade_given_pass=change(CE[a] - BI[a], CE[b] - BI[b])) for a, b in (("mix", "none"), ("mix", "app"), ("none", "app"))}
for k, v in res.items(): print(k, v)
ok = all(res[k]["logloss"][0] <= -.05 and res[k]["logloss"][2] < 0 for k in ("mix-none", "mix-app")) and res["mix-none"]["four_grade"][0] < .5 and res["mix-none"]["grade_given_pass"][0] < 1
(G / "readout-decisive.json").write_text(json.dumps(dict(res, passed=ok), indent=1)); print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 3)

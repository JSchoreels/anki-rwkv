"""WL01 blog: merge the numbers quoted by the blog draft into blog_numbers.json.

Sources: summary.json (WL01 main result), RESULT.md "Second view" (retention_match.py, recomputed here),
blog_numbers_policy.json (blog_policy.py: analyses A and B), blog_cards.json (blog_cards.py: part C + histogram).
usage: python blog_numbers.py
"""
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def interp(x, xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    o = np.argsort(xs)
    return None if x < xs[o][0] or x > xs[o][-1] else float(np.interp(x, xs[o], ys[o]))


def main():
    s = json.loads((HERE / "summary.json").read_text())
    pol = json.loads((HERE / "blog_numbers_policy.json").read_text())
    cards = json.loads((HERE / "blog_cards.json").read_text())
    v0 = s["variants"]["v0"]
    out = dict(
        users=s["users"], sm2_era=s["sm2"],
        equal_memorized=dict(vs_actual=dict(ratio_answers=v0["act"]["ratio_answers"], dr=v0["act"]["dr"], flags=v0["act"]["flags"]),
                             vs_replay=dict(ratio_answers=v0["rep"]["ratio_answers"], dr=v0["rep"]["dr"], flags=v0["rep"]["flags"])),
        histogram=cards["ratio_histogram"])
    rows = [json.loads(line) for line in gzip.open(HERE / "per_user.jsonl.gz", "rt")]
    eqr = {}
    for ref in ("actual", "sm2_replay"):
        wr, mr = [], []
        for r in rows:
            v, f = r["v0"], r["v0"]["fsrs"]
            a = interp(v[ref]["retention"], f["retention"], f["answers"])
            if a is None:
                continue
            wr.append(a / v[ref]["answers"])
            mr.append(interp(v[ref]["retention"], f["retention"], f["memorized"]) / v[ref]["memorized"])
        eqr[ref] = dict(users=len(wr), workload_ratio_mean=float(np.mean(wr)), memorized_ratio_mean=float(np.mean(mr)))
    out["equal_retention_v0"] = eqr
    out["A_by_difficulty"] = {k: pol[k] for k in ("A_equal_memorized_vs_sm2", "A_equal_memorized_vs_actual")}
    out["B_hidden_dr"] = {k: pol[k] for k in ("B_hidden_dr_actual", "B_hidden_dr_sm2")}
    out["B_imitation"] = {k: pol[k] for k in pol if k.startswith("B_imit")}
    out["C_cards"] = {name: {k: (v if k not in ("sm2", "fsrs") else {kk: vv for kk, vv in v.items() if kk != "typical"} | {
        "typical_reviews": len(v["typical"]["reviews"]), "typical_lapses": sum(1 for x in v["typical"]["reviews"] if not x[2])})
        for k, v in c.items()} for name, c in cards["cards"].items()}
    out["C_model"] = dict(w_median=cards["w_median"], dr=cards["dr"], days=cards["days"], runs=cards["runs"])
    (HERE / "blog_numbers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["equal_retention_v0"]), json.dumps(out["C_cards"]["france"]["sm2"]))


if __name__ == "__main__":
    main()

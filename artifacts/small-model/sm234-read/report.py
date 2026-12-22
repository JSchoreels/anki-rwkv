"""Read-out for design.md: paired pooled LogLoss changes, grade costs, RMSE(bins). Prints and writes readout.json."""
import json
from pathlib import Path
import numpy as np

W = Path("C:/Users/jonat/workspace/wt")
G = Path(__file__).resolve().parent / "gpu"
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
SRC = {"sm205": (W / "sm205/artifacts/small-model/sm205/gpu/sm205-rows-732.jsonl", "io-lo")}
S226 = Path("C:/Users/jonat/.codex/worktrees/sm226/anki-rwkv/artifacts/small-model/sm226/gpu/sm226-rows-732.jsonl")
SRC.update({"t100": (S226, "stock"), "t20": (S226, "mix")})
_c = {}


def rows(who, label):
    path, tag = SRC.get(who, (G / "rows-732.jsonl", who))
    if path not in _c:
        o = {}
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            if "benchmark" in r:
                o.setdefault(r["label"], {})[r["user_id"]] = r
        _c[path] = o
    return _c[path].get(f"{tag}/{label}@e2s-query", {})


def boot(a, c, q):
    a, c = np.asarray(a, float), np.asarray(c, float)
    idx = np.random.default_rng(0).integers(0, len(a), (10000, len(a)))
    d = 100 * (a[idx].sum(1) / c[idx].sum(1) - 1)
    return [round(float(x), 4) for x in (100 * (a.sum() / c.sum() - 1), *np.percentile(d, [50 - q / 2, 50 + q / 2]))]


def compare(x, y, label, q):
    A, C = rows(x, label), rows(y, label)
    us = sorted(set(A) & set(C))
    b = lambda r: r["benchmark"]["instant"]
    assert len(us) == 723, (x, y, label, len(us))
    assert all(b(A[u])["size"] == b(C[u])["size"] and A[u]["instant_labels"] == C[u]["instant_labels"] for u in us)
    n = np.array([b(A[u])["size"] for u in us], float)
    la, lc = (np.array([b(R[u])["LogLoss"] for u in us]) for R in (A, C))
    ce = [np.array([R[u]["instant_rating_cross_entropy"] * R[u]["instant_labels"] for u in us]) for R in (A, C)]
    bi = [np.array([R[u]["instant_log_loss"] * R[u]["instant_labels"] for u in us]) for R in (A, C)]
    rm = [np.array([b(R[u])["RMSE(bins)"] for u in us], float) for R in (A, C)]
    out = {"pooled": boot(la * n, lc * n, q), "equal_user": boot(la, lc, q), "logloss": [float((v * n).sum() / n.sum()) for v in (la, lc)],
           "better": int((la < lc).sum()), "ce4": boot(ce[0], ce[1], q), "grade_given_pass": boot(ce[0] - bi[0], ce[1] - bi[1], q),
           "rmse_bins": [float((v * n).sum() / n.sum()) for v in rm]}
    print(f"{x} vs {y} {label}: LogLoss {out['pooled']} equal-user {out['equal_user']} better {out['better']}/723 | 4-grade {out['ce4'][0]:+.3f}% "
          f"grade|pass {out['grade_given_pass'][0]:+.3f}% | RMSE(bins) {out['rmse_bins'][0]:.5f} vs {out['rmse_bins'][1]:.5f}")
    return out


def main():
    res = {}
    for lab in (REF, F6):
        for x, y, q in (("mix", "stock", 97.5), ("mid", "stock", 97.5), ("stock", "sm205", 95), ("mix", "sm205", 95), ("mid", "sm205", 95)):
            res[f"{x}-{y}-{lab}"] = compare(x, y, lab, q)
    for y in ("t100", "t20"):
        res[f"light-{y}"] = compare("light", y, REF, 95)
    res["control-t20-t100"] = compare("t20", "t100", REF, 95)
    (G / "readout.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

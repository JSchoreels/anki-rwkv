"""Rebuild the public leaders comparison from existing benchmark outputs, without training or rescoring.

Run once per family change from the main checkout with the private Tiny prediction archives available.
Only the aggregate JSON on stdout belongs in pages/data/factory-curated.json (leaders). The regular
publisher must not read prediction archives. Use the paired two-model configuration for both schedulers.
"""
import json
import math
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT.parent / "wt"
FORK = "fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26"
REF, F6, T24 = "w8+s8hx8", "w8+lr2.16.4q6x8", "w8+lr2.16.4q8x8"
# Trial, immutable source revision, encoding, names of the default and opt-in arms where applicable.
SOURCES = {
    "sm213": ("39f1d22d2ba2e4c4cf7bb1b207c409c92d5e0f10", REF, ["sm91s2-big-release", "sm187-big-ses"]),
    "sm188": ("f62a13a33b4b74ec85502f138db84e6753426961", REF, ["sm99-big-inst-release", "sm188-big-ses"]),
    "sm152": ("8f4604c7d7516b6036729184fda59c91490cd1b6", F6, ["sm118-e26-dec2ep32k-t91s2", "sm113-inst-e35st-st-dec2ep32k-t99"]),
    "sm195": ("d7fe023c67791fd51025b761761d2cbbc0f66f1e", F6, ["th-ctl"]),
    "sm205": ("1ca81061a0464d1a017a66f064ad712fd90f69d6", F6, ["io-lo"]),
    "sm160": ("3a5530cc1d77ec173d0a269ef798f3e6011c0d05", T24, ["sm130-th-dec2ep32k-t91s2", "sm130-io-dec2ep32k-t99"]),
    "sm219": ("a511c6710a47f0f8954a733aa7ba0ca91f822599", T24, ["thk2b", "tk0b"]),
}
TINY = {"sm160": ("sm160/work/sm160-dump/e732", 0.69), "sm219": ("sm219/work/ens/dump/e732", 0.68)}


def read_rows():
    rows = {}
    for trial, (rev, fmt, arms) in SOURCES.items():
        spec = f"{rev}:artifacts/small-model/{trial}/gpu/{trial}-rows-732.jsonl"
        wanted = {f"{arm}/{fmt}@e2s-query": (trial, i) for i, arm in enumerate(arms)}
        rows.update({k: {} for k in wanted.values()})
        with subprocess.Popen(["git", "show", spec], cwd=ROOT, stdout=subprocess.PIPE) as stream:
            for line in stream.stdout:
                r = json.loads(line)
                key = wanted.get(r.get("label"))
                if key is None or "benchmark" not in r:
                    continue
                b = r["benchmark"]
                if r["inputs"] != "e2s-query" or r["deleted_cards"] != "neighbour":
                    raise ValueError(f"{trial} input policy mismatch")
                metrics = {k: b[k]["LogLoss"] for k in ("ahead", "instant", "ahead_app") if k in b}
                if not all(math.isfinite(v) and b[k]["size"] == b["size"] for k, v in metrics.items()):
                    raise ValueError(f"{trial} inconsistent benchmark")
                rows[key][r["user_id"]] = (b["size"], metrics)
            if stream.wait():
                raise RuntimeError(f"Cannot read benchmark rows for {trial}")
    return rows


def tiny_loss(rows, user, trial):
    folder, weight = TINY[trial]
    _, fmt, arms = SOURCES[trial]
    logits = []
    for i, arm in enumerate(arms):
        path = WT / folder / f"{user}_{arm}_{fmt}@e2s-query.npz"
        with np.load(path, allow_pickle=False) as data:
            y = data["y"].astype(np.float64)
            ids = data["review_th"]
            p = data["p_instant"].astype(np.float64)
        if i and (not np.array_equal(ids, first_ids) or not np.array_equal(y, first_y)):
            raise ValueError("Tiny pair uses different reviews")
        first_ids, first_y = ids, y
        n, metrics = rows[trial, i][user]
        raw_loss = -np.log(np.clip(np.where(y, p, 1 - p), np.finfo(float).eps, 1)).mean()
        if n != len(y) or not abs(raw_loss - metrics["instant"]) <= 2e-6:
            raise ValueError(f"{trial} prediction archive does not reproduce the benchmark")
        p = np.clip(p, 1e-7, 1 - 1e-7)
        logits.append(np.log(p) - np.log1p(-p))
    z = (1 - weight) * logits[0] + weight * logits[1]
    return np.logaddexp(0, (1 - 2 * y) * z).mean(), ids, y


def comparison():
    rows = read_rows()
    users = sorted(set.intersection(*(set(arm) for arm in rows.values())))
    if len(users) < 715:
        raise ValueError("Unexpected coverage loss on the standard pool")
    counts, paired = [], {trial: [] for trial in TINY}
    for user in users:
        sizes = {arm[user][0] for arm in rows.values()}
        if len(sizes) != 1 or min(sizes) <= 0:
            raise ValueError("Different numbers of benchmark labels")
        counts.append(sizes.pop())
        for trial in TINY:
            loss, ids, y = tiny_loss(rows, user, trial)
            if trial == "sm219" and (not np.array_equal(ids, ref_ids) or not np.array_equal(y, ref_y)):
                raise ValueError("Tiny families use different review sets")
            ref_ids, ref_y = ids, y
            paired[trial].append(loss)
    counts = np.asarray(counts)
    # Reuse the paired user bootstrap definition used in model reports.
    draws = np.random.default_rng(0).integers(len(users), size=(2000, len(users)))

    def metric(a, b, labels=("default", "optional")):
        a, b = counts * np.asarray(a), counts * np.asarray(b)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("Non-finite comparison")
        ratio = b[draws].sum(axis=1) / a[draws].sum(axis=1)
        return {labels[0]: round(a.sum() / counts.sum(), 6), labels[1]: round(b.sum() / counts.sum(), 6),
                "change": round(100 * (b.sum() / a.sum() - 1), 4),
                "ci": np.percentile(100 * (ratio - 1), [2.5, 97.5]).round(4).tolist()}

    def values(trial, i, head):
        return [rows[trial, i][u][1][head] for u in users]

    def entry(size, precision, default_pair, optional_pair, curve_rows, instant):
        head = "ahead_app" if size == "Big" else "ahead"
        return {"size": size, "format": precision, "default": default_pair, "optional": optional_pair,
                "curve": metric(*(values(t, i, head) for t, i in curve_rows)), "instant": metric(*instant)}

    return {"fork": FORK, "users": len(users), "pool": 732, "reviews": int(counts.sum()),
            "tinyWeights": [TINY[t][1] for t in ("sm160", "sm219")],
            "smallVsBig": metric(values("sm188", 1, "instant"), values("sm205", 0, "instant"), ("big", "small")),
            "rows": [
                entry("Big", "REF", ["SM91s2", "SM99"], ["SM187", "SM188"],
                      [("sm213", 0), ("sm213", 1)], [values("sm188", i, "instant") for i in (0, 1)]),
                entry("Small", "F6", ["SM118", "SM113"], ["sm195th", "sm205sio"],
                      [("sm152", 0), ("sm195", 0)], [values("sm152", 1, "instant"), values("sm205", 0, "instant")]),
                entry("Tiny", "T24", ["sm130th", "sm130io"], ["sm217tth", "sm217tio"],
                      [("sm160", 0), ("sm219", 0)], [paired["sm160"], paired["sm219"]]),
            ]}


if __name__ == "__main__":
    print(json.dumps(comparison(), indent=2, allow_nan=False))

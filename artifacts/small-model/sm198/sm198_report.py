"""SM198 read-out (design.md "Rule"): python sm198_report.py report  ->  sm198-result.json / sm198-result.md
Exit 0 = decided, 2 = pending (too few rule users, non-finite rows, missing scorings).

Statistic as SM197 (sm197_part1.compare): the model after the extra pass vs its own starting model, per head,
% = 100 x (sum over users of LogLoss x reviews after / the same of the start - 1), benchmark rows, paired user bootstrap
(2,000 draws, numpy default_rng(0), 95% CI), on the rule users (a finite row for both models on both heads and equal
benchmark sizes). Heads: instant ("instant") and curve ("ahead"). Negative = the extra pass is better.
Rows: the pass models and the starts at F6 come from this run's working files (gpu/sm198-rows-732.jsonl,
gpu/sm198-rows-decisive.jsonl); the starts at REF are the committed rows of SM187 / SM188 (git show, commit recorded).

  python sm198_report.py selftest   (SM197's committed rows through this statistic reproduce sm197-result.json)
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
REPO = "C:/Users/jonat/workspace/anki-rwkv"
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
HEADS = {"instant": "instant", "curve": "ahead"}
BAR = 0.05
MIN_USERS = {("732", "REF"): 715, ("decisive", "REF"): 740, ("732", "F6"): 710}
IMPLEMENTATION = "4654d729cade8325867c0cd961c615dbad26e11d9889d4f81791edf9555c1009"
SRC = {   # name: (branch or "local", path)
    "sm198-732": ("local", str(G / "sm198-rows-732.jsonl")),
    "sm198-dec": ("local", str(G / "sm198-rows-decisive.jsonl")),
    "sm188-732": ("sm188", "artifacts/small-model/sm188/gpu/sm188-rows-732.jsonl"),
    "sm188-dec": ("sm188", "artifacts/small-model/sm188/gpu/sm188-rows-decisive.jsonl"),
    "sm187-732": ("sm187", "artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl"),
    "sm187-dec": ("sm187", "artifacts/small-model/sm187/gpu/sm187-rows-decisive.jsonl"),
    # selftest only
    "sm197-732": ("sm197", "artifacts/small-model/sm197/gpu/sm197-rows-732.jsonl"),
    "sm185-732": ("sm185", "artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl"),
}
ARMS = {   # arm: (plain name, two-head, {(set, format): ((source, continued label), (source, start label))}, train folder)
    "io": ("Big Instant-Only with session inputs (SM188)", False, {
        ("732", "REF"): (("sm198-732", "io-pass/" + REF), ("sm188-732", "sm188-big-ses/" + REF)),
        ("decisive", "REF"): (("sm198-dec", "io-pass/" + REF), ("sm188-dec", "sm188-big-ses/" + REF)),
        ("732", "F6"): (("sm198-732", "io-pass/" + F6), ("sm198-732", "start-sm188/" + F6)),
    }, "sm198-big-io-pass"),
    "th": ("Big two-head with session inputs (SM187)", True, {
        ("732", "REF"): (("sm198-732", "th-pass/" + REF), ("sm187-732", "sm187-big-ses/" + REF)),
        ("decisive", "REF"): (("sm198-dec", "th-pass/" + REF), ("sm187-dec", "sm187-big-ses/" + REF)),
        ("732", "F6"): (("sm198-732", "th-pass/" + F6), ("sm198-732", "start-sm187/" + F6)),
    }, "sm198-big-th-pass"),
}


def load(name, cache={}):
    if name not in cache:
        branch, path = SRC[name]
        if branch == "local":
            p = Path(path)
            raw, commit = (p.read_bytes() if p.exists() else b""), "working file"
        else:
            raw = subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout
            commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short=8", branch], capture_output=True,
                                    text=True, check=True).stdout.strip()
        rows = {}
        for line in raw.decode("utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "benchmark" in r:
                rows.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
        cache[name] = (rows, {"branch": branch, "commit": commit, "path": path, "sha256": hashlib.sha256(raw).hexdigest()})
    return cache[name]


def ll_n(r, head):
    b = r["benchmark"][HEADS[head]]
    return b["LogLoss"], b["size"]


def finite(r):
    return all(ll_n(r, h)[0] is not None and math.isfinite(ll_n(r, h)[0]) and ll_n(r, h)[1] > 0 for h in HEADS)


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def meta_key(r):
    return (r.get("inputs"), r.get("deleted_cards"), json.dumps(r.get("scorer"), sort_keys=True),
            tuple((r.get("prior_buckets") or {}).get("edges") or ()))


def compare(cont, start):
    (A, sa), (C, sc) = load(cont[0]), load(start[0])
    A, C = A.get(cont[1], {}), C.get(start[1], {})
    common = set(A) & set(C)
    size_mismatch = sorted(u for u in common if ll_n(A[u], "instant")[1] != ll_n(C[u], "instant")[1]
                           or ll_n(A[u], "curve")[1] != ll_n(C[u], "curve")[1])
    users = sorted(u for u in common if finite(A[u]) and finite(C[u]) and u not in size_mismatch)
    out = {"continued": {"label": cont[1], **sa, "users": len(A)}, "start": {"label": start[1], **sc, "users": len(C)},
           "nonfinite_any": sorted(u for u in set(A) | set(C) if (u in A and not finite(A[u])) or (u in C and not finite(C[u]))),
           "rule_users": len(users), "only_continued": len(set(A) - set(C)), "only_start": len(set(C) - set(A)),
           "size_mismatch_users": size_mismatch,
           "meta_mismatch_users": sorted(u for u in common if meta_key(A[u]) != meta_key(C[u]))}
    if not users:
        return out
    for head in HEADS:
        a = [ll_n(A[u], head)[0] * ll_n(A[u], head)[1] for u in users]
        c = [ll_n(C[u], head)[0] * ll_n(C[u], head)[1] for u in users]
        n = sum(ll_n(A[u], head)[1] for u in users)
        h = boot(a, c)
        h["continued_logloss"], h["start_logloss"] = round(sum(a) / n, 6), round(sum(c) / n, 6)
        h["passes_bar"] = h["pct"] <= -BAR and h["ci"][1] < 0
        out[head] = h
    return out


def verdict(arm, res):
    name, two_head, keys, _ = ARMS[arm]
    pend = [f"{s} {f}" for (s, f), c in res.items() if c.get("rule_users", 0) < MIN_USERS[(s, f)] or c.get("nonfinite_any")]
    if pend:
        return "PENDING (" + ", ".join(pend) + ")", None, True
    p732, pdec, pfmt = (res[("732", "REF")]["instant"]["passes_bar"], res[("decisive", "REF")]["instant"]["passes_bar"],
                        res[("732", "F6")]["instant"]["passes_bar"])
    curve = None
    if two_head:
        curve = "curve not worse" if all(res[(s, "REF")]["curve"]["ci"][1] <= BAR for s in ("732", "decisive")) else "curve worse"
    if p732 and pdec and pfmt and curve != "curve worse":
        v = "GO"
    elif p732 and pdec and not pfmt:
        v = "PARTIAL (not kept)"
    elif p732 and pdec:
        v = "PARTIAL (curve worse)"
    elif p732 or pdec:
        v = "PARTIAL"
    else:
        v = "NO GO"
    return v, curve, False


def training(folder, track):
    f = G / f"train-{folder}-result.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    out = {k: r.get(k) for k in ("status", "updates", "review_presentations", "training_seconds", "reviews_per_second",
                                 "peak_allocated_mib", "peak_reserved_mib", "implementation_sha256")}
    out["trainer_identical"] = r.get("implementation_sha256") == IMPLEMENTATION
    return out


def gpu_minutes():
    f = G / "gpu-minutes.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []
    return {"total": round(sum(r["minutes"] for r in rows), 1), "tickets": rows}


def report():
    out, md, pending = {"arms": {}, "rule": {"bar_pct": BAR, "min_rule_users": {f"{s} {f}": n for (s, f), n in MIN_USERS.items()}}}, \
        ["# SM198 read-out (sm198_report.py)", ""], False
    for arm, (name, two_head, keys, folder) in ARMS.items():
        res = {k: compare(*v) for k, v in keys.items()}
        if not any(c["continued"]["users"] for c in res.values()):
            out["arms"][arm] = {"name": name, "verdict": "NOT RUN"}
            md += [f"**{name} + one extra pass: NOT RUN** (no rows of the pass model)", ""]
            if arm == "io":
                pending = True
            continue
        v, curve, pend = verdict(arm, res)
        pending = pending or pend
        out["arms"][arm] = {"name": name, "verdict": v, "curve_label": curve, "training": training(folder, None),
                            "sets": {f"{s} {f}": {k: c[k] for k in c} for (s, f), c in res.items()}}
        md += [f"**{name} + one extra pass: {v}**{' (' + curve + ')' if curve else ''} [pre-registered]", "",
               "| set / format | rule users | head | start LogLoss | after the pass | change | 95% CI |", "|---|---|---|---|---|---|---|"]
        for (s, f), c in res.items():
            for head in ("instant", "curve"):
                if head not in c:
                    md.append(f"| {s} {f} | {c.get('rule_users', 0)} | {head} | - | - | - | - |")
                    continue
                h = c[head]
                md.append(f"| {s} {f} | {c['rule_users']} | {head} | {h['start_logloss']:.6f} | {h['continued_logloss']:.6f} | "
                          f"{h['pct']:+.3f}% | [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}] |")
        md += ["", "Training: " + json.dumps(out["arms"][arm]["training"]), ""]
    out["gpu_minutes"] = gpu_minutes()
    md += [f"GPU minutes: {out['gpu_minutes']['total']}"]
    (HERE / "sm198-result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "sm198-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(line for line in md if line.startswith("**")))
    return 2 if pending else 0


def selftest():
    """SM197's Small Instant-Only arm (sio) through this statistic: must equal sm197-result.json's 732 REF numbers."""
    c = compare(("sm197-732", "sio-ctl/" + REF), ("sm185-732", "sm185-io-ses/" + REF))
    raw = subprocess.run(["git", "-C", REPO, "show", "sm197:artifacts/small-model/sm197/sm197-result.json"],
                         capture_output=True, check=True).stdout
    want = json.loads(raw)["arms"]["sio"]["sets"]["732 REF"]
    ok = c["rule_users"] == want["rule_users"] and all(c[h]["pct"] == want[h]["pct"] and c[h]["ci"] == want[h]["ci"] for h in HEADS)
    print(json.dumps({"selftest": ok, "got": {h: [c[h]["pct"], c[h]["ci"]] for h in HEADS},
                      "want": {h: [want[h]["pct"], want[h]["ci"]] for h in HEADS}, "rule_users": c["rule_users"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["report"]:
        sys.exit(report())
    if cmd == ["selftest"]:
        sys.exit(selftest())
    raise SystemExit(__doc__)

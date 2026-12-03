"""SM197 Part 1 (CPU only, committed rows, no new scoring): does one extra pass of SM189's continued-training recipe
improve a model against its own starting checkpoint?

    python sm197_part1.py   ->  part1-result.json (and a table on stdout)

Every row file is read from its committed branch with `git show <branch>:<path>` (the commit is recorded), so the
numbers do not depend on worktree state. Statistic as SM183 / SM189 / SM195: per head,
% = 100 x (sum over users of LogLoss x reviews of the continued model / the same of its starting model - 1), benchmark
rows, paired user bootstrap (2,000 draws, numpy default_rng(0), 95% CI), on the users with a finite row for both models
on both heads and equal benchmark sizes. Heads: instant ("instant") and curve ("ahead").
"""
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = "C:/Users/jonat/workspace/anki-rwkv"
REF, F6, T24 = "w8+s8hx8", "w8+lr2.16.4q6x8", "w8+lr2.16.4q8x8"
HEADS = {"instant": "instant", "curve": "ahead"}
BAR = 0.05

SRC = {   # name: (branch, path)
    "sm195-732": ("sm195", "artifacts/small-model/sm195/gpu/sm195-rows-732.jsonl"),
    "sm195-dec": ("sm195", "artifacts/small-model/sm195/gpu/sm195-rows-decisive.jsonl"),
    "sm185-732": ("sm185", "artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl"),
    "sm185-dec": ("sm185", "artifacts/small-model/sm185/gpu/sm185-rows-decisive.jsonl"),
    "sm186-732": ("sm186", "artifacts/small-model/sm186/gpu/sm186-rows-732.jsonl"),
    "sm189-732": ("sm189", "artifacts/small-model/sm189/gpu/sm189-rows-732.jsonl"),
    "sm189-dec": ("sm189", "artifacts/small-model/sm189/gpu/sm189-rows-decisive.jsonl"),
    "sm183-732": ("sm183", "artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl"),
    "sm183-dec": ("sm183", "artifacts/small-model/sm183/gpu/sm183-rows-decisive.jsonl"),
    "sm148-732": ("sm164", "artifacts/small-model/sm148/gpu/sm148-rows-732.jsonl"),
}

# (pair, model name, set, format, continued (source, label), start (source, label), like-for-like note)
COMPARISONS = [
    ("small-th", "Small two-head with session inputs (SM185)", "732", "REF",
     ("sm195-732", "th-ctl/" + REF), ("sm185-732", "sm185-th-ses/" + REF),
     "like-for-like: same 723 users, same flags; the SM195 run tree reproduced SM185's committed rows exactly (G4)"),
    ("small-th", "Small two-head with session inputs (SM185)", "decisive", "REF",
     ("sm195-dec", "th-ctl/" + REF), ("sm185-dec", "sm185-th-ses/" + REF),
     "like-for-like: SM185's 761 decisive users are exactly SM195's 761 (same users-decisive.json, sha 3edad607)"),
    ("small-th", "Small two-head with session inputs (SM185)", "732", "F6",
     ("sm195-732", "th-ctl/" + F6), ("sm186-732", "sm185-th-ses/" + F6),
     "like-for-like: start rows from SM186 (run tree sm186-run); SM195's smoke F6 stock rows equal SM186's on 3 users"),
    ("tiny-io", "six-layer Tiny Instant-Only with session inputs (SM183)", "732", "REF",
     ("sm189-732", "b-ctl/" + REF), ("sm183-732", "sm183-io-ses/" + REF),
     "like-for-like: same 723 users and flags; the SM189 scorer reproduced SM183's committed SM130 rows exactly"),
    ("tiny-io", "six-layer Tiny Instant-Only with session inputs (SM183)", "732", "T24",
     ("sm189-732", "b-ctl/" + T24), ("sm186-732", "sm183-io-ses/" + T24),
     "like-for-like: start rows from SM186; SM189's smoke T24 stock rows equal SM148's on 3 users, as SM186's do"),
    ("tiny-rel", "six-layer Tiny Instant-Only (SM130)", "732", "REF",
     ("sm189-732", "a-ctl/" + REF), ("sm183-732", "sm130-io-release/" + REF),
     "like-for-like: start rows from SM183 (equal to SM148's REF rows); SM189's smoke reproduced them exactly"),
    ("tiny-rel", "six-layer Tiny Instant-Only (SM130)", "732", "T24",
     ("sm189-732", "a-ctl/" + T24), ("sm148-732", "sm130-io-dec2ep32k-t99/" + T24),
     "like-for-like: start rows from SM148; SM189's smoke T24 stock rows equal SM148's on 3 users"),
]
# not available from committed rows (no start-side scoring): six-layer Tiny Instant-Only with session inputs (SM183)
# on the decisive users (SM183 skipped it for budget), six-layer Tiny Instant-Only (SM130) on the decisive users
# (a-ctl was not scored there), Small Instant-Only with session inputs (SM185) (no continued model yet).
MISSING = [
    "six-layer Tiny Instant-Only with session inputs (SM183), decisive users: start never scored (SM183 budget gate)",
    "six-layer Tiny Instant-Only (SM130), decisive users: the continued model a-ctl was not scored there (SM189)",
    "Small Instant-Only with session inputs (SM185): no continued model yet (SM195 arm io skipped)",
    "six-layer Tiny two-head with session inputs (SM183): no continued model yet",
]


def git_show(branch, path):
    return subprocess.run(["git", "-C", REPO, "show", f"{branch}:{path}"], capture_output=True, check=True).stdout


def load(name, cache={}):
    if name not in cache:
        branch, path = SRC[name]
        if branch == "local":   # Part 2 rows of this run (sm197_report.py)
            p = Path(path)
            raw, commit = (p.read_bytes() if p.exists() else b""), "working file"
        else:
            raw = git_show(branch, path)
            commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short=8", branch], capture_output=True,
                                    text=True, check=True).stdout.strip()
        rows = {}
        for line in raw.decode("utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "benchmark" in r:
                rows.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
        cache[name] = (rows, {"branch": branch, "commit": commit, "path": path,
                              "sha256": hashlib.sha256(raw).hexdigest()})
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
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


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
           "nonfinite_any": sorted(u for u in set(A) | set(C) if (u in A and not finite(A[u]))
                                   or (u in C and not finite(C[u]))),
           "rule_users": len(users), "only_continued": len(set(A) - set(C)), "only_start": len(set(C) - set(A)),
           "size_mismatch_users": size_mismatch,
           "meta_mismatch_users": sorted(u for u in common if meta_key(A[u]) != meta_key(C[u])),
           "nonfinite_users": sorted(u for u in common if not (finite(A[u]) and finite(C[u])))}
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


def main():
    res = {"statistic": "100 x (sum LogLoss x reviews continued / same start - 1), paired user bootstrap 2,000 draws, "
                        "default_rng(0), 95% CI; negative = the extra pass is better",
           "comparisons": [], "missing": MISSING}
    print(f"{'model':58s} {'set':8s} {'fmt':4s} {'users':>5s} {'instant':>26s} {'curve':>26s}")
    for pair, name, set_name, fmt, cont, start, note in COMPARISONS:
        c = compare(cont, start)
        c.update({"pair": pair, "model": name, "set": set_name, "format": fmt, "like_for_like": note})
        res["comparisons"].append(c)
        f = lambda h: f"{c[h]['pct']:+.3f}% [{c[h]['ci'][0]:+.3f}, {c[h]['ci'][1]:+.3f}]"
        print(f"{name:58s} {set_name:8s} {fmt:4s} {c['rule_users']:5d} {f('instant'):>26s} {f('curve'):>26s}"
              f"  size-mismatch {len(c['size_mismatch_users'])} meta-mismatch {len(c['meta_mismatch_users'])}")
    # Part 2 gate (brief): at least one model with instant <= -0.05% and CI upper < 0 on BOTH the 732 set and the
    # decisive users at REF
    gate = {}
    for pair in sorted({c["pair"] for c in res["comparisons"]}):
        got = {c["set"]: c["instant"]["passes_bar"] for c in res["comparisons"] if c["pair"] == pair
               and c["format"] == "REF"}
        gate[pair] = bool(got.get("732")) and bool(got.get("decisive"))
    res["gate_per_pair"] = gate
    res["launch_part2"] = any(gate.values())
    print("gate (732 REF and decisive REF both pass at 0.05%):", gate, "-> launch" if res["launch_part2"] else
          "-> no launch")
    (HERE / "part1-result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

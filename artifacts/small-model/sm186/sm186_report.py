#!/usr/bin/env python
"""Session models at the shipped state formats (SM186): GPU smoke check and the read-out (design.md "Rules"). CPU only.

  python sm186_report.py smoke     gpu/smoke-rows.jsonl vs SM148 / SM152 / SM183 / SM185 rows; exit 0 = OK
  python sm186_report.py report    -> sm186-result.{json,md}; exit 0 decided, 2 pending (coverage)
"""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = HERE / "gpu"
SM = HERE.parent
W = Path("C:/Users/jonat/workspace/wt")
REPORT = Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/small-model/showtime/showtime_report.py")
REPORT_SHA = "3cdfed03afd40734d4b1931c244e8c1e73453d281a40c3843e80cd310d70dd9d"
SRC148 = W / "sm164" / "artifacts" / "small-model" / "sm148" / "gpu" / "sm148-rows-732.jsonl"
SRC148_SHA = "b5d3721561cdfd621ff3b7d866b19ebe43f073e3686375e3e2edf2ad9397b2b3"
SRC152 = W / "sm164" / "artifacts" / "small-model" / "sm152" / "gpu" / "sm152-rows-732.jsonl"
SRC152_SHA = "1e716ec4fdf3893fd439375378368b8950331a5cf58977a8c1f92d3796f59779"
SRC183 = SM / "sm183" / "gpu" / "sm183-rows-732.jsonl"
SRC185 = SM / "sm185" / "gpu" / "sm185-rows-732.jsonl"
NEW = G / "sm186-rows-732.jsonl"
SMOKE = G / "smoke-rows.jsonl"
U732 = W / "sm72s" / "artifacts" / "small-model" / "sm72s" / "eval-users-732-fit.json"
E2S = "@e2s-query"
REF, T24, F6 = "w8+s8hx8", "w8+lr2.16.4q8x8", "w8+lr2.16.4q6x8"
FMT = {T24: "T24", F6: "F6"}
MIN_USERS = 715
MIN_EFFECT = 0.05
TWO, IO = ("curve", "instant"), ("instant",)
KEY = {"curve": "ahead", "instant": "instant"}
BIG = {"sm91s2": ("sm91s2-big-showtime", "Big two-head (SM91s2)"), "sm99": ("sm99-big-inst-e2", "Big Instant-Only (SM99)")}
# key: new tag, plain name, release tag, release plain name, shipped format, heads, size, ceiling vs Big, Big key
MODELS = [
    ("sm183-th-ses", "six-layer Tiny two-head with session inputs (SM183)", "sm130-th-dec2ep32k-t91s2",
     "six-layer Tiny two-head (SM130)", T24, TWO, "Tiny", 1.0, "sm91s2"),
    ("sm183-io-ses", "six-layer Tiny Instant-Only with session inputs (SM183)", "sm130-io-dec2ep32k-t99",
     "six-layer Tiny Instant-Only (SM130)", T24, IO, "Tiny", 1.0, "sm99"),
    ("sm185-th-ses", "Small two-head with session inputs (SM185)", "sm118-e26-dec2ep32k-t91s2",
     "Small two-head (SM118)", F6, TWO, "Small", 0.5, "sm91s2"),
]
# release REF labels in SM183 / SM185's rows (equal to SM148's REF rows, checked before launch)
REL_REF_ALIAS = {"sm130-th-dec2ep32k-t91s2": "sm130-th-release", "sm130-io-dec2ep32k-t99": "sm130-io-release",
                 "sm118-e26-dec2ep32k-t91s2": "sm118-th-release"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lab(tag, v):
    return f"{tag}/{v}{E2S}"


def read_rows(path):
    rows, nonfinite = {}, {}
    if Path(path).exists():
        for raw in open(path, "rb"):
            try:
                r = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if "error" in r:
                continue
            if "benchmark" in r:
                rows.setdefault(r["label"], {}).setdefault(r["user_id"], r)
            elif "nonfinite" in r:
                nonfinite.setdefault(r["label"], set()).add(r["user_id"])
    return rows, nonfinite


def showtime():
    if sha(REPORT) != REPORT_SHA:
        raise SystemExit("[sm186] showtime_report.py changed: refusing")
    spec = importlib.util.spec_from_file_location("showtime_report", REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def as_loss(rows):
    return {u: {h: ((r["benchmark"][h]["LogLoss"], r["benchmark"][h]["size"]) if h in r["benchmark"] else (float("nan"), 0))
                for h in ("ahead", "instant")} for u, r in rows.items()}


def cells(r):
    return {h: r["benchmark"].get(h, {}).get("LogLoss") for h in ("ahead", "instant")}


def same(a, b, tol=1e-6):
    worst = 0.0
    for u in a:
        for h in ("ahead", "instant"):
            x, y = cells(a[u])[h], cells(b[u])[h]
            if (x is None) != (y is None):
                return False, float("inf")
            if x is not None:
                worst = max(worst, abs(x - y))
    return worst <= tol, worst


def smoke():
    if sha(SRC148) != SRC148_SHA or sha(SRC152) != SRC152_SHA:
        raise SystemExit("[sm186] SM148 / SM152 rows changed: refusing")
    s, snf = read_rows(SMOKE)
    r148, _ = read_rows(SRC148)
    r152, _ = read_rows(SRC152)
    r183, _ = read_rows(SRC183)
    r185, _ = read_rows(SRC185)
    users = [2388, 4676, 1866]
    checks = [  # (smoke label, reference rows, reference label)
        (lab("sm130-th-dec2ep32k-t91s2", T24), r148, lab("sm130-th-dec2ep32k-t91s2", T24)),
        (lab("sm118-e26-dec2ep32k-t91s2", F6), r152, lab("sm118-e26-dec2ep32k-t91s2", F6)),
        (lab("sm183-th-ses", REF), r183, lab("sm183-th-ses", REF)),
        (lab("sm185-th-ses", REF), r185, lab("sm185-th-ses", REF)),
    ]
    out, ok = {"checks": []}, True
    for L, ref, RL in checks:
        a = {u: s.get(L, {}).get(u) for u in users}
        if any(v is None for v in a.values()) or any(ref.get(RL, {}).get(u) is None for u in users):
            out["checks"].append({"label": L, "ok": False, "why": "missing rows"}); ok = False; continue
        eq, worst = same(a, {u: ref[RL][u] for u in users})
        out["checks"].append({"label": L, "vs": RL, "ok": eq, "worst": worst}); ok &= eq
    for L in (lab("sm183-th-ses", T24), lab("sm185-th-ses", F6)):
        a = s.get(L, {})
        fin = len(a) == 3 and all(v is not None and math.isfinite(v) for u in a for v in cells(a[u]).values())
        out["checks"].append({"label": L, "ok": fin, "why": "finite rows at the shipped format"}); ok &= fin
    out["ok"] = bool(ok)
    (G / "smoke-check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0 if ok else 1


def fmt(c):
    return "n/a" if not c else f"{c['value']:+.3f}% [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"


def report():
    if sha(SRC148) != SRC148_SHA or sha(SRC152) != SRC152_SHA:
        raise SystemExit("[sm186] SM148 / SM152 rows changed: refusing")
    st = showtime()
    rows, nf = {}, {}
    for p in (SRC148, SRC152, SRC183, SRC185, NEW):   # first source wins per (label, user)
        r, n = read_rows(p)
        for L, d in r.items():
            for u, row in d.items():
                rows.setdefault(L, {}).setdefault(u, row)
        for L, s in n.items():
            nf.setdefault(L, set()).update(s)
    for t, a in REL_REF_ALIAS.items():   # release REF rows: SM148's (identical to SM183 / SM185's aliases)
        rows.setdefault(lab(t, REF), rows.get(lab(a, REF), {}))
    fit = set(json.loads(U732.read_text())["users"])

    def cmp(la, lb, heads):
        a, b = rows.get(la, {}), rows.get(lb, {})
        users = sorted(u for u in fit if u in a and u in b)
        if len(users) < MIN_USERS:
            return {"pending": True, "users": len(users)}
        c = st.compare(as_loss(a), as_loss(b), as_loss(b), users)
        return {h: {"value": c[h]["pct_of_ref"], "ci": c[h]["pct_of_ref_ci"], "new": c[h]["new"], "ref": c[h]["ref"]}
                for h in heads} | {"users": c["users"]}

    res, pending, md = {"models": {}}, False, []
    md += ["# Session models at the shipped state formats (SM186): tables", "",
           "% change of the review-weighted benchmark LogLoss, paired user bootstrap (2,000 draws), 95% CI; 732 set.", "",
           "| model | format | head | (a) new vs release, both at format | (b) own format cost (new format vs new REF) "
           "| release format cost | budget: new format vs Big int8 (ceiling) | verdict |", "|---|---|---|---|---|---|---|---|"]
    for tag, name, rtag, rname, f, heads, size, ceil, bk in MODELS:
        btag, bname = BIG[bk]
        m = {"name": name, "release": rname, "format": FMT[f], "size": size, "ceiling": ceil, "big": bname,
             "a_vs_release_at_format": cmp(lab(tag, f), lab(rtag, f), heads),
             "b_own_format_cost": cmp(lab(tag, f), lab(tag, REF), heads),
             "release_format_cost": cmp(lab(rtag, f), lab(rtag, REF), heads),
             "budget_vs_big_int8": cmp(lab(tag, f), lab(btag, REF), heads),
             "report_new_vs_release_at_ref": cmp(lab(tag, REF), lab(rtag, REF), heads),
             "report_release_format_vs_big_int8": cmp(lab(rtag, f), lab(btag, REF), heads),
             "nonfinite_users": sorted(nf.get(lab(tag, f), set()))}
        if any(v.get("pending") for k, v in m.items() if isinstance(v, dict)):
            pending = True; m["verdict"] = "pending"; res["models"][tag] = m; continue
        rule1 = {h: m["budget_vs_big_int8"][h]["ci"][1] <= ceil for h in heads}
        growth = {h: m["b_own_format_cost"][h]["value"] - m["release_format_cost"][h]["value"] for h in heads}
        rule2 = {h: growth[h] <= MIN_EFFECT for h in heads}
        kept = {h: m["a_vs_release_at_format"][h]["ci"][1] < 0 and m["a_vs_release_at_format"][h]["value"] <= -MIN_EFFECT
                for h in heads}
        m |= {"rule1_budget": rule1, "rule2_format_cost_growth": growth, "rule2_ok": rule2, "gain_kept": kept,
              "verdict": "FITS" if all(rule1.values()) and all(rule2.values()) else "DOES NOT FIT"}
        res["models"][tag] = m
        for h in heads:
            md.append(f"| {name} | {FMT[f]} | {h} | {fmt(m['a_vs_release_at_format'][h])}{' kept' if kept[h] else ''} "
                      f"| {fmt(m['b_own_format_cost'][h])} | {fmt(m['release_format_cost'][h])} (growth {growth[h]:+.3f}%) "
                      f"| {fmt(m['budget_vs_big_int8'][h])} (+{ceil}%) {'pass' if rule1[h] else 'FAIL'} | {m['verdict']} |")
    md += ["", "Report only: new vs release at REF int8 (reproduces SM183 / SM185) and release at format vs Big int8 "
           "(reproduces SM164's 732-set cells).", "", "| model | head | new vs release at REF | release format vs Big int8 |",
           "|---|---|---|---|"]
    for tag, name, *_rest in MODELS:
        m = res["models"][tag]
        if m["verdict"] == "pending":
            continue
        for h in _rest[3]:
            md.append(f"| {name} | {h} | {fmt(m['report_new_vs_release_at_ref'][h])} "
                      f"| {fmt(m['report_release_format_vs_big_int8'][h])} |")
    res["pending"] = pending
    (HERE / "sm186-result.json").write_text(json.dumps(res, indent=1, default=list))
    (HERE / "sm186-result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 2 if pending else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"smoke": smoke, "report": report}.get(cmd, lambda: print(__doc__) or 64)())

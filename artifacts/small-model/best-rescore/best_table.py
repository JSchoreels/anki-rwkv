"""Best models on one LogLoss scale (best-rescore): the 732-user standard set in the newer scorer setup.

One scale = the setup of the session-input experiments (SM183, SM185, SM187): label "<tag>/w8+s8hx8@e2s-query", flags
--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000,
--pool 732 --users-file wt/sm72s/.../eval-users-732-fit.json (723 users = the 732 set minus 9 never-fit). Statistic: review-
weighted benchmark LogLoss (sum of LogLoss x size / sum of size) per head over the users every exact-setup model has a
finite row for (expected: all 723).

Also (CPU only, from rows that already exist):
  checks   for every model that also has rows of the older setup (w8+s8, the old headline card): the old rows on the old
           722 users (= the card value), the old rows on the 723 users, the per-user max |delta| old vs new rows.
  bridge   older card models with no exact-setup rows (SM63, SM92, SM98, SM101): their old w8+s8 rows on the same 723
           users (the state format w8+s8 vs w8+s8hx8 changes nothing measurable: see checks).

  python best_table.py            -> best-table.json, best-table.md next to this file; exit 0 all rows present, 2 pending
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
MAIN = Path("C:/Users/jonat/workspace/anki-rwkv")
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
OLD_USER_OUT = 4852   # in the 723 users, missing from the big model (1 leak-free epoch) normal-input rows -> old 722 set
NEW = "/w8+s8hx8@e2s-query"
OLD = "/w8+s8@e2s-query"
HEADS = {"curve": "ahead", "instant": "instant"}

BEST = HERE / "gpu/best-rows-732.jsonl"
SM183 = W / "sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl"
SM185 = W / "sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl"
SM187 = W / "sm187/artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl"
O_SM91S2 = (W / "sm91s2/artifacts/small-model/sm91s2/gpu/sm91s2-inputs.jsonl", "sm91s2-big-showtime" + OLD)
O_SM99 = (W / "sm99/artifacts/small-model/sm99/gpu/sm99-rows.jsonl", "sm99-big-inst-e2" + OLD)
O_SM118 = (W / "sm118/artifacts/small-model/sm118/gpu/sm118-rows.jsonl", "sm118-e26-dec2ep32k-t91s2" + OLD)
O_SM113 = (W / "sm113/artifacts/small-model/sm113/gpu/sm113-rows.jsonl", "sm113-inst-e35st-st-dec2ep32k-t99" + OLD)
O_SM130TH = (W / "sm130/artifacts/small-model/sm130/gpu/sm130-rows.jsonl", "sm130-th-dec2ep32k-t91s2" + OLD)
O_SM130IO = (W / "sm130/artifacts/small-model/sm130/gpu/sm130-rows.jsonl", "sm130-io-dec2ep32k-t99" + OLD)
O_FORK = (MAIN / "artifacts/small-model/showtime/gpu/showtime-rows.jsonl", "fork-shipped-big" + OLD)
O_SM72 = (W / "sm31/artifacts/small-model/sm31/gpu/sm31-inputs.jsonl", "big-leakfree-1ep" + OLD)

# role: release = shipped in the RWKV family release of 2026-11-28; session = session-input candidate; reference
MODELS = [
    dict(key="sm91s2", name="the show-time big model (SM91s2)", short="Big two-head", role="release", curve=True,
         src=(SM187, "sm91s2-big-release" + NEW), old=O_SM91S2, card=(0.299415, 0.276183), by="SM187"),
    dict(key="sm99", name="the show-time instant-only big model (SM99)", short="Big Instant-Only", role="release",
         curve=False, src=(BEST, "sm99-big-inst-e2" + NEW), old=O_SM99, card=(None, 0.275894), by="best-rescore"),
    dict(key="sm118", name="Small two-head (SM118)", short="Small two-head", role="release", curve=True,
         src=(SM185, "sm118-th-release" + NEW), old=O_SM118, by="SM185"),
    dict(key="sm113", name="Small Instant-Only (SM113)", short="Small Instant-Only", role="release", curve=False,
         src=(BEST, "sm113-io-release" + NEW), old=O_SM113, by="best-rescore"),
    dict(key="sm130th", name="the six-layer Tiny two-head model (SM130)", short="Tiny two-head", role="release",
         curve=True, src=(SM183, "sm130-th-release" + NEW), old=O_SM130TH, by="SM183"),
    dict(key="sm130io", name="the six-layer Tiny Instant-Only model (SM130)", short="Tiny Instant-Only",
         role="release", curve=False, src=(SM183, "sm130-io-release" + NEW), old=O_SM130IO, by="SM183"),
    dict(key="sm187ses", name="the Big cool-down with session inputs (SM187)", short="Big two-head + session",
         role="session", curve=True, src=(SM187, "sm187-big-ses" + NEW), by="SM187"),
    dict(key="sm185th", name="the Small two-head cool-down with session inputs (SM185)",
         short="Small two-head + session", role="session", curve=True, src=(SM185, "sm185-th-ses" + NEW), by="SM185"),
    dict(key="sm185io", name="the Small Instant-Only cool-down with session inputs (SM185)",
         short="Small Instant-Only + session", role="session", curve=False, src=(SM185, "sm185-io-ses" + NEW),
         by="SM185"),
    dict(key="sm185ioctl", name="the Small Instant-Only control retrain of SM185 (SM185 control)",
         short="Small Instant-Only control", role="control", curve=False, src=(SM185, "sm185-io-ctl" + NEW),
         by="SM185"),
    dict(key="sm183th", name="the Tiny two-head cool-down with session inputs (SM183)",
         short="Tiny two-head + session", role="session", curve=True, src=(SM183, "sm183-th-ses" + NEW), by="SM183"),
    dict(key="sm183io", name="the Tiny Instant-Only cool-down with session inputs (SM183)",
         short="Tiny Instant-Only + session", role="session", curve=False, src=(SM183, "sm183-io-ses" + NEW),
         by="SM183"),
    dict(key="fork", name="the shipped big model (fork RWKV)", short="fork RWKV", role="reference", curve=True,
         src=(BEST, "fork-shipped-big" + NEW), old=O_FORK, card=(0.300225, 0.277559), by="best-rescore"),
    dict(key="sm72", name="the big model (1 leak-free epoch) (SM72)", short="Big (1 leak-free epoch)",
         role="reference", curve=True, src=(BEST, "big-leakfree-1ep" + NEW), old=O_SM72, card=(0.29958, 0.277157),
         by="best-rescore"),
]
# older card rows without exact-setup rows: their old w8+s8 rows on the same users
BRIDGE = [
    dict(key="sm92", name="the show-time retrain of the default small model (SM92)", curve=True,
         old=(W / "sm92/artifacts/small-model/sm92/gpu/sm92-inputs.jsonl", "sm92-e26-dec1ep32k" + OLD),
         card=(0.300356, 0.276876)),
    dict(key="sm63", name="the default small model, 25 epochs (SM63)", curve=True,
         old=(W / "sm31/artifacts/small-model/sm31/gpu/sm31-inputs.jsonl",
              "s-w64kd-final-sc-lanes-leakfree-dec25-1ep32k-muon" + OLD), card=(0.300414, 0.277718)),
    dict(key="sm98", name="the Small Instant-Only model (SM98)", curve=False,
         old=(W / "sm98/artifacts/small-model/sm98/gpu/sm98-rows.jsonl", "sm98-inst-e35st-st-dec1ep32k" + OLD),
         card=(None, 0.276191)),
    dict(key="sm101", name="the Tiny Instant-Only model (SM101)", curve=False,
         old=(W / "sm101/artifacts/small-model/sm101/gpu/sm101-rows.jsonl", "sm101-c1-e38st-st-dec1ep32k" + OLD),
         card=(None, 0.27672)),
]

_CACHE = {}


def rows_of(path, label):
    """{user: row} with a finite benchmark row of that label (errors / nonfinite markers skipped)."""
    path = Path(path)
    if path not in _CACHE:
        got = {}
        if path.exists():
            for raw in open(path, "rb"):
                try:
                    r = json.loads(raw.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if "error" in r or "benchmark" not in r:
                    continue
                got.setdefault(r["label"], {})[r["user_id"]] = r
        _CACHE[path] = got
    rows = _CACHE[path].get(label, {})
    return {u: r for u, r in rows.items()
            if all(h in r["benchmark"] and math.isfinite(r["benchmark"][h]["LogLoss"]) for h in HEADS.values())}


def level(rows, users, head):
    h = HEADS[head]
    n = sum(rows[u]["benchmark"][h]["size"] for u in users)
    return sum(rows[u]["benchmark"][h]["LogLoss"] * rows[u]["benchmark"][h]["size"] for u in users) / n, n


def rel(p):
    p = str(p).replace("\\", "/")
    for root in ("C:/Users/jonat/workspace/wt/", "C:/Users/jonat/workspace/"):
        if p.startswith(root):
            return p[len(root):]
    return p


def f6(x):
    return "–" if x is None else f"{x:.6f}"


def main():
    pool = json.loads(USERS732.read_text())["users"]
    loaded = {m["key"]: rows_of(*m["src"]) for m in MODELS}
    have = {k: v for k, v in loaded.items() if v}
    users = sorted(set(pool).intersection(*[set(v) for v in have.values()])) if have else sorted(pool)
    old722 = [u for u in users if u != OLD_USER_OUT]
    res = {"setup": {"label": "<tag>" + NEW, "users_file": rel(USERS732), "pool": 732, "pool_users": len(pool),
                     "flags": "--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows "
                              "--prior-buckets 0,1,3,5,9,16,32,128,300,1000",
                     "statistic": "review-weighted benchmark LogLoss over the common users"},
           "users": len(users), "reviews": None, "models": [], "bridge": [], "pending": []}
    for m in MODELS:
        rows = loaded[m["key"]]
        e = {"key": m["key"], "name": m["name"], "short": m["short"], "role": m["role"], "scored_by": m["by"],
             "label": m["src"][1], "source": rel(m["src"][0]), "users_with_rows": len(rows)}
        if not rows:
            e["status"] = "pending"
            res["pending"].append(m["key"])
            res["models"].append(e)
            continue
        missing = [u for u in users if u not in rows]
        e["missing_common_users"] = missing
        if missing:
            e["status"] = "incomplete"
            res["pending"].append(m["key"])
            res["models"].append(e)
            continue
        e["status"] = "ok"
        e["curve_trained"] = m["curve"]
        for head in HEADS:
            v, n = level(rows, users, head)
            e[head] = v if (head == "instant" or m["curve"]) else None
            if head == "curve" and not m["curve"]:
                e["curve_untrained_value"] = v
            res["reviews"] = n
            e[f"{head}_without_user_{OLD_USER_OUT}"] = level(rows, old722, head)[0]
        e["checkpoint"] = next(iter(rows.values())).get("checkpoint")
        e["parameters"] = next(iter(rows.values())).get("parameters")
        if m.get("old"):
            o = rows_of(*m["old"])
            chk = {"old_label": m["old"][1], "old_source": rel(m["old"][0]), "old_users": len(o)}
            if all(u in o for u in users):
                for head in HEADS:
                    chk[f"{head}_old_rows_722"] = level(o, old722, head)[0]
                    chk[f"{head}_old_rows_723"] = level(o, users, head)[0]
                    h = HEADS[head]
                    chk[f"{head}_max_abs_user_delta"] = max(abs(o[u]["benchmark"][h]["LogLoss"] - rows[u]["benchmark"][h]["LogLoss"]) for u in users)
                chk["same_benchmark_sizes"] = all(o[u]["benchmark"][h]["size"] == rows[u]["benchmark"][h]["size"]
                                                  for u in users for h in HEADS.values())
            if m.get("card"):
                chk["card"] = dict(zip(HEADS, m["card"]))
            e["check_old_setup"] = chk
        res["models"].append(e)
    for b in BRIDGE:
        o = rows_of(*b["old"])
        e = {"key": b["key"], "name": b["name"], "label": b["old"][1], "source": rel(b["old"][0]),
             "card": dict(zip(HEADS, b["card"]))}
        if all(u in o for u in users):
            for head in HEADS:
                v = level(o, users, head)[0]
                e[head] = v if (head == "instant" or b["curve"]) else None
                e[f"{head}_old_rows_722"] = level(o, old722, head)[0]
            e["status"] = "ok"
        else:
            e["status"] = f"rows miss {sum(u not in o for u in users)} users"
        res["bridge"].append(e)
    (HERE / "best-table.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    write_md(res)
    print(f"[best-table] {len(users)} common users, {res['reviews']} reviews; pending: {', '.join(res['pending']) or 'none'}")
    return 2 if res["pending"] else 0


def write_md(res):
    s = res["setup"]
    md = ["# Best models on one LogLoss scale (732-user standard set, newer scorer setup)", "",
          f"One scale: label `{s['label']}`, pool 732 with `{s['users_file']}` ({s['pool_users']} users = the 732 set "
          f"minus 9 never-fit), flags `{s['flags']}`. Review-weighted benchmark LogLoss over the {res['users']} users "
          f"that every scored model has (reviews per head: {res['reviews']:,}). Lower is better. Instant-Only models "
          "never trained the curve head, so their curve is not shown." if res["reviews"] else "No rows yet.", "",
          "| model | role | curve | instant | users | label | source |", "|---|---|---|---|---|---|---|"]
    for e in res["models"]:
        if e["status"] != "ok":
            md.append(f"| {e['name']} | {e['role']} | {e['status']} | {e['status']} | {e['users_with_rows']} | "
                      f"`{e['label']}` | `{e['source']}` |")
            continue
        md.append(f"| {e['name']} | {e['role']} | {f6(e['curve'])} | {f6(e['instant'])} | {res['users']} | "
                  f"`{e['label']}` | `{e['source']}` |")
    md += ["", "Roles: release = shipped in the RWKV family release of 2026-11-28; session = cool-down with session "
           "inputs (candidate); control = matched control retrain; reference = older big models.", "",
           "## Older card rows on the same users (bridge, w8+s8 rows of the older setup)", "",
           "These models have no rows in the newer setup. Their older show-time rows (w8+s8 state format, same "
           "scorer flags except the state format) recomputed on the same users. The checks below show that the "
           "state format moves single users by at most about 1e-4 and the review-weighted LogLoss by at most about 4e-6 (0.001%), so these sit on the same scale.", "",
           "| model | curve | instant | card value (old 722 users) | label | source |", "|---|---|---|---|---|---|"]
    for e in res["bridge"]:
        if e["status"] != "ok":
            md.append(f"| {e['name']} | {e['status']} | | | `{e['label']}` | `{e['source']}` |")
            continue
        md.append(f"| {e['name']} | {f6(e['curve'])} | {f6(e['instant'])} | {f6(e['card']['curve'])} / "
                  f"{f6(e['card']['instant'])} | `{e['label']}` | `{e['source']}` |")
    md += ["", "## Checks: older setup vs this scale (same model)", "",
           f"Old rows on the old 722 users should reproduce the card; the 723rd user (user {OLD_USER_OUT}) explains "
           "the offset; old and new rows of the same model should agree per user.", "",
           "| model | head | card (old, 722 users) | old rows, 722 users | old rows, 723 users | new rows, 723 users | "
           "new rows without the 723rd user | max per-user abs. diff old vs new |", "|---|---|---|---|---|---|---|---|"]
    for e in res["models"]:
        c = e.get("check_old_setup")
        if e["status"] != "ok" or not c or f"curve_old_rows_722" not in c:
            continue
        for head in HEADS:
            if head == "curve" and e["curve"] is None:
                continue
            card = (c.get("card") or {}).get(head)
            md.append(f"| {e['name']} | {head} | {f6(card)} | {f6(c[head + '_old_rows_722'])} | "
                      f"{f6(c[head + '_old_rows_723'])} | {f6(e[head])} | {f6(e[head + '_without_user_' + str(OLD_USER_OUT)])} | "
                      f"{c[head + '_max_abs_user_delta']:.2e} |")
    (HERE / "best-table.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

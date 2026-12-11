"""Issue #9 counts, aggregate only. Read-only on the inventory cache: index/pairs/arrays are read; group caches,
strict-block files and index saves go to a scratch dir. Prints rounded aggregates only."""
import json, math, os, shutil, sys, time
from pathlib import Path
REPO = Path(r"C:/Users/jonat/workspace/anki-rwkv")
sys.path.insert(0, str(REPO / "scripts"))
SCR = Path(sys.argv[1])
import dx_consent as dc
import donations_incremental as inc
import publish_donations_page as pp

cache = inc.Cache(inc.DEFAULT_CACHE)  # dirs exist already; __init__ only reads index.json
real_root = cache.root
(SCR / "groups").mkdir(parents=True, exist_ok=True)
shutil.copy2(real_root / "pairs.npz", SCR / "pairs.npz")
cache.root = SCR
cache.groups = SCR / "groups"
cache.save = lambda: None
cache.index_path = SCR / "index-unused.json"

rows = dc.load_consents(dc.DEFAULT_CONSENTS)
export_ms = max(r["recorded_at"] for r in rows)
first_row_ms = min(r["recorded_at"] for r in rows)
ledger = dc.load_ledger(dc.DEFAULT_LEDGER)
releasable = dc.releasable_uploads(rows, ledger)
_, wh = dc.ledger_withdrawn(ledger)
answered = {}
for r in rows:
    n = dc.campaign_upload(r["destination"]) if r["destination"] else None
    if n:
        answered.setdefault(n, set()).add((r["public_sharing"], r["text_version"]))
index = dc.conform_index(dc.DEFAULT_CONFORM_STATE)

folders = [Path(f) for f in pp.DEFAULT_FOLDERS]
items = inc.scan(folders, pp.SOURCES, settle=0)
idx = cache.index
cols = []
for it in items:
    meta = idx["files"].get(it["fkey"])
    if meta is None or it["source"] != "campaign":
        continue
    pid = inc.path_id(it)
    ghosts = idx["ghosts"].get(pid, [])
    arrival = it["arrival"]
    for k, sub in enumerate(meta["subs"]):
        cols.append({"ckey": f"{it['fkey']}:{k}", "fkey": it["fkey"], "k": k, "pid": pid, "source": it["source"],
                     "label": sub["label"], "kind": sub["kind"], "sha": sub["sha"], "row": sub["row"],
                     "n": sub["n"], "lo": sub["lo"], "hi": sub["hi"], "arrival": arrival, "first_arrival": arrival,
                     "ghosts": ghosts, "folder": it["folder"], "name": it["name"], "size": it["size"],
                     "mtime_ns": it["mtime_ns"]})
by_name = {Path(f).name: Path(f) for f in folders}
# consent key (source Worker name) per collection; keep files uploaded up to the consents export (consistent snapshot)
keyed = []
no_key = 0
for c in cols:
    src, rec = dc.consent_source(by_name[c["folder"]] / c["name"], index)
    name = dc.campaign_upload(src) if src else None
    t = inc.worker_upload_ms(name) if name else None
    if name is None or t is None:
        no_key += 1
        continue
    c["cname"], c["t"], c["donor"] = name, t, name[5:41]
    keyed.append(c)
snap = [c for c in keyed if c["t"] <= export_ms]
rel = pp.releasable_cols(snap, folders, releasable, wh, index)
relkeys = {c["ckey"] for c in rel}
print("campaign collections in cache:", len(cols), "without a consent key:", no_key, "after export time:",
      len(keyed) - len(snap))
print("consents export up to", time.strftime("%Y-%m-%d %H:%M", time.gmtime(export_ms / 1000)),
      "first row", time.strftime("%Y-%m-%d %H:%M", time.gmtime(first_row_ms / 1000)))

pairs = inc.update_pairs(cache, snap)
groups, *_ = inc.group_cols(snap, pairs)
with_rev = [g for g in groups if any(snap[i]["n"] for i in g)]
partial = [g for g in with_rev if any(snap[i]["ckey"] in relkeys for i in g)
           and not all(snap[i]["ckey"] in relkeys for i in g)]
full = [g for g in with_rev if all(snap[i]["ckey"] in relkeys for i in g)]
print("donor groups with reviews:", len(with_rev), "fully releasable:", len(full), "partly releasable:", len(partial))

def rsig(x, s=2):
    return 0 if not x else int(round(x, s - 1 - int(math.floor(math.log10(abs(x))))))

def figures(sub, scope):
    if not any(c["n"] for c in sub):
        return 0, 0
    agg = inc.compute(cache, sub, history=False, pairs=pairs, scope=scope, gc=False)["agg"]
    return int(agg["donors_with_reviews"]), pp.milestone_reviews(agg)

full_cols = [snap[i] for g in full for i in g]
d_fbm, r_fbm = figures(rel, "-issue9fbm")
d_strict, r_strict = figures([c for c in full_cols if c["ckey"] in relkeys], "-issue9strict")
fl = lambda d: d // 5 * 5
print(f"filter-before-merge (page/stage rule): donors {fl(d_fbm)}, reviews {rsig(r_fbm)}")
print(f"strict full-build rule (every merged file releasable): donors {fl(d_strict)}, reviews {rsig(r_strict)}")
print(f"gain: donors {fl(d_fbm - d_strict)} (floored), reviews {rsig(r_fbm - r_strict)}")

# re-prompt audience by donor ID (campaign collection ID)
CUT = first_row_ms
per = {}
for c in keyed:  # all files known, also after the export (their answers are unknown in this export)
    per.setdefault(c["donor"], []).append(c)
cat = {}
for donor, cs in per.items():
    pre = [c for c in cs if c["t"] < CUT and c["cname"] not in answered]
    if not pre:
        continue
    later = [c for c in cs if c["t"] >= CUT]
    later_known = [c for c in later if c["t"] <= export_ms]
    yes = any(c["ckey"] in relkeys for c in later_known)
    ext = {c["cname"].rsplit(".", 1)[-1] for c in pre}
    client = "helper" if ext == {"revlog"} else ("fork" if ext == {"colpkg"} else "mixed")
    if not later:
        k = "no_upload_since"
    elif yes:
        k = "reuploaded_yes"
    elif later_known:
        k = "reuploaded_no_only"
    else:
        k = "reuploaded_after_export_unknown"
    cat.setdefault(k, {}).setdefault(client, []).append(donor)
tot = sum(len(v) for d in cat.values() for v in d.values())
print("donor IDs with an upload before the checkbox (no consents row):", fl(tot))
for k, d in sorted(cat.items()):
    print(f"  {k}: {fl(sum(len(v) for v in d.values()))}  by client " +
          ", ".join(f"{cl} {fl(len(v))}" for cl, v in sorted(d.items())))
# reviews of the never-re-uploaded audience (what a re-prompt could add at most, as of their last upload)
aud = set(sum(cat.get("no_upload_since", {}).values(), []))
aud_cols = [c for c in snap if c["donor"] in aud]
d_aud, r_aud = figures(aud_cols, "-issue9aud")
print(f"never re-uploaded audience: donor groups {fl(d_aud)}, reviews {rsig(r_aud)}")
reup = set(sum(cat.get("reuploaded_yes", {}).values(), []))

"""Push donated review logs to the two Hugging Face datasets (D-1230-04). CPU only, low priority. Guide: docs/HF_DATASETS.md.

  push_datasets.py private [--dry-run]                 new or changed campaign donors -> anki-revlogs-private (members only)
  push_datasets.py public [--dry-run] [--force]        a complete new version of the consented uploads -> anki-revlogs-public (MIT)
  push_datasets.py hourly                              private every hour, public once on Sundays from 04:00 (the scheduled task)

Private: donors keep their number between runs (state: LOCAL/registry.json). A donor is rebuilt only when their files
changed, and removed when their files are gone (withdrawn) or joined another donor. The donors of the held-out list
(mit-history/20261226/heldout.json) keep their role, whatever file arrives later. Refuses if the repo is not private.
Public: staged by per-file consent, built, re-keyed, scanned (dx_scan --for-publication); pushed only if every check
passes and the consent list is fresh. A version is tagged only after the remote files match the manifest.
Everything per donor stays in LOCAL; the log holds aggregates only. Stop: create LOCAL/STOP."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_n, "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "scripts"))
import donations_incremental as inc  # noqa: E402
import donations_to_dataset as dtd  # noqa: E402
import donor_inventory as inv  # noqa: E402
import dx_consent as dc  # noqa: E402
import review_dedup as rd  # noqa: E402

HOME = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations"; LOCAL = HOME / "hf"; CACHE = HOME / "inventory-cache"
HELD = HOME / "mit-history/20261226/heldout.json"; DELTA = REPO / "data/hf-private-delta"; PUB = REPO / "data/hf-public-build"
PRIVATE, PUBLIC = "open-spaced-repetition/anki-revlogs-private", "open-spaced-repetition/anki-revlogs-public"
CONFORMED = "D:/anki-rwkv-revlog-only/Anki Data"; HF = str(Path.home() / ".local/bin/hf.exe"); TABLES = ("revlogs", "cards", "decks")
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
MAX_REMOVED, MAX_CHANGED, MIN_NEW_PUBLIC, CONSENT_HOURS, NEAR = 0.02, 0.3, 50, 26, 0.1
UID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"); J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def log(m):
    LOCAL.mkdir(parents=True, exist_ok=True); line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"; print(line, flush=True)
    with open(LOCAL / "push.log", "a", encoding="utf-8") as f: f.write(line + "\n")


class Stop(Exception): pass


def save(p, o): p = Path(p); t = p.with_suffix(".tmp"); t.write_text(json.dumps(o), encoding="utf-8"); os.replace(t, p)


def hf(*a, retries=1):
    for k in range(retries):
        r = subprocess.run([HF, *a], capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=FLAGS, stdin=subprocess.DEVNULL)
        if r.returncode == 0: return r.stdout
        if k + 1 < retries: time.sleep(120)
    raise Stop(f"hf {a[0]} {a[1]} failed: " + re.sub(r"hf_\w+", "hf_***", (r.stderr or r.stdout).strip())[-300:])


def info(repo): return json.loads(hf("datasets", "info", repo, "--json", retries=3))


def remote_files(repo): return {x["rfilename"] for x in info(repo)["siblings"]}                 # `hf datasets ls -R` lists the same files, but takes minutes


def tag(repo, name, message): hf("repos", "tag", "create", repo, name, "-m", message, "--type", "dataset", retries=3)


# ------------------------------------------------------------------------------------------------ private: who is a donor
class ReadCache(inc.Cache):
    """The watcher's inventory cache, read only, from a copied index."""
    def __init__(self, snap): self.root, self.files, self.ghost_dir, self.groups = CACHE, CACHE / "files", CACHE / "ghosts", CACHE / "groups"; self.index_path = snap / "index.json"; self.index = J(self.index_path)


def current_donors(snap):
    """Today's campaign donors by the campaign page's own grouping: [{names, ckeys, paths, subs, members}], and the file names not grouped yet."""
    for n in ("index.json", "pairs.npz"): shutil.copy2(CACHE / n, snap / n)
    cache, cols, waiting = ReadCache(snap), [], set()
    for it in inc.scan(dtd.FOLDERS, inc.SOURCES, settle=0):
        meta = cache.index["files"].get(it["fkey"])
        if meta is None: waiting.add(it["name"]); continue
        cols += [dict(ckey=f"{it['fkey']}:{k}", fkey=it["fkey"], k=k, source=it["source"], label=s["label"], kind=s["kind"], sha=s["sha"], row=s["row"], n=s["n"], lo=s["lo"], hi=s["hi"], path=it["path"], name=it["name"]) for k, s in enumerate(meta["subs"])]
    with np.load(snap / "pairs.npz", allow_pickle=False) as z: U, ia, ib, sh, ready = [str(x) for x in z["universe"]], z["ia"].tolist(), z["ib"].tolist(), z["sh"].tolist(), "cards_checked" in z.files
    if not ready: raise Stop("the watcher has not checked the shared reviews yet: run it first")
    known = set(U); waiting |= {c["name"] for c in cols if c["n"] and c["ckey"] not in known}; cols = [c for c in cols if not c["n"] or c["ckey"] in known]; keys = {c["ckey"]: i for i, c in enumerate(cols)}
    pairs = {(U[a], U[b]): s for a, b, s in zip(ia, ib, sh) if U[a] in keys and U[b] in keys}; groups = inc.group_cols(cols, pairs)[0]; out = []
    near = defaultdict(set)                                                                             # files sharing 10%+: other donors, but never on both sides of a test
    for (a, b), s in pairs.items():
        a, b = keys[a], keys[b]
        if s >= NEAR * min(cols[a]["n"], cols[b]["n"]) > 0: near[a].add(cols[b]["name"]); near[b].add(cols[a]["name"])
    led = dc.load_ledger(dc.DEFAULT_LEDGER); gone, hashes = dc.ledger_withdrawn(led)
    if hashes: raise Stop("the withdrawal ledger names files by hash: handle them by hand first")
    for g in groups:
        g = [i for i in g if cols[i]["source"] == inc.SOURCES[0]]                                    # campaign files only
        if any(u in cols[i]["name"].lower() for i in g for u in gone): continue                        # withdrawn
        if sum(cols[i]["n"] for i in g): out.append(dict(names=[cols[i]["name"] for i in g], ckeys=[cols[i]["ckey"] for i in g], paths=[cols[i]["path"] for i in g], subs=[cols[i]["k"] for i in g], members=g, near={x for i in g for x in near[i]}))
    return out, waiting


def assign(groups, reg, waiting, held):
    """Give every donor their number. -> (users: {number: group}, removed, untouched). Pure function, see check_push_datasets.py."""
    owner = {n: int(u) for u, r in reg["users"].items() for n in r["names"]}; role_of = {}
    for h in held:
        for x in [*h["files"], *h["collection_ids"]]: role_of[x] = {"stop": "stopping"}.get(h["group"], h["group"])
    claim = []
    for gi, g in enumerate(groups):
        roles = {role_of[x] for n in g["names"] for x in [n, *UID.findall(n.lower())] if x in role_of}; g["held"] = "test" if "test" in roles else next(iter(roles), None)
        g["apart"] = any(x in role_of for n in g.get("near", ()) for x in [n, *UID.findall(n.lower())])       # shares reviews with a held-out donor: never for training
        for u, k in Counter(owner[n] for n in set(g["names"]) if n in owner).items():
            claim.append((not (g["held"] and reg["users"][str(u)]["role"] == g["held"]), -k, u, gi))
    users, taken = {}, set()
    for _, _, u, gi in sorted(claim):                                                                  # held-out number first, then most files in common, then the oldest number
        if u not in users and gi not in taken: users[u] = groups[gi]; taken.add(gi)
    nxt = reg["next"]
    for gi, g in enumerate(groups):
        if gi not in taken: users[nxt] = g; nxt += 1
    for u, g in users.items(): g["role"] = g["held"] or (reg["users"].get(str(u)) or {}).get("role", "new"); g["role"] = "left_out" if g["apart"] and g["role"] == "new" else g["role"]; g["sig"] = hashlib.sha256("|".join(sorted(g["ckeys"])).encode()).hexdigest()
    untouched = {int(u) for u, r in reg["users"].items() if waiting & set(r["names"])}               # a file is still being read: next run
    users = {u: g for u, g in users.items() if u not in untouched}; seen = {n for g in users.values() for n in g["names"]}
    users = {u: g for u, g in users.items() if str(u) in reg["users"] or not any(owner.get(n) in untouched for n in g["names"])}
    return users, sorted(int(u) for u in reg["users"] if int(u) not in users and int(u) not in untouched), untouched, nxt


# ------------------------------------------------------------------------------------------------ private: build
def ranks(v, universe): return np.searchsorted(np.unique(universe), v).astype(np.int64)


def build(job):
    """One donor in the show-time layout; the same rules as the frozen December 26 set (SM247)."""
    g, user, out, scratch = job; scratch = Path(scratch) / f"b{user}"; scratch.mkdir(parents=True, exist_ok=True)
    try:
        parts, days = [], []
        for path, k in zip(g["paths"], g["subs"]):
            got = None
            for kk, (_, db, _, _) in enumerate(inv.entry_sources(path, scratch, f"x{k}")):
                try:
                    if kk == k: got = dtd.extract_arrays(db)
                finally:
                    if Path(db).parent == scratch: Path(db).unlink(missing_ok=True)
            if got is None: return user, 0, "collection missing"
            parts.append(got[:3]); days.append(got[3])
        prio = sorted(range(len(parts)), key=lambda i: (-int(parts[i][0].size), g["members"][i])); rev, cards, decks = dtd.merge_donor([parts[i] for i in prio]); c, b = rd.within_donor(rev); rev = rev[~(c | b)]; rev = rev[rev["id"] >= dtd.MIN_REVIEW_MS]
        if not rev.size: return user, 0, None
        nda, _ = dtd.next_day_at(next((days[i] for i in prio if days[i]), {}), int(rev["id"].max())); show = dtd.build_revlogs(rev, nda, show_time=True)
        if show is None or not len(show): return user, 0, None
        cu, du, pa = np.r_[cards["id"], rev["cid"]], np.r_[decks["id"], cards["did"]], decks["parent"]; show["card_id"] = ranks(show["card_id"].to_numpy(), cu)
        dtd.write_user(Path(out), user, show, pd.DataFrame({"card_id": ranks(cards["id"], cu), "note_id": ranks(cards["nid"], cards["nid"]), "deck_id": ranks(cards["did"], du)}), pd.DataFrame({"deck_id": ranks(decks["id"], du), "parent_id": np.where(np.isin(pa, du), ranks(pa, du), -1), "preset_id": ranks(decks["preset"], decks["preset"])}))
        return user, len(show), None
    except Exception as e: return user, 0, type(e).__name__  # noqa: BLE001 - no message: it can hold a file name
    finally: shutil.rmtree(scratch, ignore_errors=True)


def first_registry():
    """The frozen December 26 set as the starting point."""
    L = HOME / "sm247"; g = J(L / "groups.json"); role = {u: r for k, r in (("train", "train"), ("stop", "stopping"), ("test", "test")) for u in g[k]}; rows = {json.loads(l)["user"]: json.loads(l).get("rows", 0) for l in open(L / "build.jsonl")}; users = {}
    for p in J(L / "pick.json"):
        d, u = p["donor"], p["user"]
        if rows.get(u): users[str(u)] = dict(names=sorted({Path(x).name for x in d["paths"]}), sig=hashlib.sha256("|".join(sorted(d["ckeys"])).encode()).hexdigest(), role=role.get(u, "left_out"), rows=rows[u], since="2026-12-26")
    return dict(users=users, next=max(p["user"] for p in J(L / "pick.json")) + 1, empty={})


PRIVATE_CARD = (REPO / "docs/hf/private-README.md", REPO / "docs/hf/private-LICENSE.txt")


def same(users, old, have):
    """Nothing to upload: same donors, files, roles and row counts as the last run, and exactly these donors online."""
    return users == old and have == {int(u) for u in users}


def public_due(now, tried):
    """The weekly public version: the first run on a Sunday from 04:00, one attempt a day."""
    return now.tm_wday == 6 and now.tm_hour >= 4 and tried != time.strftime("%Y-%m-%d", now)


def private(dry=False):
    if info(PRIVATE)["private"] is not True: raise Stop("the private dataset is not private")
    remote = remote_files(PRIVATE); reg = J(LOCAL / "registry.json") if (LOCAL / "registry.json").exists() else first_registry()
    have = {int(m[1]) for f in remote if (m := re.match(r"revlogs/user_id=(\d+)/", f))}
    if not (LOCAL / "registry.json").exists() and (miss := {int(u) for u in reg["users"]} - have): raise Stop(f"the first upload is not complete: {len(miss)} donors missing")
    if not (LOCAL / "registry.json").exists() and not dry and "2026-12-26" not in hf("repos", "tag", "list", PRIVATE, "--type", "dataset", "-q"): tag(PRIVATE, "2026-12-26", "Frozen copy behind the first MIT family")
    tmp = Path(tempfile.mkdtemp(prefix="push-datasets-"))
    try:
        groups, waiting = current_donors(tmp); users, removed, untouched, nxt = assign(groups, reg, waiting, J(HELD)["donors"]); old = reg["users"]
        todo = [u for u, g in users.items() if (old.get(str(u)) or {}).get("sig") != g["sig"] and reg["empty"].get(g["sig"]) is None]; new = [u for u in todo if str(u) not in old]
        log(f"private: {len(users)} donors today, {len(new)} new, {len(todo) - len(new)} changed, {len(removed)} removed or merged, {len(untouched)} waiting; roles {dict(Counter(g['role'] for g in users.values()))}")
        if len(removed) > MAX_REMOVED * len(old) or len(todo) - len(new) > MAX_CHANGED * len(old): raise Stop("too many donors removed or changed at once: look before pushing")
        if dry: return
        shutil.rmtree(DELTA, ignore_errors=True); DELTA.mkdir(parents=True); res = {}
        with ProcessPoolExecutor(2) as ex:
            for k, (u, n, err) in enumerate(ex.map(build, [(users[u], u, str(DELTA), str(tmp)) for u in todo], chunksize=4), 1):
                res[u] = (n, err)
                if k % 500 == 0: log(f"private: {k}/{len(todo)} built")
        bad = {u for u, (n, e) in res.items() if e}; empty = {u for u, (n, e) in res.items() if not e and not n}
        if len(bad) > 0.02 * max(len(todo), 50): raise Stop(f"{len(bad)} donors failed to build: {dict(Counter(e for _, e in res.values() if e))}")
        today = time.strftime("%Y-%m-%d"); R = {k: dict(v) for k, v in old.items() if int(k) not in removed}
        for u, (n, e) in res.items():
            if u in bad: continue                                                                      # unchanged entry: tried again next time
            if u in empty: reg["empty"][users[u]["sig"]] = today; continue
            R[str(u)] = dict(names=sorted(set(users[u]["names"])), sig=users[u]["sig"], role=users[u]["role"], rows=n, since=(old.get(str(u)) or {}).get("since", today))
        for u, g in users.items():
            if str(u) in R: R[str(u)]["role"] = g["role"]
        by = defaultdict(list); [by[r["role"]].append(int(u)) for u, r in sorted(R.items(), key=lambda x: int(x[0]))]; lists = {k: by.get(k, []) for k in ("train", "stopping", "test", "left_out", "new")}
        if same(R, old, have): save(LOCAL / "registry.json", dict(users=R, next=nxt, empty=reg["empty"])); return log(f"PRIVATE DONE: {len(R)} donors, nothing new, {len(bad)} to retry")
        (DELTA / "splits.json").write_text(json.dumps(dict(updated=today, **lists))); card, lic = (p.read_text(encoding="utf-8") for p in PRIVATE_CARD)
        for a, b in {"DATE": today, "DONORS": f"{len(R):,}", "REVIEWS": f"{sum(r['rows'] for r in R.values()) / 1e6:,.1f}", **{k.upper(): f"{len(v):,}" for k, v in lists.items()}}.items(): card = card.replace("{" + a + "}", b)
        (DELTA / "README.md").write_text(card, encoding="utf-8"); (DELTA / "LICENSE").write_text(lic, encoding="utf-8")
        if info(PRIVATE)["private"] is not True: raise Stop("the private dataset is not private")
        hf("upload", PRIVATE, str(DELTA), ".", "--type", "dataset", "--commit-message", f"{today}: {len(R)} donors", retries=4)
        stale = sorted(have - {int(u) for u in R})
        for i in range(0, len(stale), 60): hf("repos", "delete-files", PRIVATE, *(f"{t}/user_id={u}/*" for u in stale[i:i + 60] for t in TABLES), "--type", "dataset", "--commit-message", f"{today}: removed donors", retries=3)
        now = {int(m[1]) for f in remote_files(PRIVATE) if (m := re.match(r"revlogs/user_id=(\d+)/", f))}
        if now != {int(u) for u in R}: raise Stop(f"the private dataset does not match after the push: {len(now ^ {int(u) for u in R})} donors differ")
        save(LOCAL / "registry.json", dict(users=R, next=nxt, empty=reg["empty"])); shutil.rmtree(DELTA, ignore_errors=True); log(f"PRIVATE DONE: {len(R)} donors, {len(res) - len(bad) - len(empty)} pushed, {len(stale)} removed, {len(bad)} to retry")
    finally: shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ public
MIN_RUN = 20


def ids_path(ckey): f, k = ckey.rsplit(":", 1); return CACHE / "files" / f / f"{k}.ids.npy"


def runs(a, b, least=MIN_RUN):
    """Positions in the sorted review ids `a` that lie in unbroken runs of `least` or more ids also held by `b`."""
    if len(a) < least or not len(b): return np.zeros(0, np.int64)
    lo, hi = np.searchsorted(b, [a[0], a[-1] + 1]); b = np.asarray(b[lo:hi])
    if len(b) < least: return np.zeros(0, np.int64)
    i = np.searchsorted(a, b); i[i == len(a)] = 0; h = np.unique(i[a[i] == b])
    if len(h) < least: return np.zeros(0, np.int64)
    start = np.r_[0, np.flatnonzero(np.diff(h) != 1) + 1]; size = np.diff(np.r_[start, len(h)]); return h[np.repeat(size >= least, size)]


def cards(ckey): return np.load(str(ids_path(ckey)).replace(".ids.npy", ".ev.npy"), mmap_mode="r")["cid"]


def true_copies(a, card_a, b, card_b):
    """`runs`, minus matches by accident: collections converted from other tools hold times in whole seconds, which fit any busy history. Those need the same card too."""
    h = runs(a, b)
    if not len(h) or len(whole := h[a[h] % 1000 == 0]) == 0: return h
    ca, cb = card_a(), card_b()
    if len(ca) != len(a) or len(cb) != len(b): return h                    # cannot tell: leave them out of the public set
    bad = whole[ca[whole] != cb[np.searchsorted(b, a[whole])]]; return np.setdiff1d(h, bad)


def shared_runs(job): x, others = job; a = np.load(ids_path(x)); got = [true_copies(a, lambda: cards(x), np.load(ids_path(y), mmap_mode="r"), lambda y=y: cards(y)) for y in others]; return x, a[np.unique(np.concatenate(got))] if got else a[:0]


def inherited(out, staged):
    """Reviews in consented files that also stand, as a run of 20 or more, in the history of someone outside the public set (a shared deck exported with its
    author's reviews). Written to `out` per upload name, for the converter to leave out. People are told apart by the inventory's same-person links."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = J(CACHE / "index.json")["files"]; name = {it["fkey"]: it["name"] for it in inc.scan([CONFORMED], inc.SOURCES, settle=0)}; ok = {f"{f}:{k}" for f, n in name.items() if n in staged and f in idx for k in range(len(idx[f]["subs"]))}
    with np.load(CACHE / "pairs.npz", allow_pickle=False) as z: U, A, B, S = z["universe"].astype(str), z["ia"], z["ib"], z["sh"]
    n = np.array([idx[f]["subs"][int(k)]["n"] if f in idx else 0 for f, k in (u.rsplit(":", 1) for u in U)]); same = S >= inc.inv.SAME_SHARE * np.maximum(np.minimum(n[A], n[B]), 1); first = {}
    ids = [(i, first.setdefault(d, i)) for i, u in enumerate(U) if (f := u.rsplit(":", 1)[0]) in idx and (d := inc.inv.donor_id(idx[f]["name"]))]; A1, B1 = (np.r_[x[same], [q[k] for q in ids]].astype(np.int64) for k, x in enumerate((A, B)))
    who = connected_components(coo_matrix((np.ones(len(A1)), (A1, B1)), shape=(len(U),) * 2), directed=False)[1]; pub = np.array([u in ok for u in U]); inside = np.zeros(who.max() + 1, bool); inside[who[pub]] = True
    if (missing := len(ok) - int(pub.sum())) > 0.2 * len(ok): raise Stop(f"{missing} consented collections are not compared with the others yet")
    jobs = defaultdict(list)
    for a, b in ((A, B), (B, A)):
        for i in np.flatnonzero((S >= MIN_RUN) & pub[a] & ~inside[who[b]] & (n[b] > 0)): jobs[str(U[a[i]])].append(str(U[b[i]]))
    drop = defaultdict(list)
    with ProcessPoolExecutor(10) as ex:
        for x, ids in ex.map(shared_runs, jobs.items(), chunksize=4):
            if len(ids): drop[name[x.rsplit(":", 1)[0]]].append(ids)
    np.savez(out, **{k: np.unique(np.concatenate(v)) for k, v in drop.items()}); log(f"public: {sum(len(np.unique(np.concatenate(v))) for v in drop.values())} reviews in {len(drop)} files also belong to someone without public consent; left out")


def fresh_consents():
    s = J(HOME / "consents-refresh.json"); age = (time.time() - s["unix"]) / 3600
    if not s["result"].startswith("REFRESHED") or age > CONSENT_HOURS: raise Stop(f"the consent list is not fresh ({age:.0f} h, {s['result'][:40]})")


def py(script, *a):
    r = subprocess.run([sys.executable, "-X", "utf8", str(REPO / "scripts" / script), *map(str, a)], capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=FLAGS, cwd=REPO)
    return r.returncode, r.stdout, r.stderr


def public(dry=False, force=False, reuse=None, suffix=""):
    fresh_consents(); state = J(LOCAL / "public.json") if (LOCAL / "public.json").exists() else dict(files=0, versions=[]); day = time.strftime("%Y%m%d"); version = f"dx-a-{day}{suffix}"
    if version in state["versions"]: return log(f"public: {version} is already out")
    if reuse: build_dir, dmap, staged = Path(reuse), Path(str(reuse) + "-donor-map.json"), None
    else:
        shutil.rmtree(PUB, ignore_errors=True); PUB.mkdir(parents=True); build_dir, dmap = PUB / "build", PUB / "donor-map.json"
        rc, o, e = py("dx_export.py", "--stage-to", PUB / "stage", "--folder", CONFORMED, "--conform-state", dc.DEFAULT_CONFORM_STATE)
        if rc: raise Stop(f"staging failed ({rc})")
        staged = json.loads(o)["staged"]; log(f"public: {staged} consented files")
        if staged < state["files"] + MIN_NEW_PUBLIC and not force: return log("public: fewer than 50 more files than the last version, nothing to do")
        inherited(PUB / "inherited.npz", {p.name for p in (PUB / "stage").iterdir()})
        rc, o, e = py("donations_to_dataset.py", "--drop-reviews", PUB / "inherited.npz", "--validate", 0, "--folder", PUB / "stage", "--source-labels", "campaign", "--out", build_dir, "--donor-map", dmap)
        if rc: raise Stop(f"the build failed ({rc})")
    out = PUB / "export"; shutil.rmtree(out, ignore_errors=True)
    rc, o, e = py("dx_export.py", "--dataset", build_dir, "--donor-map", dmap, "--out", out, "--release-candidate", "--license", "MIT", "--version", version)
    if rc: raise Stop(f"the export failed ({rc})")
    rep = json.loads(o); rc, o, e = py("dx_scan.py", out, "--source-dataset", build_dir, "--for-publication")
    if rc or "dx_scan: PASS" not in o: raise Stop("privacy checks failed: " + " / ".join(o.splitlines()[:5]))
    m = J(out / "manifest.json"); log(f"public: checks passed; {m['users']} donors, {m['reviews']} reviews, {m['cards']} cards; left out {rep['suppressed_k_anonymity']} rare histories, {rep['excluded_withdrawn_or_partial']} partly consented")
    card = (REPO / "docs/hf/public-README.md").read_text(encoding="utf-8")
    for a, b in {"DATE": time.strftime("%Y-%m-%d"), "TAG": version, "DONORS": f"{m['users']:,}", "REVIEWS": f"{m['reviews'] / 1e6:,.1f}", "CARDS": f"{m['cards'] / 1e6:,.1f}", "RARE": f"{rep['suppressed_k_anonymity']:,}"}.items(): card = card.replace("{" + a + "}", b)
    if dry: return log("public: dry run, nothing pushed")
    fresh_consents(); (out / "README.md").write_text(card, encoding="utf-8"); (out / "LICENSE").write_text((REPO / "docs/hf/public-LICENSE.txt").read_text(encoding="utf-8"), encoding="utf-8")
    hf("upload", PUBLIC, str(out), ".", "--type", "dataset", "--commit-message", f"{version}: {m['users']} donors", retries=4)
    want = {*m["files"], "manifest.json", "README.md", "LICENSE", ".gitattributes"}; extra = sorted({int(re.search(r"user_id=(\d+)/", f)[1]) for f in remote_files(PUBLIC) - want if "user_id=" in f})
    for i in range(0, len(extra), 60): hf("repos", "delete-files", PUBLIC, *(f"{t}/user_id={u}/*" for u in extra[i:i + 60] for t in TABLES), "--type", "dataset", "--commit-message", f"{version}: smaller than the last version", retries=3)
    if (now := remote_files(PUBLIC)) != want: raise Stop(f"the public dataset does not match its manifest: {len(now ^ want)} files differ; not tagged")
    tag(PUBLIC, version, f"{m['users']} donors, {m['reviews']} reviews"); save(LOCAL / "public.json", dict(files=staged or len({f["name"] if "name" in f else json.dumps(f) for u in J(dmap)["users"].values() for f in u}), versions=[*state["versions"], version])); shutil.rmtree(PUB, ignore_errors=True); log(f"PUBLIC DONE: {version}, {m['users']} donors, {m['reviews']} reviews")


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0]); a.add_argument("what", choices=("private", "public", "hourly")); a.add_argument("--dry-run", action="store_true"); a.add_argument("--force", action="store_true"); a.add_argument("--reuse-build"); a.add_argument("--suffix", default="", help="second version on one day, for example -b"); a = a.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True); lock = LOCAL / "push.lock"
    if (LOCAL / "STOP").exists(): log("stop file present"); return 0
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        old = lock.read_text().strip(); alive = subprocess.run(["tasklist", "/FI", f"PID eq {old or 0}", "/NH"], capture_output=True, text=True, creationflags=FLAGS).stdout
        if old and "python" in alive and time.time() - lock.stat().st_mtime < 20 * 3600: log("another run is active"); return 0
        lock.unlink(); fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd); rc = 0
    try:
        tried = LOCAL / "public-tried.txt"; now = time.localtime(); due = a.what == "hourly" and public_due(now, tried.read_text().strip() if tried.exists() else "")
        if due and not a.dry_run: tried.write_text(time.strftime("%Y-%m-%d", now))
        jobs = [("public", public)] if a.what == "public" else [("private", private)] + ([("public", public)] if due else [])
        for name, f in jobs:
            try: f(a.dry_run, **(dict(force=a.force, reuse=a.reuse_build, suffix=a.suffix) if name == "public" else {}))
            except Stop as e: log(f"STOP {name}: {e}"); rc = 1
            except Exception as e: log(f"STOP {name}: {type(e).__name__} at line {e.__traceback__.tb_lineno if not e.__traceback__.tb_next else e.__traceback__.tb_next.tb_lineno}"); rc = 1  # noqa: BLE001
    finally: lock.unlink(missing_ok=True)
    return rc


if __name__ == "__main__": sys.exit(main())

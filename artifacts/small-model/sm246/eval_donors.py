"""SM246: held-out donors for evaluation, with the scheduler of every review. CPU only.
  select    700 random donors that no training run used + up to 300 extra donors that uploaded from the fork -> LOCAL/eval-pick.json
  build     donations_to_dataset's rules through donors.build_donor (show-time and answer-time layouts), plus sched/<user>.npz
  overlap   donors sharing reviews with a public training user (8,000) or a training donor (2,500) are dropped -> LOCAL/eval-users.json
Everything per donor stays in LOCAL or in the untracked data folder; stdout is aggregate only."""
import json, os, shutil, sqlite3, sys, tempfile, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import donors as S
dtd, inv, rd = S.dtd, S.inv, S.rd
L, OLD = S.LOCAL, S.LOCAL.parent / "sm196"
SCHED = S.DATA_SHOW.parent / "sm246-sched"; BASE, N_RANDOM, N_FORK, MIN_MATCH = 2_000_000, 700, 300, 10
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def select():
    D, O = J(L / "donors.json")["donors"], {d["gid"]: d for d in J(OLD / "donors.json")["donors"]}
    names = lambda d: {Path(p).name for p in d["paths"]}
    trained = set().union(*(names(O[g]) for g in J(OLD / "plan-gids.json").values()))
    fork = {Path(r["destination"]).name for r in J(L / "fork-uploads.json")[0]["results"]}
    pool = [d for d in D if 200 <= d["union"] <= 400_000 and not names(d) & trained]
    isfork = {d["gid"] for d in pool if names(d) & fork}
    order = np.random.default_rng(246).permutation(len(pool)); rnd = [pool[i] for i in order[:N_RANDOM]]
    extra = [pool[i] for i in order[N_RANDOM:] if pool[i]["gid"] in isfork][:N_FORK]
    pick = [dict(user=BASE + 1 + k, group="random" if k < N_RANDOM else "fork", fork=d["gid"] in isfork, donor=d) for k, d in enumerate(rnd + extra)]
    S.save_json(L / "eval-pick.json", pick)
    print(json.dumps(dict(unused_in_size_range=len(pool), fork_uploaders_unused=len(isfork), random=len(rnd), fork_extra=len(extra), fork_in_random=sum(d["gid"] in isfork for d in rnd), reviews=sum(p["donor"]["union"] for p in pick))))


def varints(blob):
    """Top-level varint fields of a protobuf message."""
    out, i = {}, 0
    def rd_(i):
        v = s = 0
        while True:
            b = blob[i]; i += 1; v |= (b & 127) << s; s += 7
            if b < 128: return v, i
    while i < len(blob):
        t, i = rd_(i); f, w = t >> 3, t & 7
        if w == 0: v, i = rd_(i); out[f] = v
        elif w == 1: i += 8
        elif w == 5: i += 4
        elif w == 2: n, i = rd_(i); i += n
        else: raise ValueError("wire type")
    return out


def settings(path):
    """(collection FSRS switch or None, {preset id: (RWKV on, RWKV-Instant order on)})."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}; fsrs, pre = None, {}
        if "deck_config" in tables:
            for i, c in con.execute("select id, config from deck_config"):
                v = varints(bytes(c or b"")); pre[int(i)] = (bool(v.get(67)), bool(v.get(72)))
        if "config" in tables:
            r = con.execute("select val from config where key='fsrs'").fetchone(); fsrs = json.loads(bytes(r[0])) if r else None
        if not pre and "col" in tables:
            r = con.execute("select conf, dconf from col").fetchone()
            if r and r[1]:
                for i, c in json.loads(r[1]).items(): pre[int(i)] = (bool(c.get("rwkvReviewEnabled")), bool(c.get("rwkvReviewInstantOrderEnabled")))
            if r and r[0] and fsrs is None: fsrs = json.loads(r[0]).get("fsrs")
        return fsrs, pre
    finally: con.close()


def build_one(job):
    p, scratch_root = job; d, user = p["donor"], p["user"]
    r = S.build_donor((d, user, scratch_root))
    if "error" in r or not r.get("rows"): return r
    scratch = Path(scratch_root) / f"s{user}"; scratch.mkdir()
    try:
        fac, cid, best, setting = [], [], {}, (None, {})
        for path, k in zip(d["paths"], d["subs"]):
            for kk, (_, sq, _, _) in enumerate(inv.entry_sources(path, scratch, f"y{k}")):
                try:
                    if kk == k:
                        rev, cards, decks, _ = dtd.extract_arrays(sq); fac.append(rev[["id", "cid", "factor"]])
                        last = int(rev["id"].max()) if rev.size else 0
                        if last >= best.get("last", 0):       # settings of the newest upload
                            try: setting = settings(sq)
                            except (sqlite3.Error, ValueError, IndexError): setting = (None, {})
                            pr = dict(zip(decks["id"].tolist(), decks["preset"].tolist())); on = {c: setting[1].get(pr.get(x), (False, False)) for c, x in zip(cards["id"].tolist(), cards["did"].tolist())}
                            best = dict(last=last, on=on)
                finally:
                    if Path(sq).parent == scratch: Path(sq).unlink(missing_ok=True)
        f = np.concatenate(fac); f = f[np.unique(f["id"], return_index=True)[1]]
        show = pd.read_parquet(S.DATA_SHOW / f"revlogs/user_id={user}/data.parquet"); ans = pd.read_parquet(S.DATA_ANSWER / f"revlogs/user_id={user}/data.parquet")
        ids = (show["review_time"] + show["duration"]).reindex(ans.index).to_numpy()
        at = np.searchsorted(f["id"], ids); assert (f["id"][at] == ids).all() and (np.diff(ids) >= 0).all() and np.array_equal(ans["rating"], show["rating"].reindex(ans.index))
        w = np.array([best["on"].get(c, (False, False)) for c in f["cid"][at].tolist()], bool)
        SCHED.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SCHED / f"{user}.npz", id=ids, factor=f["factor"][at].astype(np.int32), rwkv=w[:, 0], instant=w[:, 1], card=ans["card_id"].to_numpy(), duration=ans["duration"].to_numpy(), rating=ans["rating"].to_numpy())
        r.update(fsrs=setting[0], rwkv_share=float(w[:, 0].mean()), instant_share=float(w[:, 1].mean()))
        return r
    except Exception as e: return {"user": user, "gid": d["gid"], "error": f"sched {type(e).__name__}: {e}"[:300]}
    finally: shutil.rmtree(scratch, ignore_errors=True)


def build():
    pick = J(L / "eval-pick.json"); root = tempfile.mkdtemp(prefix="sm246-build-"); t = time.time()
    with ProcessPoolExecutor(5) as ex: res = list(ex.map(build_one, [(p, root) for p in pick], chunksize=2))
    shutil.rmtree(root, ignore_errors=True); S.save_json(L / "eval-build.json", res); ok = [r for r in res if "error" not in r and r.get("rows")]
    print(json.dumps(dict(built=len(ok), errors=Counter(r["error"].split(":")[0] for r in res if "error" in r), empty=sum(r.get("rows") == 0 for r in res), rows=sum(r["rows"] for r in ok), deleted=round(sum(r["deleted_rows"] for r in ok) / sum(r["rows"] for r in ok), 4),
          rwkv_on=sum(r["rwkv_share"] > 0 for r in ok), instant_on=sum(r["instant_share"] > 0 for r in ok), fsrs=Counter(str(r["fsrs"]) for r in ok), minutes=round((time.time() - t) / 60, 1))))


def frame_hash(root, user, sched=False):
    if sched:
        with np.load(SCHED / f"{user}.npz") as z: return S.triple_hash(z["id"], z["rating"], z["duration"])
    f = pd.read_parquet(root / f"revlogs/user_id={user}/data.parquet", columns=["review_time", "duration", "rating"])
    return S.triple_hash((f["review_time"] + f["duration"]).to_numpy(), f["rating"].to_numpy(), f["duration"].to_numpy())


def match(job):
    root, users = job; h, u = np.load(L / "eval-h.npy", mmap_mode="r"), np.load(L / "eval-u.npy", mmap_mode="r"); out = []
    for user in users:
        x = np.unique(frame_hash(Path(root), user)); a = np.searchsorted(h, x); a[a == h.size] = 0; hit = a[h[a] == x]
        if hit.size:
            c = Counter(u[hit].tolist()); out += [(int(user), int(e), n) for e, n in c.items()]
    return out


def overlap():
    ok = [r["user"] for r in J(L / "eval-build.json") if "error" not in r and r.get("rows")]
    hs = [np.unique(frame_hash(None, u, True)) for u in ok]; h = np.concatenate(hs); u = np.repeat(np.array(ok, np.int32), [x.size for x in hs]); o = np.argsort(h, kind="stable")
    np.save(L / "eval-h.npy", h[o]); np.save(L / "eval-u.npy", u[o]); del h, u, hs, o
    pub = J(S.TIERS)["tiers"]["final"]["train_users"]; don = sorted(v[0] for v in J(OLD / "plan.json")["slots"].values()); bad, res = {}, {}
    with ProcessPoolExecutor(5) as ex:
        for name, root, users in (("public", S.TEN_K_ID, pub), ("donor", OLD_SHOW, don)):
            m = [x for y in ex.map(match, [(str(root), users[i:i + 50]) for i in range(0, len(users), 50)]) for x in y]
            real = {e for _, e, n in m if n >= MIN_MATCH}; bad[name] = real
            res[name] = dict(users=len(users), pairs_with_1_to_9=sum(n < MIN_MATCH for *_, n in m), pairs_10_plus=sum(n >= MIN_MATCH for *_, n in m), eval_donors_dropped=len(real))
    keep = [u for u in ok if u not in bad["public"] | bad["donor"]]; g = {p["user"]: p["group"] for p in J(L / "eval-pick.json")}
    S.save_json(L / "eval-users.json", dict(random=[u for u in keep if g[u] == "random"], fork=[u for u in keep if g[u] == "fork"]))
    print(json.dumps(dict(res, kept_random=sum(g[u] == "random" for u in keep), kept_fork=sum(g[u] == "fork" for u in keep))))


OLD_SHOW = Path("C:/Users/jonat/workspace/wt/sm196/data/sm196-donors")
if __name__ == "__main__": {"select": select, "build": build, "overlap": overlap}[sys.argv[1]]()

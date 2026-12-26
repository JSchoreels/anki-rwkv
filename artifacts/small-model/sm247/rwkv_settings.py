"""SM247: RWKV and FSRS-7 preset settings recovered from every ARCHIVED ORIGINAL upload (read only). Resumable.
-> LOCAL/rwkv-settings.jsonl: file, newest review, per preset [RWKV-Curve on, RWKV-Instant on, has FSRS-7 parameters], share of cards per mode. Local only; stdout is aggregate only."""
import collections, json, os, shutil, sqlite3, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sm246"))
import eval_donors as E
from traces4 import f255
OUT = E.S.LOCAL.parent / "sm247/rwkv-settings.jsonl"; ROOT = "D:/Dropbox/Collection Archive"
def one(f):
    t = Path(tempfile.mkdtemp()); r = dict(file=os.path.relpath(f, ROOT), subs=[])
    try:
        for _, sq, _, _ in E.inv.entry_sources(f, t, "o"):
            con = sqlite3.connect(f"file:{Path(sq).as_posix()}?mode=ro&immutable=1", uri=True)
            try:
                pre = {}
                for i, c in con.execute("select id, config from deck_config"):
                    try: j = json.loads(f255(bytes(c or b"")) or b"{}")
                    except ValueError: j = {}
                    s = {**(j.get("jschoreels.fsrs") or {}), **(j.get("jschoreels.rwkv") or {})} if isinstance(j, dict) else {}
                    pre[int(i)] = [bool(s.get("rwkv_review_enabled")), bool(s.get("rwkv_review_instant_order_enabled")), bool(s.get("fsrs_params_7"))]
                dk = E.dtd.read_decks(con.cursor()); home = dict(zip(dk["id"].tolist(), dk["preset"].tolist())); n = collections.Counter()
                for d, k in con.execute("select case when odid=0 then did else odid end, count(*) from cards group by 1"): v = pre.get(home.get(d), [0, 0, 0]); n["cards"] += k; n["curve"] += k * v[0]; n["instant"] += k * v[1]
                r["subs"].append(dict(last=con.execute("select max(id) from revlog").fetchone()[0] or 0, presets=pre, fork=any(v[2] or v[0] or v[1] for v in pre.values()), **n))
            except sqlite3.OperationalError: r["subs"].append(dict(schema11=True))
            finally: con.close()
    except Exception as e: r["error"] = type(e).__name__
    finally: shutil.rmtree(t, ignore_errors=True)
    return r
if __name__ == "__main__":
    F = [os.path.join(r, f) for r, _, fs in os.walk(ROOT) for f in fs if f.endswith((".colpkg", ".apkg"))]; done = {json.loads(l)["file"] for l in open(OUT, encoding="utf-8")} if OUT.exists() else set(); todo = [f for f in F if os.path.relpath(f, ROOT) not in done]; t = time.time()
    with ProcessPoolExecutor(2) as ex, open(OUT, "a", encoding="utf-8") as g:
        for r in ex.map(one, todo, chunksize=4): g.write(json.dumps(r) + "\n"); g.flush()
    R = [json.loads(l) for l in open(OUT, encoding="utf-8")]; S = [s for r in R for s in r["subs"]]
    print("SETTINGS DONE", json.dumps(dict(files=len(R), errors=sum("error" in r for r in R), from_fork_presets=sum(bool(s.get("fork")) for s in S), curve_on=sum(s.get("curve", 0) > 0 for s in S), instant_on=sum(s.get("instant", 0) > 0 for s in S), minutes=round((time.time() - t) / 60, 1))), flush=True)

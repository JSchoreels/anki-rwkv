"""SM247: a frozen copy of the campaign donations for the MIT family (trained only on donations). CPU only.
  freeze   today's donor groups (donors.py's rules) -> LOCAL/donors.json, then campaign donors with reviews -> LOCAL/pick.json
  build    every picked donor in both dataset layouts; resumable -> LOCAL/build.jsonl
Per-donor files stay in LOCAL and in the untracked data folder; stdout is aggregate only."""
import json, os, shutil, sys, tempfile, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sm246"))
import donors as S
DATA = Path("C:/Users/jonat/workspace/anki-rwkv/data"); L = S.LOCAL.parent / "sm247"
S.LOCAL, S.SNAP, S.DATA_SHOW, S.DATA_ANSWER = L, L / "snap", DATA / "mit-donors-20261226", DATA / "mit-donors-20261226-answer-time"
BASE = 3_000_000; J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def freeze():
    import dx_consent as dc
    if not (L / "donors.json").exists(): S.cmd_groups(None)
    led = [p for p in S.LOCAL.parent.glob("*ledger*.json")]; uuids, hashes = set(), set()
    for p in led: a, b = dc.ledger_withdrawn(dc.load_ledger(p)); uuids |= a; hashes |= b
    D = J(L / "donors.json")["donors"]; why, pick = Counter(), []
    for d in D:
        if not d["union"]: why["no reviews"] += 1; continue
        keep = [i for i, p in enumerate(d["paths"]) if "Anki Data" in Path(p).parts or "Anki Data" in str(p)]; own = [i for i in keep if not any(u in Path(d["paths"][i]).name.lower() for u in uuids)]
        if not keep: why["not from the campaign"] += 1; continue
        if len(own) < len(keep): why["withdrawn"] += 1; continue
        if len(keep) < len(d["paths"]): why["campaign donor, other sources left out"] += 1
        pick.append(dict(user=BASE + 1 + len(pick), donor={**d, **{k: [d[k][i] for i in keep] for k in ("members", "ckeys", "paths", "subs")}}))
    assert not hashes, "file withdrawals need handling"
    S.save_json(L / "pick.json", pick); print(json.dumps(dict(groups=len(D), ledgers=len(led), picked=len(pick), reviews=sum(p["donor"]["union"] for p in pick), **why)))


def one(job): p, root = job; return {**S.build_donor((p["donor"], p["user"], root)), "user": p["user"]}


def build():
    out = L / "build.jsonl"; done = {json.loads(l)["user"] for l in open(out)} if out.exists() else set(); todo = [p for p in J(L / "pick.json") if p["user"] not in done]
    root = tempfile.mkdtemp(prefix="sm247-build-"); t = time.time(); print(len(done), "done,", len(todo), "to build", flush=True)
    with ProcessPoolExecutor(5) as ex, open(out, "a") as f:
        for k, r in enumerate(ex.map(one, ((p, root) for p in todo), chunksize=2), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if k % 500 == 0: print(f"{k}/{len(todo)}, {(time.time() - t) / 60:.1f} min", flush=True)
    shutil.rmtree(root, ignore_errors=True); R = [json.loads(l) for l in open(out)]; ok = [r for r in R if "error" not in r and r.get("rows")]
    print("BUILD DONE", json.dumps(dict(built=len(ok), empty=sum(r.get("rows") == 0 for r in R), errors=Counter(r["error"].split(":")[0] for r in R if "error" in r), rows=sum(r["rows"] for r in ok))), flush=True)


if __name__ == "__main__": {"freeze": freeze, "build": build}[sys.argv[1]]()

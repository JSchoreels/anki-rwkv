"""Big decisive users (SM187): benchmark test-review labels for the 765 users of users-decisive-big.json.

Why: the scorer (scripts/small_model_heldout.py) reads labels from the 8k run's label DB
(artifacts/full-run/run-8k-20261013/label-db), which holds only the run's 2,000 validation users. The decisive users
are training users of the 8k split (ids < 5000, outside the gate tier), so every one of them got "no labels" and 0 users
were scored on 2026-11-30 18:23-18:42. This builds their labels with the same code and settings as the run's label DB
(rwkv/find_equalize_test_reviews.py, FSRS-6, SHORT, SECS, the same dataset) into a separate LMDB; the scorer reads it
through HELDOUT_EXTRA_LABEL_DB (only for users the run's label DB lacks).

  check : label 8 validation users (spread over history lengths) into a scratch DB and compare with the run's label DB
          (decoded tensors, exact), proving the builder reproduces it.
  build : label the 765 decisive users (resumable; existing users are skipped), --processes N (CPU, low priority).
  verify: every decisive user present; the 401 users also in the compression track's label-db-b are identical there.
Run from anywhere; the label code is imported from the scorer tree wt/sm187-run (unedited for this).
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = Path(r"C:\Users\jonat\workspace\wt\sm187-run")
MAIN = Path(r"C:\Users\jonat\workspace\anki-rwkv")
RUN = MAIN / "artifacts" / "full-run" / "run-8k-20261013"
WORK = Path(r"C:\Users\jonat\workspace\wt\sm187\work")
DB = WORK / "label-db-decisive-big"
CHECK_DB = WORK / "label-db-check"
DB_B = Path(r"C:\Users\jonat\workspace\wt\compression\artifacts\compression\label-db-b")
DATA = MAIN / "data" / "anki-revlogs-10k-original-20261011"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def toml_for(db):
    path = WORK / f"{db.name}.toml"
    path.write_text(f'DATA_PATH = "{DATA.as_posix()}"\nLABEL_FILTER_LMDB_PATH = "{db.as_posix()}"\n'
                    'LABEL_FILTER_LMDB_SIZE = 10_000_000_000\nALGO = "FSRS-6"\nSHORT = true\nSECS = true\n'
                    'USER_START = 1\nUSER_END = 10000\nPROCESSES = 4\n', encoding="utf-8")
    return path


def init(toml):
    os.chdir(TREE)
    sys.path.insert(0, str(TREE))
    sys.argv = [sys.argv[0], "--config", str(toml)]
    from rwkv import find_equalize_test_reviews as labels
    labels.set_low_priority()


def job(user):
    from rwkv import find_equalize_test_reviews as labels
    labels.process(user)
    return user


def build(users, db, processes):
    import lmdb
    WORK.mkdir(parents=True, exist_ok=True)
    toml = toml_for(db)
    if db.exists():
        env = lmdb.open(str(db), readonly=True, lock=False)
        with env.begin() as txn:
            users = [u for u in users if txn.get(f"{u}_review_ths".encode()) is None]
        env.close()
    started = time.time()
    print(f"[labels] {len(users)} users to label into {db}", flush=True)
    with multiprocessing.Pool(processes, initializer=init, initargs=(toml,), maxtasksperchild=20) as pool:
        for done, _ in enumerate(pool.imap_unordered(job, users, chunksize=1), 1):
            if done % 25 == 0 or done == len(users):
                print(f"[labels] {done}/{len(users)} users, {time.time() - started:.0f}s", flush=True)


def read(db, users):
    import lmdb
    import torch
    env = lmdb.open(str(db), readonly=True, lock=False, map_size=10_000_000_000)
    out = {}
    with env.begin() as txn:
        for u in users:
            a, b = txn.get(f"{u}_review_ths".encode()), txn.get(f"{u}_rmse_bins".encode())
            if a is not None and b is not None:
                out[u] = (torch.load(BytesIO(a), weights_only=True).tolist(), torch.load(BytesIO(b), weights_only=True).tolist())
    env.close()
    return out


def decisive():
    return json.loads((HERE / "users-decisive-big.json").read_text())["users"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("check", "build", "verify"))
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    if args.cmd == "check":
        split = json.loads((RUN / "run.json").read_text())
        counts = split["review_counts"]
        val = sorted((u for u in split["validation_users"] if u < 5000), key=lambda u: (counts[str(u)], u))
        pick = [val[int(q * (len(val) - 1))] for q in (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.97)]
        build(pick, CHECK_DB, args.processes)
        mine, ref = read(CHECK_DB, pick), read(RUN / "label-db", pick)
        same = {u: u in mine and u in ref and mine[u] == ref[u] for u in pick}
        res = {"check": "builder reproduces the run's label DB", "users": pick,
               "reviews": {u: counts[str(u)] for u in pick}, "labels": {u: len(ref.get(u, ([], []))[0]) for u in pick},
               "identical": same, "ok": all(same.values())}
    elif args.cmd == "build":
        build(decisive(), DB, args.processes)
        return
    else:
        users = decisive()
        mine, b = read(DB, users), read(DB_B, users)
        overlap = [u for u in users if u in b]
        diff = [u for u in overlap if mine.get(u) != b[u]]
        res = {"verify": "decisive labels", "users": len(users), "present": len(mine),
               "missing": [u for u in users if u not in mine], "labels_total": sum(len(v[0]) for v in mine.values()),
               "label_db_b_overlap": len(overlap), "label_db_b_differ": diff,
               "ok": len(mine) == len(users) and not diff}
    out = HERE / f"check-labels-{args.cmd}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("users", "reviews", "labels")} if args.cmd == "check" else
                     {k: v for k, v in res.items() if k != "missing" or v}))


if __name__ == "__main__":
    main()

"""SM216: SM197's Instant-Only extra pass (scripts/sm195_train.py of the run tree, unedited) with a recall-weighted
instant loss.

  python sm226_extra.py --kappa K [--stop-after-users N] <every sm195_train.py argument>   (only with --loss instant)

The instant head is a 4-way softmax (Again, Hard, Good, Easy). Its stock training loss, the 4-class cross-entropy CE4,
splits exactly into the recall part and the grade-given-pass part:

    CE4 = BCE(recall) + 1[pass] * CE(grade | pass)

and the instant LogLoss we score is the BCE part alone. The trainer's own `instant_losses` (expertium/model/
sm189_writeback.py) already returns both CE4 and the binary BCE of p = 1 - P(Again). This wrapper trains on

    loss = K * CE4 + (1 - K) * BCE  =  BCE + K * CE(grade | pass)

so K = 1 is the stock loss, K < 1 gives the grade-given-pass part (about half of CE4) less weight. With K = 1 the
wrapper returns the stock function's outputs untouched (CPU proof K1a: bit for bit). It also adds up the stock CE4 and
BCE of every trained user (label-weighted) for result.json.

--stop-after-users N (G1 only): stop before the (N+1)-th trainable user (the trainer skips users with fewer than 8
reviews without counting them); the logged lines up to user N are the stock trainer's; no checkpoint is written;
result.json gets status "stopped-after-users".

The run tree's trainer is imported from SM216_RUN_TREE (default C:/Users/jonat/workspace/wt/sm195-run, 7b7a86c7).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

RUN_TREE = Path(os.environ.get("SM216_RUN_TREE", "C:/Users/jonat/workspace/wt/sm195-run"))
if str(RUN_TREE) not in sys.path:
    sys.path.insert(0, str(RUN_TREE))   # also seen by the trainer's spawned data workers (spawn copies sys.path)


BASE = Path('C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v2/75299740cff05894ef42d7ad990666691efdd2da')
TIME = Path('C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v2/93a7e8242690022d75943f67943901f81c556b0e')
assert BASE.is_dir() and TIME.is_dir()
# Verify the actual training exports before any worker features, including spawned workers.
import importlib.util
spec = importlib.util.spec_from_file_location("training_exclusion", BASE.parents[3]/"scripts/training_exclusion.py")
exclusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exclusion)
for view in (BASE,TIME):
    exclusion.verify_view(view,view.name+"+dq08-v2")
for key in ('GPU_R01_SHARED_DATA_PATH','GPU_BATCH1_DATA_PATH'):
    if os.environ.get(key) and Path(os.environ[key]).resolve()!=BASE.resolve():
        raise ValueError('unfiltered override '+key)
os.environ['SM179_TIME_DATA'] = str(TIME)
os.environ['GPU_BATCH1_DATA_PATH'] = str(BASE)

assert RUN_TREE.resolve() == Path('C:/Users/jonat/workspace/wt/sm195-run').resolve()
from scripts import compress_common as cc

def filtered_path(run=None):
    assert Path(os.environ["SM179_TIME_DATA"]).resolve()==TIME.resolve()
    return BASE

cc.data_path = filtered_path

def worker_proof():
    from scripts import sm195_train
    assert cc.data_path().resolve()==BASE.resolve()
    _, batch, n=sm195_train.load_user((6810,1024,2026))
    assert n==1024 and batch is not None
    return dict(filtered=True, session=True, reviews=n, child=os.getpid())

if __name__=="__main__" and sys.argv[1:]==["--verify-worker"]:
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(1) as pool:
        result=pool.apply(worker_proof)
    assert result.pop("child")!=os.getpid()
    print(json.dumps(result))
    sys.exit(0)

class StopAfterUsers(Exception):
    pass


def split_argv(argv):
    kappa, stop, rest, i = 1.0, 0, [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("--kappa", "--stop-after-users"):
            v = argv[i + 1]
            i += 2
        elif a.startswith("--kappa=") or a.startswith("--stop-after-users="):
            a, v = a.split("=", 1)
            i += 1
        else:
            rest.append(a)
            i += 1
            continue
        if a == "--kappa":
            kappa = float(v)
        else:
            stop = int(v)
    return kappa, stop, rest


def main():
    kappa, stop, rest = split_argv(sys.argv[1:])
    if not 0.0 <= kappa <= 1.0:
        raise SystemExit("--kappa must be in [0, 1]")
    loss = rest[rest.index("--loss") + 1] if "--loss" in rest else "instant"
    if loss != "instant":
        raise SystemExit("sm226_extra.py: only --loss instant (Instant-Only models)")
    from scripts import sm195_train as T
    if Path(T.__file__).resolve().parents[1] != RUN_TREE.resolve():
        raise SystemExit(f"sm195_train imported from {T.__file__}, not from {RUN_TREE}")
    import expertium.model.sm189_writeback as WB
    stock_losses = WB.instant_losses
    acc = {"ce4": 0.0, "bce": 0.0, "n": 0}

    def instant_losses(p_logits, labels):
        ce, bce, n = stock_losses(p_logits, labels)
        if n:
            acc["ce4"] += float(ce.detach()) * n
            acc["bce"] += float(bce.detach()) * n
            acc["n"] += n
        if kappa == 1.0:
            return ce, bce, n          # the stock outputs, untouched
        return kappa * ce + (1.0 - kappa) * bce, bce, n

    WB.instant_losses = instant_losses   # the trainer imports it inside main(), after this line

    stock_prefetch = T.prefetch
    seen = [0]

    def prefetch(pool, items, depth):
        for item in stock_prefetch(pool, items, depth):
            if stop and seen[0] >= stop:
                raise StopAfterUsers()
            if item[1] is not None:      # the trainer skips users with fewer than 8 reviews without counting them
                seen[0] += 1
            yield item

    T.prefetch = prefetch
    sys.argv = [T.__file__] + rest
    out = Path(rest[rest.index("--out") + 1])
    stopped = False
    try:
        T.main()
    except StopAfterUsers:
        stopped = True
    res_path = out / "result.json"
    extra = {"kappa": kappa, "stop_after_users": stop, "users_trained": seen[0],
             "instant_ce4_mean": acc["ce4"] / acc["n"] if acc["n"] else None,
             "instant_bce_mean": acc["bce"] / acc["n"] if acc["n"] else None, "instant_labels": acc["n"],
             "sm216_wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if stopped:
        out.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps({"status": "stopped-after-users", **extra}, indent=1))
    elif res_path.exists():
        r = json.loads(res_path.read_text())
        r.update(extra)
        res_path.write_text(json.dumps(r, indent=1))
    print(json.dumps({"sm216": {k: extra[k] for k in ("kappa", "stop_after_users", "users_trained",
                                                       "instant_ce4_mean", "instant_bce_mean")}}), flush=True)


if __name__ == "__main__":
    main()

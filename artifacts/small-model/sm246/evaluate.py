"""SM246 evaluator: every model over the same whole histories; one saved probability per labelled review.
  evaluate.py <set> [--cpu] [--limit N]    set = app | s2025 | s2026. Resumable (one file per user and set).
Inputs as in training and the scorer: show-time queries (e2s-query), deleted cards "neighbour", no session inputs. Float state.
Per-review files stay in the untracked work folder; stdout is aggregate only."""
import json, multiprocessing as mp, os, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("RWKV_NO_JIT", "1"); os.environ.pop("SM179_INPUTS", None)
if "--cpu" in sys.argv: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
W = Path("C:/Users/jonat/workspace/wt"); RUN = W / "sm246-run"; OUT = Path(os.environ.get("SM246_OUT", RUN / "work/eval")); os.chdir(RUN); sys.path.insert(0, str(RUN))
import numpy as np, torch
TINY, MAX_ROWS = "w64-c1-d2p1u1", 200_000
END = "expertium/E89-F65e-F77a/master.pth"; M = W / "sm234-read/artifacts/small-model/sm245/masters"
MODELS = {"app": {"tiny-app": (TINY, W / f"sm130/artifacts/small-model/sm130-io-dec2ep32k-p2/{END}"), "tiny-new": (TINY, M / "sm243io.pth"), "small-new": ("w64", M / "sm242io.pth")},
          **{f"s{s}": {f"{a}{s}": (TINY, RUN / f"work/train/{a}{s}/master.pth") for a in ("public", "donated")} for s in (2025, 2026)}}
DON = RUN / "data/sm246-donors-answer-time"


def users():
    from scripts import compress_common as cc
    L = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm246"; d = json.loads((L / "eval-users.json").read_text())
    pub = json.loads((W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json").read_text()); pub = pub if isinstance(pub, list) else pub["users"]
    n = lambda root, u: __import__("pyarrow.parquet").parquet.read_metadata(root / f"revlogs/user_id={u}/data.parquet").num_rows
    out = [(p, u, str(root), n(root, u)) for p, root, us in (("public", cc.data_path(), pub), ("donated", DON, d["random"] + d["fork"])) for u in us]
    return sorted((x for x in out if x[3] <= MAX_ROWS), key=lambda x: (x[1] * 7919) % 10007)


def load(job):
    pop, user, root, _ = job; torch.set_num_threads(1)
    from scripts import compress_common as cc, sm31_inputs, sm71_leak
    from rwkv.prepare_batch import prepare
    data = Path(root); frame = sm31_inputs.load_frame(data, user, "e2s-query"); frame, _ = sm71_leak.neutralise(frame, "neighbour", data, user); frame = sm31_inputs.apply_frame(frame, "e2s-query")
    if len(frame) < 8: return job, None, None
    with sm31_inputs.query_patch("e2s-query"): samples = cc.make_samples(frame, user, len(frame))
    assert len(samples) == 1
    return job, prepare(samples, seed=2025 + user), samples[0].label_review_ths.numpy()


def main():
    name = sys.argv[1]; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.8)
        from rwkv.model import nvrtc
        nvrtc.register(); nvrtc.set_max_timesteps(1 << 22)
    from expertium import variants
    from scripts.sm199_train import instant_logits_of
    nets = {}
    for tag, (arch, path) in MODELS[name].items():
        w = torch.load(path, map_location="cpu", weights_only=True); m = variants.build(arch); m.load_state_dict(w, strict=True); f = m.float()
        c = variants.build(arch).to(dev).selective_cast(torch.bfloat16); c.copy_downcast_(f.to(dev), dtype=torch.bfloat16); nets[tag] = c.eval()
    todo = users(); todo = todo[:int(sys.argv[sys.argv.index("--limit") + 1])] if "--limit" in sys.argv else todo
    for p in ("public", "donated"): (OUT / name / p).mkdir(parents=True, exist_ok=True)
    f = lambda j: OUT / name / j[0] / f"{j[1]}.npz"; total = len(todo); todo = [j for j in todo if not f(j).exists()]; print(f"{total} users, {len(todo)} to do, {sum(j[3] for j in todo)} reviews", flush=True)
    t, done, fails = time.time(), 0, 0; it, q = iter(todo), deque()
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex, torch.no_grad():
        for j in it:
            q.append(ex.submit(load, j))
            if len(q) >= 9: break
        while q:
            job, b, th = q.popleft().result(); nxt = next(it, None)
            if nxt: q.append(ex.submit(load, nxt))
            done += job[3]
            if b is None: continue
            lab = b.labels.reshape(-1, b.labels.shape[-1]).float(); m = (lab[:, 6] > .5) & (lab[:, 4] > .5); b = b.to(dev); r = {}
            try:
                for tag, net in nets.items(): r[tag] = (1 - torch.softmax(instant_logits_of(net, None, b, 3, 2, "user_id:0")[0].float().reshape(-1, 4), -1)[:, 0]).cpu()[m].numpy()
            except torch.cuda.OutOfMemoryError: fails += 1; del b; torch.cuda.empty_cache(); continue
            assert len(th) == len(lab); tmp = f(job).with_suffix(".tmp.npz"); np.savez(tmp, th=th[m.numpy()], y=lab[m, 2].numpy().astype(np.int8), rating=lab[m, 3].numpy().astype(np.int8), **r); os.replace(tmp, f(job))
            del b
            if job[3] > 40000 and dev.type == "cuda": torch.cuda.empty_cache()
            if done // 2_000_000 != (done - job[3]) // 2_000_000: print(f"{done / 1e6:.0f}M reviews, {done / (time.time() - t):.0f} reviews/s, {fails} too large", flush=True)
    print(f"EVAL DONE {name}: {sum(1 for _ in (OUT / name).glob('*/*.npz'))} of {total} users, {fails} too large, {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__": main()

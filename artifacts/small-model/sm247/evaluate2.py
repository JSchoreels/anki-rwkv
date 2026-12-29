"""SM247 scorer for two-head models: RWKV-Curve and RWKV-Instant probabilities for every labelled review of whole histories (float state, show-time queries, deleted cards "neighbour", no session inputs).
  evaluate2.py <group> <tag>=<arch>:<master.pth> ... [--cpu] [--limit N]    group = stop | test | public. One file per user and tag set; resumable. stdout is aggregate only."""
import json, multiprocessing as mp, os, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("RWKV_NO_JIT", "1"); os.environ.pop("SM179_INPUTS", None)
if "--cpu" in sys.argv: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
W = Path("C:/Users/jonat/workspace/wt"); RUN = W / "sm246-run"; OUT = Path(os.environ.get("SM247_OUT", RUN / "work/mit-eval")); os.chdir(RUN); sys.path[:0] = [str(RUN), str(Path(__file__).resolve().parent.parent / "sm246")]
import numpy as np, torch
from evaluate import load
DON = Path("C:/Users/jonat/workspace/anki-rwkv/data/mit-donors-20261226-answer-time"); L = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm247"


def users(group):
    if group == "public":
        from evaluate import users as both
        return [x for x in both() if x[0] == "public"]
    g = json.loads((L / "groups.json").read_text()); return sorted(((group, u, str(DON), g["rows"][str(u)]) for u in g[group]), key=lambda x: (x[1] * 7919) % 10007)


def heads(net, b):
    b.start = b.start.to(net.features2card[0].weight.dtype); s = net.get_loss(b); f = lambda x: x.float().reshape(-1).cpu().numpy(); h, q = f(s.has_label) > .5, f(s.is_query) > .5
    return dict(th=s.label_review_th.reshape(-1).cpu().numpy(), y=f(s.label_rating) > .5, curve=f(s.p_curve), instant=f(s.p_imm), c=h & ~q, i=h & q)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None; group = a[0]; spec = [x for x in a[1:] if "=" in x]; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.8)
        from rwkv.model import nvrtc
        nvrtc.register(); nvrtc.set_max_timesteps(1 << 22)
    from expertium import variants
    nets = {}
    for s in spec:
        tag, r = s.split("=", 1); arch, path = r.split(":", 1); m = variants.build(arch); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True); m = m.float().to(dev); c = variants.build(arch).to(dev).selective_cast(torch.bfloat16); c.copy_downcast_(m, dtype=torch.bfloat16); nets[tag] = c.eval()
    todo = users(group)[:lim]; total = len(todo); t = time.time(); bad = []; T = {k: np.zeros(6) for k in nets}
    for k in nets: (OUT / group / k).mkdir(parents=True, exist_ok=True)
    f = lambda k, u: OUT / group / k / f"{u}.npz"; work = [j for j in todo if not all(f(k, j[1]).exists() for k in nets)]; it, q = iter(work), deque()
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex, torch.no_grad():
        for j in it:
            q.append(ex.submit(load, j))
            if len(q) >= 9: break
        while q:
            job, b, _ = q.popleft().result(); nxt = next(it, None)
            if nxt: q.append(ex.submit(load, nxt))
            if b is None: bad.append(job[1]); continue
            b = b.to(dev)
            for k, net in nets.items():
                r = heads(net, b); c, i = r["c"], r["i"]; oc, oi = np.argsort(r["th"][c], kind="stable"), np.argsort(r["th"][i], kind="stable"); assert np.array_equal(r["th"][c][oc], r["th"][i][oi]) and np.array_equal(r["y"][c][oc], r["y"][i][oi]), "heads cover different reviews"
                tmp = f(k, job[1]).with_suffix(".tmp.npz"); np.savez(tmp, th=r["th"][i][oi], y=r["y"][i][oi].astype(np.int8), curve=r["curve"][c][oc], instant=r["instant"][i][oi]); __import__("steady").move(tmp, f(k, job[1]))
            del b
            if job[3] > 40000 and dev.type == "cuda": torch.cuda.empty_cache()
    for k in nets:
        n = 0; S = np.zeros(2)
        for j in todo:
            if f(k, j[1]).exists():
                with np.load(f(k, j[1])) as z:
                    for h, x in enumerate(("curve", "instant")): p = np.clip(z[x].astype(float), 1e-5, 1 - 1e-5); S[h] -= np.where(z["y"] > 0, np.log(p), np.log1p(-p)).sum()
                    n += len(z["y"])
        print("SCORES", json.dumps(dict(group=group, model=k, users=total - len(bad), of=total, reviews=n, curve=round(S[0] / n, 6), instant=round(S[1] / n, 6), mean=round(S.sum() / n / 2, 6), minutes=round((time.time() - t) / 60, 1))), flush=True)


if __name__ == "__main__": main()

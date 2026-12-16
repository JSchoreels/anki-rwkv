"""Synthetic factor arithmetic only. Run from the main checkout with the pinned scoring tree."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
OUT = HERE / "gpu"
PIN = ROOT.parent / "wt/sm195-run"
REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
WRITES = {1, 2, 15, 16, 17, 32}
FORMATS = ("q6", "q8", "f")
N = 64
assert __debug__ and sys.argv[1:] in (["cpu"], ["cuda"])
gpu = sys.argv[1] == "cuda"
if not gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(PIN))
import torch
from scripts import state_lowrank as codec
from scripts.small_model_wkv import round_scale_f16

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
assert Path(codec.__file__).resolve().is_relative_to(PIN)
def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args], text=True).strip()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check():
    assert not (OUT / "STOP").exists() and not (ROOT / "artifacts/factory-page/codex/PAUSE").exists()
    assert git(PIN, "rev-parse", "HEAD") == REV and not git(PIN, "status", "--porcelain")
    assert not git(HERE, "diff", "--name-only", "HEAD", "--", "fixture.py")
    assert git(HERE, "ls-files", "fixture.py") == "fixture.py"

def encoded(quant, operands, n, route):
    codec.FUSED_CUDA = route == "fused"
    dev = "cpu" if route == "cpu" else "cuda"
    c = codec.LowRankCodec("2.16.4", quant)
    counts = torch.full((N,), n, dtype=torch.int64, device=dev)
    rank = 2 if n < 16 else 4
    assert (c.kind_of(counts) == rank).all()
    args = [x.to(dev) for x in operands]
    s, l = c.encode(*args, counts, None)
    assert s.shape == args[0].shape and l.shape == args[1].shape
    assert torch.isfinite(s).all() and torch.isfinite(l).all()
    assert not l[..., min(n,rank):].count_nonzero()
    return s.cpu(), l.cpu()

def updates(k):
    gen = torch.Generator().manual_seed(2026)
    def rand(*shape):
        return torch.randn(N, 1, k, *shape, generator=gen)
    base = rand()
    for n in range(1,33):
        v, key = rand(), rand()
        v[32:] = base[32:] + 0.0001 * v[32:]
        transform = 0.9*torch.eye(k) + 0.05*rand(k)
        yield n, v, key, transform

def chain(k, quant, route, frozen=None):
    state = torch.zeros(N,1,k,k)
    left = torch.zeros(N,1,k,4)
    for n, v, key, transform in updates(k):
        # Identical CPU arithmetic between writes isolates the encoder.
        args = (state @ transform + v.unsqueeze(-1) @ key.unsqueeze(-2), left, v)
        if frozen is not None and n in WRITES:
            frozen[k,n] = args
        state,left = encoded(quant,args,n,route)
        if n in WRITES:
            yield n,(state,left)

def codes(l, q):
    scale = round_scale_f16(l.abs().amax(-2,keepdim=True)/q)
    value = torch.where(scale>0,scale,torch.ones_like(scale))
    x = torch.round(l/value)
    assert x.abs().max() <= q and torch.equal(x*value,l)
    return scale,x

def compare(a,b,q,sl):
    s,l = (v[sl,0] for v in a)
    t,m = (v[sl,0] for v in b)
    diff = (s-t).double().flatten(1)
    rel = diff.norm(dim=1)/s.double().flatten(1).norm(dim=1).clamp(min=1e-20)
    d = dict(max_abs=float(diff.abs().max()),max_relative=float(rel.max()),
             median_relative=float(rel.median()),changed=int((rel>0).sum()))
    if q:
        # Match the returned left columns up to permutation and sign by squared distance.
        permutations = torch.tensor(list(itertools.permutations(range(4))))
        candidates = m.transpose(-1,-2)[:,permutations,:]
        signs = torch.where((candidates*l.transpose(-1,-2)[:,None]).sum(-1,True)<0,-1.,1.)
        aligned = (candidates*signs).transpose(-1,-2)
        best = (aligned-l[:,None]).double().square().sum((-1,-2)).argmin(1)
        matched = aligned[torch.arange(len(l)),best]
        sa,ca = codes(l,q)
        sb,cb = codes(matched,q)
        d.update(left_scale_changes=int((sa!=sb).sum()),left_code_changes=int((ca!=cb).sum()))
    return d

def run():
    check()
    rev = git(HERE, "rev-parse", "HEAD")
    data = dict(revision=rev, scorer=REV, fixture=sha(Path(__file__)), torch=str(torch.__version__),
                python=sys.version.split()[0], seed=2026, widths=[16,32], per_width=N,
                files={f:sha(PIN/"scripts"/f) for f in ("state_lowrank.py","state_lowrank_cuda.py","small_model_wkv.py")})
    import importlib.util
    spec=importlib.util.spec_from_file_location("capture", HERE.parents[2]/"scripts/experiment_provenance.py")
    provenance=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provenance)
    provenance.SOURCE_PATHS=("artifacts/small-model/sm227/fixture.py","artifacts/small-model/sm227/launch.py","artifacts/small-model/sm227/design.md")
    identity=provenance.capture_source(HERE.parents[2])
    assert not identity["git_dirty"] and identity["git_commit"]==rev
    data["source_tree_sha256"]=identity["source_tree_sha256"]
    path = OUT/"frozen.pt"
    if not gpu:
        # CPU checks include half-scale rounding and all 32 recurrent writes.
        frozen = {}
        for k in (16,32):
            for fmt in FORMATS:
                a = dict(chain(k,fmt,"cpu",frozen if fmt=="q6" else None))
                b = dict(chain(k,fmt,"cpu"))
                for n in sorted(WRITES):
                    assert all(torch.equal(x.view(torch.uint8),y.view(torch.uint8)) for x,y in zip(a[n],b[n]))
                    if fmt!="f":
                        codes(a[n][1],codec.FACTOR_QMAX[fmt])
                if fmt=="f":
                    for n in (1,2):
                        target = frozen[k,n]
                        rec,_ = encoded("f",target,n,"cpu")
                        rel=(rec-target[0]).flatten(1).norm(dim=1).div(target[0].flatten(1).norm(dim=1))
                        assert float(rel[:32].max()) < 5e-5 and float(rel[32:].max()) < 1e-3
        for q in (31,127):
            x=torch.tensor([0.,-1.,1.,31.49,31.5,31.51,127.5]).reshape(1,-1)
            scale=round_scale_f16(x.abs().amax(-1,True)/q)
            assert torch.equal(codec.quant_vectors(x,-1,q),torch.round(x/scale).clamp(-q,q)*scale)
        torch.save(frozen,path)
        data.update(frozen=sha(path),ok=True,writes=sorted(WRITES))
    else:
        pre=json.loads((OUT/"cpu.json").read_text())
        assert pre["ok"] and all(pre[key]==val for key,val in data.items()) and pre["frozen"]==sha(path)
        frozen=torch.load(path,map_location="cpu",weights_only=True)
        data.update(frozen=pre["frozen"],device=torch.cuda.get_device_name(),cuda=torch.version.cuda,results={})
        for k in (16,32):
            for fmt in FORMATS:
                q=codec.FACTOR_QMAX[fmt]
                routes=("cpu","fused","unfused")
                chains={route:dict(chain(k,fmt,route)) for route in routes}
                for n in sorted(WRITES):
                    isolated={route:encoded(fmt,frozen[k,n],n,route) for route in routes}
                    for route in routes:
                        again=encoded(fmt,frozen[k,n],n,route)
                        assert all(torch.equal(x.view(torch.uint8),y.view(torch.uint8)) for x,y in zip(isolated[route],again))
                    for mode,values in (("fixed",isolated),("chain",{route:chains[route][n] for route in routes})):
                        for group,sl in (("ordinary",slice(0,32)),("dependent",slice(32,None))):
                            for route in routes[1:]:
                                tag=f"{k}/{fmt}/{mode}/{group}/{route}"
                                data["results"].setdefault(tag,{})[n]=compare(values["cpu"],values[route],q,sl)
        data["ok"]=True
    data["provenance"]=identity
    result=OUT/("gpu.json" if gpu else "cpu.json")
    result.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("verified",result.name,len(frozen),"operand batches",flush=True)

if __name__=="__main__":
    run()

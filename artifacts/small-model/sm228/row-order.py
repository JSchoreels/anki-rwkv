"""Synthetic CPU ordering only for the carried path. No weights, reviews, device or kernel tests."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import ast,subprocess,textwrap,json
import torch
torch.set_num_threads(1)
root=Path(__file__).resolve().parents[3]
rev='bf5c05cd15f21cb2c03c694f453fd78987e96621'
def code(f):
    return subprocess.check_output(['git','-C',root,'show',rev+':'+f],text=True)
s=code('scripts/state_carry_train.py')
a=s.index('        cur = torch.arange(x.size(0)')
b=s.index('        v0s =',a)
gather=compile(textwrap.dedent(s[a:b]),'pinned-carry','exec')
f,=[x for x in ast.parse(code('rwkv/model/exact_index.py')).body if getattr(x,'name','')=='row_order']
ctx={'torch':torch}
exec(compile(ast.Module(body=[f],type_ignores=[]),'pinned-order','exec'),ctx)
def ref(ids,n):
    bins=[[] for _ in range(n)]
    for i,x in enumerate(ids):
        if x>=0:bins[x].append(i)
    order=[];limits=[len(ids)-sum(map(len,bins))]
    for group in bins:
        order.extend(group)
        limits.append(limits[-1]+len(group))
    return order,limits
def verify(ids,n,swap=False):
    order,starts=ctx['row_order'](torch.tensor(ids),n)
    expected,limits=ref(ids,n)
    actual=order.tolist()[limits[0]:]
    assert starts.tolist()==limits
    if swap:
        assert len(actual)>1 and ids[actual[0]]==ids[actual[1]]
        actual[0],actual[1]=actual[1],actual[0]
    if actual!=expected:raise ValueError('unstable')
def run(n,pad,dup=False):
    first=list(range(0,n,2))+[-1]*pad+list(range(1,n,2))
    if dup:first[-1]=0
    kept=[i for i,v in enumerate(first) if v>=0]
    second=kept[::-1]+[-1]*3
    inp=[[first[:(n+1)//2+pad],first[(n+1)//2+pad:]], [second]]
    ns=dict(torch=torch,x=torch.empty(n,64,dtype=torch.bfloat16),batch_sub_gather=[[torch.tensor(v) for v in group] for group in inp])
    exec(gather,ns)
    prior=list(range(n))
    for j,group in enumerate(inp):
        actual=[prior[i] if i>=0 else -1 for block in group for i in block]
        idx=[max(v,0) for v in actual]
        valid=[x for x in actual if x>=0]
        if len(set(valid))!=len(valid):raise ValueError('duplicate destination')
        pos=[i for i,v in enumerate(actual) if v>=0]
        assert sorted(valid)==list(range(n))
        assert ns['fused_gather'][j].tolist()==idx
        assert ns['fused_positions'][j].tolist()==pos
        assert ns['fused_targets'][j].tolist()==valid
        verify(idx,n)
        verify(actual,n)
        verify(pos,len(actual))
        prior=actual
    return n+pad
rows=[run(n,p) for n,p in [(7,3),(9000,1),(65536,6464),(701,5)]]
for fn,error in [(lambda:verify([0,2,0,1,0],3,True),'unstable'),(lambda:run(7,3,True),'duplicate destination')]:
    try:fn()
    except ValueError as e:assert str(e)==error
    else:raise AssertionError(error)
print('PASS padded sizes',rows,'two streams, stable duplicate order and unique kept rows, both negative controls')

"""Answer-only warm-up reference for SM229-PREFIX. Fabricated CPU inputs only."""
import ast, json, os, sys, subprocess
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import torch
torch.set_num_threads(1)
src=Path(os.environ['SM230_RUN']) if 'SM230_RUN' in os.environ else Path('../wt/sm195-run').resolve()
assert subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()=='7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090'
assert not subprocess.check_output(['git','-C',str(src),'status','--porcelain'])
sys.path.insert(0,str(src))
from rwkv import config, extra_inputs as ex
def extract(path,name):
    tree=ast.parse((src/path).read_text(encoding="utf-8"))
    fn,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
    env=dict(vars(config),np=np,torch=torch)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),path,'exec'),env)
    return env[name]
encode=extract('rwkv/prepare_batch.py','add_encodings')

import hashlib
def tensor_digest(t):return hashlib.sha256(t.numpy().tobytes()).hexdigest()
def warmup(seed,rows):
    """Freeze exact stock vectors and day phases for an answer-only prefix."""
    ids={k:torch.tensor([row[i] for row in rows]) for i,k in enumerate(config.ID_ENCODE_DIMS)}
    days=torch.tensor([row[-1] for row in rows])
    first=torch.tensor([next(row[-1] for row in rows if row[0]==r[0]) for r in rows])
    # Isolated function environment records the seven calendar baselines without changing RNG calls.
    phases=[]
    class Recorder:
        def __getattr__(self,key):return getattr(torch,key)
        def randint(self,*args,**kwargs):
            v=torch.randint(*args,**kwargs)
            if kwargs['size']==(1,): phases.append(int(v.item()))
            return v
    stock=extract('rwkv/prepare_batch.py','add_encodings')
    stock.__globals__['torch']=Recorder()
    base=torch.zeros(len(rows),30)
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        saved=stock(base,days,first,ids)
        torch.manual_seed(seed)
        assert torch.equal(saved,encode(base,days,first,ids))
    assert len(phases)==len(config.DAY_OFFSET_ENCODE_PERIODS)==7
    tables={}
    start=30
    for kind,width in config.ID_ENCODE_DIMS.items():
        tables[kind]={i: saved[j,start:start+width].clone() for j,i in enumerate(ids[kind].tolist())}
        start+=width
    assert start==70
    firstday={row[0]:int(first[j]) for j,row in enumerate(rows)}
    frozen=(tables,tuple(phases),firstday)
    rebuilt=torch.stack([row_encoding(frozen,row) for row in rows])
    assert torch.equal(saved[:,30:],rebuilt)
    return frozen,tensor_digest(rebuilt)
def row_encoding(frozen,row):
    tables,phases,firstday=frozen
    blocks=[tables[k][row[i]] for i,k in enumerate(config.ID_ENCODE_DIMS)]
    for phase,period in zip(phases,config.DAY_OFFSET_ENCODE_PERIODS,strict=True):
        for day in [row[-1],firstday[row[0]]]:
            x=2*np.pi/period*torch.tensor([(phase+day)%period])
            blocks.extend([torch.sin(x),torch.cos(x)])
    return torch.cat(blocks)
histories=[[(1,1,1,1,0),(2,2,1,1,0),(1,1,1,1,1)],
           [(7,7,7,7,0),(8,7,7,7,2),(4,4,4,4,3),(7,7,7,7,10)]]

import copy
class Prefix:
    def __init__(self,seed,rows):
        self.frozen,self.digest=warmup(seed,rows)
        self.seed=seed
        self.key=hashlib.sha256(str((seed,rows)).encode()).hexdigest()
    def vector(self,row,answer=False):
        tables,phases,first=self.frozen
        use={}
        for i,k in enumerate(config.ID_ENCODE_DIMS):
            value=row[i]
            v=tables[k].get(value)
            if v is None:
                b=hashlib.sha256(f'{self.key}/{k}/{value}'.encode()).digest()
                v=torch.tensor([int(a%4)-1.5 for a in b[:config.ID_ENCODE_DIMS[k]]])
                if answer:tables[k][value]=v
            use[k]={value:v}
        if answer:first.setdefault(row[0],row[-1])
        return row_encoding((use,phases,{row[0]:first.get(row[0],row[-1])}),row)
    def snapshot(self):
        tables,phases,first=self.frozen
        return (self.key,phases,sorted(first.items()),[(k,i,tensor_digest(v)) for k,table in tables.items() for i,v in sorted(table.items())])
def verify():
    count=0
    for h in histories:
        for seed in range(2025,2029):
            original=Prefix(seed,h)
            for i in range(4):
                def change(j):
                    r=list(h[0]);r[i]=j;r[-1]=14
                    return tuple(r)
                a,b,c=change(71),change(72),change(73)
                def query(p,r):
                    old=p.snapshot()
                    x=p.vector(r).numpy().tobytes()
                    assert old==p.snapshot()
                    return (r,True,x)
                def extend(p,rows):
                    return [(r,False,p.vector(r,True).numpy().tobytes()) for r in rows]
                for mode in range(4):
                    p=copy.deepcopy(original); q=copy.deepcopy(original)
                    saved=[query(p,r) for r in h]
                    rng=torch.random.get_rng_state()
                    if mode==0:
                        assert extend(p,[a])+extend(p,[b])==extend(q,[a,b])
                    if mode==1:
                        assert [query(p,a),query(p,b)]==[query(q,b),query(q,a)][::-1]
                    if mode==2:
                        query(p,c)
                        assert query(p,h[0])==query(q,h[0]) and query(p,a)==query(q,a)
                    if mode==3:
                        assert extend(p,[a])==extend(q,[a])
                        q=copy.deepcopy(p)
                        common=query(q,b)
                        extend(q,[c])
                        assert query(p,b)==common==query(q,b)
                    assert saved==[query(q,r) for r in h]==[query(p,r) for r in h]
                    if mode!=3:assert p.snapshot()==q.snapshot()
                    assert torch.equal(torch.random.get_rng_state(),rng)
                    count+=1
    assert count==128
    return count

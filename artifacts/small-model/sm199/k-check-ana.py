import json,sys,numpy as np
W='C:/Users/jonat/workspace/wt/sm199/work/k-check/'
G={}
for l in open('C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199/gpu/sm199-rows-732.jsonl'):
    d=json.loads(l)
    if 'benchmark' in d: G[(d['label'].split('/')[0],d['user_id'])]=d['benchmark']['instant']
def load(f):
    o={}
    for l in open(W+f):
        d=json.loads(l)
        if 'benchmark' in d: o[d['user_id']]=d['benchmark']['instant']
    return o
for tag in ('c25','a25'):
    try: r3=load(f'rows-{tag}-K3.jsonl'); r8=load(f'rows-{tag}-K8.jsonl')
    except FileNotFoundError: continue
    us=sorted(set(r3)&set(r8)); n=np.array([r3[u]['size'] for u in us])
    l3=np.array([r3[u]['LogLoss'] for u in us]); l8=np.array([r8[u]['LogLoss'] for u in us])
    gp=np.array([G[(tag,u)]['LogLoss'] for u in us])
    d=l8-l3
    print(tag,len(us),'users; mean abs per-user diff %.6f, max abs %.6f, mean signed(K8-K3) %.6f'%(abs(d).mean(),abs(d).max(),d.mean()))
    print('  aggregate (weighted) change K8 vs K3: %.4f%%'%(100*((l8*n).sum()/(l3*n).sum()-1)),' relative per-user max %.4f%%'%(100*abs(d/l3).max()))
    print('  CPU K3 vs GPU K3 rows: max abs %.6f, agg %.4f%%'%(abs(l3-gp).max(),100*((l3*n).sum()/(gp*n).sum()-1)))

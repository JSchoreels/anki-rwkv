"""Aggregate readout for the Small scheduling screen."""
from pathlib import Path
import numpy as np, json,itertools
gpu=Path(__file__).resolve().parent/'gpu'
assert json.loads((gpu/'passed.json').read_text())['arms']==2
def metrics(y,p):
 assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
 a=np.clip(p,1e-12,1-1e-12)
 neg=np.sort(p[y==0]);pos=p[y==1]
 lo,hi=np.searchsorted(neg,pos),np.searchsorted(neg,pos,'right')
 b=np.minimum((p*10).astype(int),9)
 return dict(n=len(p),passes=len(pos),loss=float(np.mean(-y*np.log(a)-(1-y)*np.log1p(-a))),
  bias=float((p-y).mean()),brier=float(((p-y)**2).mean()),ece=float(abs(np.bincount(b,weights=p-y)).sum()/len(p)),
  pairs=len(neg)*len(pos),ties=int((hi-lo).sum()),auc=float(((hi+lo)/2).mean()/len(neg)))
def movement(cards,p,policy):
 rank=[np.lexsort((cards,v)) for v in p]
 sets=[set(np.flatnonzero(v<.85)) for v in policy]
 eligible=[[i for i in r if i in s] for r,s in zip(rank,sets)]
 def flips(rows):return sum(int(x[0]!=y[0]) for x,y in zip(rows,rows[1:]) if len(x) and len(y))
 def overlap(a,b):return len(set(a[:10])&set(b[:10]))
 swaps=pairs=ctop=0; ov=[]
 for a,b in zip(eligible,eligible[1:]):
  common=set(a)&set(b)
  a=[i for i in a if i in common]; b=[i for i in b if i in common]
  ctop+=int(a[:1]!=b[:1])
  basis={x:j for j,x in enumerate(a)}
  swaps+=sum(basis[x]>basis[y] for x,y in itertools.combinations(b,2))
  pairs+=len(a)*(len(a)-1)//2
  if len(a)>=10:ov.append(overlap(a,b))
 jumps=sum(len(a^b) for a,b in zip(sets,sets[1:]))
 unique=len(set.union(*sets)-set.intersection(*sets))
 both=[(a,b) for a,b in zip(eligible,eligible[1:]) if a and b]
 top10=[overlap(a,b) for a,b in both if min(len(a),len(b))>=10]
 return dict(counts=list(map(len,sets)),unique=unique,crossings=jumps,reversals=jumps-unique,
  reopen=sum(not a and bool(b) for a,b in zip(sets,sets[1:])),
  top=flips(eligible),both=len(both),raw_top=flips(rank),
  raw10=min(overlap(a,b) for a,b in zip(rank,rank[1:])),
  common_top=ctop,common10=min(ov) if ov else None,eligible10=min(top10) if top10 else None,
  n10=len(top10),swaps=swaps,pairs=pairs)
rows=[]; pools=[]; labels=[]; costs=[]; users=[]
for i in range(3):
 x,z=[np.load(gpu/f'{arm}-{i}.npz') for arm in ['current','prior']]
 for k in ['keys','y','cards']:assert np.array_equal(x[k],z[k])
 assert len(set(x['keys']))==len(x['keys']) and len(set(x['cards']))==128
 y=x['y']
 pp=dict(old_stock=z['stock'],new_stock=x['stock'],old_live=z['live'],live=x['live'],zero=x['zero'],old=z['boundary'],boundary=x['boundary'],mixture=x['mixture'])
 labels.append(y);rows.append(pp);users.append({k:metrics(y,p) for k,p in pp.items()})
 moving=[x['pool_'+str(j)] for j in [0,.2,.5,1,2,2.5,3,5,10,30,60,120]]
 def stable(p):return [p]*len(moving)
 pool={'moving':movement(x['cards'],moving,moving),'hybrid':movement(x['cards'],moving,stable(x['pool_mixture']))}
 for key,p in [('boundary',moving[0]),('mixture',x['pool_mixture']),('old',z['pool_0'])]:
  pool[key]=movement(x['cards'],stable(p),stable(p))
 pools.append(pool)
 t,old=[json.loads((gpu/f'{a}-{i}.json').read_text()) for a in ('current','prior')]
 costs.append(dict(n=len(y),current=t['paired_boundary'],prior=old['paired_boundary'],mixture=sum(t['paired_mix'+str(j)] for j in range(5))))
assert sum(map(len,labels))==6203
summary={}
for k in pp:
 m=metrics(np.concatenate(labels),np.concatenate([r[k] for r in rows]))
 m['auc']=float(np.mean([u[k]['auc'] for u in users]))
 for field in ('pairs','ties'):m[field]=sum(u[k][field] for u in users)
 summary[k]=m
paired={}
for new,base in [('new_stock','old_stock'),('live','old_live'),('boundary','old'),('mixture','old'),('mixture','boundary'),('boundary','live'),('mixture','live')]:
 delta=[u[new]['loss']-u[base]['loss'] for u in users]
 draws=[np.average([delta[i] for i in sample],weights=[len(labels[i]) for i in sample]) for sample in itertools.product(range(3),repeat=3)]
 paired[new+'-'+base]=dict(delta=summary[new]['loss']-summary[base]['loss'],per_user=delta,interval=np.quantile(draws,[.025,.975],method='inverted_cdf').tolist())
out=dict(summary=summary,users=users,paired=paired,pools=pools,costs=costs)
(gpu/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False))
for k,v in summary.items():print(k,*[round(v[f],6) for f in ('loss','bias','brier','ece','auc','ties')])
print(paired)
for p in pools:print(p['moving'],p['hybrid'],[p[k]['counts'][0] for k in ('old','boundary','mixture')])
print(costs)

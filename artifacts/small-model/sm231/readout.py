"""Read only completed matched blocks. Keep generated files under local gpu/."""
from pathlib import Path
import hashlib
import json
import numpy as np

gpu = Path(__file__).resolve().parent / "gpu"
def read(name):
 return json.loads((gpu/name).read_text(encoding="utf-8"))

def metrics(y,p):
 p=np.asarray(p,dtype=float)
 assert p.shape==y.shape and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
 a=np.clip(p,1e-12,1-1e-12)
 neg=np.sort(p[y==0])
 pos=p[y==1]
 lo,hi=np.searchsorted(neg,pos),np.searchsorted(neg,pos,'right')
 b=np.minimum((p*10).astype(int),9)
 bins=np.bincount(b,weights=p-y,minlength=10)
 return dict(n=len(p),passes=len(pos),loss=float(np.mean(-y*np.log(a)-(1-y)*np.log1p(-a))),
  bias=float((p-y).mean()),brier=float(((p-y)**2).mean()),bins=bins.tolist(),
  ece=float(abs(bins).sum()/len(p)),pairs=len(neg)*len(pos),ties=int((hi-lo).sum()),
  auc=float(((hi+lo)/2).mean()/len(neg)) if len(neg) and len(pos) else None)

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
  idx=np.array([basis[x] for x in b])
  swaps+=int(np.count_nonzero(np.triu(idx[:,None]>idx[None,:],1)))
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
  common_both=sum(bool(a&b) for a,b in zip(sets,sets[1:])),common_top=ctop,common10=min(ov) if ov else None,eligible10=min(top10) if top10 else None,
  n10=len(top10),total10=sum(top10),n10common=len(ov),total10common=sum(ov),swaps=swaps,pairs=pairs)

def pool_scores(x,z):
 cards=x['cards']
 moving=[x['pool_'+str(j)] for j in [0,.2,.5,1,2,2.5,3,5,10,30,60,120]]
 assert all(v.shape==cards.shape and np.isfinite(v).all() and (v>=0).all() and (v<=1).all()
            for v in moving+[z['pool_0'],x['pool_mixture']])
 result={}
 for horizon,series in [('5s',moving[:8]),('120s',moving)]:
  def frozen(v):return [v]*len(series)
  result[horizon]={'moving':movement(cards,series,series)}
  for key,v in [('boundary',series[0]),('mixture',x['pool_mixture']),('old',z['pool_0'])]:
   result[horizon][key]=movement(cards,frozen(v),frozen(v))
   result[horizon]['hybrid_'+key]=movement(cards,series,frozen(v))
 return result

def summarize_pool(rows):
 out={}
 for name in rows[0]:
  s=[r[name] for r in rows]
  fields='unique crossings reversals reopen top both raw_top common_both common_top n10 total10 n10common total10common swaps pairs'.split()
  agg={k:sum(r[k] for r in s) for k in fields}
  agg['histories']={k:sum(r[k]>0 for r in s) for k in fields}
  counts=np.array([r['counts'] for r in s])
  agg.update(counts=counts.sum(axis=0).tolist(),empty=(counts==0).sum(axis=0).tolist(),
             count_range_percentiles=np.percentile(np.ptp(counts,axis=1),[50,90,100]).tolist())
  out[name]=agg
 return out

def summarize(rows):
 n=np.array([r['old']['n'] for r in rows])
 out={}
 for key in rows[0]:
  data=[r[key] for r in rows]
  auc=[r['auc'] for r in data if r['auc'] is not None]
  s={k:sum(r[k] for r in data) for k in ('n','passes','pairs','ties')}
  s.update(auc=float(np.mean(auc)) if auc else None,auc_defined=len(auc),auc_undefined=len(data)-len(auc),
           ece=float(abs(np.sum([r['bins'] for r in data],axis=0)).sum()/n.sum()))
  for k in ('loss','bias','brier','ece'):
   a=np.array([r[k] for r in data])
   s['equal_'+k]=float(a.mean())
   if k!='ece':s[k]=float(np.average(a,weights=n))
  out[key]=s
 pairs=[('new_stock','old_stock'),('live','old_live'),('boundary','old'),('zero','old'),('boundary','live'),('old','old_live')]
 d=np.array([[r[a]['loss']-r[b]['loss'] for a,b in pairs] for r in rows])
 rng=np.random.default_rng(20261216)
 pooled=[]
 equal=[]
 for _ in range(100):
  ids=rng.integers(len(n),size=(100,len(n)))
  pooled.append((d[ids]*n[ids,None]).sum(axis=1)/n[ids].sum(axis=1,keepdims=True))
  equal.append(d[ids].mean(axis=1))
 def ci(draws):
  return np.quantile(np.vstack(draws),[.025,.975],axis=0,method='inverted_cdf').T.tolist()
 p,e=ci(pooled),ci(equal)
 paired={}
 for j,(a,b) in enumerate(pairs):
  paired[a+'-'+b]=dict(delta=float(np.average(d[:,j],weights=n)),interval=p[j],
       equal=float(d[:,j].mean()),equal_interval=e[j],better=int((d[:,j]<0).sum()),ties=int((d[:,j]==0).sum()))
 gain=out['old_live']['loss']-out['live']['loss']
 return dict(histories=len(rows),scores=out,paired=paired,
   retained=(out['old']['loss']-out['boundary']['loss'])/gain if gain>0 else None)


def one(k,u,plan):
 with np.load(gpu/f'current-{k}.npz') as x,np.load(gpu/f'prior-{k}.npz') as z:
  for col in ('keys','y','cards','overlap'):assert np.array_equal(x[col],z[col])
  y=x['y']
  keep=~x['overlap']
  assert keep.dtype==bool and keep.shape==y.shape and np.isin(y,[0,1]).all()
  assert len(y)==len(set(x['keys']))==plan['expected'][str(u)]
  assert len(x['cards'])==len(set(x['cards']))==plan['pool'][str(u)]
  pp=dict(old_stock=z['stock'],new_stock=x['stock'],old_live=z['live'],live=x['live'],
          zero=x['zero'],old=z['boundary'],boundary=x['boundary'])
  return dict(index=k,all={key:metrics(y,p) for key,p in pp.items()},
        clean={key:metrics(y[keep],p[keep]) for key,p in pp.items()} if keep.any() else {},
        pools=pool_scores(x,z),cards=len(x['cards']),
        times={a:read(f'{a}-{k}.json') for a in ('current','prior')})

def main():
 assert __debug__ and not (gpu/'STOP').exists()
 assert (gpu/'launch-sm231-gpu.log').read_text(encoding='utf8').strip().endswith('SM231 DONE')
 assert hashlib.sha256((gpu/'cohort.json').read_bytes()).hexdigest()=='fb64b4d65a6d8e6870b829bbe48d012984de6252a138a9b596e88c74fe8aa201'
 plan=read('cohort.json')
 done=read('passed.json')
 assert 0<done['blocks']<=len(plan['blocks'])==23
 users=plan['users']
 assert len(set(users))==len(users)==723 and users==sum(plan['blocks'],[])
 results=[]
 exclusions=events=0
 for i,group in enumerate(plan['blocks'][:done['blocks']]):
  missed=set()
  for arm in ('current','prior'):
   receipt=read(f'{arm}-{i}-passed.json')
   fail=set(receipt['missed'])
   assert fail<=set(group) and len(fail)<=2 and receipt['ok']+len(fail)==len(group)
   missed.update(fail)
  exclusions+=len(missed)
  assert exclusions<=8
  for u in group:
   if u in missed:continue
   r=one(users.index(u),u,plan)
   results.append(r)
   events+=r['all']['live']['n']
  block=read(f'matched-{i:02d}.json')
  assert (block['blocks'],block['matched'],block['missing'],block['events'])==(i+1,len(results),exclusions,events)
 assert block==done
 costs={}
 for arm in ('current','prior'):
  costs[arm]={k:sum(r['times'][arm][k] for r in results) for k in results[0]['times'][arm]}
 cards=sum(r['cards'] for r in results)
 out=dict(receipt=done,unattempted=len(users)-len(results)-exclusions,cards=cards,
          all=summarize([r['all'] for r in results]),clean=summarize([r['clean'] for r in results if r['clean']]),
          pools={h:summarize_pool([r['pools'][h] for r in results]) for h in ('5s','120s')},seconds=costs)
 if len(results)==723:
  assert events==30476751 and cards==91766 and events-out['clean']['scores']['live']['n']==459828
 for name,obj in [('per-user',results),('aggregate',out)]:
  (gpu/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,indent=2 if name=='aggregate' else None),encoding='utf8')
 print(done, out['all']['paired']['boundary-old'])

if __name__=='__main__':main()

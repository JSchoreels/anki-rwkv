"""Adapted from SM231 score.py (24338d80) for Small at 20% grade weight (SM234-MIX); see ../design-clock.md.
Small scheduling screen. CPU preflight or queued scoring on the registered standard public cohort."""
from pathlib import Path
import copy,hashlib,json,math,os,subprocess,sys,time
here=Path(__file__).resolve().parent
gpu=here/'gpu'
main=Path.cwd()
old=sys.argv.pop()=='prior'
arm='mix'
assert not old
archive=Path('C:/Users/jonat/.codex/worktrees/sm231/anki-rwkv/artifacts/small-model/sm231/gpu')
wt=main.parent/'wt'
run=wt/'sm195-run'
master=wt/'sm226-run/artifacts/small-model/sm234-mix-p2/expertium/E89-F65e-F77a/master.pth'
refrev='1ca81061a0464d1a017a66f064ad712fd90f69d6'
score_rev='7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090'
block=int(sys.argv.pop())
gaps=[0,.2,.5,1,2,2.5,3,5,10,30,60,120]
variant='w8+lr2.16.4q6x8'
def guard():
 assert __debug__ and not (gpu/'STOP').exists() and not (here.parent/'STOP').exists()
def git(repo,*args):
 return subprocess.check_output(['git','-C',str(repo),*args],encoding='utf8').strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
guard()
assert git(run,'rev-parse','HEAD')==score_rev and not git(run,'status','--porcelain')
assert sha(master)=='2e08ede8d7991c34076a130a391beebecdc1f56ce9976404c54d54279384ef7a'
assert json.loads((main/'artifacts/full-run/run-8k-20261013/run.json').read_text())['dataset_path']=='data/anki-revlogs-10k-original-20261011'
rows=[json.loads(l) for l in git(wt/'sm205','show',refrev+':artifacts/small-model/sm205/gpu/sm205-rows-732.jsonl').splitlines() if l.startswith('{')]
ref={r['user_id']:r['benchmark'] for r in rows if r.get('label')=='io-lo/'+variant+'@e2s-query' and 'benchmark' in r}
own={r['user_id']:r['benchmark'] for r in map(json.loads,open(here.parent/'gpu/rows-732.jsonl',encoding='utf8')) if r.get('label')=='mix/'+variant+'@e2s-query' and 'benchmark' in r}
assert set(own)==set(ref)
assert len(ref)==723
register=json.loads((archive/'cohort.json').read_text())
assert len(register['users'])==len(set(register['users']))==723 and set(register['users'])==set(ref)
users=register['users']
group=register['blocks'][block] if block>=0 else users
assert set(group)<=set(users)
if old:
 master=wt/'sm113/artifacts/small-model/sm113-inst-e35st-st-dec2ep32k-t99-p2/expertium/E89-F65e-F77a/master.pth'
 assert sha(master)=='e4574e2aa8b2cfe6360dbd86f2a75b71d23ea81677b00ffcc9c3abce6b4cb736'
 assert variant=='w8+lr2.16.4q6x8'
os.environ['SM230_RUN']=str(run)
for k in ('RWKV_DELETED_CARDS','EXPERTIUM_END_TO_START','SM11_INPUTS','SM189_ZERO_GATE','SM189_WRITERS','SM189_SOURCE','HELDOUT_EXTRA_LABEL_DB'):
 os.environ.pop(k,None)
os.environ.update(SM179_INPUTS='' if old else 'session',PYTORCH_JIT='0',HELDOUT_GPU_MEMORY_FRACTION='0.86',SM179_TIME_DATA=str(main/'data/anki-revlogs-10k'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
assert len(sys.argv)==2 and sys.argv[1] in ('preflight','sweep')
preflight=sys.argv[1]=='preflight'
if preflight:os.environ['CUDA_VISIBLE_DEVICES']=''
os.chdir(run)
sys.path.insert(0,str(run))
scorer=run/'scripts/small_model_heldout.py'
src=scorer.read_text(encoding='utf8')
needle='values, predictions = evaluate(model, [{"batch": gpu_batch}])'
assert src.count(needle)==1
src=src.replace(needle,'values, predictions = sweep(evaluate,bench_metrics,model,gpu_batch,user,labels)')
# Keep the original scorer entry point and the unchanged legacy metrics.
env={'__name__':'sm231_stock','__file__':str(scorer)}
exec(compile(src,str(scorer),'exec'),env)
import torch,numpy as np
from rwkv import data_processing as dp,extra_inputs as extra
from scripts import heldout_fast_metrics as fm
torch.set_num_threads(1)
col=24
assert dp.CARD_FEATURE_COLUMNS[col:]==([] if old else extra.SESSION)
mean,sd=extra.SCALE['sm179_gap']
assert (mean,sd)==(.5174,1.6065)
data=env['cc'].data_path()
assert data.resolve()==(main/'data/anki-revlogs-10k-original-20261011').resolve()
def layout(batch):
 assert batch.num_data==1 and batch.labels.shape[0]==1
 n=batch.start.shape[0]
 mask=batch.labels[0,:,6].bool()
 assert mask.shape==(n,) and mask.any() and (~mask).any()
 q=mask.nonzero().flatten()
 # Every query must skip the state update and never act as a prior shift source.
 prior=torch.arange(n,device=mask.device)
 for splits,widths,skips,shifts in zip(batch.sub_gather,batch.sub_gather_lens,batch.skips,batch.time_shift_selects,strict=True):
  parts=[]
  for raw,w,skip,sel in zip(splits,widths,skips,shifts,strict=True):
   idx=torch.where(raw>=0,prior.index_select(0,raw.long().clamp(min=0)),-1)
   live=idx>=0
   query=mask[idx.clamp(min=0)]&live
   assert skip.flatten()[query].all()
   picked=query.view(-1,w).gather(1,sel.long().view(-1,w)).flatten()
   assert not (picked&live&~query).any()
   parts.append(idx)
  prior=torch.cat(parts)
  assert torch.equal(prior[prior>=0].sort().values,torch.arange(n,device=mask.device))
 assert torch.isfinite(batch.start[:,col]).all()
 return q

from scripts import sm31_inputs
from rwkv.prepare_batch import prepare
from prefix import Prefix
import pandas as pd
W=1000
def prepare_causal(u):
 # Use no final card/deck membership, note per card and a shared neutral deck and preset.
 f=sm31_inputs.load_frame(data,u,'e2s-query')
 f['note_id']=f.card_id
 f['deck_id']=f['preset_id']=1
 for k in ['note_id_is_nan','deck_id_is_nan','preset_id_is_nan']:f[k]=0
 f=sm31_inputs.apply_frame(f,'e2s-query')
 show,duration=extra._time_frame(data,u)
 ans=show+duration
 assert (duration==f.duration.to_numpy()).all()
 cards=f.card_id.to_numpy().astype('int64')
 days=f.day_offset.to_numpy().astype('int64')
 ratings=f.rating.to_numpy()
 assert (days[1:]>=days[:-1]).all() and days[0]==0
 def ids(c,t):return (int(c),int(c),1,1,int(t))
 history=[ids(c,t) for c,t in zip(cards[:W],days[:W])]
 state=Prefix(2025+u,history)
 def batch_of(frame,pool=None):
  original=dp.add_queries
  def insert(section,eq):
   n=len(section)
   if pool is not None:
    tail=section.iloc[pool].copy()
    tail['review_th']=np.arange(n+1,n+len(tail)+1)
    tail['is_first_review']=0
    tail['day_offset']=days[n-1]
    tail['rating']=3
    section=pd.concat([section,tail],ignore_index=True)
   q=sm31_inputs._query_rows_show_time(original(section,eq))
   if pool is not None:
    q=q[(q.review_th<=n)|(q.is_query==1)].copy().reset_index(drop=True)
    q['index']=np.arange(len(q))
   return q
  dp.add_queries=insert
  try:
   sample=env['cc'].make_samples(frame,u,len(frame))[0]
  finally:dp.add_queries=original
  batch=prepare([sample],seed=2025+u)
  positions=layout(batch).numpy()
  idx=sample.review_ths.numpy().astype(int)-1
  assert (idx[positions]+1==batch.label_review_th[0,positions].numpy()).all()
  return batch,idx,positions

 assert (np.diff(ans)>=0).all() and (duration>=0).all()
 full,indices,q=batch_of(f)
 width=24 if old else 30
 assert full.start.shape[1]==width+68
 signed=np.r_[0,show[1:]-ans[:-1]]
 g=np.maximum(signed,0)/1000
 start=np.maximum.accumulate(np.where(g>=1800,np.arange(len(g)),0))
 counts_new=np.cumsum(f.is_first_review.to_numpy())
 today=np.maximum.accumulate(np.where(np.r_[True,np.diff(days)!=0],np.arange(len(days)),0))
 cumulative=f.elapsed_seconds_cumulative.to_numpy()
 # Compute deterministic vectors once per card. No ordinal of a later ID enters a code.
 codes,unique=pd.factorize(cards,sort=False)
 first=np.flatnonzero(~pd.Series(cards).duplicated().to_numpy())
 assert np.array_equal(cards[first],unique)
 firstday=days[first[codes]]
 prev=f.groupby('card_id',sort=False).review_th.shift(1).fillna(0).to_numpy().astype('int64')-1
 assert np.array_equal(prev<0,f.is_first_review.to_numpy().astype(bool))
 assert np.array_equal(cards[prev[indices[q]]],cards[indices[q]])
 tables,phases,_=state.frozen
 dims={'card_id':12,'note_id':12,'deck_id':8,'preset_id':8}
 def table(k):
  values=unique if k in ('card_id','note_id') else [1]
  mat=np.empty((len(values),dims[k]),dtype=np.float32)
  for j,value in enumerate(values):
   if int(value) in tables[k]:mat[j]=tables[k][int(value)].numpy()
   else:
    raw=hashlib.sha256(f'{state.key}/{k}/{int(value)}'.encode()).digest()
    mat[j]=np.frombuffer(raw,dtype=np.uint8,count=dims[k])%4-1.5
  return torch.from_numpy(mat)
 blocks=[table(k) for k in dims]
 def encode(idx,t):
  code=codes[idx]
  sel=[b[code] if b.shape[0]>1 else b.expand(len(idx),-1) for b in blocks]
  day=torch.as_tensor(t); fd=torch.as_tensor(firstday[idx])
  for phase,period in zip(phases,[3,7,30,100,365,3650,36500],strict=True):
   for curr in (day,fd):
    a=2*np.pi/period*((phase+curr)%period)
    sel += [torch.sin(a)[:,None],torch.cos(a)[:,None]]
  return torch.cat(sel,dim=1)
 for off in range(0,len(indices),32768):
  idx=indices[off:off+32768]
  full.start[off:off+len(idx),width:]=encode(idx,days[idx])
 # Only the pre-answer past, known card and previous answer day may enter the query.
 again=np.r_[0,np.cumsum(ratings==1)]
 def prospective(k,i):
  assert (i>=0).all() and (i<=k).all()
  now=ans[k]; day=days[k]; delta=(now-ans[i])//1000
  elapsed=day-days[i]; sec=cumulative[i]+delta
  dt=day-firstday[i]-1
  v=np.zeros((len(k),width),dtype=np.float32)
  v[:,0]=dp.scale_elapsed_days(elapsed)
  v[:,1]=dp.scale_elapsed_days_cumulative(dt)
  for j,x,z in [(2,delta,dp.scale_elapsed_seconds),(5,sec,dp.scale_elapsed_seconds_cumulative)]:
   angle=(x%86400)*2*np.pi/86400
   v[:,j]=z(x);v[:,j+1]=np.sin(angle);v[:,j+2]=np.cos(angle)
  v[:,16]=dp.scale_day_offset_diff(0)
  v[:,17]=((day%7)-3)/3
  v[:,18]=dp.scale_diff_new_cards(counts_new[k]-counts_new[i])
  v[:,19]=dp.scale_diff_reviews(k-i)
  begin=today[k]
  v[:,20]=dp.scale_cum_new_cards_today(counts_new[k]-np.r_[0,counts_new][begin])
  v[:,21]=dp.scale_cum_reviews_today(k-begin+1)
  v[:,23]=1
  if not old:
   j=start[k];win=np.maximum(k-9,j)
   vals=[np.zeros(len(k)),*[np.log1p(k+1-np.searchsorted(ans,now-span)) for span in (600000,3600000)],
         np.log1p(np.maximum(0,now-show[j])/60000),np.log1p(k+1-j),(again[k+1]-again[win])/(k+1-win)]
   for pos,(name,x) in enumerate(zip(extra.SESSION,vals,strict=True),24):
    m,s=extra.SCALE[name];v[:,pos]=(x-m)/s
  return torch.cat([torch.from_numpy(v),encode(i,day)],dim=1)
 speculative=full.labels[0,:,6].bool().numpy()
 boundary=full.start.clone()
 active=q[indices[q]>=W]
 for off in range(0,len(active),32768):
  pos=active[off:off+32768]
  ix=indices[pos]
  boundary[pos]=prospective(ix-1,prev[ix])
 assert torch.equal(full.start[~speculative],boundary[~speculative])
 pool=np.flatnonzero(~pd.Series(cards[:W]).duplicated(keep='last').to_numpy())[::-1][:128].copy()
 pvals=prospective(np.full(len(pool),W-1),pool)
 pgaps=np.quantile(g[1:W][g[1:W]<1800],[.1,.3,.5,.7,.9])
 base=f.iloc[:W].copy()
 # Drop target fields referring past the prefix. They never enter model inputs.
 future=base.label_review_th>W
 for name,value in [('has_label',0),('label_review_th',0),('label_y',0),('label_rating',1),('label_elapsed_days',0),('label_elapsed_seconds',0)]:
  base.loc[future,name]=value
 pb,pi,pq=batch_of(base,pool)
 hit=np.flatnonzero(pi>=W)
 assert len(hit)==len(pool) and np.isin(hit,pq).all()
 assert np.array_equal(pi[hit],np.arange(W,W+len(hit)))
 assert np.array_equal(indices[:hit[0]],pi[:hit[0]])
 pb.start[:hit[0]]=full.start[:hit[0]]
 pb.start[hit]=pvals
 assert torch.isfinite(pb.start).all() and torch.isfinite(boundary).all()
 return full,boundary,np.array(active),signed,pb,hit,pgaps,cards[pool],ratings,indices[active]+1

gpu.mkdir(exist_ok=True)
if preflight:
 import lmdb
 from scripts.compress_metrics import read_labels
 assert set(users)<=set(env['heldout_users'](env['cc'].run_info()['review_counts'],732))
 spec=env['parse_variant'](variant)[1]
 assert spec.spec=='2.16.4' and spec.quant=='q6' and not spec.float_shift
 control=Path(os.environ['SM230_CONTROL'])
 source=control.read_bytes()
 assert hashlib.sha256(source).hexdigest()=='4450b2e713d86f884db957cdc8ff26921ed45be154b122ddd9a6fc6af267e9a8'
 baseline=source.decode().split('def prepare_causal(u):',1)[1].split('gpu.mkdir(exist_ok=True)',1)[0]
 exec('def pilot(u):'+baseline,globals())
 with lmdb.open(str(env['cc'].RUN/'label-db'),readonly=True,lock=False,map_size=10_000_000_000) as db,db.begin() as txn:
  for i,u in enumerate([2388,4676,1712, min(users,key=lambda u:register['pool'][str(u)])]):
   full,boundary,q,signed,pb,hit,pgaps,cards,ratings,keys=prepare_causal(u)
   assert len(set(cards))==len(cards)==register['pool'][str(u)]
   th=np.array(read_labels(txn,u)[0])
   th=th[th>W]
   assert len(th)==len(set(th))==register['expected'][str(u)] and set(th)<=set(keys)
   assert np.array_equal(full.labels[0,q,3].numpy(),ratings[keys-1])
   if i<3:
    f0,b0,q0,_,p0,h0,g0,c0,r0,t0=pilot(u)
    for x,z in [(q,q0),(hit,h0),(pgaps,g0),(cards,c0),(ratings,r0),(keys,t0)]:assert np.array_equal(x,z)
    for x,z in [(full.start,f0.start),(boundary,b0),(pb.start,p0.start)]:
     assert torch.equal(x,z),(x.shape,float((x-z).abs().max()),torch.where(x!=z)[1].unique().tolist())
   print('input parity',arm,i,len(th),len(hit),flush=True)
 ready.write_text(json.dumps(config))
 raise SystemExit

observations={}
def match(left,right,heads):
 for key in heads:
  for a,b in zip(left.heads[key],right.heads[key],strict=True):
   assert a.tobytes()==b.tobytes(),('unexpected state, label or live drift',key)
def sweep(evaluate,metrics,model,batch,user,labels):
 guard()
 assert user in ref and user not in observations and batch.start.is_cuda
 keys=np.array(labels[0],dtype=np.int64)
 keys=keys[keys>W]
 assert len(keys)==len(set(keys))==register['expected'][str(user)]
 values,stock=evaluate(model,[{'batch':batch}])
 if not old:
  before=metrics(user,labels,stock)
  assert all(abs(before[k]['LogLoss']-own[user][k]['LogLoss'])<=2e-6 for k in ('instant',))
 def get(pred,key,th):
  ok,p=pred.lookup(key,th)
  assert ok.all() and np.isfinite(p).all()
  if key=='instant':assert (p>=0).all() and (p<=1).all()
  return p
 live=get(stock,'instant',keys)
 full,boundary,q,signed,pb,hit,pgaps,cards,ratings,ids=prepare_causal(user)
 assert len(set(cards))==len(cards)==register['pool'][str(user)]
 assert set(keys)<=set(ids) and np.array_equal(get(stock,'rating',keys),ratings[keys-1]-1)
 y=(ratings[keys-1]>1).astype(int)
 times={}
 def score(cpu,variants,indices,th,tag):
  device=batch.start.device
  on=cpu.to(device)
  base=None
  pred={}
  for key,features,gap in variants:
   guard()
   altered=copy.copy(on)
   altered.start=features.to(device)
   if gap is not None:
    g=np.broadcast_to(gap,(len(indices),))
    altered.start[torch.as_tensor(indices,device=device),col]=torch.as_tensor((np.log1p(g)-mean)/sd,dtype=on.start.dtype,device=device)
   real=~on.labels[0,:,6].bool()
   assert torch.equal(altered.start[real],on.start[real])
   torch.cuda.synchronize()
   tick=time.perf_counter()
   _,pr=evaluate(model,[{'batch':altered}])
   torch.cuda.synchronize()
   times[tag+'_'+key]=time.perf_counter()-tick
   if base is None:base=pr
   else:match(base,pr,['ahead','rating'])
   pred[key]=get(pr,'instant',th)
  return pred
 variants=[('live',full.start,None),('boundary',boundary,None)]
 if not old:variants+=[('zero',full.start,0)]
 pred=score(full,variants,q,keys,'paired')
 pred['stock']=live

 pv=[('0',pb.start,None)]
 if not old:pv += [(str(g),pb.start,g) for g in gaps[1:]]+[(f'mix{i}',pb.start,g) for i,g in enumerate(pgaps)]
 pool=score(pb,pv,hit,np.arange(W+1,W+1+len(hit)),'pool')
 if not old:pool['mixture']=np.mean([pool.pop(f'mix{i}') for i in range(5)],axis=0)
 _,again=evaluate(model,[{'batch':batch}])
 match(stock,again,['ahead','instant','rating'])
 observations[user]=True
 k=users.index(user)
 saved=np.load(archive/f'current-{k}.npz')
 for name,x in [('keys',keys),('y',y),('cards',cards),('overlap',signed[keys-1]<0)]:assert np.array_equal(saved[name],x),name
 np.savez_compressed(gpu/f'{arm}-{k}.npz',keys=keys,y=y,cards=cards,overlap=signed[keys-1]<0,**pred,**{'pool_'+key:v for key,v in pool.items()})
 (gpu/f'{arm}-{k}.json').write_text(json.dumps(times))
 print('Passed',arm,k+1,'paired',len(keys),'pool',len(hit),'stock live unchanged',flush=True)
 return values,stock
env['sweep']=sweep
roster=gpu/f'{arm}-{block}-users.json'
raw=gpu/f'{arm}-{block}-raw.jsonl'
assert not roster.exists() and not raw.exists()
roster.write_text(json.dumps({'users':group}))
sys.argv=[str(scorer),'--pool','732','--users-file',str(roster),'--model',f'io-lo=expertium:w64:{master}','--only','io-lo/'+variant,'--inputs','e2s-query','--deleted-cards','neighbour','--time-limit','28700','--workers','0','--lanes','1','--out',str(raw)]
assert env['main']() in (None,0)
scored=[json.loads(line) for line in raw.read_text(encoding='utf-8').splitlines()]
assert len(scored)==len(group) and {r['user_id'] for r in scored}==set(group)
missed=[]
for r in scored:
 u=r['user_id']
 if u not in observations:
  assert r.get('error','').startswith('OOM:'),str(r.get('error','unknown error'))[:130]
  missed.append(u)
 else:
  assert r['state_lowrank']['spec']=='2.16.4' and r['state_lowrank']['quant']=='q6' and r['state_lowrank']['shift_bits']==264
  assert r['benchmark']['instant_coverage']==1 and r['benchmark']['size']==ref[u]['size']
assert len(missed)<=2
(gpu/f'{arm}-{block}-passed.json').write_text(json.dumps(dict(ok=len(observations),missed=missed)))

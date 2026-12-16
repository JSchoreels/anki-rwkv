"""Small query-gap pilot. CPU preflight or queued scoring on three pre-existing public smoke users."""
from pathlib import Path
import copy,hashlib,json,math,os,subprocess,sys,time
here=Path(__file__).resolve().parent
gpu=here/'gpu'
main=Path('C:/Users/jonat/workspace/anki-rwkv')
wt=main.parent/'wt'
run=wt/'sm195-run'
master=wt/'sm179-run/artifacts/small-model/sm205-io-lo-p2/expertium/E89-F65e-F77a/master.pth'
refrev='1ca81061a0464d1a017a66f064ad712fd90f69d6'
score_rev='7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090'
users=[2388,4676,1712]
gaps=[0,.2,.5,1,2,2.5,3,5,10,30,60,120]
variant='w8+lr2.16.4q6x8'
def guard():
 assert __debug__ and not (gpu/'STOP').exists() and not (main/'artifacts/factory-page/codex/PAUSE').exists()
def git(repo,*args):
 return subprocess.check_output(['git','-C',str(repo),*args],encoding='utf8').strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
guard()
assert git(run,'rev-parse','HEAD')==score_rev and not git(run,'status','--porcelain')
assert sha(master)=='27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487'
assert json.loads((main/'artifacts/full-run/run-8k-20261013/run.json').read_text())['dataset_path']=='data/anki-revlogs-10k-original-20261011'
rows=[json.loads(l) for l in git(wt/'sm205','show',refrev+':artifacts/small-model/sm205/gpu/sm205-rows-732.jsonl').splitlines() if l.startswith('{')]
ref={r['user_id']:r['benchmark'] for r in rows if r.get('label')=='io-lo/'+variant+'@e2s-query' and r.get('user_id') in users}
assert set(ref)==set(users) and sum(r['size'] for r in ref.values())==6790
for k in ('RWKV_DELETED_CARDS','EXPERTIUM_END_TO_START','SM11_INPUTS','SM189_ZERO_GATE','SM189_WRITERS','SM189_SOURCE','HELDOUT_EXTRA_LABEL_DB'):
 os.environ.pop(k,None)
os.environ.update(SM179_INPUTS='session',PYTORCH_JIT='0',HELDOUT_GPU_MEMORY_FRACTION='0.8',SM179_TIME_DATA=str(main/'data/anki-revlogs-10k'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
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
env={'__name__':'sm229_stock','__file__':str(scorer)}
exec(compile(src,str(scorer),'exec'),env)
import torch,numpy as np
from rwkv import data_processing as dp,extra_inputs as extra
from scripts import heldout_fast_metrics as fm
torch.set_num_threads(1)
col=dp.CARD_FEATURE_COLUMNS.index('sm179_gap')
assert col==24 and dp.CARD_FEATURE_COLUMNS[col:]==extra.SESSION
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
def replace(batch,q,g):
 altered=copy.copy(batch);altered.start=batch.start.clone()
 altered.start[q,col]=(math.log1p(g)-mean)/sd
 assert torch.equal(altered.start[:,:col],batch.start[:,:col]) and torch.equal(altered.start[:,col+1:],batch.start[:,col+1:])
 assert torch.equal(altered.start[batch.labels[0,:,6]==0,col],batch.start[batch.labels[0,:,6]==0,col])
 return altered
config=dict(scorer=score_rev,master=sha(master),source=sha(Path(__file__)),variant=variant,reference=refrev,gaps=gaps)
if preflight:
 eligible=set(env['heldout_users'](env['cc'].run_info()['review_counts'],732))
 assert set(users)<=eligible
 ds=env['LeakBatches'](users,data,env['cc'].run_info()['review_counts'],'neighbour',0,'e2s-query')
 for i,u in enumerate(users):
  user,batch,error,_=ds[i]
  if error:raise ValueError(error)
  q=layout(batch)
  assert user==u and int(q.numel())>=ref[u]['size']
  for g in gaps:replace(batch,q,g)
 print('PASS CPU: three public users, full session inputs, held-out membership, skipped queries, unchanged updates, twelve interventions',flush=True)
 gpu.mkdir(exist_ok=True)
 (gpu/'ready.json').write_text(json.dumps(config))
 raise SystemExit
assert json.loads((gpu/'ready.json').read_text())==config
assert not any((gpu/f).exists() for f in ('raw.jsonl','passed.json','partial.json'))
observations={}
def sweep(evaluate,metrics,model,batch,user,labels):
 guard()
 assert user in ref and user not in observations and batch.start.is_cuda
 q=layout(batch)
 th=np.asarray(labels[0],dtype=np.int64)
 assert len(th)==len(set(th.tolist()))==ref[user]['size']
 values,base=evaluate(model,[{'batch':batch}])
 before=metrics(user,labels,base)
 errors=[abs(before[k]['LogLoss']-ref[user][k]['LogLoss']) for k in ('instant','ahead')]
 assert all(math.isfinite(e) and e<=2e-4 for e in errors),errors
 def selected(pred,key):
  found,arr=pred.lookup(key,th)
  assert found.all() and np.isfinite(arr).all()
  return arr
 y=np.clip(selected(base,'rating'),0,1)
 rows={}
 for g in [None]+gaps:
  guard()
  if g is None:pred=base
  else:
   _,pred=evaluate(model,[{'batch':replace(batch,q,g)}])
   for key in ('ahead','rating'):
    for a,b in zip(base.heads[key],pred.heads[key],strict=True):
     assert a.tobytes()==b.tobytes(),('unexpected state or label change',key,g)
   assert np.array_equal(base.heads['instant'][0],pred.heads['instant'][0])
  p=selected(pred,'instant')
  assert ((p>=0)&(p<=1)).all()
  rows['observed' if g is None else str(g)]=p
 observations[user]=(y,rows,max(errors))
 print('Passed public smoke user',len(observations),'of',len(users),'coverage',len(y),'reference max error',max(errors),flush=True)
 (gpu/'partial.json').write_text(json.dumps({'completed':len(observations)}))
 return values,base
env['sweep']=sweep
(gpu/'users.json').write_text(json.dumps({'users':users}))
sys.argv=[str(scorer),'--pool','732','--users-file',str(gpu/'users.json'),'--model',f'io-lo=expertium:w64:{master}','--only','io-lo/'+variant,'--inputs','e2s-query','--split-existing','--deleted-cards','neighbour','--nonfinite-rows','--prior-buckets','0,1,3,5,9,16,32,128,300,1000','--workers','0','--lanes','1','--out',str(gpu/'raw.jsonl')]
assert env['main']() in (None,0)
assert set(observations)==set(users)
ys=[observations[u][0] for u in users]
def vector(name):return np.concatenate([observations[u][1][name] for u in users])
y=np.concatenate(ys)
def loss(p):
 v=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
 return -y*np.log(v)-(1-y)*np.log1p(-v)
control=vector('observed')
zero=vector('0')
result={}
for key in ['observed']+[str(g) for g in gaps]:
 p=vector(key)
 deltas=np.split(loss(p)-loss(control),np.cumsum(list(map(len,ys)))[:-1])
 result[key]=dict(mean=float(p.mean()),loss=float(loss(p).mean()),below=int(sum(p<.85)),
                  down_from_zero=int(sum((p<.85)&(zero>=.85))),up_from_zero=int(sum((p>=.85)&(zero<.85))),
                  abs_vs_zero=float(abs(p-zero).mean()),worse_users=int(sum(x.mean()>0 for x in deltas)))
swing=np.stack([vector(str(g)) for g in gaps])
out=dict(config=config,users=3,n=len(y),actual=float(y.mean()),max_error=max(t[2] for t in observations.values()),
         any_cross=int(((swing.min(0)<.85)&(swing.max(0)>=.85)).sum()),rows=result)
assert len(y)==6790
(gpu/'passed.json').write_text(json.dumps(out,allow_nan=False,indent=2))
print('SM229 sweep passed',flush=True)

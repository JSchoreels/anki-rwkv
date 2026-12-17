"""Pin public training inputs and prove the four session mappings before dispatch."""
from pathlib import Path
import os, sys, json, hashlib, subprocess
import numpy as np
here=Path(__file__).resolve().parent
tree=here.parents[2]
gpu=here/'gpu'
main=Path(os.environ['SM232_MAIN']).resolve()
sys.path.insert(0,str(tree))
arms=('past','none','six','nogap')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(j):return hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def write(p,j):
    with p.open('x',encoding='utf8') as f:json.dump(j,f,indent=1)
def revision():
    assert not subprocess.check_output(['git','-C',tree,'status','--porcelain','--','scripts','rwkv','expertium','artifacts/small-model/sm232'])
    return subprocess.check_output(['git','-C',tree,'rev-parse','HEAD'],text=True).strip()
def env(arm):
    assert arm in arms
    for k in ('EXPERTIUM_END_TO_START','SM11_INPUTS','RWKV_NO_JIT','GPU_R01_SHARED_DATA_PATH'):
        os.environ.pop(k,None)
    os.environ.update(SM179_INPUTS='session',SM232_ARM=arm,RWKV_DELETED_CARDS='neighbour',
        GPU_BATCH1_DATA_PATH=str(base),SM179_TIME_DATA=str(times),PYTHONPATH=str(tree),PYTHONDONTWRITEBYTECODE='1')
views=main/'artifacts/training-data/dq08-v2'
base=views/'75299740cff05894ef42d7ad990666691efdd2da'
times=views/'93a7e8242690022d75943f67943901f81c556b0e'
start_sha='50cfb643e034a4898c4a2f46b2cec867dfa687bf618a037e7a97384062338070'
def inputs():
    import importlib.util
    path=main/'scripts/training_exclusion.py'
    assert sha(path)=='eb61b1970a2071cdb2b82b9edf35e35a89f430dd03627cca9c6277ad6c7114a9'
    spec=importlib.util.spec_from_file_location('exclusion',path)
    ex=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    for v in (base,times):ex.verify_view(v,v.name+'+dq08-v2')
    s=main.parent/'wt/sm179-run/artifacts/small-model/sm205-io-lo-p1'
    assert sha(s/'protocol.json')=='bd47f2e56e1ea96c3fd203e5edca635a22af7055e6fc4139ba8b02ae74b3c8e2'
    assert sha(s/'decay.json')=='398ae4ca2ba2e0b25349da83b71b65570f6e386c9f7a3070d589eb153d9bbe6a'
    p,d=load(s/'protocol.json'),load(s/'decay.json')
    # The Small schedule metadata is named sm113. Adapt only that bookkeeping key.
    p,d=ex.prepare_two_pass(p,dict(d,sm130=d['sm113']))
    assert ex.check_protocol(p,require_public=True) and Path(p['dataset_path']).resolve()==base
    assert not p['evaluation_rows'] and not p['full_run']['evaluate'] and ex.exposure(p['rows'])==579585986
    rows=p['rows'][:400]
    ids={r['user_id'] for r in rows}
    cohort=tree.parents[1]/'sm231/anki-rwkv/artifacts/small-model/sm231/gpu/cohort.json'
    assert sha(cohort)=='fb64b4d65a6d8e6870b829bbe48d012984de6252a138a9b596e88c74fe8aa201'
    blocks=load(cohort)['blocks'][:4]
    assert len(set(sum(blocks,[])))==128 and ids.isdisjoint(load(cohort)['users'])
    assert len(ids)==400 and ex.USER not in ids and ex.exposure(rows)==31962943
    opts=d['options']
    assert opts['architecture']=='w64' and opts['curve_loss_weight']==0 and opts['training_seed']==2025
    assert not any(opts.get(k) for k in ('distillation','preprocessing_cache','worker_frames','grade_order'))
    init=Path(p['full_run']['init_master'])
    assert sha(init)==start_sha and p['full_run']['optimizer_state']=='fresh'
    return p,rows,opts,init
def checks():
    from rwkv import extra_inputs as f
    assert f.DIMS==6 and Path(f.__file__).resolve()==tree/'rwkv/extra_inputs.py'
    for seed in range(12):
        rng=np.random.default_rng(seed)
        answer=np.cumsum(rng.choice([0,200,5000,600000,1800000,3600001],80))
        duration=rng.integers(10,60001,80)
        show=answer-duration
        rating=rng.integers(1,5,80)
        orig=f.session_values(show,duration,rating)
        past,none,six,nogap=[f.causal_columns(show,duration,rating,a) for a in arms]
        for j,key in enumerate(f.SESSION):
            mu,sd=f.SCALE[key]
            assert np.array_equal(six[key],(orig[key]-mu)/sd)
            assert not none[key].any()
            assert np.array_equal(nogap[key],six[key]) if j else not nogap[key].any()
        for k in (0,1,2,7,23,79):
            # Arbitrary current event and no suffix.
            other=f.causal_columns(np.r_[show[:k],-9000],np.r_[duration[:k],2],np.r_[rating[:k],5],'past')
            for key in f.SESSION:
                assert np.array_equal(other[key],past[key][:k+1])
        for k in range(1,len(answer)):
            t=answer[k-1]
            first=next((i for i in range(k-1,0,-1) if answer[i]-answer[i-1]>=1800000),0)
            raw=[np.log1p((t-answer[max(0,k-2)])/1000),np.log1p(sum(answer[:k]>=t-600000)),
                 np.log1p(sum(answer[:k]>=t-3600000)),np.log1p((t-answer[first])/60000),np.log1p(k-first),
                 np.mean(rating[max(first,k-10):k]==1)]
            for name,v in zip(f.SESSION,raw,strict=True):
                mu,sd=f.SCALE[name]
                assert abs(past[name][k]-(v-mu)/sd)<1e-12
    print('12 session fixtures, 72 current/suffix mutations and 948 historical boundaries passed')
def prepare():
    env('past')
    checks()
    p,rows,opts,init=inputs()
    print('Matched source, both filtered exports, 400 training histories and independent scoring blocks verified.')
    if '--check' in sys.argv:return
    import shutil
    commit=revision()
    gpu.mkdir(exist_ok=True)
    assert not (gpu/'ready.json').exists()
    receipts={}
    for arm in arms:
        out=gpu/arm
        out.mkdir()
        shutil.copyfile(init,out/'start.pth')
        assert sha(out/'start.pth')==start_sha
        run=dict(p['full_run'],init_master=(out/'start.pth').as_posix(),snapshot_users=100,
                 control_dir=(out/'control').relative_to(tree).as_posix(),
                 lr_resume=dict(total_reviews=31962943,reviews_offset=0))
        run.pop('benchmark_db',None)
        write(out/'protocol.json',dict(p,rows=rows,full_run=run))
        write(out/'decay.json',dict(track='E89-F65e-F77a',model='expertium',options=opts,arm=arm,
                training_users=400,training_reviews=31962943,training_reviews_after_trims=31962943,
                start_master_sha256=start_sha,dataset_revision=p['dataset_revision'],commit=commit))
        receipts[arm]=[sha(out/n) for n in ('protocol.json','decay.json','start.pth')]
    write(gpu/'ready.json',dict(commit=commit,rows=digest(rows),receipts=receipts))
if __name__=='__main__':
    assert __debug__
    prepare()

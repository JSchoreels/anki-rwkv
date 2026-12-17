"""One detached queue claim for the registered Causal Small training pilot."""
import os,sys,time,datetime,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
tree=here.parents[2]
os.environ.setdefault('SM232_MAIN',str(Path.cwd()))
from prepare import gpu, main, env, inputs, arms, sha, load, write, revision, digest
py=[sys.executable,'-B','-X','utf8']
stop=gpu/'STOP'
pause=main/'artifacts/factory-page/codex/PAUSE'
log=gpu/'launch-sm232-gpu.log'
block=main.parent/'wt/sm195-run/artifacts/small-model/sm135/sm135_block.py'
def stamp(text):
    with log.open('a',encoding='utf8') as f:print(datetime.datetime.now().isoformat(timespec='seconds'),text,file=f)
def free():
    state=subprocess.check_output(py+[str(block)],text=True).split()
    return state[0]=='NEXT' and int(state[1])>=2
def check(arm):
    env(arm)
    info=load(gpu/'ready.json')
    assert not stop.exists() and not pause.exists() and revision()==info['commit']
    out=gpu/arm
    assert [sha(out/n) for n in ('protocol.json','decay.json','start.pth')]==info['receipts'][arm]
    assert not (out/'expertium').exists() and not (out/'control/STOP').exists()
    assert load(out/'decay.json')['arm']==arm
    return out

def train(arm):
    out=check(arm)
    os.chdir(tree)
    from rwkv import extra_inputs as f
    from scripts import expertium_decay
    assert f.DIMS==6 and f.MODE=='session' and Path(f.__file__).resolve()==tree/'rwkv/extra_inputs.py'
    return expertium_decay.run(out)

def bounded():
    import psutil
    start=time.monotonic()
    env('past')
    _,rows,opts,_=inputs()
    assert digest(rows)==load(gpu/'ready.json')['rows']
    receipts={}
    for arm in arms:
        out=check(arm)
        assert free() and time.monotonic()-start<7100
        stamp(arm+' started')
        with (gpu/(arm+'.out')).open('x') as outlog:
            proc=subprocess.Popen(py+[str(here/'launch.py'),'train',arm],cwd=tree,stdout=outlog,stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    if time.monotonic()-start>=7160:
                        raise TimeoutError('training cap')
                    if stop.exists() or pause.exists() or not free() or time.monotonic()-start>=7020:
                        stop.touch()
                        (out/'control').mkdir(exist_ok=True)
                        (out/'control/STOP').touch()
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:pass
                if proc.returncode:raise RuntimeError(f'{arm} exited {proc.returncode}')
            finally:
                if proc.poll() is None:
                    parent=psutil.Process(proc.pid)
                    for child in reversed(parent.children(recursive=True)):
                        try:child.kill()
                        except psutil.NoSuchProcess:pass
                    proc.kill()
                    proc.wait()
        case=out/'expertium/E89-F65e-F77a'
        result=load(case/'result.json')
        assert result['status']=='complete' and result['progress_users']==400
        assert result['review_presentations']==31962943 and result['curve_loss_weight']==0
        assert result['options']==opts and result['training_instant_labels']>0
        import json,math
        updates=[json.loads(line) for line in (case/'updates.jsonl').read_text().splitlines()]
        assert len(updates)==result['updates'] and all(math.isfinite(x['loss']) for x in updates if 'loss' in x)
        order=digest([[u['user_id'],u['reviews'],u['instant_labels']] for u in updates])
        if receipts:assert order==receipts['past']['order']
        receipts[arm]=dict(order=order,master=sha(case/'master.pth'),seconds=result['training_seconds'],
                           reviews=result['review_presentations'],updates=result['updates'],labels=result['training_instant_labels'])
        write(gpu/(arm+'-complete.json'),receipts[arm])
        stamp(arm+' completed and verified')
    write(gpu/'passed.json',receipts)

def launch():
    assert Path.cwd()==main and free()
    for arm in arms:check(arm)
    log.touch(exist_ok=False)
    stamp('Causal Small (SM232) training, cap 120 GPU minutes')
    try:
        cmd=py+[str(main/'scripts/r01_queue.py'),'run','--owner','sm232','--claim','gpu','--claim','cpu-heavy',
            '--expected-minutes','120','--launched-by','detached Causal Small launcher sm232/launch.py',
            '--purpose','Causal Small (SM232): matched Past Only, no sessions, six sessions and No Gap training',
            '--',*py,str(here/'launch.py'),'bounded']
        with (gpu/'queue.out').open('x') as f, subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as p:
            for line in p.stdout:
                print(line,end='',file=f,flush=True)
                if '[queue]' in line:stamp(line.strip())
            assert p.wait()==0 and (gpu/'passed.json').exists()
    except BaseException:
        stop.touch()
        stamp('SM232 STOP')
        raise
    stamp('SM232 DONE')

if __name__=='__main__':
    assert __debug__
    if len(sys.argv)==1:launch()
    elif sys.argv[1:]==['bounded']:bounded()
    elif len(sys.argv)==3 and sys.argv[1]=='train':sys.exit(train(sys.argv[2]))
    else:raise ValueError('bad mode')

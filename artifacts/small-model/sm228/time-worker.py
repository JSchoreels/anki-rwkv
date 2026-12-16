"""Synthetic-only worker and planning adapter. No actual fit or access to saved reviews."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json,sys,tempfile,subprocess
from pathlib import Path
import torch
from torch.utils.data import DataLoader,Dataset
from unittest.mock import patch
repo=Path(__file__).resolve().parents[3]
pin=Path(os.environ.get('SM219_TEST_TREE',repo.parent/'wt/sm219-run')).resolve()
assert subprocess.check_output(['git','-C',str(pin),'rev-parse','HEAD'],text=True).strip()=='32dd779ebcef5ba2d122df4b12b14614eb3738d1'
sys.path.insert(0,str(pin))
from scripts import sm117_head as head, compress_common as cc
revs=['75299740cff05894ef42d7ad990666691efdd2da','93a7e8242690022d75943f67943901f81c556b0e']
filtered=[x+'+dq08-v2' for x in revs]
class Rejected(Exception): pass
def bind(root):
    cc.MAIN=root
    cc.RUN=root/'mock'
    assert cc.data_path()==root/'original'
def check(root, batch, views, holdout):
    if set(batch.users)&set(holdout): raise Rejected('overlap')
    for idx,view in enumerate(views):
        if view['revision']!=filtered[idx]: raise Rejected('revision')
        path=cc.data_path(view).resolve(strict=True)
        if path!=root/revs[idx] or (path/'sentinel').read_text()!=filtered[idx]:raise Rejected('view')
    if batch.data!=cc.data_path(views[0]): raise Rejected('worker-default')
    if (cc.data_path()/'sentinel').read_text()!='original': raise Rejected('score')

def views():
    return [dict(dataset_path=r,revision=f) for r,f in zip(revs,filtered)]
class Guarded(head.TrainBatches):
    def __init__(self,root):
        self.root=root
        bind(root)
        super().__init__([7],cc.data_path(views()[0]),5)
        self.guard()
    def guard(self):
        bind(self.root)
        v=json.loads((self.root/'views.json').read_text())
        if len(v)!=2:raise Rejected('count')
        check(self.root,self,v,json.loads((self.root/'held.json').read_text()))
        if Path(os.environ.get('SM179_TIME_DATA','')).resolve()!=cc.data_path(v[1]).resolve():
            raise Rejected('timestamp-default')
    def planned(self):
        self.guard()
        return head._plan_user((self.data,7,self.cap))
    def __getitem__(self,index):
        self.guard()
        out=super().__getitem__(index)
        if out[3] is not None or out[1] is None:raise Rejected('skip')
        return out

cases=['valid','revision','view','stale-secondary','overlap','timestamp-default','worker-default','skip']
class Tests(Dataset):
    def __init__(self,base):
        self.items=[]
        for name in cases:
            root=base/name
            for r,f in zip(revs+['original'],filtered+['original']):
                (root/r).mkdir(parents=True)
                (root/r/'sentinel').write_text(f)
            (root/'mock').mkdir()
            (root/'mock/run.json').write_text(json.dumps(dict(dataset_path='original')))
            (root/'views.json').write_text(json.dumps(views()))
            (root/'held.json').write_text('[8]')
            os.environ['SM179_TIME_DATA']=str(root/revs[1])
            job=Guarded(root)
            self.items.append(job)
            v=views()
            if name=='revision':v[0]['revision']=revs[0]+'+dq08-v1'
            if name=='view':v[1]['dataset_path']=revs[0]
            if name=='stale-secondary':(root/revs[1]/'sentinel').write_text('stale')
            if name=='overlap':(root/'held.json').write_text('[7]')
            if name=='worker-default':job.data=root/'original'
            (root/'views.json').write_text(json.dumps(v))
            if name=='valid':
                import pandas as pd
                sub=job.data/'revlogs/user_id=7'
                sub.mkdir(parents=True)
                pd.DataFrame(dict(card_id=[1,1,1,2,2],rating=[3,4,1,3,2],duration=[15,1200,0,500,1300],elapsed_days=[-1,0,1,-1,2])).to_parquet(sub/'data.parquet',index=False)
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        name=cases[i]
        job=self.items[i]
        root=job.root
        os.environ['SM179_TIME_DATA']=str(root/('original' if name=='timestamp-default' else revs[1]))
        def mock(data,user,cap):
            assert data==root/revs[0] and user==7 and cap==5
            (root/'feature').write_text('entered')
            if name=='skip':raise ValueError('synthetic feature failure')
            return 'synthetic',5
        with patch.object(head,'show_time_batch',mock):
            u,b,y,e,_=job[0]
        assert cc.data_path()==root/'original'
        return os.getpid(),u,b,y,e

if __name__=='__main__':
    assert subprocess.check_output(['git','-C',str(pin),'rev-parse','HEAD'],text=True).strip()=='32dd779ebcef5ba2d122df4b12b14614eb3738d1'
    with tempfile.TemporaryDirectory() as d:
        base=Path(d).resolve()
        tests=Tests(base)
        os.environ['SM179_TIME_DATA']=str(base/'valid'/revs[1])
        u,n,c,_,pri=tests.items[0].planned()
        assert (n,c,pri['n'])==(5,{'labelled':2,'same_day':1},2)
        assert cc.data_path()==base/'valid'/'original'
        for i in range(1,7):
            job=tests.items[i]
            os.environ['SM179_TIME_DATA']=str(job.root/('original' if i==5 else revs[1]))
            try:job.planned()
            except Rejected:pass
            else:raise AssertionError(cases[i])
        it=iter(DataLoader(tests,batch_size=1,num_workers=1,collate_fn=head.first,prefetch_factor=1,multiprocessing_context='spawn',timeout=40))
        pid,uid,b,y,e=next(it)
        assert pid!=os.getpid() and uid==u and b=='synthetic' and e is None
        assert y['full']==len(y['explicit'])==5 and list(y['rating'])==[3,4,1,3,2]
        assert list(y['lower']>=0)==[False,True,False,False,True]
        for name in cases[1:]:
            try: next(it)
            except Rejected as error:
                assert 'Rejected: '+('view' if name=='stale-secondary' else name) in str(error),name
                assert (base/name/'feature').exists()==(name=='skip')
            else: raise AssertionError(name)
        assert list(it)==[]
        print('PASS 5 mock rows, 2 labels, six rejected plan and worker bindings before features, skip propagated, original scoring default intact')

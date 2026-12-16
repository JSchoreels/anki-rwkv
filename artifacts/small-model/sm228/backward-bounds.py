"""Only saved aggregate checks and synthetic split lengths."""
import ast,json,re,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
here=Path(__file__).resolve().parent
root=Path(__file__).resolve().parents[3]
rev='bf5c05cd15f21cb2c03c694f453fd78987e96621'
def code(f):
    return subprocess.check_output(['git','-C',root,'show',rev+':'+f],text=True)
def receipt(f):
    return json.loads((root/Path(f).relative_to(Path(f).parts[0])).read_text())
w=receipt('wide-kernels/artifacts/wide-kernels/check-parity.json')
s=receipt('state-carry/artifacts/small-model/check-state-carry-kernels-gpu.json')
l=receipt('state-carry/artifacts/small-model/check-long-wkv.json')
for x in [w,l]:
    assert not x['failed'] and len(x['results'])==x['cases'] and all(i['ok'] for i in x['results'].values())
assert s['passed'] and not s['fails'] and all(i['pass'] for i in s['checks']['synthetic'])
assert all(x['torch']=='2.9.1+cu128' for x in [w,s,l])
wkeys=w['results'].keys()
row_ns=sorted({int(re.search(r'n=(\d+)',k)[1]) for k in wkeys if k.startswith('rows ordered bfloat16 C=64 ')})
group_ns=sorted(int(k.split('N=')[1]) for k in wkeys if k.startswith('group_norm bfloat16 C=64 G=4 '))
carried=[x for x in s['checks']['synthetic'] if x['head']==16 and x['dtype']=='bfloat16']
assert {x['backend'] for x in carried}=={'generic','row_tiles_exact4'}
assert len(carried)==64 and max(x['timesteps'] for x in carried)==700
assert any('K=16 T=2100 bfloat16' in k for k in l['results'])
assert 'queries = np.flatnonzero(data["is_first_review"] == False)' in code('scripts/gpu_r01_samples.py')
assert 'from rwkv.prepare_batch import greedy_splits' in code('scripts/gpu_optimizations.py')
assert 'set_max_timesteps(4 * chunk_reviews)' in code('scripts/gpu_r01_training.py')
fn,=[n for n in ast.parse(code('rwkv/prepare_batch.py')).body if getattr(n,'name',None)=='greedy_splits']
ctx=dict(RWKV_SUBMODULES=['entity','user'],RWKVSample=object)
exec(compile(ast.Module(body=[fn],type_ignores=[]),'split','exec'),ctx)
def shape(lengths):
    def module(lens):
        a,b=np.unique(lens,return_counts=True)
        return SimpleNamespace(split_len=a,split_B=b)
    obj=SimpleNamespace(modules=dict(entity=module(lengths),user=module([sum(lengths)])))
    split=ctx['greedy_splits']([obj],.9,20000)
    assert split['user']==[65536]
    return split
assert shape([36000,29536])['entity']==[36000]
assert shape([65535,1])['entity']==[1,65535]
result=dict(wide=w['cases'],long=l['cases'],carried=len(s['checks']['synthetic']),bf16_head16_carried=len(carried),row_ns=row_ns,group_ns=group_ns,
    carried_timesteps=sorted({x['timesteps'] for x in carried}),max_review_rows=32768,max_query_rows=32768,max_user_steps=65536,
    padded_upper_bound=65536*19//10,synthetic_padded_rows=72000,active_limit=131072)
print(result)

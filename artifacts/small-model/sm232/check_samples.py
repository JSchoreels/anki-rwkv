"""CPU-only feature check on the first public training history."""
from prepare import *
env('past')
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from rwkv import data_processing as dp, extra_inputs as f
from scripts import gpu_r01_samples as samples
from scripts.state_carry_train import user_segment_features
import torch

if __name__=="__main__":
    assert __debug__
    _,rows,opts,_=inputs()
    user=rows[0]['user_id']
    assert dp.CARD_FEATURE_COLUMNS[24:30]==f.SESSION
    all_samples={}
    for arm in arms:
        env(arm)
        df=dp.get_rwkv_data(base,user)
        if isinstance(df,tuple):df=df[0]
        frame=user_segment_features(samples.show_time_frame(df).iloc[:2048])
        sample=samples.make_samples_fast(frame,user,32768,columnar=True,user_segment_features=True,show_time=True)[0]
        x=sample.card_features
        assert torch.isfinite(x).all()
        all_samples[arm]=(x,sample.global_labels)
    six,labels=all_samples['six']
    for name,(x,y) in all_samples.items():
        assert torch.equal(labels,y) and torch.equal(x[:,:24],six[:,:24]) and torch.equal(x[:,30:],six[:,30:])
    assert not all_samples['none'][0][:,24:30].count_nonzero()
    assert not all_samples['nogap'][0][:,24].count_nonzero()
    assert torch.equal(all_samples['nogap'][0][:,25:30],six[:,25:30])
    assert not torch.equal(all_samples['past'][0][:,24:30],six[:,24:30])
    print("All four fast sample paths, unchanged labels and non-session features", tuple(six.shape))

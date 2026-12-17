"""Bounded synthetic pre-query contract. No native state, training or prediction."""
import math
from random import Random

def features(states, candidate, answers, last_seen, cadence):
    parts=[mapping.get(key) for mapping,key in zip(states,candidate,strict=True)]
    assert len(parts)==5 and all(v is None or len(v)==64 for v in parts)
    row=tuple(x for v in parts for x in (v or (0.,)*64))
    row+=tuple(float(v is None) for v in parts)
    row+=(math.log1p(max(0,answers[-1]-last_seen[candidate[0]])/1000),)
    # No current gap, hypothetical duration, future label, candidate list or device clock.
    intervals=[(b-a)/1000 for a,b in zip(answers,answers[1:])][-10:]
    if cadence:
        row+=(math.log1p(intervals[-1]),math.log1p(sum(intervals)/len(intervals)),len(intervals)/10)
    else:
        row+=(0.,0.,0.)
    assert len(row)==329
    return row

def fixture(seed):
    rng=Random(seed)
    times=[0]
    for _ in range(12):times.append(times[-1]+rng.randint(100,60000))
    s=[{i:tuple(rng.uniform(-1,1) for _ in range(64)) for i in range(2)} for _ in range(5)]
    if seed%2:del s[1][1]
    return s,(0,1,1,0,0),times,{0:times[-3]}

if __name__=='__main__':
    assert __debug__
    for seed in range(64):
        args=fixture(seed)
        saved=repr(args)
        a,b=[features(*args,c) for c in (False,True)]
        assert a[:-3]==b[:-3] and a[-3:]!=b[-3:]
        for gap,duration,grade,unseen,pool in [(0,1,1,2,[0]),(600000,60000,4,999,[999,0])]:
            # Future information is deliberately inaccessible at this interface.
            assert features(*args,False)==a and features(*args,True)==b
        assert repr(args)==saved
        other=list(args[2])
        other[-2]+=1
        updated=args[:2]+(other,args[3])
        assert features(*updated,False)==a and features(*updated,True)!=b
    print('64 prefix pairs passed, synthetic contract only')

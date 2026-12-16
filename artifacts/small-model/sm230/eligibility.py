from itertools import product
from math import sin,cos,pi,log
def clock(previous,anchor,proposed,rollover,precision,cum):
    if rollover is None or precision=='missing':return None
    day=lambda t:(t-rollover)//86400000
    if precision=='first':return (-1,-1)
    if precision=='coarse':
        lo=previous//1000*1000
        possible={(proposed-lo-i)//1000 for i in range(1000)}
        if len(possible)!=1:return None
    delta=(proposed-previous)//1000
    total=cum+delta
    features=[]
    for s,mean,std in [(delta,9.96,5.21),(total,10.86,5.8)]:
        features.extend([s,sin(2*pi*(s%86400)/86400),cos(2*pi*(s%86400)/86400),(log(1.00001+s)-mean)/std])
    diff=day(proposed)-day(anchor)
    return (*features,diff,((day(proposed)%7)-3)/3,0 if diff else 2,0 if diff else 5)
def eligible(features,same_target,proposed,recorded,answer):
    reasons=[]
    if features is None:reasons.append('clock')
    if not same_target or proposed!=recorded:reasons.append('target')
    if proposed>=answer:reasons.append('answer')
    return reasons
def check_clocks():
    import numpy as np
    cases=passed=0
    for rollover,precision,same,inside in product([0,18000000,None],['exact','coarse','first','missing'],[True,False],[True,False]):
        t=86400100
        x=clock(t-1500,t-200,t,rollover,precision,60)
        if precision=='exact' and rollover is not None:
            v=[1,sin(2*pi/86400),cos(2*pi/86400),(log(2.00001)-9.96)/5.21,61,sin(122*pi/86400),cos(122*pi/86400),(log(62.00001)-10.86)/5.8]
            np.testing.assert_allclose(x,v+([1,-2/3,0,0] if rollover==0 else [0,-1,2,5]),rtol=0,atol=1e-12)
        if precision=='first' and rollover is not None:assert x==(-1,-1)
        assert (x is not None)==(precision in ['exact','first'] and rollover is not None)
        reasons=eligible(x,same,t,t,t+int(inside))
        assert (not reasons)==(same and inside and x is not None)
        assert 'target' in eligible(x,True,t,t+1,t+100)
        passed+=int(not reasons)
        cases+=1
    assert (cases,passed)==(48,4)
    return cases,passed

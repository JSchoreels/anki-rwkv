"""Synthetic clock and queue contracts only. No model, native or campaign input."""
import json
from bisect import bisect_left
from itertools import product
from pathlib import Path
from struct import pack,unpack

offsets=(0,200,300,500,1000,2000,2500,3000,5000,10000,30000,60000,120000,300000,600000)
primary=(0,200,500,1000,2000,2500,3000,5000,10000,30000,60000,120000)
def f(x):
    return unpack('f',pack('f',x))[0]

def clocks(answers,t,mode):
    # Times relative to the final completed answer. Synthetic answer duration 1 s.
    advance=0 if mode=='gap' else t
    g=0 if mode=='other' else t
    reset=advance>=1800000
    return (g/1000,len(answers)-bisect_left(answers,advance-600000),
            len(answers)-bisect_left(answers,advance-3600000),
            0 if reset else (advance-answers[0]+1000)/60000,
            0 if reset else len(answers),0 if reset else 0.2,
            (advance+4300)//1000,int(advance>=300000))

def rank(scores,policy,targets):
    return [c for c in sorted(scores,key=lambda c:(scores[c],c)) if policy[c]<=targets[c]]

def matrix():
    n=0
    for mins in (5,240):
        answers=tuple(range(-mins*60000,1,30000))
        base=clocks(answers,0,'all')
        for t in offsets:
            gap,other,normal=[clocks(answers,t,m) for m in ('gap','other','all')]
            assert gap[1:]==base[1:] and other[0]==base[0]
            assert gap[:1]+other[1:]==normal and normal[0]==t/1000
            assert normal[1:3]==tuple(sum(a>=t-w for a in answers) for w in (600000,3600000))
            assert normal[7]==int(t>=300000)
            for target in (.8,.82,.85,None):
                # Supplied targets are fixtures, not a reconstruction of dynamic retention.
                thresholds={i:f(target if target else [.79,.82,.85,.82][i]) for i in range(4)}
                for mode,values in zip(('gap','other','all'),(gap,other,normal)):
                    scores={0:f(.82),1:f(.82),2:f(.86),3:f(.82)}
                    if t>=5000 and values[0]>0:scores[2]=f(.77)
                    if t>=300000 and values[-1]:scores[2]=f(.89)
                    current=rank(scores,scores,thresholds)
                    assert current==[i for i in sorted(scores,key=lambda i:(scores[i],i)) if scores[i]<=thresholds[i]]
                    assert (2 in current)==(t>=5000 and mode!='other' and not (t>=300000 and mode=='all'))
                    if target==.82:assert [i for i in current if i!=2]==[0,1,3]
                    n+=1
        assert clocks(answers,600000,'all')[1]==1 and clocks(answers,600001,'all')[1]==0
        assert clocks(answers,1799999,'all')[4]==len(answers)
        assert clocks(answers,1800000,'all')[3:6]==(0,0,0)
    return n

def snapshot(version,values):
    return json.dumps([version,sorted(values.items())])
def order(saved,version,ids):
    try:
        old,items=json.loads(saved)
        scores=dict(items)
        if len(items)!=len(scores) or any(type(c)!=int or not isinstance(v,(int,float)) or not 0<=v<=1 for c,v in items):
            return None
    except (ValueError,TypeError):
        return None
    if version!=old or set(scores)!=set(ids):return None
    return sorted((i for i in ids if scores[i]<f(.85)),key=lambda i:(scores[i],i))
def frozen():
    totals=dict(refreshes=0,empty=0,undersized=0,top10=0,invalidated=0)
    version=[1,4,0,0,1,0] # answer, day, session, model, target, spacing revision
    for size in (0,1,2,9,10,11,128):
        scores={c:f(.70 if c<10 else (.85 if c%2==0 else .90)) for c in reversed(range(size))}
        saved=snapshot(version,scores)
        expected=list(range(min(10,size)))
        for t,dup,restart in product(primary,range(2),range(2)):
            record=snapshot(version,dict(json.loads(saved)[1])) if restart else saved
            ids=list(scores)[::(-1 if dup else 1)]
            actual=order(record,version,ids)
            assert actual==expected
            totals['refreshes']+=1
            totals['empty' if not actual else 'undersized' if len(actual)<10 else 'top10']+=1
        for j in range(len(version)):
            changed=version.copy()
            changed[j]+=1
            assert order(saved,changed,scores) is None
            totals['invalidated']+=1
        assert order(saved,version,[*scores,999]) is None
        totals['invalidated']+=1
    # Positive controls: crossing, reopening and rank-only swap under frozen membership.
    limit={1:f(.85),2:f(.85)}
    a={1:f(.9),2:f(.9)}
    b={1:f(.71),2:f(.73)}
    c={1:f(.78),2:f(.70)}
    assert not rank(a,a,limit) and rank(b,b,limit)==[1,2] and not rank(a,a,limit)
    assert rank(c,b,limit)==[2,1]
    # Strict vs inclusive at a float32 tie and the adjacent representable values.
    for target in (.8,.82,.85):
        bits=unpack("I",pack("f",target))[0]
        adjacent={j:unpack("f",pack("I",bits+j))[0] for j in [-1,0,1]}
        assert rank(adjacent,adjacent,dict.fromkeys(adjacent,f(target)))==[-1,0]
        if target==.85:assert order(snapshot(version,adjacent),version,adjacent)==[-1]
    for broken in ('[',json.dumps([version,[[1,.5]]]),json.dumps([version,[[1,.5],[1,.6],[2,.8]]]),json.dumps([version,[[1,None],[2,.8]]])):
        assert order(broken,version,[1,2]) is None
    return totals
if __name__=='__main__':
    assert __debug__
    print(json.dumps(dict(clock_cases=matrix(),synthetic_snapshot=frozen())))

"""Six-bit Tiny states. See design.md for decisions and eligibility."""
from pathlib import Path
import os
import numpy as np,subprocess,json,hashlib
M=Path(os.environ.get("SM225_MAIN",Path.cwd()))
WT=M.parent/"wt"
C=Path(__file__).resolve().parents[5]
REF,T24,F6="w8+s8hx8","w8+lr2.16.4q8x8","w8+lr2.16.4q6x8"
U=WT/"sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
PIN="7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
SOURCES={"sm223":("d53c532f88f1822eee3ca47d1ac58976c3ea56a1","rk2x",T24,C/"sm223/anki-rwkv/work/sm223-dump/e732"),
         "sm217":("d58f58a08b9f69fe5038256b47040399615c8f20","thk2b",T24,WT/"sm217/work/sm217-dump/e732"),
         "sm187":("45a8528aa244d38cfd690157c1843066c7786b34","sm187-big-ses",REF,None),
         "sm188":("f62a13a33b4b74ec85502f138db84e6753426961","sm188-big-ses",REF,None)}
def rows(raw,tag,fmt):
    out={}
    for line in raw.splitlines():
        r=json.loads(line)
        if r.get("label")!=f"{tag}/{fmt}@e2s-query" or "benchmark" not in r:continue
        assert r["inputs"]=="e2s-query" and r["deleted_cards"]=="neighbour"
        if fmt!=REF: assert r["provenance_commit"]==PIN and not r["provenance_dirty"]
        assert r["user_id"] not in out
        out[r["user_id"]]=r
    return out
def refs():
    base={}
    for key,(rev,tag,fmt,d) in SOURCES.items():
        raw=subprocess.check_output(["git","-C",str(M),"show",f"{rev}:artifacts/small-model/{key}/gpu/{key}-rows-732.jsonl"])
        base[key]=rows(raw,tag,fmt)
        assert len(base[key])==(723 if d else 716)
    assert set(base["sm187"])==set(base["sm188"])<set(base["sm217"])==set(base["sm223"])==set(json.loads(U.read_text())["users"])
    for trial,tag,ref,n in [("sm213","sm91s2-big-release","39f1d22d2ba2e4c4cf7bb1b207c409c92d5e0f10",716),
                            ("sm188","sm99-big-inst-release",SOURCES["sm188"][0],718)]:
        raw=subprocess.check_output(["git","-C",str(M),"show",f"{ref}:artifacts/small-model/{trial}/gpu/{trial}-rows-732.jsonl"])
        base[tag]=rows(raw,tag,REF)
        assert len(base[tag])==n and set(base[tag])<set(base["sm217"])
    for trial,tag,ref in [("sm204","io-lo","d8dc7b5059e310cb003cb201e74a79163e924423"),
                          ("sm209","x2","17b91ad85e84119c4038c90f42f9bdbeb39d6c8f")]:
        raw=subprocess.check_output(["git","-C",str(M),"show",f"{ref}:artifacts/small-model/{trial}/gpu/{trial}-rows-732.jsonl"])
        base[trial]=rows(raw,tag,T24)
        assert set(base[trial])==set(base["sm217"])
    return base
def dump(folder,u,tag,fmt):
    return folder/f"{u}_{tag}_{fmt}@e2s-query.npz"

import sys
import pandas as pd
PUBLIC=M/'data/anki-revlogs-10k-original-20261011'
from scipy.special import xlogy, expit
G=Path(__file__).resolve().parent/"gpu"
NEW=C/"sm225/anki-rwkv/work/sm225-dump/e732"
def preflight():
    scorer=WT/"sm195-run"
    def git(*args):
        return subprocess.check_output(["git","-C",str(scorer),*args]).decode().strip()
    assert git("rev-parse","HEAD")==PIN and not git("status","--porcelain","--","scripts","rwkv","expertium")
    for p,h in [(U,"8303331a4295586a813ab366726243191545e8edd7a2b50d31e5938827ff530b"),
                (C/"sm223/anki-rwkv/work/sm223-train/sm223-rk2x/master.pth","5412a162f99140bb0b2abc9ad5d005a71202792414257d44a5b93fb9fe8f0e1d"),
                (WT/"sm217/work/sm217-train/sm217-thk2b/master.pth","33f946e2c2b4982826d941223ca5706f7577de57f5550e8b11ffff780343c4d6")]:
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    assert M/json.loads((M/"artifacts/full-run/run-8k-20261013/run.json").read_text())["dataset_path"]==PUBLIC
    return refs()

def paired(x,y):
    a,b=np.array(x,float),np.array(y,float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and b.sum()>0
    i=np.random.default_rng(0).integers(len(a),size=(2000,len(a)))
    d=100*(a[i].sum(1)/b[i].sum(1)-1)
    assert np.isfinite(d).all()
    return dict(pct=round(float(100*(a.sum()/b.sum()-1)),4),ci=np.percentile(d,[2.5,97.5]).round(4).tolist(),users=len(a))

def cmp(a,b,h):
    u=sorted(b)
    def loss(r):return r["benchmark"][h]
    assert all(loss(a[i])["size"]==loss(b[i])["size"]>0 for i in u)
    x,y=[np.array([loss(r[i])["LogLoss"]*loss(r[i])["size"] for i in u]) for r in (a,b)]
    n=sum(loss(a[i])["size"] for i in u)
    return dict(**paired(x,y),reviews=n,arm=x.sum()/n,control=y.sum()/n,
                mean_users=[np.mean([loss(r[i])["LogLoss"] for i in u]) for r in (a,b)])

def long_cards(a,b,h):
    def group(r):
        pb=r["prior_buckets"]
        start=pb["edges"].index(128)
        return [sum(pb["all"][h][k][start:]) for k in ("n","ll")]
    x,y=[np.array([group(r[i]) for i in sorted(b)]) for r in (a,b)]
    assert np.array_equal(x[:,0],y[:,0])
    keep=y[:,0]>0
    return dict(**paired(x[keep,1],y[keep,1]),reviews=int(y[:,0].sum())) if keep.any() else None

def grades(a,b):
    u=sorted(b)
    assert all(a[i]["instant_labels"]==b[i]["instant_labels"]>0 for i in u)
    def sums(r,cond):
        return [(r[i]["instant_rating_cross_entropy"]-(r[i]["instant_log_loss"] if cond else 0))*r[i]["instant_labels"] for i in u]
    return {key:paired(sums(a,c),sums(b,c)) for key,c in (("ce4",False),("conditional",True))}

def loss(y,p):
    eps=np.finfo(float).eps
    p=np.clip(p,eps,1-eps)
    return -(xlogy(y,p)+xlogy(1-y,1-p))

def ensemble(base,alt):
    worst=0.
    sums=[[],[]]
    count=0
    flags={k:0 for k in ("io","th","curve","pair")}
    cards=0
    for u in sorted(base["sm223"]):
        anchor=None
        pred=[]
        for seq,models,fmt in zip(sums,(alt,base),(F6,T24)):
            logits=[]
            outputs={}
            for key in ("sm223","sm217"):
                _,tag,_,folder=SOURCES[key]
                with np.load(dump(NEW if fmt==F6 else folder,u,tag,fmt)) as z:
                    p=z["p_instant"].astype(float)
                    y=z["y"].astype(float)
                    outputs["io" if key=="sm223" else "th"]=p
                    if key=="sm217":outputs["curve"]=z["p_ahead"].astype(float)
                    idx=z["review_th"]
                if anchor is None:anchor=y,idx
                assert np.array_equal(y,anchor[0]) and np.array_equal(idx,anchor[1])
                row=models[key][u]["benchmark"]["instant"]
                assert p.shape==idx.shape==y.shape==(row["size"],)
                assert np.isin(y,[0.,1.]).all() and ((0<=p)&(p<=1)).all()
                error=abs(loss(y,p).mean()-row["LogLoss"])
                assert error<=2e-6
                worst=max(worst,error)
                p=np.clip(p,1e-7,1-1e-7)
                logits.append(np.log(p)-np.log1p(-p))
            outputs["pair"]=expit(.68*logits[0]+.32*logits[1])
            seq.append(loss(y,outputs["pair"]).sum())
            pred.append(outputs)
        cid=pd.read_parquet(PUBLIC/"revlogs"/f"user_id={u}",columns=["card_id"])["card_id"].to_numpy()
        assert idx.min()>=1 and idx.max()<=len(cid)
        ids=cid[idx-1]
        cards+=len(np.unique(ids))
        for key in flags:
            delta=np.abs(pred[0][key]-pred[1][key])
            assert np.isfinite(delta).all()
            flags[key]+=len(np.unique(ids[delta>.10]))
        count+=len(y)
    return dict(**paired(*sums),vs_big=paired([v for u,v in zip(sorted(base["sm223"]),sums[0]) if u in base["sm188"]],[b["benchmark"]["instant"]["size"]*b["benchmark"]["instant"]["LogLoss"] for u,b in sorted(base["sm188"].items())]),reviews=count,arm=sum(sums[0])/count,control=sum(sums[1])/count,max_dump_error=worst,cards=cards,flag_share={k:n/cards for k,n in flags.items()})

def summary(base,alt):
    out={"t24":{},"big":{},"long":{},"grades":{}}
    for tiny,big,head,key in [("sm223","sm188","instant","io"),("sm217","sm187","instant","th"),("sm217","sm187","ahead","curve")]:
        assert set(alt[tiny])==set(base[tiny])
        out["t24"][key]=cmp(alt[tiny],base[tiny],head)
        out["big"][key]=cmp(alt[tiny],base[big],head)
        legacy="sm99-big-inst-release" if tiny=="sm223" else "sm91s2-big-release"
        out["big"]["original_"+key]=cmp(alt[tiny],base[legacy],head)
        out["long"][key]=long_cards(alt[tiny],base[tiny],head)
        if head=="instant":out["grades"][key]=grades(alt[tiny],base[tiny])
    out["stock"]={k:grades(alt[t],base[b]) for k,t,b in [("io","sm223","sm204"),("th","sm217","sm209")]}
    out["pair"]=ensemble(base,alt)
    out["flags"]=[k for k,v in out["long"].items() if not v or v["pct"]>.5 or v["ci"][1]>1]
    out["flags"]+=["card_"+k for k,v in out["pair"]["flag_share"].items() if v>.01]
    out["ok_big"]=out["pair"]["vs_big"]["ci"][1]<=1 and all(v["ci"][1]<=1 for v in out["big"].values())
    out["matched_nonregression"]=all(v["pct"]<=0 for v in [*out["t24"].values(),out["pair"]])
    out["ok_grade"]=all(v["ce4"]["pct"]<=.5 and v["conditional"]["pct"]<=1 for v in [*out["grades"].values(),*out["stock"].values()])
    out["verdict"]="NO GO" if not (out["ok_big"] and out["ok_grade"]) else ("HOLD" if out["flags"] or not out["matched_nonregression"] else "REVIEW")
    return out

if __name__=="__main__":
    if not __debug__:raise SystemExit("Require enabled assertions")
    mode=sys.argv[1]
    smoke=WT/"sm152/artifacts/small-model/sm152/users-smoke.json"
    assert json.loads(smoke.read_text())["users"]==[2388,4676,1866]
    cpu=(G/"check-cpu.jsonl").read_bytes()
    for tag in ("rk2x","thk2b"):
        ref=rows(cpu,tag,F6)
        assert set(ref)=={2388,4676,1866}
        if mode=="report" or (mode=="parity" and tag==sys.argv[2]):
            test=rows((G/"sm225-rows-732.jsonl").read_bytes(),tag,F6)
            for u,r in ref.items():
                for h in ("ahead","instant"):
                    a,b=r["benchmark"][h],test[u]["benchmark"][h]
                    assert a["size"]==b["size"] and abs(a["LogLoss"]-b["LogLoss"])<=1.00000001e-5, (tag,h,a["LogLoss"],b["LogLoss"])
                assert all(test[u][k]==r[k] for k in ("reviews","instant_labels","curve_labels"))
            print("CPU/GPU 3-user strict check passed",tag)
    if mode=="parity":
        assert sys.argv[2] in ("rk2x","thk2b")
        raise SystemExit(0)
    base=preflight()
    if mode=="check":
        for key in ("sm223","sm217"):
            _,tag,fmt,folder=SOURCES[key]
            assert all(dump(folder,u,tag,fmt).stat().st_size>0 for u in base[key])
        print("Verified original scoring path, scorer, both masters, 723 matched controls and 716 Big references")
    elif mode=="report":
        raw=(G/"sm225-rows-732.jsonl").read_bytes()
        alt={k:rows(raw,SOURCES[k][1],F6) for k in ("sm223","sm217")}
        out=summary(base,alt)
        out["gpu_minutes"]=sum(json.loads(l)["minutes"] for l in (G/"gpu-minutes.jsonl").read_text().splitlines())
        assert 0<out["gpu_minutes"]<=60
        (G/"readout-sm225.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        print(out["verdict"])
    else:raise SystemExit("check or report")

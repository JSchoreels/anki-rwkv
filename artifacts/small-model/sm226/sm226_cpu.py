"""CPU parity on identical filtered training batches for the gradient screen."""
from pathlib import Path
import os,json,subprocess,sys,math
from sm226_prepare import MAIN,R5,W,folder,verify
sys.path.insert(0,str(MAIN))
from scripts import r01_claim
S=Path(__file__).parent.resolve()
work=S.parents[2]/"work"/"sm226-check"
work.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,SM179_TIME_DATA="C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v2/93a7e8242690022d75943f67943901f81c556b0e",SM179_INPUTS="session",RWKV_DELETED_CARDS="neighbour",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
for k in ["SM11_INPUTS","EXPERTIUM_END_TO_START","RWKV_NO_JIT","GPU_R01_SHARED_DATA_PATH"]:
    env.pop(k,None)
def run(tree,arm,stock=False):
    verify(arm,1)
    output=work/(tree.name+"-"+arm+".json")
    subprocess.run([sys.executable,"-B",str(S/"sm226_updates.py"),"--tree",str(tree),"--folder",str(folder(arm,1)),"--out",str(output),"--side","1" if arm=="mix" else "0"]+(["--stock-replay"] if stock else []),env=env,check=True)
    steps=json.loads(output.read_text())["steps"]
    assert len(steps)==6 and all(x["weights_finite"] and math.isfinite(x["grad_norm"]) and x["seed"]==2026+x["user"]+x["offset"] for x in steps)
    return steps
def test():
    a=run(W/"sm221-run","stock",True)
    b=run(R5,"stock")
    c=run(R5,"mix")
    keys=("user","offset","reviews","seed","start_sha256","loss_hex","terms","grad_sha256")
    assert all(x[k]==y[k] for x,y in zip(a,b) for k in keys)
    assert all(b[0][k]==c[0][k] for k in keys[:5])
    assert b[0]["grad_sha256"]!=c[0]["grad_sha256"]
    assert all(x[k]==y[k] for x,y in zip(b,c) for k in keys[:4])
    for step in c:
        g=step["gradients"]
        assert g["matching_parameters"] and g["distinct_from_endpoints"]
        assert g["mix_grad_rel_l2"] < 1e-5 and g["k02_grad_sha256"]==step["grad_sha256"]
        x=step["ind"]
        assert x["rows"]>0 and x["pass_rows_y_is_rating_gt_1"]
        assert abs(step["loss"]-(.2*x["ce4"]+.8*x["bce"])) < 2e-5
    result=dict(ok=True,updates=len(a),parity=list(keys),matched_inputs=True,default_equals_stock=True,distinct_gradient=True,seed=2026)
    (S/"check-cpu-sm226.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":
    if r01_claim.holder("cpu-heavy") is not None: raise SystemExit("busy")
    r01_claim.acquire("cpu-heavy","sm226","one-thread gradient and filtered loader parity")
    try: test()
    finally: r01_claim.release("cpu-heavy","sm226")

"""CPU parity on identical filtered training batches for the gradient screen."""
from pathlib import Path
import os,json,subprocess,sys,math
from sm224_prepare import MAIN,R5,W,folder,verify
sys.path.insert(0,str(MAIN))
from scripts import r01_claim
S=Path(__file__).parent.resolve()
work=S.parents[2]/"work"/"sm224-check"
work.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,SM179_TIME_DATA="C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v1/93a7e8242690022d75943f67943901f81c556b0e",SM179_INPUTS="session",RWKV_DELETED_CARDS="neighbour",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
for k in ["SM11_INPUTS","EXPERTIUM_END_TO_START","RWKV_NO_JIT","GPU_R01_SHARED_DATA_PATH"]:
    env.pop(k,None)
def run(tree,arm):
    verify(arm,1)
    output=work/(tree.name+"-"+arm+".json")
    subprocess.run([sys.executable,"-B",str(S/"sm224_updates.py"),"--tree",str(tree),"--folder",str(folder(arm,1)),"--out",str(output),"--side","0"],env=env,check=True)
    steps=json.loads(output.read_text())["steps"]
    assert len(steps)==6 and all(x["weights_finite"] and math.isfinite(x["grad_norm"]) and x["seed"]==2026+x["user"]+x["offset"] for x in steps)
    return steps
def test():
    a=run(W/"sm221-run","mix")
    b=run(R5,"mix")
    c=run(R5,"split")
    keys=("user","offset","reviews","seed","start_sha256","loss_hex","terms","grad_sha256")
    assert all(x[k]==y[k] for x,y in zip(a,b) for k in keys)
    assert all(b[0][k]==c[0][k] for k in keys[:-1])
    assert b[0]["grad_sha256"]!=c[0]["grad_sha256"]
    assert all(x[k]==y[k] for x,y in zip(b,c) for k in keys[:4])
    result=dict(ok=True,updates=len(a),parity=list(keys),matched_inputs=True,identical_first_loss=True,distinct_gradient=True,seed=2026)
    (S/"check-cpu-sm224.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":
    if r01_claim.holder("cpu-heavy") is not None: raise SystemExit("busy")
    r01_claim.acquire("cpu-heavy","sm224","one-thread gradient and filtered loader parity")
    try: test()
    finally: r01_claim.release("cpu-heavy","sm224")

"""Queue-only GPU parity on a pair of freshly read users and an actual one-user checkpoint."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

S = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
R = W/"sm226-run"
TRACK = "E89-F65e-F77a"
BASE = Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v2/75299740cff05894ef42d7ad990666691efdd2da")
TIME = Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v2/93a7e8242690022d75943f67943901f81c556b0e")

def child(tree,folder):
    os.chdir(tree)
    sys.path.insert(0,str(tree))
    from scripts import expertium_decay
    return expertium_decay.run(folder)

def execute(mode, resume=None):
    tree = W/"sm221-run" if mode=="original" else R
    arm = "mix" if mode=="mix" else "stock"
    source = R/f"artifacts/small-model/sm226-{arm}-p1"
    out = Path(tempfile.mkdtemp(prefix="sm226-proof-",dir=tree/"artifacts/small-model"))
    d = json.loads((source/"decay.json").read_text())
    p = json.loads((source/"protocol.json").read_text())
    assert Path(p["dataset_path"]).resolve()==BASE.resolve()
    if mode=="original":
        assert d["options"].pop("instant_recall_kappa") == 1.0
    p["rows"] = p["rows"][:2]
    p["evaluation_rows"] = []
    full = p["full_run"]
    full.update(control_dir=(out/"control").relative_to(tree).as_posix(), snapshot_users=1)
    if resume:
        meta=json.loads((resume/"snapshot.json").read_text())
        assert meta["done_users"]==[p["rows"][0]["user_id"]]
        full["lr_resume"]["reviews_offset"]=p["rows"].pop(0)["train_range"][1]
        full.update(init_master=(resume/"master.pth").as_posix(),init_optimizer=(resume/"optimizer.pth").as_posix(),
                    optimizer_state="snapshot",update_offset=meta["update_offset_end"])
    for name,obj in [("decay",d),("protocol",p)]:
        (out/(name+".json")).write_text(json.dumps(obj))
    env=dict(os.environ,SM179_INPUTS="session",SM179_TIME_DATA=str(TIME),RWKV_DELETED_CARDS="neighbour",GPU_BATCH1_DATA_PATH=str(BASE))
    subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),str(tree),str(out)],env=env,cwd=tree,check=True)
    case=out/"expertium"/TRACK
    r=json.loads((case/"result.json").read_text())
    assert r["status"]=="complete" and r.get("instant_recall_kappa",1.0)==(0.2 if arm=="mix" else 1.0) and r["options"]["training_seed"]==2026
    assert r["review_presentations"]==sum(u["train_range"][1] for u in p["rows"])
    if mode!="original":
        assert r["instant_recall_kappa"]==d["options"]["instant_recall_kappa"]
    return r,case

def main():
    a,_=execute("original")
    b,_=execute("stock")
    c,case=execute("mix")
    h="trained_parameter_sha256"
    assert a[h]==b[h] and b[h]!=c[h]
    resumed,_=execute("mix",case/"snapshots/users-00001")
    assert resumed[h]==c[h] and resumed["update_offset_end"]==c["update_offset_end"]
    result=dict(original=a[h],stock=b[h],mix=c[h],resumed=resumed[h],reviews=b["review_presentations"],ok=True)
    (S/"gpu/check-parity-sm226.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__=="__main__":
    if len(sys.argv)>1:
        sys.exit(child(*map(Path,sys.argv[1:])))
    main()

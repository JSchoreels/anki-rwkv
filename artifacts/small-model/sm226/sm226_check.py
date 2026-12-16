"""Cross-check exposures against the filtered protocol and the paired arm."""
from sm226_prepare import *
import math

S=Path(__file__).resolve().parent
TRAIN=S.parents[2]/"work"/"sm226-train"

def inspect(arm,n):
    protocol,opt=verify(arm,n)
    d=folder(arm,n)
    case=d/"expertium"/TRACK
    r=json.loads((case/"result.json").read_text())
    assert r["status"]=="complete" and not r["smoke_only"]
    assert r["instant_recall_kappa"]==KAPPA[arm] and r["curve_loss_weight"]==0 and r["options"]["training_seed"]==2026
    assert r["options"]["instant_recall_kappa"]==KAPPA[arm] and r["provenance"]["git_commit"]=="5bacb65424d4a5b2c7995c5e2138ad1836fb797c" and not r["provenance"]["git_dirty"]
    steps=sum(math.ceil(row["train_range"][1]/opt["chunk_reviews"]) for row in protocol["rows"])
    assert steps==22006 and r["update_offset_end"]==905198+n*steps
    if (d/"resume.json").exists():
        raise RuntimeError("Review all retained partial attempts and reconcile exposure before continuation")
    assert r["review_presentations"]==579585986 and r["training_instant_labels"]>0
    updates=[json.loads(line) for line in (case/"updates.jsonl").open()]
    assert len(updates)==steps
    assert all(u["seed"]==2026+u["user_id"]+u["offset"] for u in updates)
    assert sum(u["reviews"] for u in updates)==579585986
    assert sum(u["instant_labels"] for u in updates)==r["training_instant_labels"]
    if arm=="mix":
        other=folder("stock",n)/"expertium"/TRACK
        old=json.loads((other/"result.json").read_text())
        assert old["training_instant_labels"]==r["training_instant_labels"]
        keys=("seed","user_id","offset","instant_labels","curve_labels","reviews","lr")
        with (other/"updates.jsonl").open() as stream:
            for a,line in zip(updates,stream,strict=True):
                b=json.loads(line)
                assert all(a[k]==b[k] for k in keys)
    print(arm,n,steps,r["training_instant_labels"])

def extra(arm):
    d=TRAIN/f"sm226-{arm}x"
    r=json.loads((d/"result.json").read_text())
    base=folder(arm,2)/"expertium"/TRACK/"master.pth"
    assert Path(r["base"]).resolve()==base.resolve() and r["base_sha256"]==sha256(base)
    assert r["status"]=="complete" and r["kappa"]==0 and r["args"]["seed"]==2026
    assert r["master_sha256"]==sha256(d/"master.pth")
    p=json.loads((folder(arm,1)/"protocol.json").read_text())
    counts={u["user_id"]:u["available_reviews"] for u in p["rows"]}
    ids=json.loads((W/"sm195-run/artifacts/accuracy/tiers.json").read_text())["tiers"]["gate"]["train_users"]
    random.Random(2026).shuffle(ids)
    exposure=sum(min(counts[u],81920) for u in ids[:500]+ids[:5000])
    assert exposure==222996818 and r["reviews"]==exposure and r["users"]==5500 and r["steps"]==2750

if __name__=="__main__":
    arm,mode=sys.argv[1:]
    if mode=="extra": extra(arm)
    else: inspect(arm,int(mode))

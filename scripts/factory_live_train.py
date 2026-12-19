"""Frozen public Instant training only. Copy into a signed-off local packet.

Preflight performs no training. The dispatcher calls run() under the GPU and
training-source claims. Never continue a partial or pre-existing output.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path.cwd().resolve()
WT = ROOT.parent/"wt"
COOL = WT/"sm226-run"
EXTRA = WT/"sm195-run"
ARCHIVE = Path.home()/".codex/worktrees/sm226/anki-rwkv"
CODE = ARCHIVE/"artifacts/small-model/sm226"
MODELS = COOL/"artifacts/small-model"
CASE = "expertium/E89-F65e-F77a"
VIEWS = ROOT/"artifacts/training-data/dq08-v2"
BASE = VIEWS/"75299740cff05894ef42d7ad990666691efdd2da"
TIMES = VIEWS/"93a7e8242690022d75943f67943901f81c556b0e"
COOL_REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
EXTRA_REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
PY = [sys.executable,"-B","-X","utf8"]
ARMS = {"SM233-EXTRA":.2,"SM234-STOCK":1.,"SM234-MIX":.2,"SM234-MID":.5,"SM235-LIGHT":.1}
REVIEWS = 579585986
TINY = "w64-c1-d2p1u1"
# Indices are in the packed 98-column input, before random ID/calendar
# encodings. Keep the preset's existing disabled state column (22).
SESSION_KEEP = {
    "SM238-NONE": (), "SM238-HISTORY": (28,29),
    "SM238-GAP": (24,), "SM238-BOTH": (24,28,29),
    "SM239-NONE": (), "SM239-HISTORY": (28,29),
}
ARMS.update(dict.fromkeys(SESSION_KEEP, 1.0))
CONTROLS = {
    "w64": ("sm234-stock", 332279,
            "74cbe163b6442695db81589cf0fe89c26d66a33b69c661a1eef27b4aea66488f",
            "5edb4a49a5bfc13d3435648086a9a3cbbd39db51c5f78cd90bd4260f3ff55388",
            "35911656a661236b6e945ffd2cb6ca72c97ee396e3a06f14315fb2407173142c"),
    TINY: ("sm226-stock", 185825,
           "0a77c0955db5490f4e5f6d0032030f458e39719c9c13c74dae9ddaa6823837eb",
           "b7663cb0aa2da12a23e59026dcfc96c2aeb2fb38268380a293afcdf4627440d1",
           "a731ba65c6addc09f3e6fac08f80c6c9cfa6e91763f2919d4cc645a2ee68e25d"),
}
ORDER = ("4076882ff34cda42a5c248fad02b2f31ddd230fb8d8b2a87253db5ba0efc679a",
         "67edeb5f122320abbc317e91fe147097c8a108060366c7ba39884e2427091a45")


def small(key):
    return key.startswith(("SM234-", "SM238-"))


def session_architecture(key):
    keep = SESSION_KEEP[key]
    return dict(base="w64" if small(key) else TINY,
                zero_features=[22] + [i for i in range(24,30) if i not in keep])


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def check_architecture(arch, reported):
    name = arch["base"] + "+zero_features=" + str(tuple(arch["zero_features"]))
    check(reported == dict(name=name,parameters=CONTROLS[arch["base"]][1]), "Unexpected active feature mask")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(path,expected):
    check(sha(path)==expected,"Pin mismatch "+path.name)
    return path


def load(path):
    return json.loads(path.read_bytes())


def freeze(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,allow_nan=False)


def source(tree,revision):
    def git(*args):
        return subprocess.check_output(["git","-C",str(tree),*args],text=True).strip()
    check(git("rev-parse","HEAD")==revision and
          not git("status","--porcelain","--","scripts","rwkv","expertium"),"Source drift")


def original(key):
    if small(key):
        folder = WT/"sm179-run/artifacts/small-model/sm205-io-lo-p1"
        p = load(pinned(folder/"protocol.json","bd47f2e56e1ea96c3fd203e5edca635a22af7055e6fc4139ba8b02ae74b3c8e2"))
        d = load(pinned(folder/"decay.json","398ae4ca2ba2e0b25349da83b71b65570f6e386c9f7a3070d589eb153d9bbe6a"))
        pinned(Path(p["full_run"]["init_master"]),"50cfb643e034a4898c4a2f46b2cec867dfa687bf618a037e7a97384062338070")
        return p,d
    folder = MODELS/"sm226-mix-p1"
    p = load(pinned(folder/"protocol.json","afb01a75290def1f85f4fb49781f8067b9c88af27f45658761b396f6476b0e78"))
    d = load(pinned(folder/"decay.json","e44a1050e44a68c29c3b8abd27f4fdeb8100c46e090a6c89c864d6662796e858"))
    pinned(Path(p["full_run"]["init_master"]),"9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91")
    return p,d


def prepare(key):
    check(__debug__ and key in ARMS and shutil.disk_usage(ROOT).free>40*1024**3,"Invalid arm or disk space")
    source(COOL,COOL_REV)
    path = pinned(ROOT/"scripts/training_exclusion.py","eb61b1970a2071cdb2b82b9edf35e35a89f430dd03627cca9c6277ad6c7114a9")
    spec = importlib.util.spec_from_file_location("exclusion",path)
    exclusion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exclusion)
    for view in (BASE,TIMES):
        exclusion.verify_view(view,view.name+"+dq08-v2")
    protocol,decay = original(key)
    if small(key):
        protocol,decay = exclusion.prepare_two_pass(protocol,dict(decay,sm130=decay["sm113"]))
        decay["sm113"] = decay.pop("sm130")
        decay.pop("sm205",None)
    check(exclusion.check_protocol(protocol,require_public=True) and Path(protocol["dataset_path"])==BASE
          and not protocol["evaluation_rows"] and not protocol["full_run"]["evaluate"],"Training-only inputs")
    rows = protocol["rows"]
    check(len(rows)==len(set(r["user_id"] for r in rows))==8000 and exclusion.exposure(rows)==REVIEWS,
          "Training exposure")
    check(protocol["full_run"]["lr_resume"]==dict(total_reviews=2*REVIEWS,reviews_offset=0,segment=True)
          and protocol["full_run"]["optimizer_state"]=="fresh","Initial schedule")
    opts = decay["options"]
    check(opts["architecture"]==("w64" if small(key) else TINY) and
          opts["curve_loss_weight"]==0 and not opts.get("distillation") and opts["chunk_reviews"]==32768,
          "Mismatched architecture")
    opts.update(training_seed=2026,instant_recall_kappa=ARMS[key])
    if key in SESSION_KEEP:
        control,_,plan_hash,options_hash,master_hash = CONTROLS[opts["architecture"]]
        check(canonical(protocol)==plan_hash and canonical(opts)==options_hash, "Unmatched session control")
        pinned(MODELS/(control+"-p2")/CASE/"master.pth",master_hash)
        check(all(not output(key,n).exists() for n in (1,2)), "Existing session output")
        opts["architecture"] = session_architecture(key)
    decay.pop("sm226",None)
    decay["study"] = key
    if key=="SM233-EXTRA":
        source(EXTRA,EXTRA_REV)
        pinned(CODE/"sm226_extra.py","bcacff1e0a1e8e44221240123ca3e513912613541284f4c29231c37fae964e79")
        pinned(MODELS/"sm226-mix-p2"/CASE/"master.pth","8aa70295fe5457ccf227939807e1a2d6c107fbcc00e256405d5699050eebfdae")
        pinned(ARCHIVE/"work/sm226-train/sm226-mixx/result.json","753b7c228770b1a0be53cc7c7ab655fcc340c50e2d07fa9d4be4b388ceb993ef")
        tiers = load(pinned(EXTRA/"artifacts/accuracy/tiers.json","98feb84a318aba0f6e72fbc057dc88daa7c9b284a938db54e3d5b2735d36579e"))
        ids = tiers["tiers"]["gate"]["train_users"]
        random.Random(2026).shuffle(ids)
        counts = {r["user_id"]:r["available_reviews"] for r in rows}
        check(sum(min(counts[u],81920) for u in ids[:500]+ids[:5000])==222996818,"Extra exposure")
    return protocol,decay,exclusion


def environment(tree):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("SM","GPU_","EXPERTIUM_","RWKV_","PYTHON"))}
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(tree),GPU_BATCH1_DATA_PATH=str(BASE),
               SM179_TIME_DATA=str(TIMES),SM179_INPUTS="session")
    if tree==COOL:
        env["RWKV_DELETED_CARDS"]="neighbour"
    else:
        env.update(SM216_RUN_TREE=str(EXTRA),PYTORCH_JIT="0")
    return env


def extra(folder):
    base = MODELS/"sm226-mix-p2"/CASE/"master.pth"
    out = folder/"extra"
    check(not out.exists(),"Existing checkpoint")
    subprocess.run([*PY,str(CODE/"sm226_extra.py"),"--kappa","0.2","--arm","ctl","--arch",TINY,
                    "--loss","instant","--source","user_id:0","--base",str(base),"--out",str(out),
                    "--max-reviews","81920","--seed","2026","--workers","6","--memory-fraction","0.8",
                    "--log-every","100"],env=environment(EXTRA),cwd=EXTRA,check=True)
    r = load(out/"result.json")
    check(r["status"]=="complete" and r["kappa"]==.2 and r["users_trained"]==5500 and
          r["steps"]==2750 and r["reviews"]==222996818 and r["instant_labels"]==186745172 and
          r["args"]["seed"]==2026 and r["base_sha256"]==sha(base) and
          r["master_sha256"]==sha(out/"master.pth") and r["sm179_inputs"]=="session" and
          math.isfinite(r["instant_ce4_mean"]) and math.isfinite(r["instant_bce_mean"]),"Extra receipt")
    return dict(master=r["master_sha256"],source=EXTRA_REV,reviews=r["reviews"],labels=r["instant_labels"])


def verify_pass(case,opts,offset,n):
    r = load(case/"result.json")
    check(r["status"]=="complete" and r["progress_users"]==8000 and r["options"]==opts
          and r["updates"]==22006 and r["update_offset_end"]==offset+22006
          and r["instant_recall_kappa"]==opts["instant_recall_kappa"] and r["curve_loss_weight"]==0
          and r["review_presentations"]==REVIEWS and r["training_instant_labels"]==503568522
          and r["provenance"]["git_commit"]==COOL_REV and not r["provenance"]["git_dirty"],"Pass receipt")
    reference = MODELS/f"sm226-mix-p{n}"/CASE/"updates.jsonl"
    keys = ("user_id","offset","reviews","curve_labels","instant_labels","seed","lr")
    order = hashlib.sha256()
    count = 0
    with reference.open() as old, (case/"updates.jsonl").open() as new:
        for a,b in zip(old,new,strict=True):
            u,v = json.loads(a),json.loads(b)
            check(all(u[k]==v[k] for k in keys) and math.isfinite(v["loss"]) and
                  math.isfinite(v["gradient_norm"]),"Unexpected update")
            order.update(json.dumps([v[k] for k in keys]).encode())
            count += 1
    check(count==22006,"Truncated updates")
    if isinstance(opts["architecture"],dict):
        check_architecture(opts["architecture"],r["expertium_catch_up"]["architecture"])
        check(order.hexdigest()==ORDER[n-1], "Different session order")
    return dict(master=sha(case/"master.pth"),optimizer=sha(case/"optimizer.pth"),order=order.hexdigest(),
                updates=count,offset=r["update_offset_end"],seconds=r["training_seconds"])


def output(key,n):
    return MODELS/f"{key.lower()}-p{n}"


def run(folder,ticket):
    key = folder.name
    p,d,exclusion = prepare(key)
    freeze(folder/"inputs.json",dict(key=key,ticket=ticket,source=COOL_REV,
           protocol=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest(),options=d["options"]))
    if key=="SM233-EXTRA":
        return extra(folder)
    full = p["full_run"]
    completed = []
    for n in (1,2):
        source(COOL,COOL_REV)
        out = output(key,n)
        if n==2:
            random.Random(2).shuffle(p["rows"])
            previous = output(key,1)/CASE
            check(sha(previous/"master.pth")==completed[0]["master"] and
                  sha(previous/"optimizer.pth")==completed[0]["optimizer"],"Continuation changed")
            full.update(init_master=str(previous/"master.pth"),init_optimizer=str(previous/"optimizer.pth"),
                        optimizer_state="continued from pass 1 (Muon state of p1's end)",
                        update_offset=completed[0]["offset"],
                        lr_resume=dict(total_reviews=2*REVIEWS,reviews_offset=REVIEWS))
            d.update(source_case=str(previous),source_update_offset_end=full["update_offset"],
                     start_master_sha256=completed[0]["master"])
        full["control_dir"] = (out/"control").relative_to(COOL).as_posix()
        check(exclusion.check_protocol(p,require_public=True),"Pass input check")
        exclusion.verify_view(TIMES,TIMES.name+"+dq08-v2")
        out.mkdir()
        freeze(out/"protocol.json",p)
        freeze(out/"decay.json",d)
        subprocess.run([*PY,str(COOL/"scripts/expertium_decay.py"),"run","--out",str(out)],
                       env=environment(COOL),cwd=COOL,check=True)
        result = verify_pass(out/CASE,d["options"],full["update_offset"],n)
        completed.append(result)
        freeze(folder/f"pass-{n}.json",result)
    return dict(source=COOL_REV,passes=completed)

"""Freeze independent filtered Tiny protocols for stock and mixed losses (SM226)."""
import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

TRACK = "E89-F65e-F77a"
W = Path("C:/Users/jonat/workspace/wt")
R1 = W / "sm179-run"            # SM183 / SM204 arm I's run tree (cd220759): the source folders (read only)
R5 = W / "sm226-run"            # SM226's run tree (cd220759 + opt-in "instant_recall_kappa")
R5_COMMIT = "5bacb654"
START_SHA = "9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91"   # SM183's padded Instant-Only start
P2_SHUFFLE_SEED = 2
KAPPA = {"stock": 1.0, "mix": 0.2}
MAIN = Path("C:/Users/jonat/workspace/anki-rwkv")
import sys
import subprocess
sys.path.insert(0, str(MAIN))
from scripts.training_exclusion import prepare_two_pass, check_protocol

FREE = ("init_master", "init_optimizer", "optimizer_state", "control_dir")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def reviews(rows):
    return sum(r["train_range"][1] - r["train_range"][0] for r in rows)


def sm(root):
    return Path(root).resolve() / "artifacts" / "small-model"


def name(arm, p):
    return f"sm226-{arm}-p{p}"


def folder(arm, p):
    return sm(R5) / name(arm, p)


def source(p):
    return sm(R1) / f"sm204-io-lo-p{p}"


def p1(args):
    s = source(1)
    decay = json.loads((s / "decay.json").read_text())
    protocol = json.loads((s / "protocol.json").read_text())
    if (s / "protocol.prepared.json").exists() or (s / "attempts").exists():
        raise SystemExit(f"{s} was resumed; its protocol.json is not the prepared one")
    start = Path(protocol["full_run"]["init_master"])
    if sha256(start) != START_SHA:
        raise SystemExit(f"{start} is not SM183's padded Instant-Only start")
    protocol, decay = prepare_two_pass(protocol, decay)
    assert reviews(protocol["rows"]) == 579585986 and decay["training_reviews"] == 579586000
    out = folder(args.arm, 1)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    full_run = dict(protocol["full_run"], control_dir=(out / "control").relative_to(R5.resolve()).as_posix())
    options = json.loads(json.dumps(decay["options"]))
    if "distillation" in options or "instant_recall_kappa" in options:
        raise SystemExit(f"{s}: unexpected distillation / kappa block")
    k = KAPPA[args.arm]
    if k is not None:
        assert options["training_seed"] == 2025
        options["training_seed"] = 2026
        options["instant_recall_kappa"] = k

    (out / "start").mkdir()
    shutil.copyfile(start, out / "start" / "master.pth")
    if sha256(out / "start" / "master.pth") != START_SHA:
        raise SystemExit("start copy differs")
    full_run["init_master"] = (out / "start" / "master.pth").as_posix()
    info = {"arm": args.arm, "pass": 1, "kappa": k, "inputs": "session", "source": str(s), "tree": str(R5),
            "tree_commit": R5_COMMIT, "start_master_sha256": START_SHA}
    protocol = dict(protocol, full_run=full_run)
    decay = dict(decay, options=options, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sm226=info)
    decay["sm204_source"] = decay.pop("sm204", None)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm226-prepare] {out}: {len(protocol['rows']):,} users, {reviews(protocol['rows']):,} reviews, kappa {k}, "
          f"seed {options['training_seed']}, start {full_run['init_master']}, lr_resume {json.dumps(full_run.get('lr_resume'))}")
    return 0


def p2(args):
    """sm204_prepare.py p2 with the names changed."""
    a = folder(args.arm, 1)
    out = folder(args.arm, 2)
    if out.exists():
        raise SystemExit(f"{out} exists")
    case = a / "expertium" / TRACK
    result = json.loads((case / "result.json").read_text())
    if result.get("status") != "complete" or result.get("smoke_only"):
        raise SystemExit(f"{case} is not complete")
    for f in ("master.pth", "optimizer.pth"):
        if not (case / f).exists():
            raise SystemExit(f"{case / f} missing")
    q = a / "protocol.prepared.json"   # a resumed p1 rewrote protocol.json to the users it had left
    protocol = json.loads((q if q.exists() else a / "protocol.json").read_text())
    decay = json.loads((a / "decay.json").read_text())
    r = reviews(protocol["rows"])
    seg = protocol["full_run"].get("lr_resume")
    if seg != {"total_reviews": 2 * r, "reviews_offset": 0, "segment": True}:
        raise SystemExit(f"{a}: p1 lr_resume {seg} is not the first half of a 2R decay")
    if int(result.get("review_presentations", -1)) != r and not (a / "resume.json").exists():
        raise SystemExit(f"{a}: trained {result.get('review_presentations')} reviews, expected {r:,}")
    rows = list(protocol["rows"])
    random.Random(P2_SHUFFLE_SEED).shuffle(rows)
    full_run = dict(protocol["full_run"])
    full_run.pop("resumed", None)
    full_run.update(init_master=(case / "master.pth").as_posix(), init_optimizer=(case / "optimizer.pth").as_posix(),
                    optimizer_state="continued from pass 1 (Muon state of p1's end)",
                    update_offset=int(result["update_offset_end"]),
                    lr_resume={"total_reviews": 2 * r, "reviews_offset": r},
                    control_dir=(out / "control").relative_to(R5.resolve()).as_posix())
    protocol = dict(protocol, rows=rows, full_run=full_run)
    info = dict(decay["sm226"], **{"pass": 2, "p1": str(a), "source": str(source(2)),
                                   "start_master_sha256": sha256(case / "master.pth"),
                                   "start_optimizer_sha256": sha256(case / "optimizer.pth"),
                                   "p1_resumed": (a / "resume.json").exists(),
                                   "pass1_trained_parameter_sha256": result.get("trained_parameter_sha256"),
                                   "pass1_instant_recall_kappa": result.get("instant_recall_kappa")})
    decay = dict(decay, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source_case=str(case),
                 source_update_offset_end=int(result["update_offset_end"]), start=str(a),
                 start_master_sha256=info["start_master_sha256"], sm226=info)
    out.mkdir(parents=True)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm226-prepare] p2 {out}: {len(rows):,} users, {r:,} reviews, from {a.name} master "
          f"{info['start_master_sha256'][:12]}, update offset {full_run['update_offset']}, lr_resume {json.dumps(full_run['lr_resume'])}")
    return 0



def verify(arm, n):
    d = folder(arm,n)
    path = d/"protocol.json"
    frozen = d/"protocol.prepared.json"
    q = json.loads((frozen if frozen.exists() else path).read_text())
    decay = json.loads((d/"decay.json").read_text())
    opt = decay["options"]
    assert check_protocol(q,require_public=True)
    from scripts.training_exclusion import verify_view, EXPORTS, RULE
    assert RULE=="dq08-v2" and len(EXPORTS)==2
    for rev in EXPORTS:
        verify_view(MAIN/"artifacts/training-data/dq08-v2"/rev,rev+"+"+RULE)
    assert decay["training_reviews"]==579586000 and opt["chunk_reviews"]==32768
    assert sum((r["train_range"][1]+32767)//32768 for r in q["rows"])==22006
    assert q["full_run"]["update_offset"]==905198+(n-1)*22006
    assert all(r["train_range"][0]==0 for r in q["rows"])
    assert decay["sm226"]["arm"]==arm and decay["sm226"]["pass"]==n
    assert opt["training_seed"] == 2026 and opt["instant_recall_kappa"] == KAPPA[arm]
    assert "split_recall_gradient" not in opt
    assert opt["curve_loss_weight"] == 0 and not opt.get("distillation") and not opt.get("preprocessing_cache")
    assert decay["training_reviews_after_trims"] == 579585986 and len(q["rows"])==8000
    assert q["dataset_revision"] == "75299740cff05894ef42d7ad990666691efdd2da+dq08-v2"
    assert Path(q["dataset_path"]).resolve()==(MAIN/"artifacts/training-data/dq08-v2"/q["dataset_revision"].split("+")[0]).resolve()
    assert reviews(q["rows"])==579585986
    full = q["full_run"]
    assert full["lr_resume"]["total_reviews"]==1159171972 and full["lr_resume"]["reviews_offset"]==(n-1)*579585986
    assert sha256(full["init_master"])==decay["sm226"]["start_master_sha256"]
    if n==2:
        assert sha256(full["init_optimizer"])==decay["sm226"]["start_optimizer_sha256"]
    ref = json.loads((source(1)/"protocol.json").read_text())
    orig = json.loads((source(1)/"decay.json").read_text())
    expected,_ = prepare_two_pass(ref,orig)
    if n==2:
        random.Random(P2_SHUFFLE_SEED).shuffle(expected["rows"])
    assert q["rows"]==expected["rows"]
    check=subprocess.check_output([sys.executable,"-B",str(MAIN/"scripts/training_exclusion.py"),"--protocol",str(path.resolve())],cwd=MAIN,text=True)
    assert "filtered partition verified" in check
    return q, opt

if __name__=="__main__":
    cmd,arm=sys.argv[1:3]
    assert arm in KAPPA
    if cmd in ("p1","p2"):
        (p1 if cmd=="p1" else p2)(argparse.Namespace(arm=arm))
    else:
        assert cmd in ("check1","check2")
    n=int(cmd[-1])
    q,opt=verify(arm,n)
    other="stock" if arm=="mix" else "mix"
    if (folder(other,n)/"decay.json").is_file():
        qq,oo=verify(other,n)
        assert q["rows"]==qq["rows"]
        assert dict(opt,instant_recall_kappa=1.0)==dict(oo,instant_recall_kappa=1.0)
    print("verified filtered inputs",arm,n,reviews(q["rows"]),q["dataset_revision"])

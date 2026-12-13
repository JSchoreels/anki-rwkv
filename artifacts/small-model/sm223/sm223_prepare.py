#!/usr/bin/env python
"""Mixed-weight Tiny Instant-Only cool-down (SM223): prepare the cool-down folders (design.md "Arms").

Every folder is a copy of SM204 arm I's prepared folder of the same pass (the labels-only Instant-Only cool-down that
made the next-family Tiny Instant-Only sm204tio; in SM183's run tree wt/sm179-run, read only), placed in SM223's run
tree wt/sm221-run (cd220759 + the opt-in switch "instant_recall_kappa", 5bacb654). Only what the arm needs changes:
  rk2        options["instant_recall_kappa"] = 0.2 (full recall loss plus 20% of conditional grade loss); a byte copy
             of SM204's (= SM183's) padded Instant-Only start in the arm's own folder. Same users and order, confirmation seed 2026,
             schedule, Muon, 32,768-review windows, strided-lane carry, show-time inputs, curve_loss_weight 0.0.
  ctlcheck   G1: SM204's pass 1 unchanged (no "instant_recall_kappa" key: the switch's default path) except
             control_dir and the start copy; trained to its first 400-user snapshot in wt/sm221-run and compared bit
             for bit with SM204's own pass-1 snapshot users-00400.
Pass 2 (rk2): SM204's p2 code: the arm's pass-1 end (master.pth + optimizer.pth, Muon state continued, update offset
continued), random.Random(2).shuffle of pass 1's rows, lr_resume = the second half of the 2R decay.

  python sm223_prepare.py p1 --arm rk2|ctlcheck
  python sm223_prepare.py p2 --arm rk2          (after pass 1 is complete)
  python sm223_prepare.py pair                  every prepared folder against SM204's folder of the same pass
"""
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
R5 = W / "sm221-run"            # SM223's run tree (cd220759 + opt-in "instant_recall_kappa")
R5_COMMIT = "5bacb654"
START_SHA = "9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91"   # SM183's padded Instant-Only start
P2_SHUFFLE_SEED = 2
KAPPA = {"rk2": 0.2, "ctlcheck": None}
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
    return "sm223-ctlcheck" if arm == "ctlcheck" else f"sm223-{arm}-p{p}"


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
    decay = dict(decay, options=options, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sm223=info)
    decay["sm204_source"] = decay.pop("sm204", None)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm223-prepare] {out}: {len(protocol['rows']):,} users, {reviews(protocol['rows']):,} reviews, kappa {k}, "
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
    info = dict(decay["sm223"], **{"pass": 2, "p1": str(a), "source": str(source(2)),
                                   "start_master_sha256": sha256(case / "master.pth"),
                                   "start_optimizer_sha256": sha256(case / "optimizer.pth"),
                                   "p1_resumed": (a / "resume.json").exists(),
                                   "pass1_trained_parameter_sha256": result.get("trained_parameter_sha256"),
                                   "pass1_instant_recall_kappa": result.get("instant_recall_kappa")})
    decay = dict(decay, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source_case=str(case),
                 source_update_offset_end=int(result["update_offset_end"]), start=str(a),
                 start_master_sha256=info["start_master_sha256"], sm223=info)
    out.mkdir(parents=True)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm223-prepare] p2 {out}: {len(rows):,} users, {r:,} reviews, from {a.name} master "
          f"{info['start_master_sha256'][:12]}, update offset {full_run['update_offset']}, lr_resume {json.dumps(full_run['lr_resume'])}")
    return 0


def check_folder(f, problems, warnings):
    """One prepared folder against SM204's folder of the same pass: only the arm's own change may differ."""
    d = json.loads((f / "decay.json").read_text())
    pr = json.loads((f / "protocol.json").read_text())
    if (f / "protocol.prepared.json").exists():
        pr = json.loads((f / "protocol.prepared.json").read_text())
    info = d["sm223"]
    arm, p = info["arm"], int(info["pass"])
    tag = f.name
    if f.parent != sm(R5):
        problems.append(f"{tag}: not in the run tree {R5}")
    s = source(p)
    sd = json.loads((s / "decay.json").read_text())
    sp = json.loads((s / "protocol.json").read_text())
    if (s / "protocol.prepared.json").exists():
        sp = json.loads((s / "protocol.prepared.json").read_text())
    o, so = json.loads(json.dumps(d["options"])), json.loads(json.dumps(sd["options"]))
    k = KAPPA[arm]
    if k is None:
        if "instant_recall_kappa" in o:
            problems.append(f"{tag}: the control check must not set instant_recall_kappa")
    else:
        if o.get("instant_recall_kappa") != k:
            problems.append(f"{tag}: instant_recall_kappa is {o.get('instant_recall_kappa')}, not {k}")
        if so.get("training_seed") != 2025:
            problems.append(f"{tag}: expected original cool-down seed 2025")
        so["training_seed"] = 2026
        so["instant_recall_kappa"] = k
    if o != so:
        problems.append(f"{tag}: options differ from {s.name} beyond the arm's change: "
                        f"{sorted(x for x in set(o) | set(so) if o.get(x) != so.get(x))}")
    if "distillation" in o:
        problems.append(f"{tag}: a distillation block is present")
    if pr["rows"] != sp["rows"]:
        problems.append(f"{tag}: rows (users, ranges or order) differ from {s.name}")
    free = FREE + (("update_offset",) if p == 2 else ())
    if {x: v for x, v in pr["full_run"].items() if x not in free} != {x: v for x, v in sp["full_run"].items() if x not in free}:
        problems.append(f"{tag}: full_run (schedule, lr_resume, epoch, snapshots) differs from {s.name}")
    if {x: v for x, v in pr.items() if x not in ("full_run", "rows")} != {x: v for x, v in sp.items() if x not in ("full_run", "rows")}:
        problems.append(f"{tag}: protocol fields differ from {s.name}")
    for x in ("training_users", "training_reviews", "training_reviews_after_trims", "lr", "shuffle_seed", "track",
              "model", "architecture"):
        if d.get(x) != sd.get(x):
            problems.append(f"{tag}: decay {x} differs")
    if p == 1:
        if pr["full_run"].get("optimizer_state") != "fresh" or "init_optimizer" in pr["full_run"]:
            problems.append(f"{tag}: pass 1 must start with a fresh optimizer")
        if sha256(pr["full_run"]["init_master"]) != START_SHA:
            problems.append(f"{tag}: the start is not SM183's padded Instant-Only start")
        if not Path(pr["full_run"]["init_master"]).resolve().is_relative_to(f.resolve()):
            problems.append(f"{tag}: the start copy is not in the arm's own folder")
    else:
        so_ = sp["full_run"]["update_offset"]
        if pr["full_run"]["update_offset"] != so_:
            msg = f"{tag}: update offset {pr['full_run']['update_offset']} vs SM204's {so_}"
            (warnings if info.get("p1_resumed") else problems).append(msg)
        if info.get("pass1_instant_recall_kappa") != k:
            problems.append(f"{tag}: pass 1's result.json records instant_recall_kappa "
                            f"{info.get('pass1_instant_recall_kappa')}, not {k}")
    return {"arm": arm, "pass": p, "kappa": o.get("instant_recall_kappa"), "seed": o["training_seed"],
            "users": len(pr["rows"]), "reviews": reviews(pr["rows"]), "start": pr["full_run"]["init_master"]}


def pair(args):
    problems, warnings, info = [], [], {}
    for f in sorted(sm(R5).glob("sm223-*")):
        if (f / "decay.json").exists():
            info[f.name] = check_folder(f, problems, warnings)
    print(json.dumps({"folders": info, "ok": bool(info) and not problems, "problems": problems, "warnings": warnings}))
    return 0 if info and not problems else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("p1")
    s.add_argument("--arm", required=True, choices=sorted(KAPPA))
    s = sub.add_parser("p2")
    s.add_argument("--arm", required=True, choices=("rk2",))
    sub.add_parser("pair")
    args = p.parse_args()
    return {"p1": p1, "p2": p2, "pair": pair}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

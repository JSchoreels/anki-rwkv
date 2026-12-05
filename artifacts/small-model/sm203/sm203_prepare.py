#!/usr/bin/env python
"""Labels-only cool-down (SM203): prepare the training folders in the run tree (design.md "Arms").

Every folder is a copy of the cool-down of six-layer Tiny two-head with session inputs (SM183), the two passes
`sm183-th-ses-p1` / `-p2` in the run tree, with only what an arm needs changed:
  p1 --arm lo        SM183's pass-1 protocol.json and decay.json, identical except
                       - options["distillation"] removed (no teacher: hard labels only, the arm under test);
                       - init_master = a byte copy of SM183's padded start (`sm183-th-ses-p1/start/master.pth`, sha256
                         checked) in the arm's own folder, control_dir = the arm's own folder;
  p1 --arm ctlcheck  SM183's pass-1 folder unchanged (teacher ON) except control_dir, for the GPU control reproduction
                     check G1 (trained to its first 400-user snapshot only, compared with SM183's own snapshot);
  p1 --arm lo-s2     the second seed (only if the near-bar rule queues it): as lo, plus options["training_seed"] 2026 and
                     the pass-1 rows reshuffled with random.Random(2026);
  p2 --arm lo|lo-s2  sm183_prepare.py p2's code: the arm's p1 end (master.pth + optimizer.pth, Muon state continued,
                     update offset continued), random.Random(2).shuffle of p1's rows, lr_resume = second half of the 2R
                     decay.
  pair               every prepared folder against SM183's folder of the same pass: only the allowed fields differ.

  python sm203_prepare.py p1 --arm lo --root <run tree>
  python sm203_prepare.py p2 --arm lo --root <run tree>          (after p1 is complete)
  python sm203_prepare.py pair --root <run tree>
"""
import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

TRACK = "E89-F65e-F77a"
SRC_NAME = "sm183-th-ses-p{}"
START_SHA = "6603782725283ab0f39a3d42dd21a6c3b66984136e5e43ace6e92289def3d7b8"   # SM183's padded start
P2_SHUFFLE_SEED = 2
SEED2 = 2026
ARMS = ("lo", "ctlcheck", "lo-s2")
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
    return "sm203-th-ctlcheck" if arm == "ctlcheck" else f"sm203-th-{arm}-p{p}"


def p1(args):
    root = Path(args.root).resolve()
    s = sm(root) / SRC_NAME.format(1)
    decay = json.loads((s / "decay.json").read_text())
    protocol = json.loads((s / "protocol.json").read_text())
    if (s / "protocol.prepared.json").exists() or (s / "attempts").exists():
        raise SystemExit(f"{s} was resumed; its protocol.json is not the prepared one")
    start = Path(protocol["full_run"]["init_master"])
    if sha256(start) != START_SHA:
        raise SystemExit(f"{start} is not SM183's padded start")
    out = sm(root) / name(args.arm, 1)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    full_run = dict(protocol["full_run"], control_dir=(out / "control").relative_to(root).as_posix())
    options = dict(decay["options"])
    info = {"arm": args.arm, "pass": 1, "inputs": "session", "source": str(s), "teacher": "distillation" in options}
    if args.arm in ("lo", "lo-s2"):
        info["removed_distillation"] = options.pop("distillation")
        info["teacher"] = False
        (out / "start").mkdir()
        shutil.copyfile(start, out / "start" / "master.pth")
        if sha256(out / "start" / "master.pth") != START_SHA:
            raise SystemExit("start copy differs")
        full_run["init_master"] = (out / "start" / "master.pth").as_posix()
        info["start_master_sha256"] = START_SHA
    rows = list(protocol["rows"])
    if args.arm == "lo-s2":
        random.Random(SEED2).shuffle(rows)
        options["training_seed"] = SEED2
        info.update(seed=SEED2, rows_shuffle_seed=SEED2)
    protocol = dict(protocol, rows=rows, full_run=full_run)
    decay = dict(decay, options=options, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sm203=info)
    decay.pop("sm183", None)
    decay["sm183_source"] = json.loads((s / "decay.json").read_text()).get("sm183")
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm203-prepare] {out.name}: {len(rows):,} users, {reviews(rows):,} reviews, teacher {info['teacher']}, "
          f"seed {options['training_seed']}, start {Path(full_run['init_master']).parent.name}, "
          f"lr_resume {json.dumps(full_run.get('lr_resume'))}")
    return 0


def p2(args):
    """sm183_prepare.py p2 with the names changed."""
    root = Path(args.root).resolve()
    a = sm(root) / name(args.arm, 1)
    out = sm(root) / name(args.arm, 2)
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
                    control_dir=(out / "control").relative_to(root).as_posix())
    protocol = dict(protocol, rows=rows, full_run=full_run)
    info = dict(decay["sm203"], **{"pass": 2, "p1": str(a), "start_master_sha256": sha256(case / "master.pth"),
                                   "start_optimizer_sha256": sha256(case / "optimizer.pth"),
                                   "p1_resumed": (a / "resume.json").exists(),
                                   "pass1_trained_parameter_sha256": result.get("trained_parameter_sha256")})
    decay = dict(decay, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source_case=str(case),
                 source_update_offset_end=int(result["update_offset_end"]), start=str(a),
                 start_master_sha256=info["start_master_sha256"], sm203=info)
    out.mkdir(parents=True)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm203-prepare] p2 {out.name}: {len(rows):,} users, {r:,} reviews, from {case.parent.parent.name} master "
          f"{info['start_master_sha256'][:12]}, update offset {full_run['update_offset']}, lr_resume {json.dumps(full_run['lr_resume'])}")
    return 0


def check_folder(f, p, problems, warnings):
    """One prepared folder against SM183's folder of the same pass: only the arm's own changes may differ."""
    root_sm = f.parent
    d = json.loads((f / "decay.json").read_text())
    pr = json.loads((f / "protocol.json").read_text())
    if (f / "protocol.prepared.json").exists():
        pr = json.loads((f / "protocol.prepared.json").read_text())
    arm = d["sm203"]["arm"]
    s = root_sm / SRC_NAME.format(p)
    sd = json.loads((s / "decay.json").read_text())
    sp = json.loads((s / "protocol.json").read_text())
    tag = f.name
    o, so = dict(d["options"]), dict(sd["options"])
    if arm in ("lo", "lo-s2"):
        if "distillation" in o:
            problems.append(f"{tag}: the labels-only arm still has a distillation block")
        so.pop("distillation", None)
        if arm == "lo-s2":
            if o.get("training_seed") != SEED2:
                problems.append(f"{tag}: training_seed is not {SEED2}")
            so["training_seed"] = SEED2
    elif "distillation" not in o:
        problems.append(f"{tag}: the control check lost its teacher")
    if o != so:
        problems.append(f"{tag}: options differ from {s.name} beyond the arm's change: "
                        f"{sorted(k for k in set(o) | set(so) if o.get(k) != so.get(k))}")
    rows, srows = pr["rows"], sp["rows"]
    if arm == "lo-s2":
        if sorted(map(json.dumps, rows)) != sorted(map(json.dumps, srows)) or rows == srows:
            problems.append(f"{tag}: the second seed must hold SM183's rows in another order")
    elif rows != srows:
        problems.append(f"{tag}: rows (users, ranges or order) differ from {s.name}")
    free = FREE + (("update_offset",) if p == 2 else ())
    if {k: v for k, v in pr["full_run"].items() if k not in free} != {k: v for k, v in sp["full_run"].items() if k not in free}:
        problems.append(f"{tag}: full_run (schedule, lr_resume, epoch, snapshots) differs from {s.name}")
    if {k: v for k, v in pr.items() if k not in ("full_run", "rows")} != {k: v for k, v in sp.items() if k not in ("full_run", "rows")}:
        problems.append(f"{tag}: protocol fields differ from {s.name}")
    for k in ("training_users", "training_reviews", "training_reviews_after_trims", "lr", "shuffle_seed", "track", "model",
              "architecture"):
        if d.get(k) != sd.get(k):
            problems.append(f"{tag}: decay {k} differs")
    if p == 1:
        if pr["full_run"].get("optimizer_state") != "fresh" or "init_optimizer" in pr["full_run"]:
            problems.append(f"{tag}: pass 1 must start with a fresh optimizer")
        if sha256(pr["full_run"]["init_master"]) != START_SHA:
            problems.append(f"{tag}: the start is not SM183's padded start")
    else:
        so_ = sp["full_run"]["update_offset"]
        if pr["full_run"]["update_offset"] != so_:
            msg = f"{tag}: update offset {pr['full_run']['update_offset']} vs SM183's {so_}"
            (warnings if d["sm203"].get("p1_resumed") or arm == "lo-s2" else problems).append(msg)
    return {"arm": arm, "pass": p, "teacher": "distillation" in d["options"], "seed": d["options"]["training_seed"],
            "users": len(rows), "reviews": reviews(rows), "start": pr["full_run"]["init_master"]}


def pair(args):
    problems, warnings, info = [], [], {}
    for f in sorted(sm(args.root).glob("sm203-*")):
        if not (f / "decay.json").exists():
            continue
        d = json.loads((f / "decay.json").read_text())
        info[f.name] = check_folder(f, int(d["sm203"]["pass"]), problems, warnings)
    print(json.dumps({"folders": info, "ok": bool(info) and not problems, "problems": problems, "warnings": warnings}))
    return 0 if info and not problems else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("p1", "p2"):
        s = sub.add_parser(c)
        s.add_argument("--arm", required=True, choices=ARMS if c == "p1" else ("lo", "lo-s2"))
        s.add_argument("--root", required=True)
    s = sub.add_parser("pair")
    s.add_argument("--root", required=True)
    args = p.parse_args()
    return {"p1": p1, "p2": p2, "pair": pair}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

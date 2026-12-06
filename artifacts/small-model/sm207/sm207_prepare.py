#!/usr/bin/env python
"""A teacher with session inputs (SM207): prepare the cool-down folders (design.md "Arms").

Every folder is a copy of one of SM183's cool-down folders (in SM183's run tree wt/sm179-run, read only), with only the
teacher changed: options["distillation"]["teacher"] and ["replay"] point to a Big model with session inputs and its
replay targets (built by scripts/sm11_replay_export.py exactly as the old targets, plus SM179_INPUTS=session). Alpha,
decay_alpha, kd_source and everything else stay SM183's. Arms (folder = sm207-<arm>-p<pass>):
  th-t187      Six-layer Tiny two-head with session inputs: SM183's `sm183-th-ses-p1` with the teacher Big with session
               inputs (SM187) instead of the show-time big model (SM91s2).
  io-t188      Arm I2. Six-layer Tiny Instant-Only with session inputs: SM183's `sm183-io-ses-p1` with the teacher Big
               Instant-Only with session inputs (SM188) instead of the Big Instant-Only model (SM99).
  <arm>-s2     the second seed (near the bar only): training_seed 2026, pass-1 rows reshuffled with random.Random(2026).
  th-ctl, io-ctl  CPU proofs only (--root staging): SM183's pass 1 unchanged except control_dir; never trained.
A byte copy of SM183's padded start (sha256 checked) goes into the arm's own folder. Run tree wt/sm179-run (cd220759,
unchanged: no code change is needed, the replay trainer reads the teacher only for its sha256).
Pass 2: sm183_prepare.py p2's code: the arm's pass-1 end (master.pth + optimizer.pth, Muon state continued, update
offset continued), random.Random(2).shuffle of pass 1's rows, lr_resume = the second half of the 2R decay.

  python sm207_prepare.py p1 --arm th-t187            (the folder goes into wt/sm179-run/artifacts/small-model)
  python sm207_prepare.py p2 --arm th-t187            (after pass 1 is complete)
  python sm207_prepare.py pair                        every prepared folder against SM183's folder of the same pass
  CPU proofs: p1 --arm X --root <staging dir> [--replay <scratch targets>]; pair --root <staging dir>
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
R1 = W / "sm179-run"            # SM183's run tree (cd220759): the sources and the run tree of both arms
COMMITS = {R1: "cd220759"}
START_SHA = {"io": "9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91",    # SM183's padded starts
             "th": "6603782725283ab0f39a3d42dd21a6c3b66984136e5e43ace6e92289def3d7b8"}
CACHE = Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/cache/kd-replay")
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
TEACHERS = {   # change: (teacher checkpoint, sha256, replay folder, the teacher SM183 used, its replay folder)
    "t187": (RS + "sm187-big-ses/expertium/big-showtime/master.pth",
             "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e",
             str(CACHE / "sm187-big-ses-showtime-final8k-neighbour-e2s").replace("\\", "/"),
             "C:/Users/jonat/workspace/wt/sm91s2/artifacts/small-model/sm91s2-big-showtime/expertium/big-showtime/master.pth",
             "C:/Users/jonat/workspace/anki-rwkv/artifacts/cache/kd-replay/sm91s2-big-showtime-final8k-neighbour-e2s"),
    "t188": (RS + "sm188-big-ses-e2/expertium/big-inst/master.pth",
             "2f8d94eac043a87c38dd3cfe4535a8f654f1401c47c658d841ad2e58bb82ccc4",
             str(CACHE / "sm188-big-inst-ses-final8k-neighbour-e2s").replace("\\", "/"),
             "C:/Users/jonat/workspace/wt/sm99/artifacts/small-model/sm99-big-inst-e2/expertium/big-inst/master.pth",
             "C:/Users/jonat/workspace/anki-rwkv/artifacts/cache/kd-replay/sm99-big-inst-final8k-neighbour-e2s"),
}
P2_SHUFFLE_SEED = 2
SEED2 = 2026
# arm: (chain, change)
ARMS = {"th-t187": ("th", "t187"), "th-t187-s2": ("th", "t187"), "io-t188": ("io", "t188"), "io-t188-s2": ("io", "t188"),
        "th-ctl": ("th", "ctl"), "io-ctl": ("io", "ctl")}
TWO_PASS = ("th-t187", "th-t187-s2", "io-t188", "io-t188-s2")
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
    return f"sm207-{arm}-p{p}"


def folder(arm, p, root=None):
    return (Path(root).resolve() if root else sm(R1)) / name(arm, p)


def source(chain, p):
    return sm(R1) / f"sm183-{chain}-ses-p{p}"


def p1(args):
    chain, change = ARMS[args.arm]
    if change == "ctl" and not args.root:
        raise SystemExit("the ctl folders are CPU-proof copies only (--root)")
    s = source(chain, 1)
    decay = json.loads((s / "decay.json").read_text())
    protocol = json.loads((s / "protocol.json").read_text())
    if (s / "protocol.prepared.json").exists() or (s / "attempts").exists():
        raise SystemExit(f"{s} was resumed; its protocol.json is not the prepared one")
    start = Path(protocol["full_run"]["init_master"])
    if sha256(start) != START_SHA[chain]:
        raise SystemExit(f"{start} is not SM183's padded {chain} start")
    out = folder(args.arm, 1, args.root)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    base = R1.resolve() if not args.root else Path(args.root).resolve().parent.parent
    full_run = dict(protocol["full_run"], control_dir=(out / "control").relative_to(base).as_posix())
    options = json.loads(json.dumps(decay["options"]))
    info = {"arm": args.arm, "chain": chain, "change": change, "pass": 1, "inputs": "session", "source": str(s),
            "tree": str(R1), "tree_commit": COMMITS[R1], **({"staging_root": str(args.root)} if args.root else {})}
    dist = options["distillation"]
    if change != "ctl":
        teacher, teacher_sha, replay, old_teacher, old_replay = TEACHERS[change]
        if dist["teacher"] != old_teacher or dist["replay"] != old_replay:
            raise SystemExit(f"{s}: SM183's teacher block is not the expected one: {dist}")
        if sha256(teacher) != teacher_sha:
            raise SystemExit(f"{teacher} is not the expected teacher")
        info["replaced_teacher"] = {"teacher": dist["teacher"], "replay": dist["replay"]}
        dist["teacher"], dist["replay"] = teacher, (args.replay or replay)
        info["teacher_sha256"] = teacher_sha
        if args.replay:
            info["replay_override"] = args.replay
    info["teacher"] = {"teacher": dist["teacher"], "replay": dist["replay"]}
    (out / "start").mkdir()
    shutil.copyfile(start, out / "start" / "master.pth")
    if sha256(out / "start" / "master.pth") != START_SHA[chain]:
        raise SystemExit("start copy differs")
    full_run["init_master"] = (out / "start" / "master.pth").as_posix()
    info["start_master_sha256"] = START_SHA[chain]
    rows = list(protocol["rows"])
    if args.arm.endswith("-s2"):
        random.Random(SEED2).shuffle(rows)
        options["training_seed"] = SEED2
        info.update(seed=SEED2, rows_shuffle_seed=SEED2)
    protocol = dict(protocol, rows=rows, full_run=full_run)
    decay = dict(decay, options=options, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sm207=info)
    decay.pop("sm183", None)
    decay["sm183_source"] = json.loads((s / "decay.json").read_text()).get("sm183")
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm207-prepare] {out}: {len(rows):,} users, {reviews(rows):,} reviews, teacher {dist['teacher']}, replay "
          f"{dist['replay']}, seed {options['training_seed']}, start {full_run['init_master']}, lr_resume "
          f"{json.dumps(full_run.get('lr_resume'))}")
    return 0


def p2(args):
    """sm183_prepare.py p2 with the names changed."""
    chain, change = ARMS[args.arm]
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
                    control_dir=(out / "control").relative_to(R1.resolve()).as_posix())
    protocol = dict(protocol, rows=rows, full_run=full_run)
    info = dict(decay["sm207"], **{"pass": 2, "p1": str(a), "source": str(source(chain, 2)),
                                   "start_master_sha256": sha256(case / "master.pth"),
                                   "start_optimizer_sha256": sha256(case / "optimizer.pth"),
                                   "p1_resumed": (a / "resume.json").exists(),
                                   "pass1_trained_parameter_sha256": result.get("trained_parameter_sha256")})
    decay = dict(decay, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source_case=str(case),
                 source_update_offset_end=int(result["update_offset_end"]), start=str(a),
                 start_master_sha256=info["start_master_sha256"], sm207=info)
    out.mkdir(parents=True)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm207-prepare] p2 {out}: {len(rows):,} users, {r:,} reviews, from {a.name} master "
          f"{info['start_master_sha256'][:12]}, update offset {full_run['update_offset']}, lr_resume {json.dumps(full_run['lr_resume'])}")
    return 0


def check_folder(f, problems, warnings):
    """One prepared folder against SM183's folder of the same chain and pass: only the teacher (teacher checkpoint and
    replay folder) may differ, plus the second seed's seed and row order."""
    d = json.loads((f / "decay.json").read_text())
    pr = json.loads((f / "protocol.json").read_text())
    if (f / "protocol.prepared.json").exists():
        pr = json.loads((f / "protocol.prepared.json").read_text())
    info = d["sm207"]
    arm, p = info["arm"], int(info["pass"])
    chain, change = ARMS[arm]
    staging = "staging_root" in info
    if not staging and f.parent != sm(R1):
        problems.append(f"{f}: not in the run tree {R1}")
    s = source(chain, p)
    sd = json.loads((s / "decay.json").read_text())
    sp = json.loads((s / "protocol.json").read_text())
    tag = f.name
    o, so = json.loads(json.dumps(d["options"])), json.loads(json.dumps(sd["options"]))
    if change != "ctl":
        teacher, teacher_sha, replay, _, _ = TEACHERS[change]
        dist = o.get("distillation") or {}
        if dist.get("teacher") != teacher:
            problems.append(f"{tag}: teacher {dist.get('teacher')} is not {teacher}")
        if dist.get("replay") != (info.get("replay_override") or replay):
            problems.append(f"{tag}: replay {dist.get('replay')} is not {replay}")
        if staging is False and "replay_override" in info:
            problems.append(f"{tag}: a run folder must read the real replay targets")
        so["distillation"]["teacher"], so["distillation"]["replay"] = dist.get("teacher"), dist.get("replay")
    if arm.endswith("-s2"):
        if o.get("training_seed") != SEED2:
            problems.append(f"{tag}: training_seed is not {SEED2}")
        so["training_seed"] = SEED2
    if o != so:
        problems.append(f"{tag}: options differ from {s.name} beyond the teacher: "
                        f"{sorted(k for k in set(o) | set(so) if o.get(k) != so.get(k))}")
    rows, srows = pr["rows"], sp["rows"]
    if arm.endswith("-s2"):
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
        if sha256(pr["full_run"]["init_master"]) != START_SHA[chain]:
            problems.append(f"{tag}: the start is not SM183's padded {chain} start")
    else:
        so_ = sp["full_run"]["update_offset"]
        if pr["full_run"]["update_offset"] != so_:
            msg = f"{tag}: update offset {pr['full_run']['update_offset']} vs SM183's {so_}"
            (warnings if info.get("p1_resumed") or arm.endswith("-s2") else problems).append(msg)
    return {"arm": arm, "pass": p, "teacher": (o.get("distillation") or {}).get("teacher"),
            "replay": (o.get("distillation") or {}).get("replay"), "seed": d["options"]["training_seed"],
            "users": len(rows), "reviews": reviews(rows), "start": pr["full_run"]["init_master"]}


def pair(args):
    problems, warnings, info = [], [], {}
    where = Path(args.root).resolve() if args.root else sm(R1)
    for f in sorted(where.glob("sm207-*")):
        if (f / "decay.json").exists():
            info[f.name] = check_folder(f, problems, warnings)
    print(json.dumps({"where": str(where), "folders": info, "ok": bool(info) and not problems or (not info and not args.root),
                      "problems": problems, "warnings": warnings}))
    return 0 if not problems and (info or not args.root) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("p1")
    s.add_argument("--arm", required=True, choices=sorted(ARMS))
    s.add_argument("--root", default="")
    s.add_argument("--replay", default="")
    s = sub.add_parser("p2")
    s.add_argument("--arm", required=True, choices=TWO_PASS)
    s = sub.add_parser("pair")
    s.add_argument("--root", default="")
    args = p.parse_args()
    if args.cmd == "p1" and args.replay and not args.root:
        raise SystemExit("--replay is for staging folders (--root) only")
    return {"p1": p1, "p2": p2, "pair": pair}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Big Instant-Only cool-down with session inputs (SM188): prepare the training folders in the run tree (design.md).

Big Instant-Only = the show-time instant-only big model (SM99): the show-time big model (SM91s2) + two instant-only
epochs of the big model's own epoch recipe (`wt/sm99/artifacts/small-model/sm99-big-inst-e1`, `-e2`: users
5000-10000, the 27 label-window trims, fresh AdamW per epoch, warmup 200 updates, 3.5e-4 -> 0 one_minus_sin over the
epoch, 2 strided lanes x 8,192-review windows with carried state, show-time intervals, deleted cards neighbour,
training seed 2025, curve loss weight 0, snapshots every 50 users, cap 0.8; shuffle seed 2 for epoch 1, 3 for epoch 2).
Every folder here is a copy of one of those epochs with only the start changed:
  epoch 1, arm ses   init_master = SM91s2's master with 6 zero columns inserted at input index 24 of
                     features2card.0.weight (512 x 92 -> 512 x 98; every other weight bit for bit); SM179_INPUTS=session
  epoch 1, arm ctl   init_master = SM91s2's master unchanged, flag unset (the matched control arm; only if G0 fails)
  epoch 1, ctlcheck  SM99's epoch 1 unchanged in a separate folder, flag unset, for G0 (trained to its 100-user snapshot)
  epoch 2, arm X     SM99's epoch 2 (its prepared protocol, before SM99's own resume) with init_master = arm X's own
                     epoch-1 master (prepared after epoch 1 finished); decay.json source_case / source_sha256 name it
decay.json and protocol.json are otherwise the source's own (same users, rows, trims, order, schedule, options, seed).

  python sm188_prepare.py p1 --epoch 1|2 --arm ses|ctl|ctlcheck --root <run tree>
  python sm188_prepare.py pair --root <run tree>            (every prepared folder vs its source)
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

W = Path("C:/Users/jonat/workspace/wt")
SOURCES = {1: W / "sm99/artifacts/small-model/sm99-big-inst-e1", 2: W / "sm99/artifacts/small-model/sm99-big-inst-e2"}
TRACK = "big-inst"
START_SHA = {1: "67ee8e9b0d0169733242c40646e0d2e5637845a25775762002ffc4e6396f9590",   # the show-time big model (SM91s2)
             2: "bbd33bd2b932fd0bb9baa2d33a0d08d90636bdfbe78929ea6c196a2fe98a3cf6"}   # SM99's epoch 1
RELEASE_SHA = "c49e45d698194da033caa1231f598f875922a4a2a3e921714a3fd433d37e5768"     # SM99 (its epoch 2)
INPUTS = {"ses": "session", "ctl": "", "ctlcheck": ""}
ARMS = {1: ("ses", "ctl", "ctlcheck"), 2: ("ses", "ctl")}
N = 6
AT = 24   # the extra columns follow the 24 deterministic features (rwkv/extra_inputs.py)
WEIGHT = "features2card.0.weight"
FREE = ("init_master", "control_dir")
FREE_DECAY_E2 = ("source_case", "source_sha256")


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


def name(arm, epoch):
    return "sm188-big-ctlcheck" if arm == "ctlcheck" else f"sm188-big-{arm}-e{epoch}"


def widen(t):
    if t.dim() != 2 or t.shape[1] != 92:
        raise ValueError(f"expected a (rows, 92) tensor, got {tuple(t.shape)}")
    z = torch.zeros(t.shape[0], N, dtype=t.dtype)
    return torch.cat([t[:, :AT], z, t[:, AT:]], 1).contiguous()


def source(epoch):
    src = SOURCES[epoch]
    decay = json.loads((src / "decay.json").read_text())
    q = src / "protocol.prepared.json"   # epoch 2 was resumed once: the prepared protocol is the epoch as planned
    protocol = json.loads((q if q.exists() else src / "protocol.json").read_text())
    if "resumed" in protocol["full_run"] or protocol["full_run"].get("optimizer_state") != "fresh":
        raise SystemExit(f"{src}: not a fresh, unresumed protocol")
    if Path(protocol["full_run"]["init_master"]) != Path(decay["source_case"]):
        raise SystemExit(f"{src}: init_master is not decay.json's source_case")
    return decay, protocol


def p1(args):
    root = Path(args.root).resolve()
    epoch = args.epoch
    if args.arm not in ARMS[epoch]:
        raise SystemExit(f"no arm {args.arm} for epoch {epoch}")
    decay, protocol = source(epoch)
    start = Path(protocol["full_run"]["init_master"])
    have = sha256(start)
    if have != decay["source_sha256"] or have != START_SHA[epoch]:
        raise SystemExit(f"{start}: sha256 {have} is not the source's start")
    out = root / "artifacts" / "small-model" / name(args.arm, epoch)
    if out.exists():
        raise SystemExit(f"{out} exists")
    full_run = dict(protocol["full_run"], control_dir=(out / "control").relative_to(root).as_posix())
    info = {"arm": args.arm, "epoch": epoch, "inputs": INPUTS[args.arm], "source": str(SOURCES[epoch]),
            "source_start": str(start), "source_start_sha256": have}
    if epoch == 1 and args.arm == "ses":
        master = torch.load(start, map_location="cpu", weights_only=True)
        master[WEIGHT] = widen(master[WEIGHT])
        out.mkdir(parents=True)
        (out / "start").mkdir()
        torch.save(master, out / "start" / "master.pth")
        full_run["init_master"] = (out / "start" / "master.pth").as_posix()
        info.update(extra_dims=N, insert_at=AT, widened=[WEIGHT], start_master_sha256=sha256(out / "start" / "master.pth"))
    elif epoch == 2:
        e1 = root / "artifacts" / "small-model" / name(args.arm, 1)
        res = e1 / "expertium" / TRACK / "result.json"
        if not res.exists() or json.loads(res.read_text()).get("status") != "complete":
            raise SystemExit(f"{e1.name} is not complete")
        m = e1 / "expertium" / TRACK / "master.pth"
        out.mkdir(parents=True)
        full_run["init_master"] = m.as_posix()
        info.update(start_master_sha256=sha256(m))
        decay = dict(decay, source_case=str(m), source_sha256=info["start_master_sha256"])
    else:
        out.mkdir(parents=True)
    protocol = dict(protocol, full_run=full_run)
    decay = dict(decay, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sm188=info)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm188-prepare] {out.name}: {len(protocol['rows']):,} users, {reviews(protocol['rows']):,} reviews, "
          f"inputs {INPUTS[args.arm] or '(unset)'}, start {full_run['init_master']}")
    return 0


def pair(args):
    """Every prepared folder (its protocol.prepared.json once resumed) vs its source: decay.json equal except created_utc / sm188 (epoch 2 also source_case /
    source_sha256 = the arm's epoch-1 master); protocol.json equal except full_run.init_master and control_dir; the
    epoch-1 ses start = SM91s2 with the zero columns (every other tensor bit for bit); an epoch-2 start = the arm's
    epoch-1 master (sha256)."""
    root = Path(args.root).resolve()
    res, ok = {}, True
    for epoch, arms in ARMS.items():
        sd, sp = source(epoch)
        for arm in arms:
            out = root / "artifacts" / "small-model" / name(arm, epoch)
            if not (out / "decay.json").exists():
                continue
            d = json.loads((out / "decay.json").read_text())
            # a resumed folder: the run tree's resume rewrites protocol.json (rows left, snapshot start relative to the
            # run tree, lr_resume) and keeps the folder as prepared in protocol.prepared.json; check that one
            q = out / "protocol.prepared.json"
            p = json.loads((q if q.exists() else out / "protocol.json").read_text())
            problems = []
            free_d = ("created_utc", "sm188") + (FREE_DECAY_E2 if epoch == 2 else ())
            dk = sorted(k for k in set(d) | set(sd) if k not in free_d and d.get(k) != sd.get(k))
            if dk:
                problems.append(f"decay.json differs in {dk}")
            pk = sorted(k for k in set(p) | set(sp) if k != "full_run" and p.get(k) != sp.get(k))
            if pk:
                problems.append(f"protocol.json differs in {pk}")
            fk = sorted(k for k in set(p["full_run"]) | set(sp["full_run"])
                        if k not in FREE and p["full_run"].get(k) != sp["full_run"].get(k))
            if fk:
                problems.append(f"full_run differs in {fk}")
            if p["full_run"]["control_dir"] != (out / "control").relative_to(root).as_posix():
                problems.append("control_dir is not the folder's own")
            if d["sm188"]["inputs"] != INPUTS[arm] or d["sm188"]["epoch"] != epoch:
                problems.append("inputs / epoch")
            if epoch == 1 and arm == "ses":
                a = torch.load(p["full_run"]["init_master"], map_location="cpu", weights_only=True)
                b = torch.load(sp["full_run"]["init_master"], map_location="cpu", weights_only=True)
                bad = [k for k in b if k != WEIGHT and not torch.equal(a[k], b[k])] + [k for k in a if k not in b]
                if bad or not torch.equal(a[WEIGHT], widen(b[WEIGHT])) or sha256(p["full_run"]["init_master"]) != d["sm188"]["start_master_sha256"]:
                    problems.append(f"widened start differs ({bad[:3]})")
            elif epoch == 2:
                m = root / "artifacts" / "small-model" / name(arm, 1) / "expertium" / TRACK / "master.pth"
                if (Path(p["full_run"]["init_master"]) != m or sha256(m) != d["sm188"]["start_master_sha256"]
                        or d["source_sha256"] != d["sm188"]["start_master_sha256"]):
                    problems.append("epoch-2 start is not the arm's epoch-1 master")
            elif p["full_run"]["init_master"] != sp["full_run"]["init_master"]:
                problems.append("init_master changed")
            res[out.name] = {"ok": not problems, "problems": problems, "users": len(p["rows"]), "reviews": reviews(p["rows"])}
            ok &= not problems
    print(json.dumps({"pair_ok": ok and bool(res), "folders": res}))
    return 0 if ok and res else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("p1")
    c.add_argument("--epoch", type=int, required=True, choices=(1, 2))
    c.add_argument("--arm", required=True, choices=sorted(INPUTS))
    c.add_argument("--root", required=True)
    c = sub.add_parser("pair")
    c.add_argument("--root", required=True)
    args = ap.parse_args()
    return p1(args) if args.cmd == "p1" else pair(args)


if __name__ == "__main__":
    raise SystemExit(main())

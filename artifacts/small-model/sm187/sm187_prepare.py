#!/usr/bin/env python
"""Big cool-down with session inputs (SM187): prepare the training folders in the run tree (design.md "Recipe").

Every folder is a copy of the last training step of Big two-head = the show-time big model (SM91s2): one added
labels-only epoch from the leak-free big model (SM72) (`wt/sm91s2/artifacts/small-model/sm91s2-big-showtime`: users
5000-10000, shuffle seed 1, the 27 label-window trims, fresh AdamW, warmup 200 updates, 3.5e-4 -> 0 one_minus_sin
over the epoch, 2 strided lanes x 8,192-review windows with carried state, show-time intervals, deleted cards
neighbour, training seed 2025, snapshots every 50 users, cap 0.8), with only the start changed:
  arm ses      init_master = the leak-free big model (SM72)'s master with 6 zero columns inserted at input index 24 of
               features2card.0.weight (512 x 92 -> 512 x 98; every other weight bit for bit); SM179_INPUTS=session;
  arm ctl      init_master unchanged, SM179_INPUTS unset (the matched control arm, only if the control reproduction
               check G0 fails; pre-approved, design.md "Control");
  ctlcheck     the ctl arm in a separate folder for G0 (trained to its 100-user snapshot).
decay.json and protocol.json are the source's own (same users, rows, trims, order, schedule, options, seed); the
source was trained in one go (no resume), so its protocol.json is the prepared one.

  python sm187_prepare.py p1 --arm ses|ctl|ctlcheck --root <run tree>
  python sm187_prepare.py pair --root <run tree>            (every prepared folder vs the source)
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

W = Path("C:/Users/jonat/workspace/wt")
SOURCE = W / "sm91s2/artifacts/small-model/sm91s2-big-showtime"
TRACK = "big-showtime"
START_SHA = "ac7f0d8a96cbc086eb17307ee13c67cf8e4a68e9b3d70dd5657eaa9957d9d240"     # the leak-free big model (SM72)
RELEASE_SHA = "67ee8e9b0d0169733242c40646e0d2e5637845a25775762002ffc4e6396f9590"   # the show-time big model (SM91s2)
INPUTS = {"ses": "session", "ctl": "", "ctlcheck": ""}
N = 6
AT = 24   # the extra columns follow the 24 deterministic features (rwkv/extra_inputs.py)
WEIGHT = "features2card.0.weight"
FREE = ("init_master", "control_dir")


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


def name(arm):
    return f"sm187-big-{arm}"


def widen(t):
    if t.dim() != 2 or t.shape[1] != 92:
        raise ValueError(f"expected a (rows, 92) tensor, got {tuple(t.shape)}")
    z = torch.zeros(t.shape[0], N, dtype=t.dtype)
    return torch.cat([t[:, :AT], z, t[:, AT:]], 1).contiguous()


def source():
    decay = json.loads((SOURCE / "decay.json").read_text())
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    if "resumed" in protocol["full_run"] or (SOURCE / "protocol.prepared.json").exists():
        raise SystemExit(f"{SOURCE}: the protocol is a resumed one")
    return decay, protocol


def p1(args):
    root = Path(args.root).resolve()
    decay, protocol = source()
    start = Path(protocol["full_run"]["init_master"])
    have = sha256(start)
    if have != decay["source_sha256"] or have != START_SHA:
        raise SystemExit(f"{start}: sha256 {have} is not the source's start")
    if protocol["full_run"].get("optimizer_state") != "fresh" or "init_optimizer" in protocol["full_run"]:
        raise SystemExit(f"{SOURCE}: not a fresh-optimizer start")
    out = root / "artifacts" / "small-model" / name(args.arm)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    full_run = dict(protocol["full_run"], control_dir=(out / "control").relative_to(root).as_posix())
    info = {"arm": args.arm, "inputs": INPUTS[args.arm], "source": str(SOURCE), "source_start": str(start),
            "source_start_sha256": have}
    if args.arm == "ses":
        master = torch.load(start, map_location="cpu", weights_only=True)
        master[WEIGHT] = widen(master[WEIGHT])
        (out / "start").mkdir()
        torch.save(master, out / "start" / "master.pth")
        full_run["init_master"] = (out / "start" / "master.pth").as_posix()
        info.update(extra_dims=N, insert_at=AT, widened=[WEIGHT], start_master_sha256=sha256(out / "start" / "master.pth"))
    protocol = dict(protocol, full_run=full_run)
    decay = dict(decay, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sm187=info)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm187-prepare] {out.name}: {len(protocol['rows']):,} users, {reviews(protocol['rows']):,} reviews, "
          f"inputs {INPUTS[args.arm] or '(unset)'}, start {full_run['init_master']}")
    return 0


def pair(args):
    """Every prepared folder vs the source: decay.json equal except created_utc / sm187; protocol.json equal except
    full_run.init_master (arm ses only: the widened start, every tensor but the widened one bit for bit, the widened
    one = the source's with the zero columns) and full_run.control_dir."""
    root = Path(args.root).resolve()
    sd, sp = source()
    res, ok = {}, True
    for arm in INPUTS:
        out = root / "artifacts" / "small-model" / name(arm)
        if not (out / "decay.json").exists():
            continue
        d = json.loads((out / "decay.json").read_text())
        p = json.loads((out / "protocol.json").read_text())
        problems = []
        dk = sorted(k for k in set(d) | set(sd) if k not in ("created_utc", "sm187") and d.get(k) != sd.get(k))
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
        if d["sm187"]["inputs"] != INPUTS[arm]:
            problems.append("inputs")
        if arm == "ses":
            a = torch.load(p["full_run"]["init_master"], map_location="cpu", weights_only=True)
            b = torch.load(sp["full_run"]["init_master"], map_location="cpu", weights_only=True)
            bad = [k for k in b if k != WEIGHT and not torch.equal(a[k], b[k])] + [k for k in a if k not in b]
            if bad or not torch.equal(a[WEIGHT], widen(b[WEIGHT])) or sha256(p["full_run"]["init_master"]) != d["sm187"]["start_master_sha256"]:
                problems.append(f"widened start differs ({bad[:3]})")
        elif p["full_run"]["init_master"] != sp["full_run"]["init_master"]:
            problems.append("init_master changed")
        res[name(arm)] = {"ok": not problems, "problems": problems, "users": len(p["rows"]),
                          "reviews": reviews(p["rows"])}
        ok &= not problems
    print(json.dumps({"pair_ok": ok and bool(res), "folders": res}))
    return 0 if ok and res else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("p1")
    c.add_argument("--arm", required=True, choices=sorted(INPUTS))
    c.add_argument("--root", required=True)
    c = sub.add_parser("pair")
    c.add_argument("--root", required=True)
    args = ap.parse_args()
    return p1(args) if args.cmd == "p1" else pair(args)


if __name__ == "__main__":
    raise SystemExit(main())

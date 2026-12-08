#!/usr/bin/env python
"""Big cool-down without the review type (SM208): prepare the training folders in the run tree (design.md "Arms").

Every folder is a copy of the committed Big two-head with session inputs (SM187) epoch folder
(`wt/sm179-run/artifacts/small-model/sm187-big-ses`: the show-time big model (SM91s2)'s epoch from the leak-free big
model (SM72) with the six session inputs; users 5000-10000, shuffle seed 1, the 27 label-window trims, fresh AdamW,
warmup 200 updates, 3.5e-4 -> 0 one_minus_sin over the epoch, 2 strided lanes x 8,192-review windows with carried
state, show-time intervals, deleted cards neighbour, training seed 2025, snapshots every 50 users, cap 0.8), with:
  ctlcheck  nothing changed (the switch off): SM187's own epoch for the control reproduction check G1 (trained to its
            400-user snapshot) and, if G1 fails, nothing else (see ctl);
  ctl       the same as ctlcheck, trained in full: the matched control arm, only if G1 fails (design.md "Control");
  z22       the arm: options.architecture "fork" -> {"base": "fork", "zero_features": [22]} (input 22, the scaled
            review type, is 0 on every row in training, expertium/variants.py; nothing else changes);
  z22s2     the arm's second seed (near the bar only): z22 + training_seed 2026 + the rows reshuffled with
            random.Random(2026) (the same 5,001 users and ranges in another order).
Each folder gets a byte copy of SM187's start (SM72 + 6 zero columns, sha256 90b0fe83...) in its own start/ and its
own control_dir. decay.json keeps SM187's "sm187" block (inputs "session") and gains "sm208" (arm, inputs, change,
run-tree commit); sm208_run.py checks both.

  python sm208_prepare.py p1 --arm z22|ctlcheck|ctl|z22s2 [--root <run tree>]
  python sm208_prepare.py pair [--root <run tree>]     (every prepared folder vs SM187's folder)
"""
import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

W = Path("C:/Users/jonat/workspace/wt")
ROOT = W / "sm179-run"
TREE_COMMIT = "cd220759"
SOURCE = ROOT / "artifacts/small-model/sm187-big-ses"      # Big two-head with session inputs (SM187), trained in one go
START_SHA = "90b0fe838da046d3e174a9b8d023f700b090a80058847300ed4db4f6555b3009"
FINAL_SHA = "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e"
ARMS = ("ctlcheck", "ctl", "z22", "z22s2")
ZERO = {"base": "fork", "zero_features": [22]}
SEED2 = 2026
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
    return f"sm208-big-{arm}"


def source():
    decay = json.loads((SOURCE / "decay.json").read_text())
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    for f in ("protocol.prepared.json", "resume.json", "attempts"):
        if (SOURCE / f).exists():
            raise SystemExit(f"{SOURCE}: {f} exists (a resumed run)")
    if "resumed" in protocol["full_run"]:
        raise SystemExit(f"{SOURCE}: the protocol is a resumed one")
    return decay, protocol


def expected(arm, decay, protocol):
    """SM187's decay.json options and protocol rows as this arm must have them."""
    options = dict(decay["options"])
    rows = list(protocol["rows"])
    if arm in ("z22", "z22s2"):
        options["architecture"] = ZERO
    if arm == "z22s2":
        options["training_seed"] = SEED2
        random.Random(SEED2).shuffle(rows)
    return options, rows


def p1(args):
    root = Path(args.root).resolve()
    decay, protocol = source()
    start = Path(protocol["full_run"]["init_master"])
    if sha256(start) != START_SHA or sha256(SOURCE / "expertium/big-showtime/master.pth") != FINAL_SHA:
        raise SystemExit("SM187's start or final master changed")
    if protocol["full_run"].get("optimizer_state") != "fresh" or "init_optimizer" in protocol["full_run"]:
        raise SystemExit(f"{SOURCE}: not a fresh-optimizer start")
    out = root / "artifacts" / "small-model" / name(args.arm)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    (out / "start").mkdir()
    shutil.copyfile(start, out / "start" / "master.pth")
    if sha256(out / "start" / "master.pth") != START_SHA:
        raise SystemExit("the start copy differs")
    options, rows = expected(args.arm, decay, protocol)
    full_run = dict(protocol["full_run"], init_master=(out / "start" / "master.pth").as_posix(),
                    control_dir=(out / "control").relative_to(root).as_posix())
    change = {"ctlcheck": "none (SM187's epoch, G1)", "ctl": "none (SM187's epoch, matched control arm)",
              "z22": "architecture fork -> {base fork, zero_features [22]}",
              "z22s2": f"architecture fork -> {{base fork, zero_features [22]}}; training_seed {SEED2}; rows "
                       f"reshuffled with random.Random({SEED2})"}[args.arm]
    info = {"arm": args.arm, "inputs": "session", "change": change, "tree_commit": TREE_COMMIT, "source": str(SOURCE),
            "start_master_sha256": START_SHA}
    protocol = dict(protocol, rows=rows, full_run=full_run)
    decay = dict(decay, options=options, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sm208=info)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[sm208-prepare] {out.name}: {len(rows):,} users, {reviews(rows):,} reviews, architecture "
          f"{json.dumps(options['architecture'])}, training_seed {options['training_seed']}, change: {change}")
    return 0


def pair(args):
    """Every prepared folder vs SM187's folder: decay.json equal except created_utc / sm208 and the arm's options
    (expected()); protocol.json equal except the arm's rows order (z22s2) and full_run.init_master (a byte copy of
    SM187's start) / control_dir (the folder's own)."""
    root = Path(args.root).resolve()
    sd, sp = source()
    res, ok = {}, True
    for arm in ARMS:
        out = root / "artifacts" / "small-model" / name(arm)
        if not (out / "decay.json").exists():
            continue
        d = json.loads((out / "decay.json").read_text())
        p = json.loads((out / "protocol.json").read_text())
        options, rows = expected(arm, sd, sp)
        problems = []
        dk = sorted(k for k in set(d) | set(sd) if k not in ("created_utc", "sm208", "options") and d.get(k) != sd.get(k))
        if dk:
            problems.append(f"decay.json differs in {dk}")
        if d.get("options") != options:
            problems.append("options differ from SM187's + the arm's change")
        changed_options = sorted(k for k in set(d["options"]) | set(sd["options"]) if d["options"].get(k) != sd["options"].get(k))
        pk = sorted(k for k in set(p) | set(sp) if k not in ("full_run", "rows") and p.get(k) != sp.get(k))
        if pk:
            problems.append(f"protocol.json differs in {pk}")
        if p["rows"] != rows:
            problems.append("rows differ from the expected order")
        if sorted(map(json.dumps, p["rows"])) != sorted(map(json.dumps, sp["rows"])):
            problems.append("rows are not SM187's rows")
        fk = sorted(k for k in set(p["full_run"]) | set(sp["full_run"])
                    if k not in FREE and p["full_run"].get(k) != sp["full_run"].get(k))
        if fk:
            problems.append(f"full_run differs in {fk}")
        if p["full_run"]["control_dir"] != (out / "control").relative_to(root).as_posix():
            problems.append("control_dir is not the folder's own")
        if Path(p["full_run"]["init_master"]).resolve() != (out / "start" / "master.pth").resolve() \
                or sha256(p["full_run"]["init_master"]) != START_SHA:
            problems.append("init_master is not a byte copy of SM187's start")
        if d["sm208"]["arm"] != arm or d["sm208"]["inputs"] != "session" or d["sm187"]["inputs"] != "session":
            problems.append("sm208 / sm187 block")
        res[name(arm)] = {"ok": not problems, "problems": problems, "users": len(p["rows"]),
                          "reviews": reviews(p["rows"]), "changed_options": changed_options,
                          "rows_order_equal": p["rows"] == sp["rows"]}
        ok &= not problems
    print(json.dumps({"pair_ok": ok and bool(res), "folders": res}))
    return 0 if ok and res else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("p1")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--root", default=str(ROOT))
    c = sub.add_parser("pair")
    c.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    return p1(args) if args.cmd == "p1" else pair(args)


if __name__ == "__main__":
    raise SystemExit(main())

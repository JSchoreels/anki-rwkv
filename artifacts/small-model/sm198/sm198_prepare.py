#!/usr/bin/env python
"""One extra training pass on Big with session inputs (SM198): prepare the pass folders in the run tree (design.md).

Each pass folder is a copy of the starting model's own last epoch folder in the run tree (wt/sm179-run, cd220759, the
tree and trainer that trained both starting models) with only the data plan, the peak learning rate and the start
changed:
  io  Big Instant-Only with session inputs (SM188) + one pass: source folder sm188-big-ses-e2 (track big-inst,
      curve loss weight 0, SM179_INPUTS=session), start = its master.pth (sha256 2f8d94ea...)
  th  Big two-head with session inputs (SM187) + one pass: source folder sm187-big-ses (track big-showtime, both heads,
      SM179_INPUTS=session), start = its master.pth (sha256 88d28830...)
Changes against the source (everything else equal, `pair` proves it):
  rows       the same 5,001 users (ids 5000-10000), order = random.Random(4).shuffle(sorted users) (sm72_big_epoch's
             own shuffle, next unused seed of the Big chain: 1 = SM91s2 / SM187, 2 and 3 = SM99 / SM188), and
             train_range = [0, min(source end, CAP)] with CAP = 40,960 (each user's first 40,960 reviews, the SM189 /
             SM195 / SM197 recipe's cap on Small; the source's 27 label-window trims kept)
  lr         lr_schedule.peak = 7e-5 (0.2 x the epoch's 3.5e-4; the recipe's trunk lr 1.4e-4 is 0.2 x Small's cool-down
             peak 7e-4); warmup 200 updates, one_minus_sin to 0 over the pass's reviews, fresh AdamW: unchanged
  start      full_run.init_master = the starting model's master.pth, control_dir = the folder's own
  decay.json created_utc, source_case, source_sha256, training_reviews, training_reviews_after_trims, shuffle_seed, lr,
             label_windows (sm72_label_windows.py re-run on the capped rows) and the "sm198" record
Probe folders (GPU smoke only): the same with rows[:PROBE_USERS] (a memory / speed probe on real pass users).

  python sm198_prepare.py p1 --arm io|th [--probe] --root <run tree>
  python sm198_prepare.py pair --root <run tree>     (every prepared folder vs its source; exit 1 on any difference)
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
CAP = 40_960
PEAK = 7e-5
SEED = 4
PROBE_USERS = 40
ARMS = {   # arm: (source folder in the run tree, track, start sha256, inputs, plain name)
    "io": ("sm188-big-ses-e2", "big-inst", "2f8d94eac043a87c38dd3cfe4535a8f654f1401c47c658d841ad2e58bb82ccc4", "session",
           "Big Instant-Only with session inputs (SM188)"),
    "th": ("sm187-big-ses", "big-showtime", "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e", "session",
           "Big two-head with session inputs (SM187)"),
}
FREE_DECAY = ("created_utc", "source_case", "source_sha256", "training_reviews", "training_reviews_after_trims",
              "shuffle_seed", "lr", "label_windows", "sm198")
FREE_FULL_RUN = ("init_master", "control_dir", "lr_schedule")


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


def name(arm, probe=False):
    return f"sm198-big-{arm}-{'probe' if probe else 'pass'}"


def source(root, arm):
    src = root / "artifacts" / "small-model" / ARMS[arm][0]
    decay = json.loads((src / "decay.json").read_text())
    if (src / "protocol.prepared.json").exists():
        raise SystemExit(f"{src}: resumed folder; not a source for this pass")
    protocol = json.loads((src / "protocol.json").read_text())
    res = json.loads((src / "expertium" / ARMS[arm][1] / "result.json").read_text())
    if res.get("status") != "complete" or protocol["full_run"].get("optimizer_state") != "fresh":
        raise SystemExit(f"{src}: not a complete, fresh-optimizer epoch")
    return src, decay, protocol


def plan_rows(src_rows, probe):
    by = {r["user_id"]: r for r in src_rows}
    users = sorted(by)
    random.Random(SEED).shuffle(users)
    rows = []
    for u in users:
        r = by[u]
        if r["train_range"][0] != 0:
            raise SystemExit(f"user {u}: source train_range does not start at 0")
        rows.append(dict(r, train_range=[0, min(r["train_range"][1], CAP)]))
    return rows[:PROBE_USERS] if probe else rows


def p1(args):
    root = Path(args.root).resolve()
    src, decay, protocol = source(root, args.arm)
    folder, track, start_sha, inputs, plain = ARMS[args.arm]
    start = src / "expertium" / track / "master.pth"
    have = sha256(start)
    if have != start_sha:
        raise SystemExit(f"{start}: sha256 {have} is not the committed starting model's")
    out = root / "artifacts" / "small-model" / name(args.arm, args.probe)
    if out.exists():
        raise SystemExit(f"{out} exists")
    rows = plan_rows(protocol["rows"], args.probe)
    n = reviews(rows)
    full_run = dict(protocol["full_run"], init_master=start.as_posix(),
                    control_dir=(out / "control").relative_to(root).as_posix(),
                    lr_schedule=dict(protocol["full_run"]["lr_schedule"], peak=PEAK))
    sched = full_run["lr_schedule"]
    info = {"arm": args.arm, "probe": args.probe, "inputs": inputs, "model": plain, "source": str(src),
            "start": str(start), "start_sha256": have, "cap_reviews_per_user": CAP, "shuffle_seed": SEED,
            "peak": PEAK, "source_peak": protocol["full_run"]["lr_schedule"]["peak"], "users": len(rows),
            "users_capped": sum(1 for r in rows if r["train_range"][1] == CAP), "reviews": n}
    decay = dict(decay, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source_case=str(start),
                 source_sha256=have, training_reviews=n, training_reviews_after_trims=n, shuffle_seed=SEED,
                 lr=f"{PEAK:g} -> 0, warmup {sched['warmup_updates']} updates, shape {sched['shape']}, over all {n:,} reviews",
                 sm198=info)
    out.mkdir(parents=True)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", dict(protocol, rows=rows, full_run=full_run))
    # every update must hold a labelled review on the capped rows (the trainer stops otherwise); --trim records the
    # check in decay.json["label_windows"] and would cut an unlabelled final window (none expected: a cap leaves whole
    # 8,192-review windows, and the users below the cap keep the source's trimmed ranges)
    lw = subprocess.run([PY, "-X", "utf8", str(root / "scripts" / "sm72_label_windows.py"), "--decay", str(out),
                         "--trim", "--out", str(out / "label-windows.json")], capture_output=True, text=True)
    rep = json.loads((out / "label-windows.json").read_text()) if (out / "label-windows.json").exists() else {}
    if lw.returncode or not rep.get("pass") or rep.get("unlabelled_tails"):
        raise SystemExit(f"label windows: exit {lw.returncode}, pass {rep.get('pass')}, "
                         f"tails {len(rep.get('unlabelled_tails') or [])}\n{lw.stdout[-1500:]}{lw.stderr[-1500:]}")
    print(f"[sm198-prepare] {out.name}: {len(rows):,} users, {n:,} reviews, inputs {inputs}, peak {PEAK:g}, "
          f"start {start.name} ({have[:8]}), label windows ok")
    return 0


def pair(args):
    root = Path(args.root).resolve()
    res, ok = {}, True
    for arm in ARMS:
        src, sd, sp = source(root, arm)
        for probe in (False, True):
            out = root / "artifacts" / "small-model" / name(arm, probe)
            if not (out / "decay.json").exists():
                continue
            d = json.loads((out / "decay.json").read_text())
            q = out / "protocol.prepared.json"   # a resumed folder keeps its prepared protocol there
            p = json.loads((q if q.exists() else out / "protocol.json").read_text())
            problems = []
            dk = sorted(k for k in set(d) | set(sd) if k not in FREE_DECAY and d.get(k) != sd.get(k))
            if dk:
                problems.append(f"decay.json differs in {dk}")
            pk = sorted(k for k in set(p) | set(sp) if k not in ("full_run", "rows") and p.get(k) != sp.get(k))
            if pk:
                problems.append(f"protocol.json differs in {pk}")
            fk = sorted(k for k in set(p["full_run"]) | set(sp["full_run"])
                        if k not in FREE_FULL_RUN and p["full_run"].get(k) != sp["full_run"].get(k))
            if fk:
                problems.append(f"full_run differs in {fk}")
            ls, lsrc = p["full_run"]["lr_schedule"], sp["full_run"]["lr_schedule"]
            if ls.get("peak") != PEAK or {k: v for k, v in ls.items() if k != "peak"} != {k: v for k, v in lsrc.items() if k != "peak"}:
                problems.append("lr_schedule: not the source's with peak = PEAK")
            start = src / "expertium" / ARMS[arm][1] / "master.pth"
            if Path(p["full_run"]["init_master"]) != start or sha256(start) != ARMS[arm][2] or d["source_sha256"] != ARMS[arm][2]:
                problems.append("init_master is not the committed starting model")
            if p["full_run"]["control_dir"] != (out / "control").relative_to(root).as_posix():
                problems.append("control_dir is not the folder's own")
            if p["rows"] != plan_rows(sp["rows"], probe):
                problems.append("rows are not the planned order / caps")
            if d["sm198"]["inputs"] != ARMS[arm][3] or d["sm198"]["arm"] != arm or d["sm198"]["probe"] != probe:
                problems.append("sm198 record")
            lw = d.get("label_windows") or {}
            if lw.get("users") != len(p["rows"]) or lw.get("unlabelled_tails_trimmed") != 0:
                problems.append(f"label windows not checked on these rows ({lw})")
            res[out.name] = {"ok": not problems, "problems": problems, "users": len(p["rows"]), "reviews": reviews(p["rows"]),
                             "users_capped": sum(1 for r in p["rows"] if r["train_range"][1] == CAP and r["available_reviews"] > CAP)}
            ok &= not problems
    print(json.dumps({"pair_ok": ok and bool(res), "folders": res}))
    return 0 if ok and res else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("p1")
    c.add_argument("--arm", required=True, choices=sorted(ARMS))
    c.add_argument("--probe", action="store_true")
    c.add_argument("--root", required=True)
    c = sub.add_parser("pair")
    c.add_argument("--root", required=True)
    args = ap.parse_args()
    return p1(args) if args.cmd == "p1" else pair(args)


if __name__ == "__main__":
    sys.exit(main())

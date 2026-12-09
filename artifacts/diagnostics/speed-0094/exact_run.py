#!/usr/bin/env python
"""Speed checks 0094 (F22 longer exactness check): prepare, smoke and run one arm on the production cool-down path.

Arms (all on the run tree wt/speed-run = cd220759, the SM183/SM185/SM187/SM208 trainer, unchanged):
  C  exact: the production options of the source folder, nothing changed (deterministic algorithms on)
  N  F22: options["nondeterministic"] = true (torch.use_deterministic_algorithms(False), the existing opt-in read by
     scripts/expertium_decay.py)

Models and how far they train (design.md):
  tiny   six-layer Tiny two-head with session inputs (SM183 pass 2, track E89-F65e-F77a): a prefix of the first 1,200
         users of the recorded pass-2 order (lr_resume "segment": same LR at every update), so the run ends exactly at
         the recorded run's users-01200 snapshot (3,199 updates). Reference: the recorded run.
  small  Small two-head with session inputs (SM185 pass 2): prefix of the first 400 users (954 updates), both arms;
         reference: the recorded run's users-00400 snapshot and the exact arm.
  big    Big two-head with session inputs (SM187 epoch, track big-showtime, fresh AdamW, warmup 200): the FULL epoch
         protocol (the LR schedule depends on the epoch's total reviews, so no prefix), stopped right after its
         users-00400 snapshot (1,958 updates): a watcher thread in this process writes control/STOP as soon as
         snapshots/users-00400/snapshot.json exists; the trainer then snapshots at the next user boundary and exits.
         Reference: SM208's G1 reproduction (sm208-big-ctlcheck, deterministic, wt/sm179-run, same commit) and
         SM187's own epoch, both at users-00400.

  python exact_run.py prepare --model M --arm C|N        (CPU; idempotent)
  python exact_run.py smoke   --model M --arm C|N        (GPU, 1-3 min; scratch copy, 2 users x 512 reviews)
  python exact_run.py run     --model M --arm C|N        (GPU)
  python exact_run.py state   --model M --arm C|N        (prints done | none | partial)
  python exact_run.py aside   --model M --arm C|N        (moves a partial folder to <folder>.aborted-K; refuses if a
                                                          trainer of this check is alive)
  python exact_run.py folder|case --model M --arm C|N
Env: SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour (checked), run from anywhere.
"""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

CODE = Path("C:/Users/jonat/workspace/wt/speed-run").resolve()
CODE_COMMIT = "cd220759"
RS179 = Path("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model")
MODELS = {
    "tiny": {"source": RS179 / "sm183-th-ses-p2", "track": "E89-F65e-F77a", "users": 1200, "kind": "prefix",
             "target": "users-01200", "updates": 3199},
    "small": {"source": RS179 / "sm185-th-ses-p2", "track": "E89-F65e-F77a", "users": 400, "kind": "prefix",
              "target": "users-00400", "updates": 954},
    "big": {"source": RS179 / "sm208-big-ctlcheck", "track": "big-showtime", "users": 400, "kind": "stop",
            "target": "users-00400", "updates": 1958,
            "start_sha256": "90b0fe838da046d3e174a9b8d023f700b090a80058847300ed4db4f6555b3009"},
}
ARMS = ("C", "N")


def folder(model, arm):
    return CODE / "artifacts" / "small-model" / f"speed0094-{model}-{arm}"


def case(model, arm):
    return folder(model, arm) / "expertium" / MODELS[model]["track"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(model, arm):
    out = folder(model, arm)
    if (out / "decay.json").exists():
        return out
    m = MODELS[model]
    src = m["source"]
    decay = json.loads((src / "decay.json").read_text())
    protocol = json.loads((src / "protocol.json").read_text())
    if decay["track"] != m["track"]:
        raise SystemExit(f"{src} track {decay['track']} != {m['track']}")
    if decay["options"].get("nondeterministic"):
        raise SystemExit(f"{src} is not an exact (deterministic) run")
    options = dict(decay["options"])
    if arm == "N":
        options["nondeterministic"] = True
    full_run = dict(protocol["full_run"])
    full_run["control_dir"] = (out / "control").relative_to(CODE).as_posix()
    out.mkdir(parents=True)
    if m["kind"] == "prefix":
        rows = protocol["rows"][:m["users"]]
        # A prefix of the source pass: same total and offset (same LR at every update); "segment" lets it end early.
        full_run["lr_resume"] = dict(full_run["lr_resume"], segment=True)
        decay.update(training_users=len(rows),
                     training_reviews=sum(r["train_range"][1] - r["train_range"][0] for r in rows))
        protocol["rows"] = rows
    else:
        start = Path(full_run["init_master"])
        if sha(start) != m["start_sha256"]:
            raise SystemExit(f"{start} is not SM187's start")
        (out / "start").mkdir()
        shutil.copy(start, out / "start" / "master.pth")
        if sha(out / "start" / "master.pth") != m["start_sha256"]:
            raise SystemExit("start copy differs")
        full_run["init_master"] = (out / "start" / "master.pth").as_posix()
        decay.pop("sm208", None)
    decay.update(track=m["track"], options=options)
    decay["speed0094"] = {"arm": arm, "model": model, "source_folder": str(src), "kind": m["kind"],
                          "users": m["users"], "target_snapshot": m["target"], "target_updates": m["updates"],
                          "tree_commit": CODE_COMMIT, "inputs": "session",
                          "execution": {"C": "exact (deterministic algorithms)",
                                        "N": "F22: torch.use_deterministic_algorithms(False)"}[arm]}
    protocol["full_run"] = full_run
    (out / "protocol.json").write_text(json.dumps(protocol, indent=1) + "\n")
    (out / "decay.json").write_text(json.dumps(decay, indent=1) + "\n")
    return out


def state(model, arm):
    c = case(model, arm)
    m = MODELS[model]
    r = json.loads((c / "result.json").read_text()) if (c / "result.json").exists() else None
    if m["kind"] == "prefix":
        if r and r.get("status") == "complete":
            return "done"
    elif (c / "snapshots" / m["target"] / "snapshot.json").exists() and r and r.get("status") != "running":
        return "done"
    return "partial" if (folder(model, arm) / "expertium").exists() else "none"


def alive_trainers():
    import psutil
    me = os.getpid()
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if p.info["pid"] != me and "exact_run.py" in cmd and (" run " in cmd or " smoke " in cmd):
            found.append(p.info["pid"])
    return found


def aside(model, arm):
    out = folder(model, arm)
    if state(model, arm) != "partial":
        return None
    alive = alive_trainers()
    if alive:
        raise SystemExit(f"a trainer of this check is alive (pids {alive}); not moving {out}")
    k = 1
    while out.with_name(f"{out.name}.aborted-{k}").exists():
        k += 1
    dest = out.with_name(f"{out.name}.aborted-{k}")
    out.rename(dest)
    return dest


def guards(out):
    decay = json.loads((out / "decay.json").read_text())
    info = decay["speed0094"]
    if os.environ.get("SM179_INPUTS", "") != info["inputs"]:
        raise SystemExit(f"SM179_INPUTS must be {info['inputs']!r}")
    if os.environ.get("RWKV_DELETED_CARDS", "") != "neighbour":
        raise SystemExit("RWKV_DELETED_CARDS must be 'neighbour'")
    if decay.get("deleted_cards") not in (None, "neighbour"):
        raise SystemExit(f"{out} was prepared for deleted_cards={decay.get('deleted_cards')}")
    for name in ("EXPERTIUM_END_TO_START", "SM11_INPUTS", "RWKV_NO_JIT", "SM206_ZERO_INPUTS"):
        if os.environ.get(name):
            raise SystemExit(f"{name} must be unset")
    head = subprocess.run(["git", "-C", str(CODE), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != info["tree_commit"]:
        raise SystemExit(f"run tree {CODE} is at {head}, not {info['tree_commit']}")
    dirty = subprocess.run(["git", "-C", str(CODE), "status", "--porcelain", "rwkv", "scripts", "expertium"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"run tree has source edits:\n{dirty}")
    return info


def stop_watcher(model, arm):
    """Big: write control/STOP as soon as the target snapshot exists (the trainer stops at the next user boundary)."""
    target = case(model, arm) / "snapshots" / MODELS[model]["target"] / "snapshot.json"
    control = folder(model, arm) / "control"

    def watch():
        while not target.exists():
            time.sleep(1)
        control.mkdir(exist_ok=True)
        (control / "STOP").touch()
        print(json.dumps({"speed0094": "stop requested", "after": MODELS[model]["target"]}), flush=True)
    t = threading.Thread(target=watch, daemon=True)
    t.start()


def main():
    ap = ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "smoke", "run", "state", "aside", "folder", "case"))
    ap.add_argument("--model", choices=tuple(MODELS), required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    a = ap.parse_args()
    if a.cmd in ("folder", "case"):
        print((folder(a.model, a.arm) if a.cmd == "folder" else case(a.model, a.arm)).as_posix())
        return 0
    if a.cmd == "state":
        print(state(a.model, a.arm))
        return 0
    if a.cmd == "aside":
        print(aside(a.model, a.arm) or "nothing to move")
        return 0
    out = prepare(a.model, a.arm)
    if a.cmd == "prepare":
        print(out.as_posix())
        return 0
    guards(out)
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    from rwkv import extra_inputs
    if extra_inputs.MODE != "session":
        raise SystemExit(f"rwkv.extra_inputs.MODE {extra_inputs.MODE!r} != 'session'")
    from scripts import expertium_decay
    print(json.dumps({"speed0094": a.cmd, "model": a.model, "arm": a.arm, "folder": out.as_posix(),
                      "nondeterministic": a.arm == "N", "pid": os.getpid()}), flush=True)
    if a.cmd == "smoke":
        return expertium_decay.smoke(out)
    if state(a.model, a.arm) != "none":
        raise SystemExit(f"{out} already has a run ({state(a.model, a.arm)}); use `aside` first (no resume in this check)")
    if MODELS[a.model]["kind"] == "stop":
        stop_watcher(a.model, a.arm)
    code = expertium_decay.run(out)
    s = state(a.model, a.arm)
    print(json.dumps({"speed0094": "run end", "model": a.model, "arm": a.arm, "exit": code, "state": s}), flush=True)
    return 0 if s == "done" else (code or 1)


if __name__ == "__main__":
    sys.exit(main())

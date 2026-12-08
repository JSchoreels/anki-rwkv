#!/usr/bin/env python
"""Big cool-down without the review type (SM208): the trainer entry. SM187's sm187_run.py with the guards of SM205:
runs `scripts/sm72_big_epoch.py` of the run tree SM179_CODE (default C:/Users/jonat/workspace/wt/sm179-run, branch
sm179-run, cd220759), unchanged (the entry Big two-head with session inputs (SM187) was trained with: it checks
RWKV_DELETED_CARDS=neighbour, then expertium_decay run / smoke / stop on the folder), after these guards: the folder
lies in that run tree and was prepared by sm208_prepare.py; the run tree is at the folder's commit and has no source
edits; the environment's SM179_INPUTS equals the folder's "sm208.inputs" (session).

  cd C:/Users/jonat/workspace/wt/sm179-run
  SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour python -X utf8 <this file> smoke|run|stop --out artifacts/small-model/sm208-big-z22
"""
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(os.environ.get("SM179_CODE", "C:/Users/jonat/workspace/wt/sm179-run")).resolve()


def main():
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    out = (out if out.is_absolute() else CODE / out).resolve()
    if out.parent != CODE / "artifacts" / "small-model" or not out.name.startswith("sm208-"):
        raise SystemExit(f"{out} is not an sm208 folder of the run tree {CODE}")
    info = json.loads((out / "decay.json").read_text())["sm208"]
    want = info["inputs"]
    have = os.environ.get("SM179_INPUTS", "")
    if have != want:
        raise SystemExit(f"SM179_INPUTS={have!r} but {out.name} needs {want!r}")
    head = subprocess.run(["git", "-C", str(CODE), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != info["tree_commit"]:
        raise SystemExit(f"run tree {CODE} is at {head}, {out.name} was prepared for {info['tree_commit']}")
    dirty = subprocess.run(["git", "-C", str(CODE), "status", "--porcelain", "rwkv", "scripts", "expertium"],
                           capture_output=True, text=True).stdout.strip()
    if dirty and argv[0] != "stop":
        raise SystemExit(f"run tree has source edits:\n{dirty}")
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    from rwkv import extra_inputs
    if extra_inputs.MODE != want:
        raise SystemExit(f"rwkv.extra_inputs.MODE {extra_inputs.MODE!r} != {want!r}")
    sys.argv = [str(CODE / "scripts" / "sm72_big_epoch.py"), argv[0], "--out", str(out)]
    from scripts import sm72_big_epoch
    return sm72_big_epoch.main()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""A Small two-head with the session-aware teacher (SM210): the trainer entry (SM207's sm207_run.py, itself SM203's
sm203_run.py, reading decay.json "sm210"). Runs `scripts/expertium_decay.py` of the run tree SM179_CODE (wt/sm179-run,
cd220759), unchanged, after four guards: the folder lies in that run tree; the run tree is at the commit the folder was
prepared for (decay.json "sm210.tree_commit") and has no source edits; the environment's SM179_INPUTS equals the
folder's "sm210.inputs".

  cd <run tree>
  SM179_CODE=<run tree> SM179_INPUTS=session python -X utf8 <this file> smoke|run|stop --out artifacts/small-model/<folder>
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
    if out.parent != CODE / "artifacts" / "small-model":
        raise SystemExit(f"{out} is not a folder of the run tree {CODE}")
    info = json.loads((out / "decay.json").read_text())["sm210"]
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
    sys.argv = [str(CODE / "scripts" / "expertium_decay.py")] + argv
    from scripts import expertium_decay
    return expertium_decay.main()


if __name__ == "__main__":
    sys.exit(main())

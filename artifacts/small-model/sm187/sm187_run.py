#!/usr/bin/env python
"""Big cool-down with session inputs (SM187): the trainer entry. `scripts/sm72_big_epoch.py` of the run tree (SM179_CODE,
default C:/Users/jonat/workspace/wt/sm179-run, branch sm179-run, cd220759, committed and clean), unchanged: the entry the
show-time big model (SM91s2) was trained with (it checks RWKV_DELETED_CARDS=neighbour, then expertium_decay run / smoke /
stop on the folder), after two guards: the environment's SM179_INPUTS equals the folder's decay.json "sm187.inputs"
("" = unset), and the run tree has no source edits.

  cd C:/Users/jonat/workspace/wt/sm179-run
  SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour python -X utf8 <this file> smoke|run|stop --out artifacts/small-model/sm187-big-ses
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
    out = out if out.is_absolute() else CODE / out
    want = json.loads((out / "decay.json").read_text())["sm187"]["inputs"]
    have = os.environ.get("SM179_INPUTS", "")
    if have != want:
        raise SystemExit(f"SM179_INPUTS={have!r} but {out.name} needs {want!r}")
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

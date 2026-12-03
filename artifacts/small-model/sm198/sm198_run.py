#!/usr/bin/env python
"""One extra training pass on Big with session inputs (SM198): the trainer entry (SM188's sm188_run.py, reading the
"sm198" record). `scripts/sm72_big_epoch.py` of the run tree (SM179_CODE, default C:/Users/jonat/workspace/wt/sm179-run,
branch sm179-run, cd220759, committed and clean), unchanged: the entry that trained both starting models, Big two-head
with session inputs (SM187) and Big Instant-Only with session inputs (SM188) (it checks RWKV_DELETED_CARDS=neighbour,
then expertium_decay run / smoke / stop on the folder), after two guards: the environment's SM179_INPUTS equals the
folder's decay.json "sm198.inputs", and the run tree has no source edits.

  cd C:/Users/jonat/workspace/wt/sm179-run
  SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour python -X utf8 <this file> smoke|run|stop --out artifacts/small-model/sm198-big-io-pass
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
    want = json.loads((out / "decay.json").read_text())["sm198"]["inputs"]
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

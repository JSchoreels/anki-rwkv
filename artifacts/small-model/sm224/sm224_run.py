#!/usr/bin/env python
"""Separate recall and grade gradients (SM224): the trainer entry (SM204's sm204_run.py, reading decay.json
"sm224"). Runs `scripts/expertium_decay.py` of SM224's run tree SM179_CODE (wt/sm224-run, 45be9f41), unchanged, after
four guards: the folder lies in that run tree; the run tree is at the commit the folder was prepared for (decay.json
"sm224.tree_commit") and has no source edits; the environment's SM179_INPUTS equals the folder's "sm224.inputs".

  cd <run tree>
  SM179_CODE=<run tree> SM179_INPUTS=session python -X utf8 <this file> run|stop --out artifacts/small-model/<folder>
  SM179_CODE=<run tree> SM179_INPUTS=session python -X utf8 <this file> smoke --out artifacts/small-model/<folder>

`smoke` is expertium_decay.py's smoke (2 users in the trainer's smoke mode, on a scratch copy; the prepared folder is
never touched) that also prints what the trainer recorded for the arm's switch (result.json "instant_recall_kappa")
and the options it ran with, before the scratch copy is removed. Exit 0 only if the run completed and the recorded
kappa equals the folder's option (absent for the control check).
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

CODE = Path(os.environ.get("SM179_CODE", "C:/Users/jonat/workspace/wt/sm224-run")).resolve()


BASE = Path('C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v1/75299740cff05894ef42d7ad990666691efdd2da')
TIME = Path('C:/Users/jonat/workspace/anki-rwkv/artifacts/training-data/dq08-v1/93a7e8242690022d75943f67943901f81c556b0e')
assert BASE.is_dir() and TIME.is_dir()
for key in ('GPU_R01_SHARED_DATA_PATH','GPU_BATCH1_DATA_PATH'):
    if os.environ.get(key) and Path(os.environ[key]).resolve()!=BASE.resolve():
        raise ValueError('unfiltered override '+key)
os.environ['SM179_TIME_DATA'] = str(TIME)
os.environ['GPU_BATCH1_DATA_PATH'] = str(BASE)

def smoke(out, decay_mod):
    """expertium_decay.smoke, keeping the scratch result.json long enough to read the switch."""
    scratch = decay_mod.ROOT / "artifacts/small-model/smoke" / f"{out.name}-{os.getpid()}"
    scratch.mkdir(parents=True)
    decay = json.loads((out / "decay.json").read_text())
    decay_mod.atomic_json(scratch / "decay.json", decay)
    protocol = json.loads((out / "protocol.json").read_text())
    protocol.get("full_run", {}).pop("lr_resume", None)
    decay_mod.atomic_json(scratch / "protocol.json", protocol)
    started = time.perf_counter()
    code = decay_mod.run(scratch, smoke=True)
    rp = scratch / decay.get("model", decay_mod.MODEL) / decay["track"] / "result.json"
    r = json.loads(rp.read_text()) if rp.exists() else {}
    want = decay["options"].get("instant_recall_kappa")
    got = r.get("instant_recall_kappa")
    assert decay["options"]["training_seed"] == 2026
    ok = (r.get("options") or {}).get("training_seed") == 2026 and code == 0 and r.get("status") == "complete" and got == want and \
        (r.get("options") or {}).get("instant_recall_kappa") == want
    split = decay["options"]["split_recall_gradient"]
    ok = ok and r.get("split_recall_gradient") is split and r["options"]["split_recall_gradient"] is split and want==.2
    print(json.dumps({"split":split, "smoke": out.name, "cool_down_seed": (r.get("options") or {}).get("training_seed"), "exit": code, "status": r.get("status"), "updates": r.get("updates"),
                      "reviews": r.get("review_presentations"), "instant_recall_kappa_recorded": got,
                      "instant_recall_kappa_option": want, "curve_loss_weight": r.get("curve_loss_weight"),
                      "error": r.get("error"), "seconds": round(time.perf_counter() - started, 1), "ok": ok}), flush=True)
    if ok:
        shutil.rmtree(scratch, ignore_errors=True)
        return 0
    return code or 1


def main():
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    out = (out if out.is_absolute() else CODE / out).resolve()
    if out.parent != CODE / "artifacts" / "small-model":
        raise SystemExit(f"{out} is not a folder of the run tree {CODE}")
    info = json.loads((out / "decay.json").read_text())["sm224"]
    assert Path(json.loads((out/"protocol.json").read_text())["dataset_path"]).resolve()==BASE.resolve()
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
    from scripts import expertium_decay
    if argv[0] == "smoke":
        return smoke(out, expertium_decay)
    sys.argv = [str(CODE / "scripts" / "expertium_decay.py")] + argv
    return expertium_decay.main()


if __name__ == "__main__":
    sys.exit(main())

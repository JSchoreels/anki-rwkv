"""SM194 shared paths and helpers (CPU proofs, GPU smoke, report). Pattern of the free inputs screen (SM193)."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path("C:/Users/jonat/workspace/wt")
R = WT / "sm194-run"                       # run tree: SM193's 4ff6dd6e + the SM194 commit
R189 = WT / "sm189-run"                    # SM189's run tree (read only; the bit-for-bit reference)
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = WT / "sm194/work"
TRACK = "E89-F65e-F77a"
BASE = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/{TRACK}/master.pth"
BASE_SHA = "8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19"
RUN189 = "37b5561bce242e1eecec0bb0b1b01263a087b2db"
RUN193 = "4ff6dd6ee0af3a8c9064c702a07b399c565343fd"
BCTL = WT / "sm189/work/sm189-train/sm189-b-ctl"
S189 = WT / "sm189/artifacts/small-model/sm189"
MAX_REVIEWS = 81920
ARMS = {"b-create": "create", "b-sib": "sib"}
NEW = {"create": 4, "sib": 3}
DQ07 = {"b-ctl-ids64": "codes", "b-ctl-notes64": "notes"}
RECIPE = {"phase_a_users": 500, "phase_b_users": 5000, "max_reviews": 81920, "accum_users": 2, "lr_new": 0.0015,
          "lr_head": 0.00025, "lr_trunk": 0.00014, "picard": 3, "unroll": 2, "seed": 2025, "workers": 6,
          "memory_fraction": 0.8, "smoke": 0, "users": "", "log_every": 100, "arm": "ctl"}
CLEAN_ENV = ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
             "SM189_PICARD", "SM189_SOURCE", "SM189_WRITER_WEIGHTS", "SM193_INPUTS", "SM194_INPUTS", "SM194_IDS64")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_for(mode, base=None, ids64=""):
    """Environment of a process tree with SM179 session inputs, SM194 mode ('' = off) and SM194_IDS64 ('' = off)."""
    env = dict(base if base is not None else os.environ)
    for k in CLEAN_ENV:
        env.pop(k, None)
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0", "RWKV_NO_JIT": "1"})
    if mode:
        env["SM194_INPUTS"] = mode
    if ids64:
        env["SM194_IDS64"] = ids64
    return env


def setup(tree):
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    os.chdir(tree)
    import importlib
    return importlib.import_module("scripts.sm189_train")


def gate_users(seed=2025):
    import random
    tiers = json.loads((R / "artifacts" / "accuracy" / "tiers.json").read_text())
    users = list(tiers["tiers"]["gate"]["train_users"])
    random.Random(seed).shuffle(users)
    return users


def frame_of(user):
    """The trainer's / scorer's frame before apply_frame (e2s-query, deleted cards "neighbour"), helper columns on."""
    from scripts import compress_common as cc
    from scripts import sm31_inputs, sm71_leak
    data = cc.data_path()
    frame = sm31_inputs.load_frame(data, user, "e2s-query")
    frame, _ = sm71_leak.neutralise(frame, "neighbour", data, user)
    return frame

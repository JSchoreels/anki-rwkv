"""SM196 shared paths and helpers (CPU proofs, GPU smoke, report). Pattern of SM189 / SM193 / SM194."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path("C:/Users/jonat/workspace/wt")
R = WT / "sm196-run"                       # run tree: SM194's 1ad7cd22 + the two SM196 commits (opt-in)
R189 = WT / "sm189-run"                    # SM189's run tree (read only; the bit-for-bit reference)
RUN196 = "59e9cc574be15e320b1e3e1accddabb820a00991"
RUN189 = "37b5561bce242e1eecec0bb0b1b01263a087b2db"
RUN194 = "1ad7cd22bb4185650845429888673bf7c436f9ad"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = WT / "sm196/work"
LOCAL = Path("C:/Users/jonat/AppData/Local/anki-rwkv-donations/sm196")
PLAN = LOCAL / "plan.json"                 # slot -> [donor user, reviews]; per donor, stays local
TRACK = "E89-F65e-F77a"
BASE = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/{TRACK}/master.pth"
BASE_SHA = "8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19"
BCTL = WT / "sm189/work/sm189-train/sm189-b-ctl"
S189 = WT / "sm189/artifacts/small-model/sm189"
MAX_REVIEWS = 81920
N_SLOTS = 2500
PHASE_A = 250
ARMS = {"a-10k": "", "d-don": "plan"}
RECIPE = {"phase_a_users": PHASE_A, "phase_b_users": N_SLOTS, "max_reviews": 81920, "accum_users": 2,
          "lr_new": 0.0015, "lr_head": 0.00025, "lr_trunk": 0.00014, "picard": 3, "unroll": 2, "seed": 2025,
          "workers": 6, "memory_fraction": 0.8, "smoke": 0, "users": "", "log_every": 100, "arm": "ctl"}
CLEAN_ENV = ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
             "SM189_PICARD", "SM189_SOURCE", "SM189_WRITER_WEIGHTS", "SM193_INPUTS", "SM194_INPUTS", "SM194_IDS64",
             "SM179_TIME_DATA", "SM196_PLAN", "SM196_USER_LOG")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_for(plan=False, base=None, user_log=""):
    """Environment of a process tree with SM179 session inputs; plan = the donor plan (arm D)."""
    env = dict(base if base is not None else os.environ)
    for k in CLEAN_ENV:
        env.pop(k, None)
    env.update({"SM179_INPUTS": "session", "PYTORCH_JIT": "0", "RWKV_NO_JIT": "1"})
    if plan:
        env["SM196_PLAN"] = str(PLAN)
    if user_log:
        env["SM196_USER_LOG"] = str(user_log)
    return env


def setup(tree):
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    os.chdir(tree)
    import importlib
    return importlib.import_module("scripts.sm189_train")


def gate_users(seed=2025):
    tiers = json.loads((R / "artifacts" / "accuracy" / "tiers.json").read_text())
    users = list(tiers["tiers"]["gate"]["train_users"])
    random.Random(seed).shuffle(users)
    return users


def plan():
    return json.loads(PLAN.read_text(encoding="utf-8"))


def plan_sha(p=None):
    p = plan() if p is None else p
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()

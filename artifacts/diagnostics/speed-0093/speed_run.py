#!/usr/bin/env python
"""Speed checks 0093 (precision screen + F22 on the production cool-down path): prepare, smoke and run one arm.

Arms (all on the run tree wt/speed-run = cd220759, the SM183/SM185/SM207 trainer, unchanged):
  C  exact control: the production options of the source decay folder, nothing changed (track E89-F65e-F77a)
  T  TF32 allowed: torch.backends.cuda.matmul.allow_tf32 = cudnn.allow_tf32 = True and float32 matmul precision
     "high", set in this process before the trainer starts (track E89-F65e-F77a-TF32)
  A  BF16 autocast: the student forward + loss (CatchUp.loss) under torch.autocast("cuda", torch.bfloat16); backward
     and optimizer outside it (track E89-F65e-F77a-BF16AC). The child model already computes in BF16 (FP32 master);
     autocast moves the FP32 islands (DTYPE_EXCLUDE head linears w/s/d/k/p/ahead, GRU head, loss) and casts the
     autocast fp32-list ops.
  N  F22 ordinary execution: options["nondeterministic"] = true (torch.use_deterministic_algorithms(False), the
     existing opt-in read by scripts/expertium_decay.py; track E89-F65e-F77a-F22)
Every arm trains the first USERS (default 100) users of the source pass-2 cool-down (same start weights, optimizer
state, LR position, seeds, KD replay targets, carried state), so the control's updates must equal the source run's
first updates bit for bit (anchor) and every control replica must equal every other.

  python speed_run.py prepare --model tiny|small --arm C|T|A|N --block B   (CPU; idempotent)
  python speed_run.py smoke   --model ... --arm ...                        (GPU, ~1-2 min; scratch copy of block 1)
  python speed_run.py run     --model ... --arm ... --block B              (GPU; one timing run)
  python speed_run.py folder|case --model ... --arm ... --block B        (prints the folder / its case dir)
Env: SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour (checked), run from anywhere.
"""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(os.environ.get("SPEED_RUN", "C:/Users/jonat/workspace/wt/speed-run")).resolve()
CODE_COMMIT = "cd220759"
SOURCES = {"tiny": Path("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-th-ses-p2"),
           "small": Path("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm185-th-ses-p2")}
TRACK = "E89-F65e-F77a"
ARMS = {"C": TRACK, "T": TRACK + "-TF32", "A": TRACK + "-BF16AC", "N": TRACK + "-F22"}
USERS = int(os.environ.get("SPEED0093_USERS", "100"))


def folder(model, arm, block):
    return CODE / "artifacts" / "small-model" / f"speed0093-{model}-{arm}-b{block}"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(model, arm, block):
    out = folder(model, arm, block)
    if (out / "decay.json").exists():
        return out
    src = SOURCES[model]
    decay = json.loads((src / "decay.json").read_text())
    protocol = json.loads((src / "protocol.json").read_text())
    if decay["track"] != TRACK:
        raise SystemExit(f"{src} track {decay['track']} != {TRACK}")
    options = dict(decay["options"])
    if arm == "N":
        options["nondeterministic"] = True
    rows = protocol["rows"][:USERS]
    decay.update(track=ARMS[arm], options=options, training_users=len(rows),
                 training_reviews=sum(r["train_range"][1] - r["train_range"][0] for r in rows))
    decay["speed0093"] = {"arm": arm, "block": block, "model": model, "source_folder": str(src), "users": len(rows),
                          "tree_commit": CODE_COMMIT, "inputs": "session",
                          "source_master_sha256": decay.get("start_master_sha256"),
                          "precision": {"C": "production (BF16 child, FP32 master, matmul highest, TF32 off)",
                                        "T": "TF32 allowed (matmul + cuDNN), float32 matmul precision high",
                                        "A": "BF16 autocast over forward + loss",
                                        "N": "production precision, nondeterministic algorithms (F22)"}[arm]}
    full_run = dict(protocol["full_run"])
    full_run["control_dir"] = (out / "control").relative_to(CODE).as_posix()
    # A prefix of the source pass: same total and offset (same LR at every update); "segment" lets it end early (SM113).
    full_run["lr_resume"] = dict(full_run["lr_resume"], segment=True)
    protocol.update(rows=rows, full_run=full_run)
    out.mkdir(parents=True)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=1) + "\n")
    (out / "decay.json").write_text(json.dumps(decay, indent=1) + "\n")
    return out


def guards(out):
    decay = json.loads((out / "decay.json").read_text())
    info = decay["speed0093"]
    if os.environ.get("SM179_INPUTS", "") != info["inputs"]:
        raise SystemExit(f"SM179_INPUTS must be {info['inputs']!r}")
    if os.environ.get("RWKV_DELETED_CARDS", "") != "neighbour":
        raise SystemExit("RWKV_DELETED_CARDS must be 'neighbour'")
    for name in ("EXPERTIUM_END_TO_START", "SM11_INPUTS", "RWKV_NO_JIT"):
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


def apply_arm(arm):
    import torch
    if arm == "T":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    elif arm == "A":
        from scripts import expertium_options
        plain = expertium_options.CatchUp.loss

        def loss(self, *args, **kwargs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return plain(self, *args, **kwargs)
        expertium_options.CatchUp.loss = loss
    return {"allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "bf16_autocast": arm == "A"}


def main():
    ap = ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "smoke", "run", "folder", "case"))
    ap.add_argument("--model", choices=tuple(SOURCES), required=True)
    ap.add_argument("--arm", choices=tuple(ARMS), required=True)
    ap.add_argument("--block", type=int, default=1)
    a = ap.parse_args()
    if a.cmd in ("folder", "case"):
        out = folder(a.model, a.arm, a.block)
        print((out if a.cmd == "folder" else out / "expertium" / ARMS[a.arm]).as_posix())
        return 0
    if a.cmd == "prepare":
        print(prepare(a.model, a.arm, a.block).as_posix())
        return 0
    out = prepare(a.model, a.arm, 1 if a.cmd == "smoke" else a.block)
    guards(out)
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    from rwkv import extra_inputs
    if extra_inputs.MODE != "session":
        raise SystemExit(f"rwkv.extra_inputs.MODE {extra_inputs.MODE!r} != 'session'")
    from scripts import expertium_decay
    applied = apply_arm(a.arm)
    print(json.dumps({"speed0093": a.cmd, "model": a.model, "arm": a.arm, "block": a.block, "folder": out.as_posix(),
                      "applied": applied}), flush=True)
    if a.cmd == "smoke":
        return expertium_decay.smoke(out)
    (out / "arm.json").write_text(json.dumps({"arm": a.arm, "applied": applied, "pid": os.getpid()}, indent=1) + "\n")
    return expertium_decay.run(out)


if __name__ == "__main__":
    sys.exit(main())

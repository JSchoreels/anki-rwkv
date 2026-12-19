"""Compare synthetic resumed group settings against an uninterrupted analytic schedule."""
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace as Record

ROOT = Path(__file__).resolve().parents[1]
REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
MUON = "74ebe39f3ba167cf9306ba4f5c44984b3de027ea4d74b35183cbf405b0c89599"
N, STEPS = 579585986, 22006
PLAN = dict(decay_start=0.0, decay_end=1.0, shape="one_minus_sin", final=0.0)


def records(groups, **settings):
    return Record(param_groups=groups, **settings)


def definitions():
    """Only materialize rate arithmetic and group builders, with record-only constructors."""
    env = dict(math=math, Namespace=Record, HybridOptimizer=lambda a, m: (a, m),
               torch=Record(optim=Record(AdamW=records, Muon=records)))
    names = {"WEIGHT_DECAY", "WEIGHT_DECAY_CHANNEL_MIXER", "WEIGHT_DECAY_HEAD",
             "ADAMW_EPS", "ADAMW_BETAS", "MATRIX_GROUPS", "MUON_GROUPS", "PEAK_LR"}
    functions = {"get_optimizer", "is_lora_matrix", "get_hybrid_optimizer", "expertium_iter53",
                 "LearningRate", "decay_factor"}

    def member(node, name):
        item, = [n for n in node.body if getattr(n, "name", None) == name]
        return item

    for path in ("rwkv/train_rwkv.py", "scripts/expertium_options.py", "scripts/muon_optimizer.py"):
        tree = ast.parse(subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=ROOT))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in names for t in ast.walk(node.targets[0])
            ):
                ast.literal_eval(node.value)
            elif getattr(node, "name", None) in functions:
                pass
            elif getattr(node, "name", None) == "CatchUp":
                node = member(node, "learning_rate")
            elif getattr(node, "name", None) == "HybridOptimizer":
                step = member(node, "step")
                scale, = [n.value for n in ast.walk(step) if isinstance(n, ast.Assign)
                          and isinstance(n.value, ast.BinOp) and isinstance(n.value.op, ast.Mult)]
                env["scale"] = compile(ast.Expression(scale), path, "eval")
                continue
            else:
                continue
            exec(compile(ast.Module([node], []), path, "exec"), env)
    source = (ROOT / ".venv/Lib/site-packages/torch/optim/_muon.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == MUON
    adjust = member(ast.parse(source), "_adjust_lr")
    exec(compile("from __future__ import annotations\n" + ast.unparse(adjust), "_muon.py", "exec"), env)
    return Record(**env)


def build(api):
    names = ("time.weight", "channel_mixer.weight", "head.weight", "features2card.weight",
             "lora.weight", "bias")
    params = [(name, Record(dim=lambda: 2, squeeze=lambda: Record(shape=(16, 16)))) for name in names]
    adam, muon = api.expertium_iter53(Record(named_parameters=lambda: params))
    assert muon.adjust_lr_fn == "original" and muon.momentum == .95
    assert len(adam.param_groups) == 1 and len(muon.param_groups) == 5
    groups = adam.param_groups + muon.param_groups
    for group in groups:
        assert len(group.pop("params")) == 1
    return dict(groups=groups, updates=0, reviews=0, mode=muon.adjust_lr_fn)


def validate(state, index):
    assert (state["updates"], state["reviews"]) == (index * STEPS, index * N)
    assert state["mode"] == "original" and len(state["groups"]) == 6
    for j, g in enumerate(state["groups"]):
        assert g.get("lr_scale") == (.0025 / .0007 if j else None)
        assert g["weight_decay"] == (.01 / (.0025 / .0007) if 1 <= j <= 4 else 0)


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    api = definitions()
    state = build(api)
    rejected = 0
    shapes = [(16, 16), (64, 16), (16, 64), (32, 32), (32, 8)]
    for index in range(2):
        if index:
            state.update(updates=STEPS, reviews=N)
            encoded = json.dumps(state, allow_nan=False)
            state = json.loads(encoded)
            for key, value in (("updates", 0), ("reviews", N - 1), ("mode", "match_rms_adamw"),
                               ("lr_scale", 1), ("weight_decay", .01), ("lr_scale", None)):
                bad = json.loads(encoded)
                target = bad if key in bad else bad["groups"][1]
                if value is None:
                    del target[key]
                else:
                    target[key] = value
                try:
                    validate(bad, index)
                except AssertionError:
                    rejected += 1
                else:
                    raise AssertionError(f"Undetected fault in {key}")
        validate(state, index)
        run = Record(schedule=api.LearningRate(PLAN, 2 * N), reviews_offset=state["reviews"])
        for i in range(STEPS):
            before = i * N // STEPS
            base = api.learning_rate(run, i, state["updates"], before)
            expected = .0007 * min(1, (index * STEPS + i + 1) / 5) * (
                1 - math.sin(math.pi / 2 * ((index * N + before) / (2 * N))))
            assert abs(base - expected) < 1e-16
            for j, group in enumerate(state["groups"]):
                group["lr"] = base
                rate = eval(api.scale, {"group": group}) if j else group["lr"]
                peak_ratio = .0025 / .0007 if j else 1
                assert abs(rate - expected * peak_ratio) < 1e-16
                shrink = expected * .01 if 1 <= j <= 4 else 0
                assert abs(rate * group["weight_decay"] - shrink) < 1e-18
                if j:
                    rows, cols = shapes[j - 1]
                    adjusted = api._adjust_lr(rate, state["mode"], (rows, cols))
                    assert abs(adjusted - expected * peak_ratio * max(1, rows / cols)**.5) < 1e-16
            if index and not i:
                seam = dict(adamw=base, muon_before_aspect=rate)
    assert rejected == 6
    return dict(updates=2 * STEPS, groups=6, rejected=rejected, seam=seam)

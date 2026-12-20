"""Verify Tiny lapse checkpoint bytes using an independently checked receipt.

The caller supplies immutable file contents and trusted, arm-specific hashes.
Only the fixture below may run before successful paired completion.
"""
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

import check_sm240_schema as schema
from check_sm240_identity import SUPPORT, WEIGHT
from sm240_receipt import digest


EXPANDED = "e15b02a0f0c367e5020d1ceaccebc765880205d92f47db46c9f359341ff5bf79"


def verify(files, hashes):
    """Check all four files before loading any. Never reopen paths after hashing."""
    expected = dict(hashes)
    blobs = dict(files)
    require = schema.require
    require(blobs.keys() == expected.keys() == SUPPORT.keys(), "arm set")
    require(all(map(digest, expected.values())) and len(set(expected.values())) == 4,
            "checkpoint hashes")
    for arm, raw in blobs.items():
        require(type(raw) is bytes and sha256(raw).hexdigest() == expected[arm],
                "checkpoint bytes " + arm)
    checked = {}
    for arm, raw in blobs.items():
        state = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        require(type(state) in (dict, OrderedDict), "state dictionary")
        require(all(type(t) is torch.Tensor and t.device.type == "cpu"
                    and t.dtype == torch.float32 and t.layout == torch.strided
                    for t in state.values()), "dense CPU floats")
        arrays = {key: value.detach().numpy() for key, value in state.items()}
        require(schema.verify(arm, arrays) == EXPANDED, "expanded inventory")
        checked[arm] = expected[arm]
    return checked


def invented():
    # Read dimensions from the frozen storage-free template, never a saved model.
    tree = schema.layouts.guard(schema.TAG)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SM", "RWKV", "GPU_", "EXPERTIUM_", "PYTHONPATH"))}
    env.update(SM179_INPUTS="session", PYTORCH_JIT="0", RWKV_NO_JIT="1")
    p = subprocess.run([sys.executable, "-I", "-B", str(Path(schema.__file__).resolve()),
                        "template"], cwd=tree, env=env, text=True, capture_output=True, check=True)
    line, = [s for s in p.stdout.splitlines() if s.startswith("EXPANDED ")]
    entries = json.loads(line[len("EXPANDED "):])["entries"]
    for arm, columns in zip("ABCD", [[], [98, 99, 100], [101], [102, 103, 104]]):
        state = OrderedDict((key, torch.zeros(row[0])) for key, row in entries.items())
        state[WEIGHT][0, columns] = 0.125
        state["features2card.0.bias"].fill_(1)
        yield arm, state


def serialize(state):
    buffer = BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def check():
    torch.set_num_threads(1)
    states = dict(invented())
    valid = {arm: serialize(state) for arm, state in states.items()}
    frozen = {arm: sha256(raw).hexdigest() for arm, raw in valid.items()}
    assert verify(valid, frozen) == frozen
    changed = states["D"].copy()
    a, b = "features2card.0.bias", "features2card.2.bias"
    assert changed[a].shape == changed[b].shape and not torch.equal(changed[a], changed[b])
    changed[a], changed[b] = changed[b], changed[a]
    altered = serialize(changed)
    assert altered != valid["D"]
    swapped = dict(valid, A=valid["B"], B=valid["A"])
    faults = {
        "swapped": swapped,
        "truncated": dict(valid, D=valid["D"][:-1]),
        "equal_shape": dict(valid, D=altered),
        "missing": {k: v for k, v in valid.items() if k != "A"},
        "extra": dict(valid, E=valid["A"]),
        "mutable": dict(valid, D=bytearray(valid["D"])),
    }
    with patch.object(torch, "load", side_effect=AssertionError("premature decode")):
        for name, files in faults.items():
            try:
                verify(files, frozen)
            except ValueError:
                continue
            raise AssertionError(name)
    # Even consistent relabeling of both content and digest must fail arm identity.
    try:
        verify(swapped, dict(frozen, A=frozen["B"], B=frozen["A"]))
    except ValueError as exc:
        assert str(exc) == "incorrect learned columns"
    else:
        raise AssertionError("relabeled arms")
    assert not torch.cuda.is_initialized()
    return dict(synthetic=True, arms=list(valid), before_decode=list(faults),
                relabeled_rejected=True, expanded=EXPANDED)

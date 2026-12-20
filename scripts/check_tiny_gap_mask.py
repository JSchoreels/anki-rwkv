"""Synthetic Tiny mask comparison. Exit at the encoder input before inference."""
from pathlib import Path
import os
import subprocess
import sys

REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
BASE = "w64-c1-d2p1u1"
MASKS = {
    "control": [22, 24, 25, 26, 27, 28, 29],
    "history": [22, 24, 25, 26, 27],
    "gap": [22, 25, 26, 27, 28, 29],
    "both": [22, 25, 26, 27],
}


def verify_tree(tree):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args], text=True).strip()

    assert git("rev-parse", "HEAD") == REV
    assert not git("status", "--porcelain", "--", "scripts", "rwkv", "expertium")


def check(tree):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify_tree(tree)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    sys.path.insert(0, str(tree))
    import torch
    from expertium import variants
    from rwkv import data_processing

    torch.set_num_threads(1)
    torch.manual_seed(2026)
    assert not torch.cuda.is_initialized()
    assert Path(variants.__file__).resolve().is_relative_to(tree)
    assert list(data_processing.CARD_FEATURE_COLUMNS)[24:] == [
        "sm179_gap", "sm179_n10", "sm179_n60", "sm179_sess_min",
        "sm179_sess_pos", "sm179_sess_again",
    ]
    # Two distinct nonzero rows stand in for query and update. They carry
    # identical session features. No historical feature builder is invoked.
    rows = torch.arange(1, 197, dtype=torch.float32).reshape(2, 98)
    rows[1, 24:30] = rows[0, 24:30]
    original = rows.clone()
    state = variants.build(BASE).state_dict()

    class Captured(Exception):
        pass

    def capture(mask, recurrent):
        spec = BASE if mask is None else dict(base=BASE, zero_features=mask)
        model = variants.build(spec, rnn=recurrent)
        assert Path(sys.modules[type(model).__module__].__file__).resolve().is_relative_to(tree)
        assert model.card_features_dim == 98
        assert sum(p.numel() for p in model.parameters()) == 185825
        model.load_state_dict(state, strict=True)
        seen = []

        def intercept(_module, args):
            seen.append(args[0].detach().clone())
            raise Captured

        hook = model.features2card.register_forward_pre_hook(intercept)
        try:
            if recurrent:
                model.step(rows, {})
            else:
                model.forward_batch_variant(rows, [], [], [], [], 2)
        except Captured:
            assert torch.equal(rows, original)
        else:
            raise AssertionError("Encoder hook missed")
        finally:
            hook.remove()
        result, = seen
        return result

    def expected(mask):
        result = original.clone()
        result[:, mask] = 0
        return result

    rejected = pairs = 0
    for recurrent in (False, True):
        actual = {k: capture(m, recurrent) for k, m in MASKS.items()}
        for name, mask in MASKS.items():
            assert torch.equal(actual[name], expected(mask))
        bare = capture(None, recurrent)
        assert torch.equal(bare, expected([22]))
        for arm, control, other in (("gap", "control", "both"), ("both", "history", "gap")):
            different = actual[arm] != actual[control]
            assert different.sum().item() == 2 and different[:, 24].all().item()
            pairs += 1
            omitted = capture(MASKS[arm][1:], recurrent)
            assert torch.equal(omitted, expected(MASKS[arm][1:]))
            for wrong in (bare, actual[other], omitted):
                assert not torch.equal(wrong, expected(MASKS[arm]))
                rejected += 1
    assert not torch.cuda.is_initialized()
    verify_tree(tree)
    return dict(pairs=pairs, rejected=rejected, columns=98, parameters=185825, revision=REV)

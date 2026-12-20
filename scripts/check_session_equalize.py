"""Trace pinned FSRS membership on invented rows without reading or writing caches."""
from abc import ABC, abstractmethod
import argparse
import ast
import hashlib
from itertools import accumulate
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple, cast


ROOT = Path(__file__).resolve().parents[1]
REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
PIN = "c7f415b6f37c6f8c448530c3d10c9c4f0a956cca899d05b7dc83f04fee416403"
DEFS = {
    "config.py": ["create_parser"],
    "utils.py": ["cum_concat", "count_lapse", "get_bin"],
    "features/base.py": ["BaseFeatureEngineer"],
    "features/fsrs_engineer.py": ["FSRSFeatureEngineer"],
    "features/factory.py": ["create_feature_engineer"],
    "features/create_features.py": ["create_features", "_create_features_standard"],
}
LABELS = "rwkv/find_equalize_test_reviews.py"
PREPARE = "scripts/run_full_training.py"


def compile_sources():
    """Only definitions and the pure membership block, never the label store."""
    digest = hashlib.sha256()
    files = {}
    for path in [*DEFS, LABELS, PREPARE]:
        data = subprocess.check_output(["git", "show", REV + ":" + path], cwd=ROOT)
        digest.update(path.encode() + b"\0" + hashlib.sha256(data).digest())
        files[path] = data
    if digest.hexdigest() != PIN:
        raise ValueError("Source drift")
    assert b'ALGO = "FSRS-6"\\nSHORT = true\\nSECS = true' in files[PREPARE]
    code = []
    for path, names in DEFS.items():
        nodes = [n for n in ast.parse(files[path]).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        assert sorted(n.name for n in nodes) == sorted(names)
        code.append(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"))
    process, = [f for f in ast.parse(files[LABELS]).body
                if isinstance(f, ast.FunctionDef) and f.name == "process"]
    selected = [s for s in process.body if 66 <= s.lineno and s.end_lineno <= 90]
    assert selected[0].lineno == 66 and selected[-1].end_lineno == 90
    return code, compile(ast.Module(body=selected, type_ignores=[]), LABELS, "exec")


def invented(n):
    # Two cards interleaved in the input, plus an invalid grade and a zero interval.
    # In the longest case card 9 hits the original per-card limit.
    rows = [(9, 3, 0), (2, 1, 0), (9, 5, 10), (9, 3, 0)]
    rows += [(9 if n == 132 or i % 2 else 2, i % 4 + 1, 86400 if i % 3 else 30)
             for i in range(n)]
    return [dict(card_id=c, rating=r, elapsed_seconds=s, elapsed_days=s // 86400,
                 day_offset=i, source_id=10001 + i * 7) for i, (c, r, s) in enumerate(rows)]


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import TimeSeriesSplit

    torch.set_num_threads(1)
    definitions, membership = compile_sources()
    scope = dict(globals(), pd=pd, np=np, torch=torch, Config=SimpleNamespace)
    for code in definitions:
        exec(code, scope)
    args = scope["create_parser"]().parse_args([])
    assert (args.max_seq_len, args.two_buttons, args.equalize_test_with_non_secs) == (64, False, False)
    config = SimpleNamespace(model_name="FSRS-6", include_short_term=True, use_secs_intervals=True,
                             max_seq_len=args.max_seq_len, two_buttons=args.two_buttons,
                             equalize_test_with_non_secs=args.equalize_test_with_non_secs)
    cases = (6, 7, 11, 12, 17, 18, 19, 29, 30, 31, 132)
    mapped = []
    for n in cases:
        raw = invented(n)
        df = scope["create_features"](pd.DataFrame(raw), config)
        size = min(n, 126)
        expected = list(range(5, 5 + size))
        assert df.review_th.tolist() == expected
        assert df.source_id.tolist() == [raw[i-1]["source_id"] for i in expected]
        folds = []

        def observe(**kwargs):
            assert kwargs == {"n_splits": 5}

            def split(frame):
                for train, test in TimeSeriesSplit(**kwargs).split(frame):
                    folds.append((train.tolist(), test.tolist()))
                    yield train, test
            return SimpleNamespace(split=split)

        env = dict(scope, df=df, TimeSeriesSplit=observe)
        exec(membership, env)
        width = size // 6
        start = size - 5 * width
        assert len(folds) == 5
        for fold, (train, test) in enumerate(folds):
            edge = start + fold * width
            assert train == list(range(edge)) and test == list(range(edge, edge + width))
        keys = env["review_ths_tensor"].tolist()
        assert keys == expected[start:] and len(keys) == len(set(keys))
        assert len(env["rmse_bins_tensor"]) == len(keys)
        mapped.append([(i, raw[i-1]["source_id"]) for i in keys])
    return dict(cases=len(mapped), folds=len(mapped)*5, selected=sum(map(len, mapped)),
                mappings=mapped, source=PIN, real_membership=None)

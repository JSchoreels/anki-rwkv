"""In-memory cache provenance on invented histories. Never open a label database."""
import ast
from copy import deepcopy
from hashlib import sha1, sha256
from io import BytesIO
import subprocess
from types import SimpleNamespace

import check_session_equalize as generator
from check_session_evidence import reject, require
from check_session_issuer import GATES, issue
from check_session_roster import historical_order
from check_session_split import PIN, digest

SERIALIZER = "fbba17def0b37eca6d11a5cba7e33c8e948116e6"


def issued():
    ids = list(range(1000, 2000))
    counts = {i: i for i in ids}
    split = dict(quick=ids[:300], validation=ids, counts=counts)
    tier = dict(screen=ids)
    subset = historical_order(ids, counts, set())[:3]
    sources = {k: dict(synthetic=True, kind=k, revision=PIN, ids=[i, i+1])
               for k, i in zip(GATES, [10, 20], strict=True)}
    pins = dict(revision=PIN, sources={k: digest(v) for k, v in sources.items()},
                roster=dict(split=digest(split), tier=digest(tier), subset=digest(subset)))

    def select(others, sizes, groups, seed):
        require(groups == {"extra": 700, "rest": 0} and seed == 20261015)
        return dict(extra=others)

    return subset, issue(split, tier, subset, sources, pins, select)


def writer(torch):
    src = subprocess.check_output(["git", "show", PIN + ":rwkv/utils.py"], cwd=generator.ROOT)
    require(PIN == generator.REV)
    require(sha1(b"blob " + str(len(src)).encode() + b"\0" + src).hexdigest() == SERIALIZER)
    fn, = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "save_tensor"]
    env = dict(torch=torch, BytesIO=BytesIO)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), SERIALIZER, "exec"), env)
    return env["save_tensor"]


def seal(context, pair):
    names = [str(context["user"]) + suffix for suffix in ("_review_ths", "_rmse_bins")]
    require(set(pair) == set(names) and all(type(pair[k]) is bytes and pair[k] for k in names))
    return dict(context=digest(context), blobs={k: sha256(pair[k]).hexdigest() for k in names})


def accept(current, pair, record, trusted):
    """The issuer pins the original manifest outside the cache. Never trust a self-reported digest."""
    require(digest(record) == trusted and seal(current, pair) == record)
    return True


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import TimeSeriesSplit

    torch.set_num_threads(1)
    users, evidence = issued()
    save = writer(torch)
    definitions, membership = generator.compile_sources()
    scope = dict(vars(generator), pd=pd, np=np, torch=torch, Config=SimpleNamespace)
    for code in definitions:
        exec(code, scope)
    defaults = scope["create_parser"]().parse_args([])
    options = dict(model_name="FSRS-6", include_short_term=True, use_secs_intervals=True,
                   max_seq_len=defaults.max_seq_len, two_buttons=defaults.two_buttons,
                   equalize_test_with_non_secs=defaults.equalize_test_with_non_secs)
    assert (options["max_seq_len"], options["two_buttons"], options["equalize_test_with_non_secs"]) == (64, False, False)
    stale = altered = selected = 0
    for user, n in zip(users, (13, 24, 37), strict=True):
        raw = generator.invented(n)
        df = scope["create_features"](pd.DataFrame(raw), SimpleNamespace(**options))
        env = dict(scope, df=df, TimeSeriesSplit=TimeSeriesSplit)
        exec(membership, env)
        ids, bins = env["review_ths_tensor"], env["rmse_bins_tensor"]
        width = n // 6
        folds = [(n - j*width, n - (j-1)*width) for j in range(5, 0, -1)]
        assert ids.tolist() == list(range(5 + folds[0][0], 5+n))
        assert ids.dtype == bins.dtype == torch.int32 and ids.shape == bins.shape
        # The generator assigns local integers by iterating a set. Keep the actual
        # mapping, not just the set of occupied integers or its cardinality.
        mapping = [list(map(float, key)) for key in sorted(env["bins_ind"], key=env["bins_ind"].get)]
        assert len(mapping) >= 2
        for review, index in zip(ids.tolist(), bins.tolist(), strict=True):
            assert mapping[index] == list(map(float, scope["get_bin"](df.iloc[review-5].copy())))
        selected += len(ids)
        context = dict(user=user, role="synthetic-screen", revision=PIN, generator=generator.PIN,
                       serializer=SERIALIZER, issuer=evidence, raw=raw, options=options,
                       folds=folds, bin_map=mapping, keys=[[i, raw[i-1]["source_id"]] for i in ids.tolist()])
        pair = {}
        sink = SimpleNamespace(put=lambda k, v: pair.__setitem__(k.decode(), v))
        save(sink, f"{user}_review_ths", ids)
        save(sink, f"{user}_rmse_bins", bins)
        record = seal(context, pair)
        trust = digest(record)
        assert accept(deepcopy(context), pair.copy(), deepcopy(record), trust)

        # Both values are still present and the lengths of both sequences are unchanged.
        for fault in ("order", "grade", "fold", "args", "role", "map", "raw_id",
                      "key", "generator", "issuer", "revision", "user"):
            changed = deepcopy(context)
            if fault == "order":
                changed["raw"][:2] = reversed(changed["raw"][:2])
            elif fault == "grade":
                changed["raw"][-1]["rating"] = 1 + raw[-1]["rating"] % 4
            elif fault == "fold":
                changed["folds"][0] = (folds[0][0]+1, folds[0][1]+1)
            elif fault == "args":
                changed["options"]["two_buttons"] = True
            elif fault == "role":
                changed["role"] = "synthetic-control"
            elif fault == "map":
                changed["bin_map"][:2] = reversed(mapping[:2])
            elif fault == "raw_id":
                changed["raw"][-1]["source_id"] += 1
            elif fault == "key":
                changed["keys"][0][1] += 1
            elif fault == "issuer":
                changed["issuer"]["bindings"]["training_disjoint"] = "wrong"
            elif fault == "user":
                changed["user"] += 1
            else:
                changed[fault] = "changed"
            assert digest(changed) != digest(context)
            reject(accept, changed, pair, record, trust)
            stale += 1

        # A writer can replace a label vector and its self-reported hash together.
        # Only the external reference stays fixed. Never deserialize offered bytes.
        for suffix, vector in (("_review_ths", ids), ("_rmse_bins", bins)):
            key = str(user) + suffix
            original = pair[key]
            save(sink, key, vector + 1)
            assert pair[key] != original
            reject(accept, context, pair, record, trust)
            reject(accept, context, pair, seal(context, pair), trust)
            del pair[key]
            reject(accept, context, pair, record, trust)
            pair[key] = original
            altered += 3
        a, b = pair
        reject(accept, context, {a: pair[b], b: pair[a]}, record, trust)
        altered += 1
        assert accept(context, pair, record, trust)
    return dict(histories=len(users), folds=5*len(users), selected=selected, stale=stale,
                altered=altered, real_membership=None)

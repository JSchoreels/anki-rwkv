"""Isolate the historical Gram cutoff on invented CPU matrices."""
import math
import os

from check_session_factor_codec import definitions

CUTOFF = 1e-5
MODES = ("raw", "q6", "q8")


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU and assertions required")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = definitions(torch)
    assert env["SOLVE_DTYPE"] == torch.float32
    assert env["KEEP_TOL"] == {torch.float32: CUTOFF, torch.float64: 1e-12}
    env["KEEP_TOL"] = dict.fromkeys((torch.float32, torch.float64), CUTOFF)

    # For columns (1,t) and (1,-t) with t in [0,1], the normalized Gram
    # eigenvalues are 2/(1+t²) and 2t²/(1+t²). Use the same FP32 input
    # for both solves. The exact ratio is t² for the represented input.
    offsets = range(-200, 201)
    t = torch.tensor([0., 1.] + [math.sqrt(CUTOFF * (1 + k / 10000)) for k in offsets],
                     dtype=torch.float32, device="cpu")
    n = len(t)
    ratio = [x * x for x in t.tolist()]
    assert all(x < y for x, y in zip(ratio[2:], ratio[3:]))
    assert ratio[2] < CUTOFF < ratio[-1]
    exact = [1 + (x > CUTOFF) for x in ratio]
    basis = torch.ones(n, 1, 2, 2, device="cpu", dtype=torch.float32)
    basis[:, 0, 1, 0] = t
    basis[:, 0, 1, 1] = -t
    state = torch.zeros_like(basis)
    state[:, 0, 0, 0] = 2
    state[1:, 0, 1, 1] = 1  # duplicate control has rank-one state
    target = state.double()
    denom = target.flatten(1).norm(dim=1)
    quant = env["quant_vectors"]
    runs = {}
    for label, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
        env["SOLVE_DTYPE"] = dtype
        left, right = env["lowrank_factors"](state, basis, 2)
        assert left.dtype == right.dtype == torch.float32
        assert left.device.type == right.device.type == "cpu"
        ranks = (right.abs().amax(dim=-1) > 0).sum(dim=-1).flatten().tolist()
        assert ranks[:2] == [1, 2] and set(ranks) == {1, 2}
        assert ranks[2] == 1 and ranks[-1] == 2
        if dtype == torch.float64:
            assert ranks == exact
        errors = {}
        for mode, limit in zip(MODES, (None, 31, 127), strict=True):
            l = left if limit is None else quant(left, -2, limit)
            r = right if limit is None else quant(right, -1, limit)
            error = ((l.double() @ r.double() - target).flatten(1).norm(dim=1) / denom)
            assert torch.isfinite(error).all() and max(error[:2].tolist()) < (1e-5 if not limit else .003)
            errors[mode] = error.tolist()
        runs[label] = ranks, errors

    def describe(i):
        return dict(offset=i - 202, ratio=ratio[i], exact_rank=exact[i],
                    ideal_error=0. if exact[i] == 2 else 1 / math.sqrt(5),
                    **{name: dict(rank=ranks[i], **{k: v[i] for k, v in errors.items()})
                       for name, (ranks, errors) in runs.items()})

    differs = [i for i in range(2, n) if runs["fp32"][0][i] != runs["fp64"][0][i]]
    worst = {name: {k: max(v[2:]) for k, v in errors.items()} for name, (_, errors) in runs.items()}
    assert not torch.cuda.is_initialized()
    return dict(controls=2, points=n - 2, cutoff=CUTOFF, divergent=len(differs),
                first=describe(differs[0]) if differs else None, worst=worst,
                parity_blocked=bool(differs), device_tested=False)

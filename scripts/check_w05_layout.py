"""Tiny backward layout inventory. CPU storage probes and shape-only byte counts."""
import torch

from check_w03_route import PIN, read


def source_contract():
    contracts = {
        "scripts/gpu_r01_training.py": (
            "nvrtc.set_checkpoint_length(32)", "set_max_timesteps(4 * chunk_reviews)",
            'row_tiled_backend(rows=options["row_tiles_exact"], tile=32, exact=True,'),
        "scripts/gpu_row_tiles.py": (
            "nvrtc.module, nvrtc.launch = module, launch", "nvrtc.state_module = state_module",
            "nvrtc.set_checkpoint_length(tile)"),
        "rwkv/model/nvrtc.py": (
            "torch.float32 if i == 3 else r.dtype", "not x.is_contiguous()",
            "skip.dtype != torch.bool", "if not skip.is_contiguous():",
            "checkpoints = (t + _checkpoint_length - 1) // _checkpoint_length",
            "states = torch.empty((b, checkpoints, h, k, k), device=r.device, dtype=torch.float32)",
            "final = torch.empty((b, h, k, k), device=r.device, dtype=torch.float32)",
            "grad = grad.contiguous()", "gradients = tuple(torch.empty_like(x) for x in inputs)"),
        "rwkv/model/wkv_state.py": (
            "state0.detach().float().contiguous()", "ctx.mark_non_differentiable(final)",
            "nvrtc.backward(r, k, v, w, a, kd, skip, checkpoints, grad_out)"),
        "expertium/model/rwkv_model.py": (
            "RWKV7_WKV.apply", "ExactGroupNorm.apply(out_BTHK.view(B * T, C)"),
        "scripts/state_carry_train.py": (
            "state0 = init[2]", "state0 = torch.zeros(B, H, K, K, dtype=torch.float32",
            "ExactGroupNorm.apply(out_BTHK.view(B * T, C)"),
        "rwkv/model/exact_group_norm.py": (
            "not x.is_contiguous()", "grad = grad.contiguous()", "if N <= 128:",
            "[True, True, True]", "[True, False, False]", "if C != 32:",
            "partial = torch.empty((2, 32, C), device=x.device, dtype=torch.float32)",
            "dgamma = torch.empty(C, device=x.device, dtype=x.dtype)",
            "dbeta = torch.empty(C, device=x.device, dtype=x.dtype)"),
    }
    for path, terms in contracts.items():
        source = read(path)
        for term in terms:
            assert term in source, (path, term)
    return len(contracts)


def probe(dtype):
    def aliases(a, b):
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()

    strides = {}
    for key, shape, kind in [
        ("recurrence", (1, 5, 4, 16), dtype), ("norm", (5, 64), dtype),
        ("skip", (2, 5), torch.bool), ("state", (1, 4, 16, 16), dtype),
    ]:
        padded = torch.empty((*shape[:-1], shape[-1] + 1), dtype=kind)[..., :-1]
        packed = padded.contiguous()
        assert not padded.is_contiguous() and packed.is_contiguous()
        assert not aliases(padded, packed) and aliases(packed, packed.contiguous())
        strides[key] = [list(t.stride()) for t in (padded, packed)]
        if key == "skip":
            # A single row ignores leading padding and needs no copy.
            assert padded[:1].is_contiguous() and aliases(padded, padded[:1].contiguous())
        if key == "recurrence":
            flat = packed.view(5, 64)
            assert flat.stride() == (64, 1) and aliases(flat, packed)
            try:
                padded.view(5, 64)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Unexpected zero-copy flatten")
        if key == "state":
            for src in (packed, padded):
                cast = src.detach().float()
                out = cast.contiguous()
                assert aliases(src, cast) == (kind == torch.float32)
                assert aliases(cast, out) == cast.is_contiguous()
                assert aliases(src, out) == (kind == torch.float32 and src.is_contiguous())
                strides["state_cast" if src is packed else "padded_state_cast"] = list(cast.stride())
    return strides


def inventory(n, dtype):
    def size(shape, kind):
        t = torch.empty(shape, device="meta", dtype=kind)
        assert t.is_contiguous()
        return t.numel() * t.element_size()

    fp = torch.float32
    activation = size((1, n, 4, 16), dtype)
    inputs = [size((1, n, 4, 16), fp if i == 3 else dtype) for i in range(6)]
    tiles = (n + 31) // 32
    state = size((1, 4, 16, 16), fp)
    checkpoints = size((1, tiles, 4, 16, 16), fp)
    assert checkpoints == tiles * 4096 and state == 4096
    assert sum(inputs) == 5 * activation + n * 256
    assert size((n, 64), dtype) == activation
    return dict(rows=n, dtype=str(dtype), tiles=tiles, tail=n % 32,
                checkpoints=checkpoints, six_gradients=sum(inputs),
                output=activation, skip=size((1, n), torch.bool),
                fresh_final=0, carried_final=state, carried_initial=state,
                padded_norm_grad_copy=activation, padded_recurrence_grad_copy=activation,
                exact_partial=size((2, 32, 64), fp) if n > 128 else 0,
                wide_affine_outputs=2 * size((64,), dtype) if n > 128 else 0)


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    sources = source_contract()
    cases, strides = [], {}
    for dtype in (torch.float32, torch.bfloat16):
        strides[str(dtype)] = probe(dtype)
        rows = [inventory(n, dtype) for n in (128, 129, 65516)]
        assert [r["exact_partial"] for r in rows] == [0, 16384, 16384]
        assert [r["tiles"] for r in rows] == [4, 5, 2048]
        assert [r["tail"] for r in rows] == [0, 1, 12]
        cases.extend(rows)
    return dict(source=PIN, files=sources, strides=strides, cases=cases)


if __name__ == "__main__":
    print(check())

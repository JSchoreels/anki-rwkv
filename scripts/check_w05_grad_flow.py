"""Trace two explicit backward conversions on invented carried Tiny CPU tensors."""
import torch
from torch.nn import functional as F

from check_w03_route import PIN, read


def contract():
    terms = {
        "scripts/state_carry_train.py": (
            "out_BTHK, state_T = wkv_state(",
            "ExactGroupNorm.apply(out_BTHK.view(B * T, C)",
            "bonus_products = r_BTHK * tm.bonus * k_BTHK",
            "bonus_BTC = (bonus_products.sum(dim=-1, keepdim=True) * v_BTHK).view(B, T, C)",
            "gated = g_BTC * (out_BTC + bonus_BTC)",
            "x_out = in_BTC + tm.dropout(tm.W_o(gated))"),
        "expertium/model/rwkv_model.py": (
            "self.W_o = torch.nn.Linear(config.d_model, config.d_model, bias=False)",
            "config.n_heads, config.d_model, eps=64e-5"),
        "rwkv/model/exact_group_norm.py": (
            "grad = grad.contiguous()", "if N <= 128:", "native_group_norm_backward("),
        "rwkv/model/wkv_state.py": (
            "nvrtc.backward(r, k, v, w, a, kd, skip, checkpoints, grad_out)",),
        "rwkv/model/nvrtc.py": (
            "def backward(r, k, v, w, a, kd, skip, states, grad):", "grad = grad.contiguous()"),
    }
    for path, anchors in terms.items():
        source = read(path)
        for anchor in anchors:
            assert anchor in source, (path, anchor)
    return len(terms)


def padded(t):
    base = t.new_empty((*t.shape[:-1], t.shape[-1] + 1))
    view = base[..., :-1]
    view.copy_(t)
    assert not view.is_contiguous() and torch.equal(view, t)
    return view


def observe(trace, name, convert):
    def hook(grad):
        assert name not in trace and grad.device.type == "cpu"
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad)
        packed = grad.contiguous() if convert else grad
        shared = packed.untyped_storage().data_ptr() == grad.untyped_storage().data_ptr()
        if convert:
            assert shared == grad.is_contiguous() and packed.is_contiguous()
            assert torch.equal(grad, packed)
        trace[name] = dict(stride=list(grad.stride()), packed_stride=list(packed.stride()),
                           shared=shared, copied=0 if shared else packed.numel() * packed.element_size())
        return packed
    return hook


def probe(n, dtype):
    gen = torch.Generator(device="cpu").manual_seed(20261220 + n)

    def sample(*shape):
        return (torch.randn(shape, generator=gen, device="cpu") * 0.125).to(dtype)

    shape = (1, n, 4, 16)
    upstream = sample(1, n, 64)
    values = [sample(*shape) for _ in range(4)]
    values += [sample(1, 1, 4, 16), sample(1, n, 64), sample(64, 64), sample(64), sample(64)]
    traces = {}
    reference = None
    for layout, dy in (("packed", upstream), ("padded", padded(upstream))):
        x, r, k, v, bonus, g, proj, weight, bias = inputs = [
            t.detach().requires_grad_() for t in values]
        # Start at the carried recurrence output. Only model the gradient layout
        # at its input to backward. No recurrent kernel or parameter update.
        norm = F.group_norm(x.view(n, 64), 4, weight, bias, 64e-5)
        extra = ((r * bonus * k).sum(dim=-1, keepdim=True) * v).view(1, n, 64)
        gated = g * (norm.view(1, n, 64) + extra)
        projected = F.linear(gated, proj)
        out = projected + torch.zeros_like(projected)  # fixed residual, no dropout
        trace = traces[layout] = {}
        for name, tensor in (("output", out), ("projection", projected), ("gate", gated),
                             ("bonus", extra), ("norm", norm), ("recurrence", x)):
            tensor.register_hook(observe(trace, name, name in ("norm", "recurrence")))
        grads = torch.autograd.grad(out, inputs, grad_outputs=dy)
        assert len(trace) == 6 and all(torch.isfinite(t).all() for t in grads)
        if reference is None:
            reference = grads
        else:
            assert all(torch.equal(a, b) for a, b in zip(grads, reference, strict=True))
    # Deliver gradients directly so intervening operations cannot repack them.
    controls = traces["controls"] = {}
    for name, dims in (("norm", (n, 64)), ("recurrence", shape)):
        leaf = sample(*dims).requires_grad_()
        target = leaf.view_as(leaf)
        target.register_hook(observe(controls, name, True))
        direct = padded(sample(*dims))
        grad, = torch.autograd.grad(target, leaf, grad_outputs=direct)
        assert torch.equal(grad, direct) and grad.is_contiguous()
        assert controls[name]["copied"] == n * 64 * direct.element_size()
    return dict(rows=n, dtype=str(dtype), traces=traces)


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    paths = contract()
    cases = [probe(n, dt) for n in (128, 129, 140) for dt in (torch.float32, torch.bfloat16)]
    return dict(pin=PIN, paths=paths, torch=str(torch.__version__), cases=cases)

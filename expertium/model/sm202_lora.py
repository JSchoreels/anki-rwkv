"""SM202: wider a / d / g adapters in the card:0 and note:0 time mixers (Logic's r16cn, Anki RWKV Discord, EXP-020).

Two layouts of the same function, both opt-in (nothing here is imported on a default path):

- **merged** (what ships and what the scorer reads): the stock modules built with a larger rank, i.e. the preset
  suffix `-r{R}cn` of expertium.variants (e.g. `w64-c1-d2p1u1-r16cn`): `a_lora_simple.A.weight` [R, C],
  `a_lora_simple.B_and_lamb.weight` [C, R], the same for `d_lora_mlp`, `lora_A_g.weight` [R, C], `lora_B_g.weight`
  [C, R]. Standard keys, so a stock rank-4 model refuses such a checkpoint with a shape error (never silently).
- **split** (training only, `install_split`): the stock rank-4 modules stay as they are and the R - 4 new ranks are
  separate parameters under new keys (`A_x.weight`, `B_x.weight`, `weight_x`), added as a second term:

      a = sigmoid(B4 A4 x + bias + Bx Ax x)        d: B4 tanh(A4 x) + bias + Bx tanh(Ax x)
      g = B4 sigmoid(A4 x) + Bx sigmoid(Ax x)

  The rank-4 term is computed by exactly the stock calls on exactly the stock tensors, so with Bx = 0 the extra term is
  an exact zero and the model is the base model bit for bit (step 0). The new ranks can take their own learning rate.

Init of the new ranks (Logic's function-preserving warm start, `exp018_ep16_warm_lab._load_r16cnu_function_preserving`):
input side (Ax, the gate's Ax) N(0, 0.01^2) from a fixed generator, output side (Bx) exactly zero, for a, d and g.
`merged_state_dict` / `split_state_dict` convert between the layouts (concatenation along the rank axis).
"""
import torch
import torch.nn.functional as F

STREAMS = ("card_id", "note_id")     # layer 0 of each (both streams have one layer in six-layer Tiny)
BASE_RANK = 4


class SplitLoraSimple(torch.nn.Module):
    """LoraSimple (B_and_lamb(A(x))) + Bx(Ax(x)); the a adapter."""

    def __init__(self, base, extra):
        super().__init__()
        self.A, self.B_and_lamb = base.A, base.B_and_lamb
        d_model = base.A.weight.shape[1]
        self.A_x = torch.nn.Linear(d_model, extra, bias=False)
        self.B_x = torch.nn.Linear(extra, d_model, bias=False)
        with torch.no_grad():
            self.A_x.weight.zero_()
            self.B_x.weight.zero_()

    def forward(self, in_BTC):
        return self.B_and_lamb(self.A(in_BTC)) + self.B_x(self.A_x(in_BTC))


class SplitLoraMLP(torch.nn.Module):
    """LoraMLP (B_and_lamb(tanh(A(x)))) + Bx(tanh(Ax(x))); the d (decay) adapter."""

    def __init__(self, base, extra):
        super().__init__()
        self.A, self.B_and_lamb = base.A, base.B_and_lamb
        d_model = base.A.weight.shape[1]
        self.A_x = torch.nn.Linear(d_model, extra, bias=False)
        self.B_x = torch.nn.Linear(extra, d_model, bias=False)
        with torch.no_grad():
            self.A_x.weight.zero_()
            self.B_x.weight.zero_()

    def forward(self, in_BTC):
        return (self.B_and_lamb(torch.nn.functional.tanh(self.A(in_BTC)))
                + self.B_x(torch.nn.functional.tanh(self.A_x(in_BTC))))


class SplitGateA(torch.nn.Module):
    """lora_A_g: returns the stock A4 x (the time mixer applies the sigmoid) and keeps x for SplitGateB's extra term,
    so the sigmoid of the stock path runs on exactly the stock tensor (an elementwise kernel on a wider tensor could
    round its vector tail differently)."""

    def __init__(self, base, extra):
        super().__init__()
        self.weight = base.weight
        self.weight_x = torch.nn.Parameter(torch.zeros(extra, base.weight.shape[1], dtype=base.weight.dtype))
        self._x = [None]

    def forward(self, in_BTC):
        self._x[0] = in_BTC
        return F.linear(in_BTC, self.weight)


class SplitGateB(torch.nn.Module):
    """lora_B_g: B4 s + Bx sigmoid(Ax x), with x from the SplitGateA call just before (same time mixer forward)."""

    def __init__(self, base, extra, gate_a):
        super().__init__()
        self.weight = base.weight
        self.weight_x = torch.nn.Parameter(torch.zeros(base.weight.shape[0], extra, dtype=base.weight.dtype))
        self._a = [gate_a]   # a plain list: not a submodule (its parameters belong to lora_A_g)

    def forward(self, s_BTR):
        a = self._a[0]
        x = a._x[0]
        a._x[0] = None
        if x is None:
            raise RuntimeError("SM202 SplitGateB called without the SplitGateA call of the same forward")
        return F.linear(s_BTR, self.weight) + F.linear(torch.sigmoid(F.linear(x, a.weight_x)), self.weight_x)


def mixers(model, streams=STREAMS):
    """(stream name, key prefix, time mixer) of layer 0 of each named stream."""
    from expertium.variants import BATCH_STREAMS
    out = []
    for index, name in enumerate(BATCH_STREAMS):
        if name in streams:
            out.append((name, f"rwkv_modules.{index}.blocks.0.time_mixer", model.rwkv_modules[index].blocks[0].time_mixer))
    return out


def install_split(model, rank):
    """Replace the a / d / g adapters of card:0 and note:0 by the split modules (rank - 4 new ranks, all zero).
    Returns the names of the new parameters. Eager models only (RWKV_NO_JIT=1)."""
    if isinstance(model, torch.jit.ScriptModule):
        raise SystemExit("SM202 split adapters need eager modules (RWKV_NO_JIT=1)")
    extra = int(rank) - BASE_RANK
    if extra <= 0:
        raise ValueError(f"rank {rank} must exceed the stock rank {BASE_RANK}")
    for _, _, tm in mixers(model):
        if tm.a_lora_simple.A.weight.shape[0] != BASE_RANK or tm.lora_A_g.weight.shape[0] != BASE_RANK:
            raise ValueError("SM202 install_split expects a stock rank-4 model")
        tm.a_lora_simple = SplitLoraSimple(tm.a_lora_simple, extra)
        tm.d_lora_mlp = SplitLoraMLP(tm.d_lora_mlp, extra)
        gate_a = SplitGateA(tm.lora_A_g, extra)
        tm.lora_A_g = gate_a
        tm.lora_B_g = SplitGateB(tm.lora_B_g, extra, gate_a)
    return [n for n, _ in model.named_parameters() if is_new(n)]


def is_new(name):
    return name.endswith((".A_x.weight", ".B_x.weight", ".weight_x"))


def new_keys(prefix):
    return {"a_in": f"{prefix}.a_lora_simple.A_x.weight", "a_out": f"{prefix}.a_lora_simple.B_x.weight",
            "d_in": f"{prefix}.d_lora_mlp.A_x.weight", "d_out": f"{prefix}.d_lora_mlp.B_x.weight",
            "g_in": f"{prefix}.lora_A_g.weight_x", "g_out": f"{prefix}.lora_B_g.weight_x"}


PAIRS = (("a_in", "a_lora_simple.A.weight", 0), ("a_out", "a_lora_simple.B_and_lamb.weight", 1),
         ("d_in", "d_lora_mlp.A.weight", 0), ("d_out", "d_lora_mlp.B_and_lamb.weight", 1),
         ("g_in", "lora_A_g.weight", 0), ("g_out", "lora_B_g.weight", 1))


def prefixes():
    from expertium.variants import BATCH_STREAMS
    return [f"rwkv_modules.{BATCH_STREAMS.index(s)}.blocks.0.time_mixer" for s in STREAMS]


def expand_base(stock_sd, rank, seed):
    """A stock rank-4 state dict -> the split layout with the new ranks initialised (input side N(0, 0.01^2) from
    torch.Generator(seed + 4242), output side 0), as Logic's function-preserving warm start."""
    extra = int(rank) - BASE_RANK
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 4242)
    out = dict(stock_sd)
    for prefix in prefixes():
        keys = new_keys(prefix)
        for short, stock, axis in PAIRS:
            base = stock_sd[f"{prefix}.{stock}"]
            if base.shape[axis] != BASE_RANK:
                raise ValueError(f"{prefix}.{stock}: rank {base.shape[axis]} is not the stock {BASE_RANK}")
            shape = (extra, base.shape[1]) if axis == 0 else (base.shape[0], extra)
            out[keys[short]] = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.01).to(base.dtype) \
                if axis == 0 else torch.zeros(shape, dtype=base.dtype)
    return out


def merged_state_dict(split_sd):
    """Split layout -> merged layout (standard keys at the larger rank; loadable as `<arch>-r{R}cn`)."""
    out = dict(split_sd)
    for prefix in prefixes():
        keys = new_keys(prefix)
        for short, stock, axis in PAIRS:
            out[f"{prefix}.{stock}"] = torch.cat([split_sd[f"{prefix}.{stock}"], out.pop(keys[short])], dim=axis)
    return out


def split_state_dict(merged_sd):
    """Merged layout -> split layout (inverse of merged_state_dict)."""
    out = dict(merged_sd)
    for prefix in prefixes():
        keys = new_keys(prefix)
        for short, stock, axis in PAIRS:
            full = merged_sd[f"{prefix}.{stock}"]
            out[f"{prefix}.{stock}"] = full.narrow(axis, 0, BASE_RANK).contiguous()
            out[keys[short]] = full.narrow(axis, BASE_RANK, full.shape[axis] - BASE_RANK).contiguous()
    return out


def extra_norms(model_or_sd):
    """Frobenius norms of the new ranks vs the stock ranks per adapter (training log / report)."""
    sd = model_or_sd if isinstance(model_or_sd, dict) else model_or_sd.state_dict()
    out = {}
    for stream, prefix in zip(STREAMS, prefixes()):
        keys = new_keys(prefix)
        for short, stock, _ in PAIRS:
            if keys[short] in sd:
                out[f"{stream.split('_')[0]}.{short}"] = [round(float(sd[keys[short]].float().norm()), 5),
                                                          round(float(sd[f"{prefix}.{stock}"].float().norm()), 5)]
    return out

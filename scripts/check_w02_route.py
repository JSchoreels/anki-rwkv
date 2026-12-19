"""Trace pinned 64-channel normalization routing with inert stand-ins only."""
import ast
from types import SimpleNamespace as NS

from check_w03_route import block, evaluate, read


class Tensor:
    is_cuda = True
    device = "stub"

    def __init__(self, dtype):
        self.dtype = dtype

    def view(self, *shape):
        self.shape = shape
        return self

    def contiguous(self):
        return self

    def is_contiguous(self):
        return True

    def dim(self):
        return len(self.shape)

    def data_ptr(self):
        return 0


class Control:
    num_groups = 4
    eps = 0.00064
    weight = "weight"
    bias = "bias"

    def __call__(self, x):
        self.called = x.shape
        return x


def trace(entry, nodes, rows, dtype, enabled):
    control = Control()
    module = NS(out_group_norm=control, exact_group_norm=False, native_group_norm=False)
    launches, masks = [], []

    def launch(name, device, grid, threads, args):
        launches.append((name, grid, threads))

    def native(x, weight, bias, n, c, hw, groups, eps):
        assert (weight, bias, n, c, hw, groups, eps) == ("weight", "bias", rows, 64, 1, 4, .00064)
        return Tensor(dtype), x, x

    def backward(*args):
        masks.append(args[-1])
        return "dx", "dw", "db"

    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    torch = NS(float32="fp32", bfloat16="bf16", empty=lambda *a, **k: Tensor(k["dtype"]),
               ops=NS(aten=NS(native_group_norm=native, native_group_norm_backward=backward)))
    env = dict(self=module, tm=module, module=module, options={"exact_group_norm": enabled},
               torch=torch, nvrtc=NS(raw_launch=launch), np=NS(uint64=int, int32=int, int64=int),
               kernel=lambda dt: {name: name for name in ("gamma_beta_chains_wide", "gamma_beta_tree_wide")},
               B=1, T=rows, C=64, out_BTHK=Tensor(dtype), cuda=True)
    evaluate(nodes, env)
    env["ExactGroupNorm"] = NS(apply=lambda *args: env["forward"](ctx, *args))
    evaluate(entry, env)
    assert env["out_BTC"].shape == (1, rows, 64)
    if not enabled:
        assert control.called == (rows, 64) and not hasattr(ctx, "saved_tensors")
        return "ordinary"
    assert not hasattr(control, "called")
    dx, dw, db, groups, eps = env["backward"](ctx, Tensor(dtype))
    assert dx == "dx" and groups is eps is None
    if rows <= 128:
        assert masks == [[True, True, True]] and not launches and (dw, db) == ("dw", "db")
        return "native"
    assert masks == [[True, False, False]] and dw.dtype == db.dtype == dtype
    assert launches == [("gamma_beta_chains_wide", (32, 2, 2), (32,)),
                        ("gamma_beta_tree_wide", (2, 2), (32,))]
    return "wide"


def check():
    source = ast.parse(read("rwkv/model/exact_group_norm.py"))
    gamma, = [f for f in source.body if getattr(f, "name", "") == "gamma_beta_backward"]
    cls, = [f for f in source.body if getattr(f, "name", "") == "ExactGroupNorm"]
    nodes = [gamma] + [f for f in cls.body if isinstance(f, ast.FunctionDef)]
    option = block("scripts/gpu_r01_training.py", 383, 385)
    for path, start, end in (("expertium/model/rwkv_model.py", 488, 497),
                             ("scripts/state_carry_train.py", 508, 513)):
        entry = option + block(path, start, end)
        for dtype in ("fp32", "bf16"):
            for rows in (128, 129):
                routes = [trace(entry, nodes, rows, dtype, on) for on in (False, True)]
                assert routes == ["ordinary", "native" if rows == 128 else "wide"]
                print(path, dtype, rows, routes)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check()

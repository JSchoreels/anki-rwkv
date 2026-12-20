"""Trace pinned recurrence wrappers into inert CPU sinks. No CUDA imports or compilation."""
import ast
import os
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import sha256
import re
from types import ModuleType, SimpleNamespace as NS

from check_w03_index import sources
from check_w03_route import block, evaluate, read

PINS = {
    "rwkv/model/nvrtc.py": "ba1228bdd0bd77f96d5128f2e79dcca234ba53f150573ec8fcbc7b86d465273b",
    "scripts/gpu_row_tiles.py": "3e0a771d7fa0334df30d1c077b76e67b4dd27d6ea5e2a65dd28491f707aa5223",
    "scripts/gpu_r01_training.py": "2e4568b550095b2153acca40e93c4fca1db9eaba2b8228e9a57e47df490f5268",
    "rwkv/model/wkv_state.py": "737680c82c61ef5a471c58126517b9939e8efa76d900b61cee3a0da200803a98",
}
KERNELS = ("798b3217175c5fc5e13adaec95c314f657ec0cf7c4735669bc9f54195dafc155",
           "5b514b6eada2c12240b51075dac26b18144c650d4685f8d80a40ca72d0bb3ac2")


def signature(source, tiled):
    # Check type and semantic position independently of both host wrappers.
    names = "B T H r k v w a kd skip".split()
    types = "int int int F* F* F* float* F* F* bool*".split()
    for op in ("forward", "backward"):
        args, = re.findall(r"__global__ void (?:rwkv7_wkv_)?"+op+r"_kernel\((.*?)\)", source, re.S)
        fields = [x.replace("const ", "").replace("__restrict__ ", "").split() for x in args.split(",")]
        got_types, got_names = zip(*fields, strict=True)
        if not tiled:
            got_names = [re.sub("_(BTHK|BT|BLHKK|BHKK)$", "", x)
                         .replace("k_deformed", "kd").replace("state_checkpoints", "checkpoints")
                         for x in got_names]
            got_names = ["d"+x[:-5] if x.endswith("_grad") else x for x in got_names]
        if op == "forward":
            tail = "out L checkpoints state0 state_final"
            kinds = "F* int float* float* float*"
        else:
            tail = "grad L checkpoints dr dk dv dw da dkd"
            kinds = "F* int float* F* F* F* float* F* F*"
        assert list(got_names) == names + tail.split() and list(got_types) == types + kinds.split()


class Tensor:
    device = NS(index=0)
    is_cuda = True
    serial = 0

    def __init__(self, shape, dtype, device=None):
        Tensor.serial += 1
        self.address = (1 << 40) + Tensor.serial * 256
        self.shape, self.ndim, self.dtype = shape, len(shape), dtype
        self.detached = False
        assert device is None or device is self.device

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self.address

    def contiguous(self):
        return self

    def float(self):
        assert self.dtype == "float"
        return self

    def detach(self):
        self.detached = True
        return self


def trace(lengths, tiled):
    import numpy as np
    nv = ModuleType("inert_nvrtc")
    calls = []

    def sink(kind):
        def record(grid, shape, args):
            calls.append((kind, grid, shape, args))
        return record

    def generic(device, dtype, head):
        assert (device, dtype, head) == (Tensor.device, "bf16", 16)
        return sink("generic-forward"), sink("generic-backward")

    def exact(device, dtype, rows, tile, exact, compact, prefetch, pipeline, head, state=False):
        assert (device, dtype, rows, tile, exact, compact, prefetch, pipeline, head) == (
            Tensor.device, "bf16", 4, 32, True, False, False, 0, 16)
        return (sink("exact-forward") if state else None, sink("exact-backward"))

    torch = NS(Tensor=Tensor, float32="float", bfloat16="bf16", bool="bool", empty=Tensor,
               empty_like=lambda x: Tensor(x.shape, x.dtype),
               cuda=NS(current_stream=lambda device: NS(cuda_stream=42), synchronize=lambda: None))
    vars(nv).update(torch=torch, np=np, _cupy=NS(cuda=NS(Device=nullcontext, ExternalStream=nullcontext)),
                    _raw_pointer_launch=True, _driver_launch=False, _stream_launch=False,
                    register=lambda: None, state_grad_module=None, module=generic,
                    state_module=lambda *args, **kw: generic(*args, **kw)[0])
    tree = ast.parse(read("rwkv/model/nvrtc.py"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ("_checkpoint_length", "_max_timesteps"):
            setattr(nv, ast.unparse(node.targets[0]), ast.literal_eval(node.value))
        if isinstance(node, ast.FunctionDef) and node.name in (
                "set_max_timesteps", "set_checkpoint_length", "validate", "launch",
                "raw_launch", "forward_with_state", "backward"):
            evaluate([node], vars(nv))
    env = dict(nvrtc=nv, nvrtc_limits=nv, torch=torch, compile_module=exact,
               options=dict(row_tiles_exact=4 if tiled else 0, chunk_reviews=32768), report={})
    evaluate(block("scripts/gpu_row_tiles.py", 155, 224), env)
    env["row_tiled_backend"] = contextmanager(env["row_tiled_backend"])
    cls, = [x for x in ast.parse(read("rwkv/model/wkv_state.py")).body
            if getattr(x, "name", "") == "RWKV7_WKV_State"]
    evaluate([n for n in cls.body if isinstance(n, ast.FunctionDef)], env)

    def inputs(n):
        return [Tensor((2, n, 4, 16), "float" if j == 3 else "bf16") for j in range(6)]

    def validate(n):
        return nv.validate(inputs(n), Tensor((2, n), "bool"))

    def reject(fn, *args):
        try:
            fn(*args)
        except (ValueError, AssertionError):
            return 1
        raise AssertionError("ineffective ABI control")

    def context():
        return (nv._max_timesteps, nv._checkpoint_length, nv.module, nv.launch,
                nv.state_module, nv.state_grad_module)

    original = context()
    assert original[:2] == (383, 32) and validate(383) == (2, 383, 4, 16)
    faults = reject(validate, 384)
    with ExitStack() as stack:
        env["kernel_stack"] = stack
        trainer = "scripts/gpu_r01_training.py"
        evaluate(block(trainer, 303, 305), env)
        evaluate(block(trainer, 344, 353), env)
        evaluate(block(trainer, 598, 602), env)
        assert nv._max_timesteps == env["report"]["nvrtc_max_timesteps"] == 131072
        assert validate(131072)[1] == 131072
        faults += reject(validate, 131073)
        for n in lengths:
            xs = inputs(n)
            skip, start, grad = Tensor((2, n), "bool"), Tensor((2, 4, 16, 16), "float"), Tensor(xs[0].shape, "bf16")
            ctx = NS()
            ctx.save_for_backward = lambda *values: setattr(ctx, "saved_tensors", values)
            ctx.mark_non_differentiable = lambda value: setattr(ctx, "final", value)
            calls.clear()
            out, final = env["forward"](ctx, *xs, skip, start)
            states = ctx.saved_tensors[-1]
            grads = env["backward"](ctx, grad, None)
            assert ctx.saved_tensors == (*xs, skip, states) and start.detached and ctx.final is final
            assert grads[-2:] == (None, None) and len(grads) == 8
            count = (n+31)//32
            assert states.shape == (2, count, 4, 16, 16) and states.dtype == "float"
            for value, like in zip((out, final, *grads[:6]), (xs[0], start, *xs), strict=True):
                assert (value.shape, value.dtype) == (like.shape, like.dtype)
            objects = [*xs, skip, start, grad, out, final, states, *grads[:6]]
            assert len({x.address for x in objects}) == len(objects)
            args = (2, n, 4, *xs, skip)
            forward = (*args, out, count, states, start, final)
            backward = (*args, grad, count, states, *grads[:6])

            def verify(call, op, expected):
                name, grid, shape, values = call
                assert name == ("exact-" if tiled else "generic-") + op
                assert grid == (2, 4) and shape == (16, 4 if tiled else 16)
                assert len(values) == len(expected)
                for x, y in zip(values, expected, strict=True):
                    if isinstance(y, Tensor):
                        assert type(x) is np.uint64 and int(x) == y.address > 2**32
                    else:
                        assert type(x) is np.int32 and int(x) == y

            fwd, back = calls
            verify(fwd, "forward", forward)
            verify(back, "backward", backward)
            name, grid, shape, v = back
            for bad in ((name, grid[::-1], shape, v), (name, grid, (16, 8), v),
                        (name, grid, shape, (*v[:3], v[4], v[3], *v[5:])),
                        (name, grid, shape, (*v[:3], np.uint64(int(v[3]) % 2**32), *v[4:])),
                        (name, grid, shape, v[:-1])):
                faults += reject(verify, bad, "backward", backward)
    assert context() == original
    faults += reject(validate, 384)
    return faults


def check(lengths):
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert len(lengths) == len(set(t % 32 for t in lengths)) == 30
    assert (min(lengths), max(lengths)) == (745, 65516)
    for path, pin in PINS.items():
        assert sha256(read(path).encode()).hexdigest() == pin
    cases = [31, 32, 33, 383, 384, *lengths]
    faults = 0
    for tiled, source, pin in zip((False, True), sources(), KERNELS, strict=True):
        assert sha256(source.encode()).hexdigest() == pin
        signature(source, tiled)
        faults += trace(cases, tiled)
    return dict(routes=2, lengths=len(cases), calls=4*len(cases), rejected=faults, limit=131072,
                sources=PINS, signatures=KERNELS)

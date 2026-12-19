"""Exercise pinned Tiny dispatch with inert symbols. Never import the training backend."""
import ast
from contextlib import ExitStack, contextmanager
from pathlib import Path
import subprocess
from types import SimpleNamespace

PIN = "bf5c05cd15f21cb2c03c694f453fd78987e96621"


def read(path):
    return subprocess.check_output(["git", "show", PIN + ":" + path],
                                   cwd=Path(__file__).resolve().parents[1]).decode()


def block(path, start, end):
    import textwrap
    return ast.parse(textwrap.dedent("\n".join(read(path).splitlines()[start-1:end]))).body


def evaluate(nodes, env):
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
        for sub in ast.walk(node):
            if isinstance(sub, (ast.If, ast.FunctionDef)):
                sub.body = [x for x in sub.body if not isinstance(x, ast.ImportFrom)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<dispatch>", "exec"), env)


class Symbol:
    dtype = "fp32"
    device = "stub"
    is_cuda = True

    def detach(self):
        return self

    float = contiguous = detach

    def to(self, dtype):
        return "dS0", dtype

    def unsqueeze(self, dim):
        return "learned"

    def view(self, *shape):
        return True


def trace(rows, learned):
    calls = []
    inputs = [Symbol() for _ in range(7)]
    gradients = tuple(range(6))
    nv = SimpleNamespace(register=lambda: None, launch=None, _checkpoint_length=32,
                         module=lambda *a, **k: (None, "generic-back"),
                         state_module=lambda *a, **k: "generic-state",
                         state_grad_module=lambda *a, **k: (None, "generic-grad"))
    nv.set_checkpoint_length = lambda t: setattr(nv, "_checkpoint_length", t)
    original = vars(nv).copy()

    def fake_compile(device, dtype, n, tile, exact, compact, prefetch, pipeline,
                     head, state=False, state_grad=False):
        assert (n, tile, exact, compact, prefetch, pipeline, head) == (4, 32, True, False, False, 0, 16)
        assert not state_grad or state
        return ("tile-state" if state else None, "tile-grad" if state_grad else "tile-back")

    # Extract the module selectors used by the head-16 branches. Ignore allocation and launches.
    source = ast.parse(read("rwkv/model/nvrtc.py"))
    for name in ("forward_with_state", "backward", "backward_with_state_grad"):
        fn = next(x for x in source.body if getattr(x, "name", "") == name)
        selector, = [x.args[0] for x in ast.walk(fn) if isinstance(x, ast.Call)
                     and getattr(x.func, "id", "") == "launch" and any(k.arg == "head" for k in x.keywords)]

        def record(*args, expr=compile(ast.Expression(selector), "<selector>", "eval"), op=name):
            assert list(args[:7]) == inputs
            calls.append(eval(expr, dict(vars(nv), r=inputs[0], k=16)))
            if op == "forward_with_state":
                return "out", "checkpoint", "final"
            assert args[7:] == ("checkpoint", "dout")
            return gradients + ((Symbol(),) if op == "backward_with_state_grad" else ())

        setattr(nv, name, record)

    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None),
                            where=lambda flag, a, b: Symbol() if flag and a == "learned" else b)
    env = dict(nvrtc=nv, torch=torch, compile_module=fake_compile)
    backend, = block("scripts/gpu_row_tiles.py", 155, 224)
    evaluate([backend], env)
    env.update(row_tiled_backend=contextmanager(env["row_tiled_backend"]),
               options={"row_tiles_exact": rows}, report={})
    state = ast.parse(read("rwkv/model/wkv_state.py"))
    ctx = SimpleNamespace()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    ctx.mark_non_differentiable = lambda x: setattr(ctx, "final", x)
    for suffix in ("", "Grad"):
        cls = next(x for x in state.body if getattr(x, "name", "") == "RWKV7_WKV_State" + suffix)
        methods = dict(nvrtc=nv)
        evaluate([n for n in cls.body if isinstance(n, ast.FunctionDef)], methods)

        def apply(*args, methods=methods):
            ctx.backward = methods["backward"]
            return methods["forward"](ctx, *args)

        env[cls.name] = SimpleNamespace(apply=apply)
    evaluate([n for n in state.body if getattr(n, "name", "") in ("wkv_state", "wkv_state_grad")], env)
    env.update(zip("r_BTHK k_BTHK v_BTHK w_BTHK a_BTHK kd_BTHK skip".split(), inputs))
    env.update(init=(None, None, Symbol()), sm77_init=learned, vq_t=-1, new=Symbol(), B=1,
               tm=SimpleNamespace(sm77_init_wkv=Symbol()))
    with ExitStack() as stack:
        env["kernel_stack"] = stack
        evaluate(block("scripts/gpu_r01_training.py", 344, 353), env)
        evaluate(block("scripts/state_carry_train.py", 492, 507), env)
        assert (env["out_BTHK"], env["state_T"], ctx.final) == ("out", "final", "final")
        result = ctx.backward(ctx, "dout", None)
        assert result == gradients + (None, ("dS0", "fp32") if learned else None)
    assert all(getattr(nv, name) == value for name, value in original.items())
    return calls, result


def compare(control, candidate):
    a, ga = control
    b, gb = candidate
    kind = "grad" if ga[-1] else "back"
    if ga != gb or a != ["generic-state", "generic-" + kind] or b != ["tile-state", "tile-" + kind]:
        raise ValueError("unmatched route or gradient contract")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for learned in (False, True):
        control, candidate = [trace(rows, learned) for rows in (0, 4)]
        compare(control, candidate)
        for bad in (control, trace(4, not learned), ([candidate[0][0], control[0][1]], candidate[1])):
            try:
                compare(control, bad)
            except ValueError:
                continue
            raise AssertionError("accepted incompatible pair")
        print(control[0], candidate[0], candidate[1])

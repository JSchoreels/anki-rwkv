"""Exercise isolated historical format routing on CPU with invented modules and inert kernels."""
import ast
import hashlib
from pathlib import Path
import subprocess
import textwrap
from types import SimpleNamespace as NS

REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
ROOT = Path(__file__).resolve().parents[1]
PARTS = {
    "small_model_wkv": "F16_SCALE HEAD_SCALE",
    "state_lowrank": "FACTOR_QMAX LowRankCodec ExpertiumLoop LowRankScoreCodec parse parse_sm148 lowrank_loop",
    "state_vq": "STATE_STREAMS training_layout install_scoring set_scoring score_wkv score_shift",
    "small_model_heldout": "IntState parse_variant",
}


def sources():
    return {key: subprocess.check_output(["git", "show", f"{REV}:scripts/{key}.py"], cwd=ROOT)
            for key in PARTS}


def pins():
    return {key: hashlib.sha256(raw).hexdigest() for key, raw in sources().items()}


class Isolate(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        return ast.copy_location(ast.Pass(), node)


def load(env):
    for key, data in sources().items():
        code = data.decode()
        wanted = PARTS[key].split()
        nodes = {}
        for node in ast.parse(code).body:
            name = getattr(node, "name", None)
            if isinstance(node, ast.Assign):
                name = getattr(node.targets[0], "id", None)
            if name in wanted:
                nodes[name] = node
        assert set(nodes) == set(wanted)
        tree = ast.Module(body=list(nodes.values()), type_ignores=[])
        exec(compile(Isolate().visit(tree), key, "exec"), env)
        if key in ("state_vq", "state_lowrank"):
            env[key] = NS(**{name: env[name] for name in wanted})

    def extract(first, last):
        lines = code.splitlines()[first-1:last]
        tree = ast.parse(textwrap.dedent("\n".join(lines)))
        return compile(Isolate().visit(tree), "small_model_heldout", "exec")

    # Isolate eager layout and variant dispatch, ending before the next variant.
    return extract(618, 619), extract(730, 746)


def require(ok):
    if not ok:
        raise ValueError("unexpected state route")


def check(writes=17):
    import torch

    def factors(x, p, rank):
        return torch.ones_like(p[..., :rank]), torch.ones_like(p[..., :rank]).transpose(-2, -1)

    def quant(x, dim, limit):
        factors_seen.append((dim, limit, int(x[0, 0].sum().item() / 4)))
        return x

    def step(*args):
        state = args[-1]
        previous.append(state[0, 0, 0, 0].item())
        return state[..., 0], state + 1

    def shift(bits):
        def apply(x):
            shifts.append(bits)
            return x + bits
        return apply

    score, hooks = {}, NS()
    env = dict(torch=torch, erm=hooks, SCORE=score, cpu=False, kind="expertium", tag="case",
               single_timestep=step, lowrank_factors=factors, quant_vectors=quant,
               int_row_quant=shift, set_expertium_state_bits=lambda model, bits: require(bits == 0))
    install, configure = load(env)

    def setup(fused=False, slots=(0, 2)):
        modules = [(f"rwkv_modules.{s}.blocks.0.{role}_mixer",
                    NS(state_vq_slot=-1, fused_shift=fused, H=1))
                   for s in slots for role in ("time", "channel")]
        env["model"] = NS(named_modules=lambda: modules)
        exec(install, env)
        env["lane_layouts"] = {"case": env["layout"]}
        return env["layout"]

    def validate(layout, limit):
        require(set(layout) == set(score) == {0, 2})
        for slot, info in layout.items():
            require(info["time"] and info["channel"])
            require(all(m.state_vq_slot == slot for m in info["time"] + info["channel"]))
            codec = score[slot].codec
            require(codec.qmax == limit and codec.shift_bits == 264 and not codec.float_shift)

    def clean(layout):
        require(not score and all(m.state_vq_slot == -1 for info in layout.values()
                                  for m in info["time"] + info["channel"]))

    def reject(fn, *args):
        try:
            fn(*args)
        except (ValueError, KeyError):
            return 1
        raise AssertionError("fault accepted")

    faults = reject(setup, True) + reject(setup, False, (0,))
    layout = setup()
    results = []
    for bits, limit in ((6, 31), (8, 127)):
        clean(layout)
        scheme, env["state_bits"] = env["parse_variant"](f"w8+lr2.16.4q{bits}x8")
        require(scheme == "w8-pc")
        exec(configure, env)
        validate(layout, limit)
        faults += reject(clean, layout) + reject(validate, layout, 158-limit)
        for slot in (0, 2):
            factors_seen, previous, shifts = [], [], []
            x = torch.zeros(1, writes+2, 1, 4)
            skip = torch.zeros(1, writes+2, dtype=torch.bool)
            skip[0, [0, 16]] = True
            out = hooks.vq_wkv(*([x]*6), skip, slot)
            ranks = [1] + [2]*14 + [4]*(writes-15)
            require(factors_seen == [(dim, limit, r) for r in ranks for dim in (-2, -1)])
            # First step and the position after write 15 are skipped, so neither advances state.
            require(previous == [0, 0, *ranks[:15], 2, *ranks[15:-1]])
            require(out[0, :, 0, 0].tolist() == previous)
            for role in (0, 1):
                shifted = hooks.vq_shift(torch.ones(1, 3, 1), torch.tensor([[0, 0, 2]]), slot, role)
                require(shifted.flatten().tolist() == [1, 265, 1])
            require(shifts == [264, 264])
            results.append([bits, slot, len(ranks), ranks[14:16], shifts])
        env["set_scoring"](layout)
        clean(layout)
    return dict(routes=results, faults=faults)

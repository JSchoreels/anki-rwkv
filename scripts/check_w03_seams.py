"""Synthetic CPU recurrence and four-head capture boundaries. No device or model."""
import ast
from hashlib import sha256
import subprocess

import torch

from check_w03_stream import FIELDS, LIMIT, STATES, binding, compare, parts, raw, require

REV = "bf5c05cd15f21cb2c03c694f453fd78987e96621"
PINS = {
    "rwkv_ops": "dece69430a391fd4e21587eb589190d939157a9cdc0c55458ac9f5e1dfe18531",
    "wkv_state": "737680c82c61ef5a471c58126517b9939e8efa76d900b61cee3a0da200803a98",
}


def reference():
    # Extract the two pinned CPU functions without loading the training package.
    env = {"torch": torch, "Tensor": torch.Tensor}
    for path, name in (("rwkv_ops", "single_timestep"), ("wkv_state", "wkv_with_state")):
        data = subprocess.check_output(["git", "show", f"{REV}:rwkv/model/{path}.py"])
        require(sha256(data).hexdigest() == PINS[path], "source")
        node, = [x for x in ast.parse(data).body if isinstance(x, ast.FunctionDef) and x.name == name]
        require(not node.decorator_list, "unexpected decorator")
        exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), env)
    return env["wkv_with_state"], env["single_timestep"]


def fingerprint(tensor):
    return sha256(raw(tensor.detach().contiguous()).numpy()).hexdigest()


def fixture(k):
    n, pad, seed = k+44, 3, 20261220+k
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def sample():
        return torch.randn(1, n, 4, 16, generator=rng)

    xs = [sample().bfloat16(), (.5*sample()).bfloat16(), sample().bfloat16(),
          torch.exp(-torch.exp(sample()-1)), sample().sigmoid().bfloat16(),
          torch.nn.functional.normalize(sample(), dim=-1).bfloat16()]
    initial = (.05*torch.randn(1, 4, 16, 16, generator=rng)).requires_grad_()
    skip = torch.zeros(1, n, dtype=torch.bool)
    skip[:, 7::19] = True
    skip[:, k-2:k+3] = torch.tensor([True, False, False, True, False])
    skip[:, -pad:] = True
    dy = sample().bfloat16()
    dy[:, -pad:] = 0
    require(all(dy[:, i].count_nonzero() for i in (k-1, k)), "inactive boundary")
    require(len({fingerprint(xs[0][:, :, h]) for h in range(4)}) == 4, "heads")
    tag = sha256("".join(map(fingerprint, [*xs, initial, skip, dy])).encode()).hexdigest()
    return dict(n=n, k=k, pad=pad, seed=seed, inputs=tag), xs, initial, skip, dy


def capture(fns, fixture_data, variant):
    ref, step = fns
    case, inputs, initial, skip, dy = fixture_data
    n, k, pad = case["n"], case["k"], case["pad"]
    xs = [x.clone().requires_grad_() for x in inputs]
    if variant == "full":
        out, end = ref(*xs, skip, initial)
        with torch.no_grad():
            _, split = ref(*(x[:, :k] for x in xs), skip[:, :k], initial)
    else:
        # Keep the graph across chunks. Only the negative control cuts it.
        state = initial.detach().clone()
        chunks = []
        for lo, hi in ((0, k), (k, n)):
            pieces = [x[:, lo:hi].float() for x in xs]
            outputs = []
            for j in range(hi-lo):
                value, nxt = step(*(x[:, j] for x in pieces), state)
                state = torch.where(skip[:, lo+j, None, None, None], state, nxt)
                outputs.append(value)
            chunks.append(torch.stack(outputs, dim=1).bfloat16())
            if hi == k:
                split = state.detach().clone()
                if variant == "cut":
                    state = state.detach()
        out, end = torch.cat(chunks, dim=1), state

    grads = torch.autograd.grad(out, [*xs, initial], dy, allow_unused=True)
    require(grads[-1] is None and all(g is not None for g in grads[:-1]), "gradient contract")
    data = dict(output=out.detach(), retained=out[:, :-pad].detach().clone(),
                split_state=split.detach(), final_state=end.detach())
    for i, g in enumerate(grads[:-1]):
        require(g[:, :k].count_nonzero() and g[:, k:-pad].count_nonzero(), "inactive gradient")
        require(g[:, -pad:].count_nonzero() == 0, "padding gradient")
        data[f"grad{i}"] = g.detach()
    return data


def blocks(case, full, sliced, width, fault=None):
    for lo, hi, names in parts(case, width):
        pair = []
        for src in (full, sliced):
            fields = {}
            for key in names:
                x = src[key] if key in STATES else src[key][:, lo:hi]
                fields[key] = x.clone(memory_format=torch.contiguous_format)
            if fault == "heads" and lo == case["k"] and src is sliced:
                fields["grad1"] = fields["grad1"].flip(2)
                require(not torch.equal(fields["grad1"], pair[0][3]["grad1"]), "ineffective swap")
            if fault == "tail" and hi == case["n"]:
                fields["grad3"].view(-1)[0] = 1.
            pair.append((binding(case), lo, hi, fields))
        yield pair
        del pair, fields


def trial(fns, k):
    batch = fixture(k)
    case = batch[0]
    full = capture(fns, batch, "full")
    cut = capture(fns, batch, "cut")
    for key in ("output", "retained", "split_state", "final_state"):
        require(fingerprint(full[key]) == fingerprint(cut[key]), "cut changed forward")
    changed = []
    for i in range(6):
        x, y = full[f"grad{i}"], cut[f"grad{i}"]
        require(torch.equal(x[:, k:], y[:, k:]), "cut changed suffix")
        if not torch.equal(x[:, :k], y[:, :k]):
            changed.append(i)
    require(changed, "ineffective detach")
    del cut
    stitched = capture(fns, batch, "stitched")
    size = sum(t.untyped_storage().nbytes() for src in (full, stitched) for t in src.values())
    # Budget room for two concurrent pairs of copied blocks, including the swap.
    require(size*3 <= LIMIT, "paired capture budget")
    expected = {key: fingerprint(full[key]) for key in FIELDS}
    require(expected == {key: fingerprint(stitched[key]) for key in FIELDS}, "stitched digests")
    reports = []
    for width in (32, 4096):
        report = compare(case, width, blocks(case, full, stitched, width))
        require(report["digests"] == expected, "stream digests")
        reports.append(report["peak"])
    for fault, reason in (("heads", "bits"), ("tail", "padding")):
        try:
            compare(case, 4096, blocks(case, full, stitched, 4096, fault))
        except ValueError as exc:
            require(str(exc) == reason, "different failure")
        else:
            raise AssertionError(fault)
    return dict(**case, changed=changed, digests=expected, pair_bytes=size,
                block_peaks=reports, capture_bound=size*3, rejected=2)


def check():
    require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "CPU required")
    fns = reference()
    cases = [trial(fns, k) for k in (32, 4096)]
    require(not torch.cuda.is_initialized(), "device")
    return dict(cases=cases, sources=PINS)

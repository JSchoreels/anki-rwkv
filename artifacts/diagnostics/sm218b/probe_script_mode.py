"""SM218b TorchScript follow-up probes (run after check_sm218b.py flagged two script-mode items).

(1) Updated PR vs first PR version (d19844ed), penalty on, SM99 weights: are the gradient differences a code difference
    or TorchScript profiling-executor warm-up? Compares both versions at the same call count (calls 1..4), and the
    updated PR against itself (fresh instance vs instance that has run before), and main's class off vs itself.
(2) copy.deepcopy of a TorchScript model: does main's class (no PR code) also lose get_loss?
Run: .venv/Scripts/python.exe artifacts/diagnostics/sm218b/probe_script_mode.py  (TorchScript mode, CPU)
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
import torch  # noqa: E402

torch.set_num_threads(4)
import check_sm218b as h  # noqa: E402
from expertium import variants  # noqa: E402
from expertium.model import variant_model as pr_mod  # noqa: E402

base_mod = h.load_base_module("3ab2cb5f")
old_mod = h.load_base_module("d19844ed", "oldpr")
batch = h.make_batches(torch)[2]
state = torch.load(h.SM99, map_location="cpu", weights_only=True)


def build(module, on):
    torch.manual_seed(0)
    m = module.VariantSrsRWKV(variants.variant("fork-interleaved"))
    m.load_state_dict(state, strict=True)
    if on:
        m.contractive_scale = 0.1
        for i, layer in m.layer_steps:
            getattr(getattr(m.rwkv_modules, str(i)).blocks, str(layer)).contractive_on = i in (1, 3, 4)
    return m


def run(m):
    m.train()
    m.zero_grad(set_to_none=True)
    torch.manual_seed(5)
    s = m.get_loss(batch)
    s.average_loss.backward()
    if hasattr(old_mod, "_CONTRACTIVE_PARTS"):
        old_mod._CONTRACTIVE_PARTS.clear()
    return float(s.average_loss.detach()), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def diff(ga, gb):
    bad = [k for k in ga if not torch.equal(ga[k], gb[k])]
    return {"mismatched_tensors": len(bad), "of": len(ga),
            "max_abs_diff": max([float((ga[k] - gb[k]).abs().max()) for k in bad], default=0.0)}


out = {"jit": not bool(__import__("os").environ.get("RWKV_NO_JIT"))}
new, old = build(pr_mod, True), build(old_mod, True)
calls = []
for c in range(1, 5):
    ln, gn = run(new)
    lo, go = run(old)
    calls.append({"call": c, "loss_new": ln, "loss_old": lo, "grads": diff(gn, go)})
    if c == 1:
        g_new_first = gn
    g_new_last, g_old_last = gn, go
out["updated vs first version, same call count"] = calls
out["updated PR: call 1 vs call 4 (same instance, same inputs)"] = diff(g_new_first, g_new_last)
fresh = build(pr_mod, True)
_, g_fresh = run(fresh)
out["updated PR: a fresh instance's call 1 vs the warmed instance's call 4"] = diff(g_fresh, g_new_last)
m0 = build(base_mod, False)
_, b1 = run(m0)
for _ in range(3):
    _, b4 = run(m0)
out["main's class, penalty absent: call 1 vs call 4"] = diff(b1, b4)
# (2) deepcopy of a scripted model
for label, module in (("main's class", base_mod), ("updated PR", pr_mod)):
    twin = copy.deepcopy(build(module, False))
    out[f"deepcopy ({label})"] = {"type": type(twin).__name__, "has_get_loss": hasattr(twin, "get_loss")}
print(json.dumps(out, indent=1))
(HERE.parent / "probe-script-mode.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

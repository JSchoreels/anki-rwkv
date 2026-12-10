"""SM217: SM209's two-head extra pass (scripts/sm195_train.py of the run tree, unedited, --loss both, with SM209's curve
loss weight) with SM216's recall-weighted instant loss applied to the two-head model's instant term.

  python sm217_train.py --kappa K --curve-weight W <every sm195_train.py argument>   (only with --loss both)

The two-head training loss (expertium/model/variant_model.py, VariantSrsRWKV._get_loss_variant) has one instant term,
the 4-class cross-entropy CE4 of the instant head on query rows (torch.nn.functional.cross_entropy, its only call in
that loss). CE4 splits exactly into the recall part and the grade-given-pass part (SM216 proof K2):

    CE4 = BCE(recall) + 1[pass] * CE(grade | pass)

With K != 1 this wrapper replaces, only while the compute model's get_loss runs, that per-row cross-entropy by

    K * CE4 + (1 - K) * BCE,   BCE = binary LogLoss of p = clamp(1 - P(Again), 1e-5, 1 - 1e-5)   (the stock p_binary)

so K = 0.2 trains the instant head as SM216's arm k2 did on the Instant-Only models. Every curve term is untouched
(and weighted by W, as sm209_train.py: the curve_loss_weight attribute of the FP32 master and the BF16 compute copy).
With K = 1 nothing is patched and W is set exactly as sm209_train.py sets it, so the path is SM209's bit for bit (CPU
proof P1a). The patched function checks its call (2-D input with 4 columns, reduction "none", no other option) and that
it is called exactly once per get_loss. After the trainer ends, result.json gains "kappa", "curve_loss_weight",
"patched_calls" and "sm217_wrapper_sha256".

The run tree's trainer is imported from SM217_RUN_TREE (default C:/Users/jonat/workspace/wt/sm195-run, 7b7a86c7).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

RUN_TREE = Path(os.environ.get("SM217_RUN_TREE", "C:/Users/jonat/workspace/wt/sm195-run"))
if str(RUN_TREE) not in sys.path:
    sys.path.insert(0, str(RUN_TREE))   # also seen by the trainer's spawned data workers (spawn copies sys.path)

CLAMP = 1e-5   # the stock out_p_binary clamp (variant_model.py)


def split_argv(argv):
    kappa, weight, rest, i = 1.0, 1.0, [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("--kappa", "--curve-weight"):
            v = argv[i + 1]
            i += 2
        elif a.startswith("--kappa=") or a.startswith("--curve-weight="):
            a, v = a.split("=", 1)
            i += 1
        else:
            rest.append(a)
            i += 1
            continue
        if a == "--kappa":
            kappa = float(v)
        else:
            weight = float(v)
    return kappa, weight, rest


def mixed_loss(kappa, stock_ce):
    """K * CE4 + (1 - K) * BCE per row, for the instant head's call cross_entropy(logits[N, 4], rating[N], 'none')."""
    import torch

    def ce(input, target, *args, **kwargs):
        if args or set(kwargs) != {"reduction"} or kwargs["reduction"] != "none" or input.dim() != 2 \
                or input.shape[-1] != 4:
            raise RuntimeError(f"sm217: unexpected cross_entropy call {tuple(input.shape)} {args} {kwargs}")
        ce4 = stock_ce(input, target, reduction="none")
        # the stock out_p_binary and p_binary_loss (variant_model.py), in FP32
        p_pass = torch.clamp(1.0 - torch.softmax(input.float(), dim=-1)[:, 0], min=CLAMP, max=1.0 - CLAMP)
        bce = torch.nn.functional.binary_cross_entropy(p_pass, (target != 0).float(), reduction="none")
        return kappa * ce4 + (1.0 - kappa) * bce.to(ce4.dtype)

    return ce


def main():
    kappa, weight, rest = split_argv(sys.argv[1:])
    if not 0.0 <= kappa <= 1.0:
        raise SystemExit("--kappa must be in [0, 1]")
    loss = rest[rest.index("--loss") + 1] if "--loss" in rest else "instant"
    if loss != "both":
        raise SystemExit("sm217_train.py: only --loss both (two-head models); Instant-Only arms use sm216_train.py")
    from scripts import sm195_train as T
    if Path(T.__file__).resolve().parents[1] != RUN_TREE.resolve():
        raise SystemExit(f"sm195_train imported from {T.__file__}, not from {RUN_TREE}")
    import torch
    F = torch.nn.functional
    stock_build = T.build
    calls = {"get_loss": 0, "patched": 0}

    def build(base, arm, device, arch):
        master, model, writers = stock_build(base, arm, device, arch)
        if weight != 1.0:   # as sm209_train.py
            for m in (master, model):
                if not hasattr(m, "curve_loss_weight"):
                    raise SystemExit("curve_loss_weight needs the Expertium variant loss")
                m.curve_loss_weight = weight
        if kappa != 1.0:
            stock_get_loss = model.get_loss
            stock_ce = F.cross_entropy
            patched = mixed_loss(kappa, stock_ce)

            def counted(*a, **k):
                calls["patched"] += 1
                return patched(*a, **k)

            def get_loss(batch, kd_mix=None):
                if kd_mix is not None:
                    raise RuntimeError("sm217: no teacher (kd_mix) in this recipe")
                before = calls["patched"]
                F.cross_entropy = counted
                try:
                    out = stock_get_loss(batch)
                finally:
                    F.cross_entropy = stock_ce
                calls["get_loss"] += 1
                if out is not None and calls["patched"] != before + 1:
                    raise RuntimeError(f"sm217: the instant cross-entropy ran {calls['patched'] - before} times")
                return out

            model.get_loss = get_loss   # the trainer calls model.get_loss(batch) on the BF16 compute copy
        return master, model, writers

    T.build = build
    sys.argv = [T.__file__] + rest
    T.main()
    out = Path(rest[rest.index("--out") + 1])
    res_path = out / "result.json"
    extra = {"kappa": kappa, "curve_loss_weight": weight, "patched_calls": calls["patched"],
             "get_loss_calls": calls["get_loss"],
             "sm217_wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if res_path.exists():
        r = json.loads(res_path.read_text())
        r.update(extra)
        res_path.write_text(json.dumps(r, indent=1))
    print(json.dumps({"sm217": extra}), flush=True)


if __name__ == "__main__":
    main()

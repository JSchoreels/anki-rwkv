#!/usr/bin/env python
"""CPU verification for the `fork` / `fork-interleaved` presets and opt-in `contractive` penalty.

Verifies:
1. `fork` and `fork-interleaved` build with identical parameter counts (2,762,884) and state shapes.
2. Default-off bit-exact parity: `VariantSrsRWKV` with `contractive` unset matches stock forward, loss,
   and every gradient (`torch.equal`) in both eager and TorchScript modes.
3. Opt-in `contractive` penalty: exact match to the standalone rank-1 bound reference, skip-mask handling,
   finite non-zero gradients into `a_lora_simple` / `d_lora_mlp` / `k_scale_linear` / `W_k` on penalized
   streams, and zero penalty contribution on non-penalized streams (`card_id`, `note_id`).
4. Instance-owned records & review invariants:
   - `forward_batch_variant` outside `get_loss` leaves zero records on every layer;
   - `eval()` mode skips penalty recomputation (bitwise equal to off, zero records);
   - `apply_contractive_penalty(model, False)` / `None` symmetrically switches the penalty back off;
   - `copy.deepcopy(model)` (eager mode) keeps records and flags completely isolated;
   - strict option validation in `scripts.expertium_options.apply_contractive_penalty`.
"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _synthetic_batch(d_in: int = 92, n_rows: int = 8):
    torch.manual_seed(7)
    start = torch.randn(n_rows, d_in)
    sub_gather = [[torch.arange(n_rows, dtype=torch.int32)] for _ in range(5)]
    sub_gather_lens = [[n_rows] for _ in range(5)]
    time_shift_selects = [[torch.clamp(torch.arange(n_rows, dtype=torch.int64) - 1, min=0)] for _ in range(5)]
    skips = [[torch.tensor([False, True, False, False, True, False, False, False], dtype=torch.bool)] for _ in range(5)]
    labels = torch.zeros(n_rows, 1, 7)
    labels[:, 0, 0] = torch.tensor([60.0, 600.0, 3600.0, 86400.0, 86400.0 * 7, 86400.0 * 30, 86400.0 * 90, 86400.0 * 180])
    labels[:, 0, 2] = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    labels[:, 0, 3] = torch.tensor([3.0, 1.0, 3.0, 4.0, 1.0, 2.0, 3.0, 1.0])
    labels[:, 0, 4] = 1.0
    labels[:, 0, 5] = 1.0
    labels[:, 0, 6] = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    label_review_th = torch.arange(1, n_rows + 1, dtype=torch.int64).unsqueeze(1)
    return SimpleNamespace(
        start=start,
        sub_gather=sub_gather,
        sub_gather_lens=sub_gather_lens,
        time_shift_selects=time_shift_selects,
        skips=skips,
        num_data=n_rows,
        labels=labels,
        label_review_th=label_review_th,
    )


def _reference_contractive_excess_np(w, a, kd, skip):
    w = np.asarray(w, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    kd = np.asarray(kd, dtype=np.float64)
    skip = np.asarray(skip, dtype=bool)
    a_bar = a.mean(axis=-1, keepdims=True)
    e_norm = np.linalg.norm(kd, axis=-1) * np.linalg.norm((a - a_bar) * kd, axis=-1)
    rho_sym = np.maximum(w.max(axis=-1), a_bar[..., 0] * np.sum(kd * kd, axis=-1) - w.min(axis=-1))
    excess = np.maximum(rho_sym + e_norm - 1.0, 0.0)
    active = np.broadcast_to(~skip[..., None], excess.shape)
    return float(np.sum(np.where(active, excess * excess, 0.0))), int(np.sum(active))


def _assert_all_records_clean(model):
    for i, layer in model.layer_steps:
        blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
        assert blk._contractive_active is False, f"Stale _contractive_active on stream={i} layer={layer}"
        assert len(blk._contractive_sq) == 0, f"Stale _contractive_sq on stream={i} layer={layer}"
        assert len(blk._contractive_n) == 0, f"Stale _contractive_n on stream={i} layer={layer}"


def main():
    from expertium.model.variant_model import contractive_excess
    from expertium.variants import build, variant
    from scripts.expertium_options import apply_contractive_penalty

    jit_on = bool(torch.jit._state._enabled)

    # 1. Parameter count & layer-schedule parity for fork vs fork-interleaved
    torch.manual_seed(0)
    m_seq = build("fork").train()
    torch.manual_seed(0)
    m_int = build("fork-interleaved").train()
    p_seq = sum(p.numel() for p in m_seq.parameters())
    p_int = sum(p.numel() for p in m_int.parameters())
    assert p_seq == p_int == 2_762_884, f"Unexpected param counts: seq={p_seq}, int={p_int}"
    assert variant("fork").interleave is False and variant("fork-interleaved").interleave is True
    assert len(m_int.layer_steps) == sum(m_int.stream_depths) == 16

    # 2. Contractive excess reference parity + skip mask + uniform-a exact zero
    torch.manual_seed(1)
    w = torch.empty(2, 6, 4, 8).uniform_(0.95, 0.9999)
    a = torch.empty(2, 6, 4, 8).uniform_(0.05, 0.95)
    kd = torch.nn.functional.normalize(torch.randn(2, 6, 4, 8), dim=-1) * 0.9
    skip = torch.tensor([[False, True, False, False, True, False], [True, False, False, True, False, False]])
    sq_t, n_t = contractive_excess(w, a, kd, skip)
    sq_np, n_np = _reference_contractive_excess_np(w.numpy(), a.numpy(), kd.numpy(), skip.numpy())
    assert int(n_t.item()) == n_np and abs(float(sq_t.item()) - sq_np) < 1e-6, (sq_t.item(), sq_np)
    a_unif = torch.full_like(a, 0.4)
    w_long = torch.full_like(w, 0.99999)
    sq_u, _ = contractive_excess(w_long, a_unif, kd, skip)
    assert float(sq_u.item()) == 0.0, f"Uniform a should have 0 excess, got {sq_u.item()}"

    # 3. Default-off bit-exact parity (eager + TorchScript, warmed past JIT profiling pass)
    batch = _synthetic_batch(d_in=m_seq.features2card[0].in_features, n_rows=8)
    torch.manual_seed(2)
    base_a = build("iter36").train()
    base_b = build("iter36").train()
    base_b.load_state_dict(base_a.state_dict())
    assert apply_contractive_penalty(base_b, False) is None
    assert base_b.contractive_scale == 0.0
    for m_warm in (base_a, base_b):
        for _ in range(2):
            m_warm.zero_grad(set_to_none=True)
            m_warm.get_loss(batch).average_loss.backward()
        m_warm.zero_grad(set_to_none=True)
    torch.manual_seed(99)
    stats_a = base_a.get_loss(batch)
    torch.manual_seed(99)
    stats_b = base_b.get_loss(batch)
    assert torch.equal(stats_a.average_loss, stats_b.average_loss)
    stats_a.average_loss.backward()
    stats_b.average_loss.backward()
    for (na, pa), (_, pb) in zip(base_a.named_parameters(), base_b.named_parameters()):
        if pa.grad is None:
            assert pb.grad is None, f"Unexpected grad on {na}"
        else:
            assert torch.equal(pa.grad, pb.grad), f"Default-off grad mismatch on {na}"

    # 4. Opt-in contractive penalty on fork-interleaved: finite loss, strict delta, and gradient flow
    m_pen = build("fork-interleaved").train()
    with torch.no_grad():
        for name, p in m_pen.named_parameters():
            if any(k in name for k in ("W_k", "a_lora_simple", "d_lora_mlp", "k_scale_linear")):
                p.add_(torch.randn_like(p) * 0.2)
    m_nop = build("fork-interleaved").train()
    m_nop.load_state_dict(m_pen.state_dict())
    applied = apply_contractive_penalty(m_pen, {"scale": 0.1, "streams": ["deck_id", "preset_id", "user_id"]})
    assert applied == {"scale": 0.1, "streams": ["deck_id", "preset_id", "user_id"]}
    for i, layer in m_pen.layer_steps:
        blk = getattr(getattr(m_pen.rwkv_modules, str(i)).blocks, str(layer))
        assert blk.contractive_on == (i in (1, 3, 4))

    # 4a. Direct forward outside get_loss leaves zero records
    with torch.no_grad():
        m_pen.forward_batch_variant(
            batch.start, batch.sub_gather, batch.sub_gather_lens,
            batch.time_shift_selects, batch.skips, batch.num_data,
        )
    _assert_all_records_clean(m_pen)

    # 4b. eval() skips recompute completely (bitwise equal to off, zero records)
    m_pen.eval()
    m_nop.eval()
    with torch.no_grad():
        eval_pen = m_pen.get_loss(batch).average_loss
        eval_nop = m_nop.get_loss(batch).average_loss
    assert torch.equal(eval_pen, eval_nop), f"eval() mismatch: {eval_pen.item()} vs {eval_nop.item()}"
    _assert_all_records_clean(m_pen)
    m_pen.train()
    m_nop.train()

    # 4c. train() adds strictly positive penalty delta and flows gradients into penalized streams
    torch.manual_seed(101)
    loss_nop = m_nop.get_loss(batch).average_loss
    torch.manual_seed(101)
    loss_pen = m_pen.get_loss(batch).average_loss
    _assert_all_records_clean(m_pen)
    assert torch.isfinite(loss_pen) and loss_pen.item() > loss_nop.item(), (loss_pen.item(), loss_nop.item())
    (loss_pen - loss_nop.detach()).backward()
    pen_grad_norm = 0.0
    for i, layer in m_pen.layer_steps:
        if i not in (1, 3, 4):
            continue
        blk = getattr(getattr(m_pen.rwkv_modules, str(i)).blocks, str(layer))
        for sub in ("a_lora_simple", "d_lora_mlp", "k_scale_linear", "W_k"):
            for p in getattr(blk.time_mixer, sub).parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
                pen_grad_norm += float(p.grad.abs().sum().item())
    assert pen_grad_norm > 0.0, "No gradient flowed into penalized streams"

    # 4d. copy.deepcopy isolation in eager mode
    if not jit_on:
        m_pen.zero_grad(set_to_none=True)
        m_copy = copy.deepcopy(m_pen)
        assert apply_contractive_penalty(m_copy, False) is None
        assert m_copy.contractive_scale == 0.0 and m_pen.contractive_scale == 0.1
        torch.manual_seed(101)
        loss_copy = m_copy.get_loss(batch).average_loss
        torch.manual_seed(101)
        loss_orig = m_pen.get_loss(batch).average_loss
        assert torch.equal(loss_copy, loss_nop)
        assert torch.equal(loss_orig, loss_pen)
        _assert_all_records_clean(m_pen)
        _assert_all_records_clean(m_copy)

    # 4e. Symmetric True -> False and True -> None turn-off
    for off_val in (False, None):
        apply_contractive_penalty(m_pen, True)
        assert m_pen.contractive_scale == 0.1
        assert apply_contractive_penalty(m_pen, off_val) is None
        assert m_pen.contractive_scale == 0.0
        for i, layer in m_pen.layer_steps:
            blk = getattr(getattr(m_pen.rwkv_modules, str(i)).blocks, str(layer))
            assert blk.contractive_on is False
        _assert_all_records_clean(m_pen)
        for m_warm in (m_nop, m_pen):
            m_warm.zero_grad(set_to_none=True)
            m_warm.get_loss(batch).average_loss.backward()
            m_warm.zero_grad(set_to_none=True)
        torch.manual_seed(102)
        l_off = m_pen.get_loss(batch).average_loss
        torch.manual_seed(102)
        l_ref = m_nop.get_loss(batch).average_loss
        assert torch.equal(l_off, l_ref), f"Symmetric {off_val!r} mismatch: {l_off.item()} vs {l_ref.item()}"

    # 5. Strict option validation
    m_val = build("iter36").eval()
    assert apply_contractive_penalty(m_val, None) is None
    assert apply_contractive_penalty(m_val, False) is None
    assert apply_contractive_penalty(m_val, True) == {"scale": 0.1, "streams": ["deck_id", "preset_id", "user_id"]}
    for bad in (
        {"bogus": 1},
        {"scale": -0.1},
        {"scale": float("nan")},
        {"scale": True},
        {"streams": []},
        {"streams": ["deck_id", "deck_id"]},
        {"streams": ["unknown_id"]},
        1,
        "true",
    ):
        try:
            apply_contractive_penalty(m_val, bad)
            raise AssertionError(f"Expected ValueError for contractive={bad!r}")
        except ValueError:
            pass

    print(
        f"PASS (JIT={jit_on}): fork==fork-interleaved ({p_int:,} params), "
        f"default-off bitwise equal, eval-skip bitwise equal, True->False/None symmetric, "
        f"excess ref err={abs(float(sq_t.item()) - sq_np):.2e}, "
        f"uniform-a=0.0, penalty delta={float(loss_pen.item() - loss_nop.item()):+.2e}, validation OK"
    )


if __name__ == "__main__":
    main()

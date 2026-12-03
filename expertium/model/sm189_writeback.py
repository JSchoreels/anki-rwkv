"""Top-down write-back to card and note states (SM189, artifacts/small-model/sm189/design.md on branch sm189).

Idea and reference implementation: suggested by Logic (Anki RWKV Discord). Ported after review from
Logiquo/anki-rwkv@e3ea08ff7afd0cabafe8e0a4bd0d563a9b31e9a0 (branch exp/tiny-io-writeback; the code in that tree last
changed in c592af47): scripts/exp009_self_replace_lab.py (SelfReplaceWriterV2, DualStreamSelfReplaceV2,
forward_arm_logits with Picard passes and the unrolled gradient) and rwkv/model/cross_card_writeback.py
(_card0_pre_wkv, _card0_post_wkv, run_interleaved_wkv_buckets, instant_head_logits, compute_instant_losses).
Nothing here is imported unless a caller asks for it (scripts/sm189_train.py, or the scorer with SM189_WRITERS set):
the stock model, trainer and scorer are unchanged.

The write (per answer row = update pass, skip 0 in the card / note stream; never on a query row): after the whole
review is processed, card_writer and note_writer read u = [LN(h_sup), LN(h_sup - h_card0)] (h_card0 = the residual
stream after card:0, h_sup = the residual stream after user:0 by default, see H_SOURCE) and write one extra RWKV-7 step
into the card:0 (note:0) WKV state of that card (note): w = 1, kd = k_hat (unit per head), a = g * a_raw (per head,
per channel), k = k_hat * a, v = v_raw, r = 0, i.e. S <- S + (v - S k_hat) (a * k_hat)^T per head (a generalised delta
rule: a = beta * 1 is the plain rule). Only the WKV matrix state changes; the token-shift vectors and the state size
are unchanged (+0 B per card and per note).

Training and scoring see the whole history at once, so the writes (which depend on the top of the stack at the answer
row and change card:0 / note:0 at that entity's later rows) are solved by Picard passes: pass 1 without writes, each
later pass with the writes computed from the previous pass's h_sup / h_card0 at the answer rows (K = 3 trained depth).
Logic's audit found K = 3 equal to K = 4 to 6 decimals and to a true online one-row-at-a-time run.
"""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PORTED_FROM = "Logiquo/anki-rwkv@e3ea08ff7afd0cabafe8e0a4bd0d563a9b31e9a0"
CARD, NOTE, USER = 0, 2, 4          # rwkv_modules / batch stream order (card, deck, note, preset, user)
H_SOURCE_DEFAULT = "user_id:0"     # Logic's h_sup: the residual stream after user:0 (layer step n - 2 of six)


class SelfReplaceWriterV2(nn.Module):
    """Logic's V2 writer, verbatim shapes and init: 2 x LN(64) + fc1 128->128 + W_k / W_v / W_a (128->64), W_v_scale /
    W_g (128->4): 42,568 parameters. Gate init sigmoid(-2.5) (card) so the writes start small, not zero."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 128):
        super().__init__()
        self.H, self.K = n_heads, head_dim
        C = n_heads * head_dim
        self.norm_sup = nn.LayerNorm(d_model)
        self.norm_delta = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model * 2, hidden)
        self.W_k = nn.Linear(hidden, C)
        self.W_v = nn.Linear(hidden, C)
        self.W_v_scale = nn.Linear(hidden, n_heads)
        self.W_a = nn.Linear(hidden, C)
        self.W_g = nn.Linear(hidden, n_heads)
        nn.init.normal_(self.W_v.weight, std=0.08)
        nn.init.zeros_(self.W_v.bias)
        nn.init.zeros_(self.W_v_scale.weight)
        nn.init.constant_(self.W_v_scale.bias, -1.0)
        nn.init.zeros_(self.W_a.weight)
        nn.init.constant_(self.W_a.bias, 0.0)
        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, -2.5)

    def forward(self, h_sup: torch.Tensor, h_card0: torch.Tensor, zero_gate: bool = False):
        """[M, D] answer rows -> (kd, k, v, a) each [M, H, K] float32, and the mean a (a detached scalar)."""
        M, H, K = h_sup.size(0), self.H, self.K
        h_s = h_sup.float()
        h_d = h_s - h_card0.float()
        h = F.silu(self.fc1(torch.cat([self.norm_sup(h_s), self.norm_delta(h_d)], dim=-1)))
        k_hat = F.normalize(self.W_k(h).view(M, H, K), dim=-1, p=2.0)
        v_scale = torch.sigmoid(self.W_v_scale(h)).view(M, H, 1)
        v = v_scale * F.normalize(self.W_v(h).view(M, H, K), dim=-1, p=2.0)
        a_raw = torch.sigmoid(self.W_a(h)).view(M, H, K)
        g = (torch.zeros((M, H, 1), device=h.device, dtype=torch.float32) if zero_gate
             else torch.sigmoid(self.W_g(h)).view(M, H, 1))
        a = g * a_raw
        return k_hat, k_hat * a, v, a, (a.detach().mean() if M else h.new_zeros(()))


class Writers(nn.Module):
    """card_writer + note_writer (Logic's DualStreamSelfReplaceV2): 85,136 parameters; note gate init -3.0."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 128):
        super().__init__()
        self.card_writer = SelfReplaceWriterV2(d_model, n_heads, head_dim, hidden)
        self.note_writer = SelfReplaceWriterV2(d_model, n_heads, head_dim, hidden)
        nn.init.constant_(self.note_writer.W_g.bias, -3.0)


# ------------------------------------------------------------------ the written layer (card:0 / note:0)
def pre_wkv(tm, in_BTC, select_BT):
    """RWKV7TimeMixer.forward up to the WKV for a stream's layer 0, the stock arithmetic in the stock order (default
    switches; the scorer's state-VQ shift coding when the mixer has a slot). Returns (r, k, v, w, a, kd, g, v_C)."""
    from expertium.model import rwkv_model as erm
    assert tm.layer_id == 0 and not (tm.fused_shift or tm.native_shift or tm.exact_shift or tm.lane_masked)
    B, T, C = in_BTC.shape
    H, K = tm.H, tm.K
    x_BTC = tm.layer_norm(in_BTC)
    x_shift_BTC = torch.gather(x_BTC, dim=1, index=select_BT.unsqueeze(-1).expand(-1, -1, tm.d_model))
    if tm.state_vq_slot >= 0:
        x_shift_BTC = erm.vq_shift(x_shift_BTC, select_BT, tm.state_vq_slot, 0)
    rkvdag = torch.lerp(x_BTC.unsqueeze(0), x_shift_BTC.unsqueeze(0), tm.rkvdag_lerp)
    r_BTC, k_BTC, v_BTC, d_BTC, a_BTC, g_BTC, k_scale_BTC, v_scale_BTC = rkvdag.unbind(dim=0)
    r_BTC = tm.W_r(r_BTC)
    k_BTC = tm.W_k(k_BTC)
    k_scale = torch.nn.functional.sigmoid(tm.k_scale_linear(k_scale_BTC))
    v_scale = torch.nn.functional.sigmoid(tm.v_scale_linear(v_scale_BTC))
    v_BTC = tm.W_v(v_BTC)
    a_BTC = torch.nn.functional.sigmoid(tm.a_lora_simple(a_BTC))
    g_BTC = tm.lora_B_g(torch.nn.functional.sigmoid(tm.lora_A_g(g_BTC)))
    _d = -0.5 - torch.nn.functional.softplus(-tm.d_lora_mlp(d_BTC))
    w_BTC = torch.exp(-torch.exp(_d.float()))
    k_BTHK = k_scale.unsqueeze(-1) * torch.nn.functional.normalize(k_BTC.view(B, T, H, K), dim=-1, p=2.0)
    r_BTHK = r_BTC.view(B, T, H, K)
    v_BTHK = v_scale.unsqueeze(-1) * torch.nn.functional.normalize(v_BTC.view(B, T, H, K), dim=-1, p=2.0)
    a_BTHK = a_BTC.view(B, T, H, K)
    kd_BTHK = k_BTHK
    return r_BTHK, k_BTHK * a_BTHK, v_BTHK, w_BTC.view(B, T, H, K), a_BTHK, kd_BTHK, g_BTC, v_BTC


def post_wkv(block, in_BTC, out_BTHK, r_BTHK, k_BTHK, v_BTHK, g_BTC, select_BT):
    """The rest of RWKV7TimeMixer.forward (default switches), then the layer's channel mixer and dropout."""
    tm = block.time_mixer
    B, T, C = in_BTC.shape
    out_BTC = tm.out_group_norm(out_BTHK.reshape(B * T, C)).view(B, T, C)
    bonus_BTC = ((r_BTHK * tm.bonus * k_BTHK).sum(dim=-1, keepdim=True) * v_BTHK).view(B, T, C)
    x = in_BTC + tm.dropout(tm.W_o(g_BTC * (out_BTC + bonus_BTC)))
    if block.cmix_stripped:
        return x
    return block.dropout(block.channel_mixer(x, time_shift_select_BT=select_BT))


def interleaved_wkv(r, k, v, w, a, kd, skip, wkd, wk, wv, wa):
    """Training / float WKV with one virtual step after every non-skipped row: the row's write (wkd, wk, wv, wa, all
    [B, T, H, K]; w = 1, r = 0). Equals Logic's run_interleaved_wkv_buckets (time key 2t + 1 = right after the answer
    row of the same entity), laid out in the split's own padded rows: [B, 2T] with real rows at even positions."""
    from expertium.model.rwkv_ops import RWKV7_WKV, reference_rwkv7
    B, T, H, K = r.shape
    dt = r.dtype

    def lace(x, y):
        return torch.stack([x, y.to(x.dtype)], dim=2).reshape(B, 2 * T, H, K).contiguous()
    R = lace(r, torch.zeros_like(r))
    Kk, V, A, KD = lace(k, wk), lace(v, wv), lace(a, wa), lace(kd, wkd)
    W = lace(w.float(), torch.ones_like(w, dtype=torch.float32))
    S = torch.stack([skip, skip], dim=2).reshape(B, 2 * T).contiguous()
    if r.is_cuda:
        out = RWKV7_WKV.apply(R, Kk, V, W, A, KD, S)
    else:
        out = reference_rwkv7(R, Kk, V, W, A, KD, S)
    return out.view(B, T, 2, H, K)[:, :, 0].to(dt)


def encode_with_write(codec, nxt, left_prev, v, v2, n, rows_quant):
    """scripts.state_lowrank.LowRankCodec.encode (its torch branch) when a review stores S after the answer step AND the
    write step: the stored columns lie in span(previous left factors, v, v2) instead of span(previous, v). Same tier
    rule as shipped (rank min(n, tier) with n = the entity's answer count), same int8 factor coding. v2 None = the
    stock encode exactly (proof only)."""
    from scripts.state_lowrank import lowrank_factors, quant_vectors
    kind = codec.kind_of(n)
    stored = nxt
    left_new = torch.zeros_like(left_prev)
    if codec.rmax:
        r_eff = torch.minimum(n, kind.clamp(min=0))
        P = torch.cat([left_prev, v.unsqueeze(-1)] + ([] if v2 is None else [v2.unsqueeze(-1)]), -1)
        finite = torch.isfinite(nxt).flatten(2).all(-1) & torch.isfinite(P).flatten(2).all(-1)
        fin4 = finite[..., None, None]
        lf, rf = lowrank_factors(torch.where(fin4, nxt, torch.zeros_like(nxt)),
                                 torch.where(fin4, P, torch.zeros_like(P)), codec.rmax)
        comp = (torch.arange(codec.rmax, device=nxt.device)[None, :] < r_eff[:, None]).to(lf.dtype)
        lf = lf * comp[:, None, None, :]
        rf = rf * comp[:, None, :, None]
        if codec.qmax:
            lf = quant_vectors(lf, -2, codec.qmax)
            rf = quant_vectors(rf, -1, codec.qmax)
        stored = torch.where(fin4, lf @ rf, nxt)
        left_new = torch.where(fin4, lf, torch.zeros_like(lf))
    if codec.has_rows:
        rowsel = (kind < 0)
        if codec.rmax == 0:
            return rows_quant(nxt), left_new
        if bool(rowsel.any()):
            stored = stored.clone()
            stored[rowsel] = rows_quant(nxt[rowsel])
            left_new[rowsel] = 0
    return stored, left_new


def coded_wkv(score_codec, r, k, v, w, a, kd, skip, wkd, wk, wv, wa, span_write=True):
    """Scoring WKV of a written stream with the scorer's state codec (scripts.state_vq.SCORE[slot]): per row the stock
    step (the answer's output uses the float update), then on non-skipped rows the write step on that float state, then
    the stored state = the codec's reconstruction of the state after BOTH (as the phone stores it once per review).
    span_write False (proof only): the low-rank basis leaves out the write's v (the stock encode)."""
    from expertium.model.rwkv_ops import single_timestep
    from scripts.state_vq import IntScoreCodec, int_row_quant
    B, T, H, K = r.shape
    dev = r.device
    lowrank = getattr(score_codec, "loop", None) is not None
    if lowrank:
        codec = score_codec.codec
        rows_quant = score_codec.rows_quant
        left = torch.zeros(B, H, K, codec.rmax, dtype=torch.float32, device=dev)
    elif isinstance(score_codec, IntScoreCodec):
        quant = int_row_quant(score_codec.wkv_bits) if score_codec.wkv_bits else (lambda s: s)
    else:
        raise NotImplementedError(f"SM189: no write-aware loop for codec {type(score_codec).__name__}")
    out = torch.empty(B, T, H, K, dtype=k.dtype, device=dev)
    state = torch.zeros(B, H, K, K, dtype=torch.float32, device=dev)
    skip = skip.bool()
    counts = torch.cumsum((~skip).long(), 1)
    zero_r = torch.zeros(B, H, K, dtype=torch.float32, device=dev)
    one_w = torch.ones(B, H, K, dtype=torch.float32, device=dev)
    for t in range(T):
        vt = v[:, t].float()
        out[:, t], nxt = single_timestep(r[:, t].float(), k[:, t].float(), vt, w[:, t].float(), a[:, t].float(),
                                         kd[:, t].float(), state)
        rows = torch.nonzero(~skip[:, t]).flatten()
        if rows.numel():
            wvt = wv[rows, t].float()
            _, nxt2 = single_timestep(zero_r[rows], wk[rows, t].float(), wvt, one_w[rows], wa[rows, t].float(),
                                      wkd[rows, t].float(), nxt[rows])
            state = state.clone()
            if lowrank:
                s_new, l_new = encode_with_write(codec, nxt2, left[rows], vt[rows], wvt if span_write else None,
                                                 counts[rows, t], rows_quant)
                state[rows] = s_new
                left[rows] = l_new
            else:
                state[rows] = quant(nxt2)
    return out


def written_layer(block, x_in, select, skip, writes):
    """A card:0 / note:0 layer step with its rows' writes (wkd, wk, wv, wa: [B, T, H, K], zero on rows without one)."""
    from scripts import state_vq
    tm = block.time_mixer
    r, k, v, w, a, kd, g, v_C = pre_wkv(tm, x_in, select)
    if tm.state_vq_slot >= 0:
        out = coded_wkv(state_vq.SCORE[tm.state_vq_slot], r, k, v, w, a, kd, skip, *writes)
    else:
        out = interleaved_wkv(r, k, v, w, a, kd, skip, *writes)
    return post_wkv(block, x_in, out, r, k, v, g, select), v_C


# ------------------------------------------------------------------ Picard passes over the interleaved streams
def stream_maps(batch_sub_gather, n_canon, device):
    """VariantSrsRWKV._interleaved_streams' re-anchoring: per stream (fused gather, sizes, positions, targets)."""
    cur = torch.arange(n_canon, dtype=torch.long, device=device)
    gathers, positions, targets = [], [], []
    for splits in batch_sub_gather:
        sg, sp, st, parts = [], [], [], []
        for split in splits:
            index = split.long()
            canonical = torch.where(index >= 0, cur.index_select(0, index.clamp(min=0)), torch.full_like(index, -1))
            keep = torch.nonzero(canonical >= 0).squeeze(-1)
            sg.append(canonical)
            sp.append(keep)
            st.append(canonical.index_select(0, keep))
            parts.append(canonical)
        gathers.append(sg)
        positions.append(sp)
        targets.append(st)
        cur = torch.cat(parts)
    maps = []
    for i in range(len(gathers)):
        sizes = [c.numel() for c in gathers[i]]
        offsets = [0]
        for size in sizes[:-1]:
            offsets.append(offsets[-1] + size)
        maps.append((torch.cat(gathers[i]).clamp(min=0), sizes,
                     torch.cat([keep + o for keep, o in zip(positions[i], offsets)]), torch.cat(targets[i])))
    return maps


def parse_source(model, spec):
    """'user_id:0' (default, Logic's) / 'top' (the last layer step) / '<stream>:<layer>' -> a (stream, layer) step."""
    from expertium.variants import BATCH_STREAMS
    if spec == "top":
        return tuple(model.layer_steps[-1])
    stream, _, layer = spec.partition(":")
    step = (BATCH_STREAMS.index(stream), int(layer))
    if step not in [tuple(s) for s in model.layer_steps]:
        raise ValueError(f"SM189 h_sup source {spec!r} is not a layer step of this model")
    return step


class Picard:
    """The write-back forward over one batch: K passes (passes before the last stop after the h_sup step)."""

    def __init__(self, model, writers, k=3, unroll=1, source=H_SOURCE_DEFAULT, zero_gate=False):
        self.model, self.writers, self.k, self.unroll, self.zero_gate = model, writers, k, unroll, zero_gate
        self.source = parse_source(model, source)
        self.stats = {}

    def streams(self, x0, sub_gather, sub_lens, selects, skips):
        model = self.model
        n, D, dev = x0.size(0), model.d_model, x0.device
        maps = stream_maps(sub_gather, n, dev)
        # canonical answer rows of the card and note streams (skip 0 = the update pass)
        upd = {}
        for i in (CARD, NOTE):
            fg, _, fp, ft = maps[i]
            flat_skip = torch.cat([s.reshape(-1) for s in skips[i]]).bool()
            canon_skip = torch.ones(n, dtype=torch.bool, device=dev).index_copy(0, ft, flat_skip.index_select(0, fp))
            upd[i] = ~canon_skip
        ans = torch.nonzero(upd[CARD] | upd[NOTE]).squeeze(-1)
        self.stats["answer_rows"] = int(ans.numel())

        def one_pass(prev, need_final):
            writes = None
            if prev is not None:
                h_sup, h_c0 = prev
                hs, hc = h_sup.index_select(0, ans), h_c0.index_select(0, ans)
                writes = {}
                for i, writer in ((CARD, self.writers.card_writer), (NOTE, self.writers.note_writer)):
                    kd, k, v, a, am = writer(hs, hc, zero_gate=self.zero_gate)
                    self.stats[f"a_mean_{i}"] = float(am)
                    full = []
                    for t in (kd, k, v, a):
                        buf = torch.zeros((n,) + t.shape[1:], dtype=t.dtype, device=dev)
                        full.append(buf.index_copy(0, ans, t))
                    writes[i] = full
            x = x0
            v0s = [[None] * len(s) for s in sub_gather]
            h_c0 = h_sup = None
            for step, (i, layer) in enumerate(model.layer_steps):
                block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
                fg, fs, fp, ft = maps[i]
                outputs = []
                for s, x_split in enumerate(x.index_select(0, fg).split(fs)):
                    L = sub_lens[i][s]
                    x_in = x_split.view(-1, L, D)
                    sel, sk = selects[i][s].view(-1, L), skips[i][s].view(-1, L)
                    if writes is not None and layer == 0 and i in writes:
                        idx = sub_gather_canon(fg, fs, s)
                        wr = [t.index_select(0, idx).view((-1, L) + t.shape[1:]) for t in writes[i]]
                        x_out, v0s[i][s] = written_layer(block, x_in, sel, sk, wr)
                    else:
                        v0_in = torch.empty_like(x_in) if layer == 0 else v0s[i][s]
                        x_out, v0s[i][s] = block.forward(x_in, v0_in, sel, sk)
                    outputs.append(x_out.reshape(-1, D))
                x = x.index_copy(0, ft, torch.cat(outputs).index_select(0, fp))
                if step == 0:
                    h_c0 = x
                if (i, layer) == self.source:
                    h_sup = x
                    if not need_final:
                        break
            return (h_sup, h_c0), (x if need_final else None)

        K = max(1, self.k)
        grad_start = max(0, K - max(1, self.unroll)) if torch.is_grad_enabled() else K
        prev, x = None, None
        for p in range(K):
            last = p == K - 1
            if p < grad_start:
                with torch.no_grad():
                    prev, x = one_pass(prev, last)
            elif not last:   # Logic's unrolled pass: gradient checkpointing, exact gradients
                if prev is None:
                    prev = torch.utils.checkpoint.checkpoint(lambda _d: one_pass(None, False)[0], x0.new_zeros(1),
                                                             use_reentrant=False)
                else:
                    prev = torch.utils.checkpoint.checkpoint(lambda hs, hc: one_pass((hs, hc), False)[0], *prev,
                                                             use_reentrant=False)
            else:
                prev, x = one_pass(prev, True)
        return x


# ------------------------------------------------------------------ SM199: shared-bottleneck writer (card, deck, note)
# Idea and reference implementation: suggested by Logic (Anki RWKV Discord). Ported by hand (formulas and init only;
# nothing copied, imported or run) from Logiquo/anki-rwkv@08fc4c59c9d9f5f77ebe38ee16da482904cf547c (branch
# exp/tiny-io-writeback), scripts/exp011_five_layer_lab.py: SharedBottleneckMultiStreamWriter (arm d1_cdn_shared24 /
# d2_cdn_shared24, B = 24) and forward_5l_arm (h_stream_s = the residual stream right after stream s's layer-0 step,
# h_sup after user:0, Picard passes); writer key of the evaluator at 5bfa2b741b40a354fde41a63440dda5dc4cfbff0.
# Design: artifacts/small-model/sm199/design.md section 1 (branch sm199). Opt-in: the SM189 classes above are unchanged.
SHARED_PORTED_FROM = ("Logiquo/anki-rwkv@08fc4c59c9d9f5f77ebe38ee16da482904cf547c "
                      "(+ 5bfa2b741b40a354fde41a63440dda5dc4cfbff0)")
STREAM_INDEX = {"card": 0, "deck": 1, "note": 2}


class SharedBottleneckWriters(nn.Module):
    """For each written stream s (card, deck, note), at an answer row:
         z_s = SiLU(fc_sup(LN_sup(h_sup)) + fc_delta(LN_delta(h_sup - h_s)) + bias_s)            [M, B]
         k_hat = normalise per head(W_k z_s); v = sigmoid(W_v_scale z_s) (per head) x normalise per head(W_v z_s);
         a = sigmoid(W_g z_s) (per head) x sigmoid(W_a z_s) (per channel); the write: w = 1, r = 0, kd = k_hat,
         k = k_hat * a, i.e. S <- S + (v - S k_hat)(a * k_hat)^T on each head (one rank-1 delta-rule step, +0 B).
    fc_sup (64 -> B, bias) and fc_delta (64 -> B, no bias) and both LayerNorms are shared; bias_s and the heads are per
    stream. B = 24, three streams: 3,352 + 3 x 5,024 = 18,424 parameters. Init: W_v normal(0.08), bias 0; W_v_scale
    weight 0, bias -1; W_a weight 0, bias 0; W_g weight 0, bias -2.5 (card) / -3.0 (deck, note); bias_s 0; W_k, fc_sup,
    fc_delta PyTorch defaults. Parameter names follow the source (stream_bias.<s>, heads.<s>.W_*), so the optimizer's
    name rules ("scale" / "W_g" -> AdamW without decay) apply as there."""

    kind = "shared"

    def __init__(self, streams=("card", "deck", "note"), d_model: int = 64, n_heads: int = 4, head_dim: int = 16,
                 bottleneck: int = 24):
        super().__init__()
        streams = tuple(streams)
        if not streams or any(s not in STREAM_INDEX for s in streams) or len(set(streams)) != len(streams):
            raise ValueError(f"SM199 writer streams {streams!r}: a subset of card, deck, note")
        self.streams = tuple(sorted(streams, key=STREAM_INDEX.get))
        self.H, self.K, self.B = n_heads, head_dim, bottleneck
        C = n_heads * head_dim
        self.norm_sup = nn.LayerNorm(d_model)
        self.norm_delta = nn.LayerNorm(d_model)
        self.fc_sup = nn.Linear(d_model, bottleneck)
        self.fc_delta = nn.Linear(d_model, bottleneck, bias=False)
        self.stream_bias = nn.ParameterDict()
        self.heads = nn.ModuleDict()
        for s in self.streams:
            self.stream_bias[s] = nn.Parameter(torch.zeros(bottleneck))
            head = nn.ModuleDict({"W_k": nn.Linear(bottleneck, C), "W_v": nn.Linear(bottleneck, C),
                                  "W_v_scale": nn.Linear(bottleneck, n_heads), "W_a": nn.Linear(bottleneck, C),
                                  "W_g": nn.Linear(bottleneck, n_heads)})
            nn.init.normal_(head["W_v"].weight, std=0.08)
            nn.init.zeros_(head["W_v"].bias)
            nn.init.zeros_(head["W_v_scale"].weight)
            nn.init.constant_(head["W_v_scale"].bias, -1.0)
            nn.init.zeros_(head["W_a"].weight)
            nn.init.constant_(head["W_a"].bias, 0.0)
            nn.init.zeros_(head["W_g"].weight)
            nn.init.constant_(head["W_g"].bias, -2.5 if s == "card" else -3.0)
            self.heads[s] = head

    @staticmethod
    def streams_of(state_dict):
        """The written streams of a saved state dict (heads.<stream>.*), in stream order."""
        found = {k.split(".")[1] for k in state_dict if k.startswith("heads.")}
        return tuple(sorted(found, key=STREAM_INDEX.get))

    def encode_sup(self, h_sup):
        return self.fc_sup(self.norm_sup(h_sup.float()))

    def stream(self, name, h_sup, h_s, sup=None, zero_gate=False):
        """[M, D] answer rows -> (kd, k, v, a) each [M, H, K] float32, and the mean a (a detached scalar)."""
        M, H, K = h_sup.size(0), self.H, self.K
        h_sup = h_sup.float()
        if sup is None:
            sup = self.encode_sup(h_sup)
        z = F.silu(sup + self.fc_delta(self.norm_delta(h_sup - h_s.float())) + self.stream_bias[name])
        hd = self.heads[name]
        k_hat = F.normalize(hd["W_k"](z).view(M, H, K), dim=-1, p=2.0)
        v = torch.sigmoid(hd["W_v_scale"](z)).view(M, H, 1) * F.normalize(hd["W_v"](z).view(M, H, K), dim=-1, p=2.0)
        a_raw = torch.sigmoid(hd["W_a"](z)).view(M, H, K)
        g = (torch.zeros((M, H, 1), device=z.device, dtype=torch.float32) if zero_gate
             else torch.sigmoid(hd["W_g"](z)).view(M, H, 1))
        a = g * a_raw
        return k_hat, k_hat * a, v, a, (a.detach().mean() if M else z.new_zeros(()))


class PicardShared(Picard):
    """SM189's Picard passes for the shared-bottleneck writer: every stream in writers.streams is written at its own
    layer-0 step; each stream's write at an answer row reads h_sup (the source step, user:0 by default) and h_s = the
    residual stream right after that stream's layer-0 step, both from the previous pass. Passes before the last stop
    after the source step; the gradient flows through the last `unroll` passes (checkpointed as SM189's).
    write_mask (proof only, default None = no effect): bool [n canonical rows]; answer rows outside it write nothing
    (a = 0 and k = 0: the write step is the identity, as the zero gate)."""

    def __init__(self, model, writers, k=3, unroll=1, source=H_SOURCE_DEFAULT, zero_gate=False):
        super().__init__(model, writers, k=k, unroll=unroll, source=source, zero_gate=zero_gate)
        self.targets = [STREAM_INDEX[s] for s in writers.streams]
        steps = [tuple(s) for s in model.layer_steps]
        for i in self.targets:
            if (i, 0) not in steps or steps.index((i, 0)) >= steps.index(self.source):
                raise ValueError(f"SM199: stream {i}'s layer 0 must come before the source step {self.source}")
        self.write_mask = None

    def _setup(self, x0, sub_gather, skips):
        n, dev = x0.size(0), x0.device
        maps = stream_maps(sub_gather, n, dev)
        upd = {}
        for i in self.targets:
            fg, _, fp, ft = maps[i]
            flat_skip = torch.cat([s.reshape(-1) for s in skips[i]]).bool()
            canon_skip = torch.ones(n, dtype=torch.bool, device=dev).index_copy(0, ft, flat_skip.index_select(0, fp))
            upd[i] = ~canon_skip
        any_upd = torch.zeros(n, dtype=torch.bool, device=dev)
        for i in self.targets:
            any_upd = any_upd | upd[i]
        ans = torch.nonzero(any_upd).squeeze(-1)
        self.stats["answer_rows"] = int(ans.numel())
        return maps, upd, ans

    def _pass(self, ctx, prev, need_final):
        x0, sub_gather, sub_lens, selects, skips, maps, ans = ctx
        model, writers = self.model, self.writers
        n, D, dev = x0.size(0), model.d_model, x0.device
        writes = None
        if prev is not None:
            hs = prev[0].index_select(0, ans)
            sup = writers.encode_sup(hs)
            mask = None
            if self.write_mask is not None:
                mask = self.write_mask.index_select(0, ans).to(torch.float32).view(-1, 1, 1)
            writes = {}
            for j, i in enumerate(self.targets):
                name = writers.streams[j]
                kd, k, v, a, am = writers.stream(name, hs, prev[1 + j].index_select(0, ans), sup,
                                                 zero_gate=self.zero_gate)
                if mask is not None:
                    k, a = k * mask, a * mask
                self.stats[f"a_mean_{name}"] = float(am)
                full = []
                for t in (kd, k, v, a):
                    buf = torch.zeros((n,) + t.shape[1:], dtype=t.dtype, device=dev)
                    full.append(buf.index_copy(0, ans, t))
                writes[i] = full
        x = x0
        v0s = [[None] * len(s) for s in sub_gather]
        captured, h_sup = {}, None
        for step, (i, layer) in enumerate(model.layer_steps):
            block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
            fg, fs, fp, ft = maps[i]
            outputs = []
            for s, x_split in enumerate(x.index_select(0, fg).split(fs)):
                L = sub_lens[i][s]
                x_in = x_split.view(-1, L, D)
                sel, sk = selects[i][s].view(-1, L), skips[i][s].view(-1, L)
                if writes is not None and layer == 0 and i in writes:
                    idx = sub_gather_canon(fg, fs, s)
                    wr = [t.index_select(0, idx).view((-1, L) + t.shape[1:]) for t in writes[i]]
                    x_out, v0s[i][s] = written_layer(block, x_in, sel, sk, wr)
                else:
                    v0_in = torch.empty_like(x_in) if layer == 0 else v0s[i][s]
                    x_out, v0s[i][s] = block.forward(x_in, v0_in, sel, sk)
                outputs.append(x_out.reshape(-1, D))
            x = x.index_copy(0, ft, torch.cat(outputs).index_select(0, fp))
            if layer == 0 and i in self.targets:
                captured[i] = x
            if (i, layer) == self.source:
                h_sup = x
                if not need_final:
                    break
        return (h_sup,) + tuple(captured[i] for i in self.targets), (x if need_final else None)

    def streams(self, x0, sub_gather, sub_lens, selects, skips):
        maps, _, ans = self._setup(x0, sub_gather, skips)
        ctx = (x0, sub_gather, sub_lens, selects, skips, maps, ans)
        K = max(1, self.k)
        grad_start = max(0, K - max(1, self.unroll)) if torch.is_grad_enabled() else K
        prev, x = None, None
        for p in range(K):
            last = p == K - 1
            if p < grad_start:
                with torch.no_grad():
                    prev, x = self._pass(ctx, prev, last)
            elif not last:   # unrolled pass: gradient checkpointing, exact gradients (SM189's)
                if prev is None:
                    prev = torch.utils.checkpoint.checkpoint(lambda _d: self._pass(ctx, None, False)[0],
                                                             x0.new_zeros(1), use_reentrant=False)
                else:
                    prev = torch.utils.checkpoint.checkpoint(lambda *pv: self._pass(ctx, pv, False)[0], *prev,
                                                             use_reentrant=False)
            else:
                prev, x = self._pass(ctx, prev, True)
        return x

    @torch.no_grad()
    def online(self, x0, sub_gather, sub_lens, selects, skips):
        """Proof only: the true online recurrence, one answer row at a time. For the j-th answer row t (row order), a
        pass whose writes are those of the answer rows before t only (each computed from its own settled h) gives t's
        settled h_sup / h_s (row t reads nothing written at or after t: its own write is placed after it); a last pass
        with every write gives the output. len(answer rows) + 1 passes."""
        maps, _, ans = self._setup(x0, sub_gather, skips)
        ctx = (x0, sub_gather, sub_lens, selects, skips, maps, ans)
        n = x0.size(0)
        first, _ = self._pass(ctx, None, False)
        settled = [torch.zeros_like(h) for h in first]
        saved = self.write_mask
        try:
            for j, t in enumerate(ans.tolist()):
                mask = torch.zeros(n, dtype=torch.bool, device=x0.device)
                mask[ans[:j]] = True
                self.write_mask = mask
                cur, _ = self._pass(ctx, tuple(settled), False)
                for h, c in zip(settled, cur):
                    h[t] = c[t]
            self.write_mask = None
            _, x = self._pass(ctx, tuple(settled), True)
        finally:
            self.write_mask = saved
        return x


def sub_gather_canon(fused_gather, sizes, s):
    """Canonical row of every padded row of split s of a stream (padding rows read row 0, their writes are unused:
    padding rows are skipped)."""
    start = sum(sizes[:s])
    return fused_gather[start:start + sizes[s]]


def instant_logits(model, x):
    """Logic's instant_head_logits = the variant model's head_p path: p_linear(head_p(prehead_dropout(prehead_norm(x))))."""
    h = model.prehead_dropout(model.prehead_norm(x))
    return model.p_linear(model.head_p(h).float())


def instant_losses(p_logits, labels):
    """Logic's compute_instant_losses: 4-class CE on query rows with a label (training objective) and binary LogLoss."""
    flat_logits = p_logits.float().reshape(-1, 4)
    flat = labels.float().reshape(-1, labels.shape[-1])
    label_y, rating = flat[:, 2], torch.clamp(flat[:, 3] - 1, min=0).long()
    m = (flat[:, 6] > 0.5) & (flat[:, 4] > 0.5)
    n = int(m.sum().item())
    if n == 0:
        z = flat_logits.new_zeros(())
        return z, z, 0
    sel = flat_logits[m]
    ce = F.cross_entropy(sel, rating[m], reduction="mean")
    p_bin = torch.clamp(1.0 - F.softmax(sel, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
    return ce, F.binary_cross_entropy(p_bin, label_y[m], reduction="mean"), n


# ------------------------------------------------------------------ scorer hook (scripts/small_model_heldout.py)
SCORER_MAX_TIMESTEPS = 1 << 23


def ensure_cuda_wkv():
    """SM199 fix (GPU smoke G3, 12-03 18:48): the scorer never registers the NVRTC operators behind RWKV7_WKV (its card /
    note streams run through the state codecs, coded_wkv). The shared writer also writes deck:0, whose state is float in
    the scorer, so its write goes through interleaved_wkv -> RWKV7_WKV on CUDA: register the NVRTC backend once (as the
    trainers do) with a whole-history step limit (interleaved: 2 steps per stream row). Idempotent."""
    try:
        torch.ops.rwkv.rwkv7_wkv_forward_float
        return False
    except (AttributeError, RuntimeError):
        pass
    from rwkv.model import nvrtc
    nvrtc.register()
    nvrtc.set_max_timesteps(SCORER_MAX_TIMESTEPS)
    return True


def install_scorer(model, path, k=None, source=None, weights=None, zero_gate=None):
    """Route an eager expertium model's _interleaved_streams through Picard with the writers in `path` (a state dict
    saved by scripts/sm189_train.py). Environment: SM189_PICARD (K, default 3), SM189_SOURCE, SM189_WRITER_WEIGHTS
    ('w8' = the writers' Linear weights int8 per output row (w8-pc, the trunk's w8), default; 'fp32'), SM189_ZERO_GATE=1
    (proof only: every write is a no-op)."""
    import os
    import types
    k = int(k or os.environ.get("SM189_PICARD", "3"))
    source = source or os.environ.get("SM189_SOURCE", H_SOURCE_DEFAULT)
    weights = weights or os.environ.get("SM189_WRITER_WEIGHTS", "w8")
    zero_gate = bool(int(os.environ.get("SM189_ZERO_GATE", "0"))) if zero_gate is None else zero_gate
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if weights == "w8":
        from scripts import compress_quant as cq
        names = [n for n, t in sd.items() if n.endswith(".weight") and t.dim() == 2]
        bits, group = cq.WEIGHT_SCHEMES["w8-pc"]
        sd = cq.quantize_state_dict(sd, names, bits, group)
    elif weights != "fp32":
        raise ValueError(f"SM189_WRITER_WEIGHTS {weights!r}")
    shared = "fc_sup.weight" in sd   # SM199: a SharedBottleneckWriters state dict (sm199_train.py)
    writers = SharedBottleneckWriters(SharedBottleneckWriters.streams_of(sd)) if shared else Writers()
    writers.load_state_dict({n: t.float() for n, t in sd.items()}, strict=True)
    writers = writers.to(next(model.parameters()).device).eval()
    picard = (PicardShared if shared else Picard)(model, writers, k=k, unroll=1, source=source, zero_gate=zero_gate)

    def _streams(self, x, batch_sub_gather, batch_sub_gather_lens, batch_time_shift_selects, batch_skips):
        # the scorer installs this before model.to(device), and the writers are not a submodule: follow the input
        if next(writers.parameters()).device != x.device:
            writers.to(x.device)
        if shared and x.is_cuda:
            ensure_cuda_wkv()
        return picard.streams(x, batch_sub_gather, batch_sub_gather_lens, batch_time_shift_selects, batch_skips)
    if not model.interleave_on:
        raise SystemExit("SM189 writers need the interleaved stream path (Tiny w64-c1-d2p1u1)")
    # the writers stay outside the model (no submodule): the scorer reloads the trunk state dict per label
    model._interleaved_streams = types.MethodType(_streams, model)
    info = {"sm189_writers": str(path), "sm189_picard": k, "sm189_source": source, "sm189_writer_weights": weights,
            "sm189_zero_gate": zero_gate, "sm189_writer_parameters": sum(p.numel() for p in writers.parameters()),
            "sm189_ported_from": PORTED_FROM}
    if shared:
        info.update(sm199_writer="shared", sm199_streams=list(writers.streams), sm189_ported_from=SHARED_PORTED_FROM)
    return info

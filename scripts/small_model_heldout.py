"""Small-model track: full-history held-out scoring of the fork's 2.76M RWKV and our smaller checkpoints on the same
users, inputs and labels (docs/SMALL_MODEL.md).

Users (--pool 464, default): the accuracy-loop screen tier's evaluation users the fork never saw (artifacts/accuracy/tiers.json, user id
< 5000: 464 validation users of the 8k/2k run, so unseen by the full run, the screens and the fork). Ordered
round-robin over history-length deciles (--pool 732 / 2225: larger sets, scripts/eval_pools.py), so any prefix is stratified (a time limit truncates evenly).
Protocol: whole history as one sequence (the fork's replay; compress_heldout_b's protocol), upstream get_stats on the
run's label DB, curve (ahead) and instant heads, FSRS-6 benchmark test reviews.

Models (repeatable --model TAG=KIND:ARCH:PATH):
  KIND fork      : the fork's SrsRWKV (ARCH ignored), the compress_heldout_b path (state rounding on card/note).
  KIND expertium : our checkpoints. ARCH iter36 = the R01 width-32 model (expertium.model.srs_model.SrsRWKV),
                   anything else = expertium.variants.build(ARCH) (w64, w80, ...). Eager mode (RWKV_NO_JIT), WKV via
                   scripts/small_model_wkv.py (any length, head size 16/32).
Variants (--variants, applied to every model): fp32, w8 (int8 per-channel weights), +s8 (int8 card/note state rows,
like the fork's runtime int8), +vq<recipe> (expertium models: Expertium-style VQ of the card/note state,
scripts/state_vq.py recipes, codebooks from --vq-codebooks; SM32 on CPU, SM44 on CUDA: rank-1 streams on the fused
kernel scripts/kernels/state_vq_wkv.cu with the Gram-squaring factorization in --vq-factor-dtype, rank-2 streams on a
per-step torch loop; see scripts/state_vq.py "GPU scoring"). Example: fp32,w8+s8,w8+vq403x214.
+s4c8n (SM45, expertium): int4 card / int8 note WKV rows. SM47 suffixes on +s8 / +s4c8n (expertium): h = float16 row
scales instead of float32, x8 = the card/note stored token-shift vectors as int8 codes + one per-vector scale (float16
with h, else float32), e.g. w8+s8h, w8+s8x8, w8+s4c8nhx8; on CUDA they run through the state-VQ slots
(scripts/state_vq.IntScoreCodec: the int WKV kernel with the F16_SCALE flag + the shift hook).
SM49 (expertium): +s4 with the same suffixes (int4 card and note rows), x4 = int4 shift vectors, g = one scale per head
(16 rows) instead of per row (kernel flag HEAD_SCALE), e.g. w8+s4hx8, w8+s4hx4, w8+s4hgx4; per-stream form card spec + c,
note spec + n (as in s4c8n), e.g. w8+s4hgx4c8hx8n = w8+s4hgx4 cards with SM47's w8+s4c8nhx8 notes.
On CPU the expertium models route their WKV recurrence through scripts/state_vq.py (before SM32, +s8 was silently
ignored on the CPU path: RWKV7TimeMixer calls reference_rwkv7, not the patched RWKV7_WKV, for CPU tensors).
Resumable JSONL, one row per (user, tag/variant).
SM48 speed (artifacts/small-model/sm48/profile.md): benchmark metrics and prediction collection run on numpy arrays
(scripts/heldout_fast_metrics.py, bitwise equal; --legacy-metrics = the old dict path), and --lanes N (CUDA) scores N
users at once in threads with their own model copies and CUDA streams, within --lane-review-budget reviews in flight.
--window W (diagnostic): the training protocol instead, i.e. the same history cut into independent W-review samples
(state reset at every sample start); labels get the suffix "@wW" so they never mix with full-history rows.
--start-of-day (SM81, scheduling-time vs review-time accuracy): each user is also scored a second time with every query
row of day D moved in front of day D's first update row (scripts/sm81_sod.py), so the instant head sees only the state
after the reviews before day D ("start of day"). The normal pass and its row fields are unchanged; the row gets a
"start_of_day" entry (benchmark metrics of that pass + exactness checks), and --dump writes per-review p_curve,
p_instant and p_sod (float32, the heads' own precision) instead of the plain dump. Off = today's scorer.
--inputs V (duration-leak scoring (SM31), robustness to other apps (SM29); scripts/sm31_inputs.py): score the history
with input variant V (e2s-query = show-time intervals, e2s-all = end-to-start on every row, passfail, notime,
passfail-notime); labels get the suffix "@V" and rows the field "inputs". Default normal = today's scorer.
--prior-buckets E0,E1,... (SM136, long-card state drift): each row also gets "prior_buckets": per head (ahead, instant)
the review count and LogLoss sum bucketed by the card's number of prior answers in the revlog (bucket k = [E_k, E_k+1),
last bucket open), for the benchmark reviews (same kept set and sklearn log_loss as the benchmark LogLoss) and for every
review the scorer predicts (the benchmark set ends at 127 prior answers). Off (default) = today's rows, bit for bit.
SM201 (grade order, measure): SM201_GRADE_PROBES=N and SM201_GRADE_OUT=<folder> (both set; --inputs e2s-query,
expertium GRU-head models, one lane) add N what-if grade probe rows per user (scripts/sm201_probes.py: skip, no label,
so the rows' metrics stay those of the plain scorer within rounding) and write each user's button intervals, computed as
the fork does, to <folder>/<label>/<user>.npz (scripts/sm201_measure.py). Unset (default) = today's scorer, bit for bit.

usage: small_model_heldout.py --model fork=fork::<pth> --model decay=expertium:iter36:<pth> --variants fp32,w8+s8
       --out artifacts/small-model/heldout.jsonl --time-limit 3000 [--device cpu --count 2]
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("RWKV_NO_JIT", "1")  # eager expertium modules so the WKV call can be redirected

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts import compress_quant as cq  # noqa: E402

cq.install_state_quant_model()

from scripts import compress_common as cc  # noqa: E402
from scripts.compress_score_heldout import UserBatches, first  # noqa: E402

TIERS = ROOT / "artifacts" / "accuracy" / "tiers.json"
STATE_MODULES = (0, 2)  # card, note (rwkv_modules order card, deck, note, preset, user)


# SM201 measure mode (see the module docstring); 0 / unset = off
SM201_PROBES = int(os.environ.get("SM201_GRADE_PROBES", "0") or 0)


def heldout_users(counts, pool=464):
    if pool != 464:  # 732 / 2225 / 1500: scripts/eval_pools.py
        from scripts.eval_pools import pool_users
        users = pool_users(pool)
    else:
        tiers = json.loads(TIERS.read_text())
        users = sorted(u for u in tiers["tiers"]["screen"]["eval_users_list"] if u < 5000) if "eval_users_list" in tiers["tiers"]["screen"] else None
        if users is None:
            users = sorted(u for u in _screen_eval_users(tiers) if u < 5000)
    users.sort(key=lambda u: (counts[str(u)], u))
    deciles = [users[len(users) * d // 10: len(users) * (d + 1) // 10] for d in range(10)]
    order = []
    for rank in range(max(len(g) for g in deciles)):
        order += [g[rank] for g in deciles if rank < len(g)]
    return order


def _screen_eval_users(tiers):
    screen = tiers["tiers"]["screen"]
    for key in ("evaluation_users", "eval_user_ids", "eval_users"):
        if isinstance(screen.get(key), list):
            return screen[key]
    raise SystemExit(f"no screen evaluation user list in {TIERS}: keys {sorted(screen)}")


class LongWKV:
    """Stand-in for expertium.model.rwkv_model.RWKV7_WKV: any-length forward, per-mixer state bits (per thread, for
    SM48's --lanes: each lane thread runs its own model copy)."""
    _local = threading.local()

    @staticmethod
    def apply(r, k, v, w, a, kd, skip):
        from scripts.small_model_wkv import wkv_long
        return wkv_long(r, k, v, w, a, kd, skip, getattr(LongWKV._local, "bits", 0)).to(k.dtype)


def score_wkv_from_state(r, k, v, w, a, kd, skip, state0):
    """SM77 (learned initial state): the card/note recurrence from the model's S0, with the same state rounding as the
    stock scoring path: CUDA = the long kernel with an initial state at this mixer's bits (LongWKV), CPU = the Hooks
    reference (scripts/state_vq._reference_wkv_q) from S0."""
    if r.is_cuda:
        from scripts.small_model_wkv import wkv_long
        return wkv_long(r, k, v, w, a, kd, skip, getattr(LongWKV._local, "bits", 0), state0).to(k.dtype)
    from scripts.state_vq import _reference_wkv_q
    return _reference_wkv_q(r, k, v, w, a, kd, skip, state0=state0)


def build_expertium(arch, state):
    from expertium.model import rwkv_model as erm
    erm.RWKV7_WKV = LongWKV
    from expertium.model import sm77
    sm77.wkv_from_state = score_wkv_from_state   # used only by models with init_state (SM77)
    if arch == "iter36":
        from expertium.architecture import DEFAULT_ANKI_RWKV_CONFIG
        from expertium.model.srs_model import SrsRWKV
        model = SrsRWKV(DEFAULT_ANKI_RWKV_CONFIG).float()
    else:
        from expertium.variants import build
        model = build(arch).float()
    model.load_state_dict(state, strict=True)
    mixers = []
    for index, module in enumerate(model.rwkv_modules):
        for sub in module.modules():
            if isinstance(sub, erm.RWKV7TimeMixer):
                sub._small_model_stream = index
                mixers.append(sub)
    if not mixers:
        raise SystemExit("no expertium time mixers found")
    for sub in mixers:
        sub.register_forward_pre_hook(_set_bits)
    return model.eval()


def _set_bits(module, _inputs):
    bits = module._small_model_bits
    if isinstance(bits, tuple):   # SM45: per-stream bits (card, note), e.g. +s4c8n
        bits = dict(zip(STATE_MODULES, bits)).get(module._small_model_stream, 0)
    LongWKV._local.bits = bits if module._small_model_stream in STATE_MODULES else 0


def set_expertium_state_bits(model, bits):
    from expertium.model import rwkv_model as erm
    for sub in model.modules():
        if isinstance(sub, erm.RWKV7TimeMixer):
            sub._small_model_bits = bits


def dump_predictions(folder, user, label, labels, predictions):
    import numpy as np
    review_ths, bins = labels
    kept = [i for i, th in enumerate(review_ths)
            if th in predictions["ahead"] and th in predictions["instant"] and th in predictions["rating"]]
    ths = [review_ths[i] for i in kept]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{user}_{label.replace('/', '_')}.npz", review_th=np.array(ths, dtype=np.int64),
                        bin=np.array([bins[i] for i in kept]),
                        y=np.clip(np.array([predictions["rating"][th] for th in ths]), 0, 1),
                        p_ahead=np.array([predictions["ahead"][th] for th in ths]),
                        p_instant=np.array([predictions["instant"][th] for th in ths]))


def dump_all_scope(folder, user, label, predictions):
    """SM145 --dump-scope all: every review the scorer predicts per head (the "all" scope of --prior-buckets: keys with a
    rating), review_th as int64 and the head's probability as float32 (the heads' own precision, lossless), so long cards
    (128+ earlier answers, outside the benchmark set) are included. Array metrics only."""
    import numpy as np
    out = {}
    for head in ("ahead", "instant"):
        keys, preds = predictions.heads[head]
        if len(keys):
            has_rating, _ = predictions.lookup("rating", keys)
            keys, preds = keys[has_rating], preds[has_rating]
        out[f"{head}_th"] = np.asarray(keys, dtype=np.int64)
        out[f"{head}_p"] = np.asarray(preds, dtype=np.float32)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{user}_{label.replace('/', '_')}.npz", **out)


def card_prior_answers(data_path, user):
    """SM136: per revlog row (review_th - 1) the number of earlier revlog rows of the same card (get_rwkv_data's frame
    order: review_th = 1 + the parquet row index)."""
    import pandas as pd
    cid = pd.read_parquet(data_path / "revlogs" / f"user_id={user}", columns=["card_id"])["card_id"]
    return cid.groupby(cid).cumcount().to_numpy()


def _bucket_sums(edges, prior, ths, y, p):
    """(counts, LogLoss sums) of the reviews `ths` by bucket of the card's prior answers (sklearn log_loss, sums)."""
    import numpy as np
    from sklearn.metrics import log_loss
    pr = prior[ths - 1]
    bucket = np.searchsorted(np.asarray(edges[1:]), pr, side="right")
    n, ll = [], []
    for k in range(len(edges)):
        m = bucket == k
        n.append(int(m.sum()))
        ll.append(float(log_loss(y[m], p[m], labels=[0, 1], normalize=False)) if m.any() else 0.0)
    return {"n": n, "ll": ll, "min_prior": int(pr.min()), "max_prior": int(pr.max())}


def prior_bucket_fields(edges, prior, labels, predictions):
    """SM136 --prior-buckets, per head (ahead, instant), by bucket of the card's prior answers (counts n, LogLoss sums ll):
    "benchmark" = the benchmark reviews (metrics_arrays' kept set, sklearn log_loss: sum(ll) / sum(n) = the head's
    benchmark LogLoss before its 6-decimal rounding); "all" = every review the scorer predicts for that head (the
    benchmark set stops at 127 prior answers of a card, so long cards appear only here)."""
    import numpy as np
    review_ths, _ = labels
    out = {"edges": list(edges), "benchmark": {}, "all": {}}
    if review_ths:
        ths = np.asarray(review_ths, dtype=np.int64)
        out["benchmark_unique"] = bool(len(np.unique(ths)) == len(ths))
        has_rating, ratings = predictions.lookup("rating", ths)
        for head in ("ahead", "instant"):
            has_pred, preds = predictions.lookup(head, ths)
            kept = has_pred & has_rating
            if kept.any():
                out["benchmark"][head] = _bucket_sums(edges, prior, ths[kept], np.clip(ratings[kept], 0, 1), preds[kept])
    for head in ("ahead", "instant"):
        keys, preds = predictions.heads[head]
        if len(keys):
            has_rating, ratings = predictions.lookup("rating", keys)
            keys, preds, ratings = keys[has_rating], preds[has_rating], ratings[has_rating]
        if len(keys):
            out["all"][head] = _bucket_sums(edges, prior, keys.astype(np.int64), np.clip(ratings, 0, 1), preds)
    return out


class WindowBatches(UserBatches):
    """The history as independent `window`-review samples (the R01 training protocol), one batch per user."""
    window = 128

    def __getitem__(self, index):
        user = self.users[index]
        started = time.perf_counter()
        try:
            from rwkv.data_processing import get_rwkv_data
            from rwkv.prepare_batch import prepare
            frame = get_rwkv_data(self.data, user)
            batch = prepare(cc.make_samples(frame, user, self.window), seed=2025 + user)
        except Exception as error:  # recorded, not fatal
            return user, None, repr(error), time.perf_counter() - started
        return user, batch, None, time.perf_counter() - started


class LeakBatches(UserBatches):
    """SM71: full-history batches with the deleted-card signals neutralised (scripts/sm71_leak.py) and/or the id/day
    codes drawn with seed 2025 + user + seed_offset. Only used when --deleted-cards != keep or --seed-offset != 0."""

    def __init__(self, users, data, counts, mode, seed_offset, inputs="normal"):
        super().__init__(users, data, counts)
        self.mode, self.seed_offset, self.inputs = mode, seed_offset, inputs

    def __getitem__(self, index):
        user = self.users[index]
        started = time.perf_counter()
        try:
            from rwkv.prepare_batch import prepare
            if self.inputs != "normal":   # SM31 / SM29 input variants (scripts/sm31_inputs.py)
                from scripts import sm31_inputs
                if SM201_PROBES:   # SM201 measure: what-if grade probe rows (scripts/sm201_probes.py)
                    from scripts import sm201_probes
                    from scripts.gpu_r01_samples import fix_leading_shift
                    with sm201_probes.probes({"count": SM201_PROBES}, user):
                        samples = sm31_inputs.samples(self.data, user, self.inputs, self.mode)
                    batch = prepare(samples, seed=2025 + user + self.seed_offset)
                    fix_leading_shift(batch)
                    return user, batch, None, time.perf_counter() - started
                samples = sm31_inputs.samples(self.data, user, self.inputs, self.mode)
                batch = prepare(samples, seed=2025 + user + self.seed_offset)
                return user, batch, None, time.perf_counter() - started
            from rwkv.data_processing import get_rwkv_data
            from scripts import sm71_leak
            frame = get_rwkv_data(self.data, user)
            if self.mode != "keep":
                frame, _ = sm71_leak.neutralise(frame, self.mode, self.data, user)
            batch = prepare(cc.make_samples(frame, user, len(frame)), seed=2025 + user + self.seed_offset)
        except Exception as error:  # recorded, not fatal
            return user, None, repr(error), time.perf_counter() - started
        return user, batch, None, time.perf_counter() - started


class SodBatches(LeakBatches):
    """SM81: (normal batch, start-of-day batch) per user; the normal batch is exactly LeakBatches' (or UserBatches' for
    --deleted-cards keep and seed offset 0: the same frame and seed)."""

    def __getitem__(self, index):
        user = self.users[index]
        started = time.perf_counter()
        try:
            from rwkv.data_processing import get_rwkv_data
            from rwkv.prepare_batch import prepare
            from scripts import sm71_leak
            from scripts.sm81_sod import sod_batch
            frame = get_rwkv_data(self.data, user)
            if self.mode != "keep":
                frame, _ = sm71_leak.neutralise(frame, self.mode, self.data, user)
            samples = cc.make_samples(frame, user, len(frame))
            seed = 2025 + user + self.seed_offset
            batch = prepare(samples, seed=seed)
            sod = sod_batch(samples[0], batch, seed)
        except Exception as error:  # recorded, not fatal
            return user, None, repr(error), time.perf_counter() - started
        return user, (batch, sod), None, time.perf_counter() - started


def sod_fields(user, labels, data_path, predictions, sod_predictions, bench_metrics, leading_fixed):
    """SM81 row entry: benchmark metrics of the start-of-day pass and its exactness checks."""
    import numpy as np
    from scripts.sm81_sod import first_of_day_ths
    out = {"benchmark": bench_metrics(user, labels, sod_predictions), "leading_query_sequences": leading_fixed}
    ka, va = predictions.heads["ahead"]
    kb, vb = sod_predictions.heads["ahead"]
    out["curve_keys_equal"] = bool(np.array_equal(ka, kb))
    out["curve_max_abs_diff"] = float(np.max(np.abs(va - vb))) if out["curve_keys_equal"] and len(va) else None
    ki, vi = predictions.heads["instant"]
    ks, vs = sod_predictions.heads["instant"]
    if not np.array_equal(ki, ks):
        out["instant_keys_equal"] = False
        return out
    fod, _ = first_of_day_ths(data_path, user)
    is_fod = np.isin(ki, fod)
    same = vi == vs
    out.update({"instant_keys_equal": True, "first_of_day_reviews": int(is_fod.sum()),
                "first_of_day_equal": int((same & is_fod).sum()),
                "first_of_day_max_abs_diff": float(np.max(np.abs(vi - vs)[is_fod])) if is_fod.any() else 0.0,
                "other_reviews": int((~is_fod).sum()), "other_equal": int((same & ~is_fod).sum())})
    return out


def dump_sod(folder, user, label, labels, predictions, sod_predictions):
    """SM81 --dump: benchmark reviews with all heads, float32 probabilities (the heads' precision: exact)."""
    import numpy as np
    review_ths, bins = labels
    ths = np.asarray(review_ths, dtype=np.int64)
    present = np.ones(len(ths), dtype=bool)
    got = {}
    for name, preds, head in (("rating", predictions, "rating"), ("p_curve", predictions, "ahead"),
                              ("p_instant", predictions, "instant"), ("p_sod", sod_predictions, "instant"),
                              ("p_curve_sod", sod_predictions, "ahead")):
        has, values = preds.lookup(head, ths)
        present &= has
        got[name] = values
    keep = np.flatnonzero(present)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{user}_{label.replace('/', '_')}.npz", review_th=ths[keep].astype(np.int32),
                        bin=np.asarray(bins)[keep].astype(np.int32),
                        y=np.clip(got["rating"][keep], 0, 1).astype(np.int8),
                        **{k: got[k][keep].astype(np.float32) for k in ("p_curve", "p_instant", "p_sod")},
                        curve_sod_equal=np.array(bool(np.array_equal(got["p_curve"][keep], got["p_curve_sod"][keep]))))


class IntState(tuple):
    """SM47 int state variant: (wkv_bits, shift_bits, scale_bits). wkv_bits = int or (card, note) tuple, F16_SCALE
    flag set for float16 row scales (SM49: HEAD_SCALE flag = one scale per head); shift_bits = 0 (float shift vectors)
    or 8 / 4 (| F16_SCALE), SM49 also a (card, note) tuple; scale_bits 16 / 32."""
    __slots__ = ()
    wkv_bits = property(lambda self: self[0])
    shift_bits = property(lambda self: self[1])
    scale_bits = property(lambda self: self[2])


def parse_variant(name):
    weights, _, state = name.partition("+")
    scheme = {"fp32": "fp32", "w8": "w8-pc", "w4": "w4-g32"}.get(weights)
    if state.startswith("vq") and scheme is not None:
        return scheme, state
    from scripts import state_lowrank   # SM147: +lr1 / +lr2 / +lr4 rank-r truncation, +lrsv float state + spectrum
    lowrank = state_lowrank.parse(state)
    if scheme is not None and lowrank is not None:
        if isinstance(lowrank, state_lowrank.LowRankCodec):   # SM148: shift vectors and the R tier in REF's formats
            ref = parse_variant(weights + "+s8hx8")[1]
            lowrank.set_ref(ref.wkv_bits, ref.shift_bits)   # SM152: x4 = int4 shift vectors
        return scheme, lowrank
    import re
    from scripts.small_model_wkv import F16_SCALE, HEAD_SCALE

    def stream_bits(wkv, h, g, x):   # SM49: (wkv bits with flags, shift bits with flags)
        flag = F16_SCALE if h else 0
        return int(wkv) | flag | (HEAD_SCALE if g else 0), (int(x[1:]) | flag) if x else 0
    # SM47: f16 row scales (h), int8 shift vectors (x8); SM49: s4 (int4 card and note rows), per-head scales (g),
    # int4 shift vectors (x4), e.g. w8+s4hx8, w8+s4hx4, w8+s4hgx4
    # SM141: tiered card / note state by answer count, card spec + "c", note spec + "n", then "hx8" (float16 row
    # scales, int8 shift vectors in every tier). spec = b0 | b0.N.b1 | b0.T.b1.N.b2: b0 below the first threshold,
    # ..., the last width from the last threshold on (thresholds = answer counts n of the stored state, from 1), e.g.
    # w8+t4.128.8c8nhx8 = int4 cards below 128 answers, int8 from 128, int8 notes; w8+t3.5.4.128.8c3.5.4.128.8nhx8 =
    # int3 up to 4 answers, int4 5-127, int8 from 128, cards and notes. Always the tier code path (a uniform spec too).
    m = re.fullmatch(r"t([0-9.]+)c([0-9.]+)nhx8", state)
    if scheme is not None and m:
        from scripts.small_model_wkv import TIER_NEVER, tier_bits
        tiers = []
        for spec in m.groups():
            v = [int(x) for x in spec.split(".")]
            if len(v) == 1:
                tiers.append(tier_bits(v[0], 0, v[0], TIER_NEVER, v[0]))
            elif len(v) == 3:
                tiers.append(tier_bits(v[0], 0, v[0], v[1], v[2]))
            elif len(v) == 5 and 1 < v[1] < v[3]:
                tiers.append(tier_bits(v[0], v[1] - 1, v[2], v[3], v[4]))
            else:
                raise SystemExit(f"{name}: tier spec {spec!r} must be b0, b0.N.b1 or b0.T.b1.N.b2 with 1 < T < N")
        return scheme, IntState((tuple(tiers), 8 | F16_SCALE, 16))
    m = re.fullmatch(r"(s8|s4c8n|s4)(h?)(g?)(x8|x4)?", state)
    if scheme is not None and m and (m.group(2) or m.group(3) or m.group(4)):
        h, g, x = m.group(2), m.group(3), m.group(4)
        streams = [stream_bits(b, h, g, x) for b in ((4, 8) if m.group(1) == "s4c8n" else (m.group(1)[1],))]
        wkv = tuple(s[0] for s in streams) if len(streams) == 2 else streams[0][0]
        return scheme, IntState((wkv, streams[0][1], 16 if h else 32))
    # SM49: per-stream specs, card spec + "c", note spec + "n" (as in s4c8n), e.g. w8+s4hgx4c8hx8n = int4 card rows with
    # one f16 scale per head and int4 shift vectors, SM47's int8 notes (f16 row scales, int8 shift vectors)
    m = re.fullmatch(r"s(8|4)(h?)(g?)(x8|x4)?c(8|4)(h?)(g?)(x8|x4)?n", state)
    if scheme is not None and m and state != "s4c8n":
        if m.group(2) != m.group(6):
            raise SystemExit(f"{name}: card and note need the same scale precision (h on both or neither)")
        card, note = stream_bits(*m.group(1, 2, 3, 4)), stream_bits(*m.group(5, 6, 7, 8))
        shift = (card[1], note[1]) if card[1] != note[1] else card[1]
        return scheme, IntState(((card[0], note[0]), shift, 16 if m.group(2) else 32))
    if scheme is not None and state == "s4c8n":   # SM45: int4 card state, int8 note state
        return scheme, (4, 8)
    if scheme is None or state not in ("", "s8", "s4"):
        raise SystemExit(f"unknown variant {name}")
    return scheme, {"": 0, "s8": 8, "s4": 4}[state]


def fork_streams(state_bits):
    """SM131: ((card WKV bits, card shift bits), (note WKV bits, note shift bits)) of a per-stream / IntState variant
    for the fork model (compress_quant.set_state_streams). Plain (4, 8) = the fork's int4 cards + int8 notes with its
    float16 shift vectors (shift bits 0)."""
    if isinstance(state_bits, IntState):
        wkv, shift = state_bits.wkv_bits, state_bits.shift_bits
        wkv = wkv if isinstance(wkv, tuple) else (wkv, wkv)
        shift = shift if isinstance(shift, tuple) else (shift, shift)
        return (wkv[0], shift[0]), (wkv[1], shift[1])
    card, note = state_bits
    return (card, 0), (note, 0)


def state_fields(state_bits):
    """Row fields describing the state precision (SM47 rows add scale / shift precision and bits per entity)."""
    if isinstance(state_bits, IntState):
        from scripts.state_vq_report import int_entity_bits
        wkv = state_bits.wkv_bits
        plain = [b & 255 for b in wkv] if isinstance(wkv, tuple) else wkv & 255
        from scripts.small_model_wkv import HEAD_SCALE
        shift = state_bits.shift_bits
        shift = [b & 255 or 32 for b in shift] if isinstance(shift, tuple) else shift & 255 or 32
        head = [bool(b & HEAD_SCALE) for b in wkv] if isinstance(wkv, tuple) else bool(wkv & HEAD_SCALE)
        card, note = int_entity_bits(plain, state_bits.scale_bits, shift, head)
        fields = {"state_bits": plain, "state_scale_bits": state_bits.scale_bits,
                  "state_shift_bits": shift, "state_entity_bits": {"card": card, "note": note}}
        if any(head) if isinstance(head, list) else head:   # SM49 (older rows keep their fields)
            fields["state_scale_per"] = ["head" if x else "row" for x in head] if isinstance(head, list) else "head"
        from scripts.small_model_wkv import TIER, tier_parts
        if any(b & TIER for b in (wkv if isinstance(wkv, tuple) else (wkv,))):   # SM141 (entity bits: the mid tier)
            fields["state_tiers"] = {name: dict(zip(("young_bits", "young_max", "mid_bits", "old_from", "old_bits"),
                                                    tier_parts(b)))
                                     for name, b in zip(("card", "note"), wkv if isinstance(wkv, tuple) else (wkv, wkv))}
        return fields
    from scripts.state_lowrank import LowRankState
    from scripts.state_lowrank import LowRankCodec
    if isinstance(state_bits, LowRankCodec):   # SM148
        return {"state_bits": 32, "state_lowrank": state_bits.fields()}
    if isinstance(state_bits, LowRankState):   # SM147
        return {"state_bits": 32, "state_lowrank": {"rank": state_bits.rank, "spectrum": state_bits.spectrum}}
    return {"state_bits": list(state_bits) if isinstance(state_bits, tuple) else state_bits or 32}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="TAG=KIND:ARCH:PATH (repeatable)")
    parser.add_argument("--variants", default="fp32")
    parser.add_argument("--only", action="append", default=[], help="TAG/VARIANT labels to score instead of the grid")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=0, help="0 = all users of the pool")
    parser.add_argument("--pool", type=int, choices=(464, 732, 2225, 1500), default=464, help="base user set: 464 screen "
                        "eval users (default), 732 validation users with id < 5000, 2225 = 732 + gate-unseen train users "
                        "(invalid for models trained on the final tier), 1500 = every validation user (small-vs-small only: "
                        "ids >= 5000 are fork / big model training users); --users-file still filters on top")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=3000, help="stop starting new users after N seconds")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--out", default="artifacts/small-model/heldout.jsonl")
    parser.add_argument("--max-reviews", type=int, default=0, help="CPU smoke: skip users above this many reviews")
    parser.add_argument("--users-file", default="", help="JSON with a 'users' list (e.g. artifacts/small-model/"
                        "gate-users.json): score only these users, in the usual stratified order")
    parser.add_argument("--window", type=int, default=0, help="diagnostic: score independent W-review samples")
    parser.add_argument("--vq-codebooks", default="artifacts/small-model/state-vq/codebooks.npz",
                        help="scripts/state_vq.py codebooks for +vq variants (scripts/state_vq_fit.py)")
    parser.add_argument("--vq-factor-dtype", choices=("float64", "float32"), default="float64",
                        help="CUDA +vq: factorization type of the fused kernel (float64 = the CPU scorer's)")
    parser.add_argument("--emulate-gpu-path", action="store_true", help="check only (SM47, --device cpu, int "
                        "variants with h/x8): run the CUDA dispatch (state-VQ slots, IntScoreCodec) on CPU tensors")
    parser.add_argument("--legacy-metrics", action="store_true", help="SM48 A/B: the dict path (collect_predictions + "
                        "upstream get_stats) instead of the bitwise-equal numpy path scripts/heldout_fast_metrics.py")
    parser.add_argument("--lanes", type=int, default=1, help="SM48, CUDA: score N users concurrently (threads with "
                        "their own model copies and CUDA streams; per-user arithmetic unchanged)")
    parser.add_argument("--lane-review-budget", type=int, default=400_000, help="--lanes: start a user only while "
                        "the reviews in flight stay <= this (~25 KB GPU memory per review; a larger user runs alone)")
    parser.add_argument("--dump", default="", help="also write per-review benchmark predictions (review_th, bin, y, "
                        "p_ahead, p_instant) to DIR/<user>_<tag>_<variant>.npz, for calibration diagnostics")
    parser.add_argument("--dump-scope", choices=("benchmark", "all"), default="benchmark", help="SM145: with --dump, "
                        "'all' writes every predicted review per head (review_th, p as float32: the 'all' scope of "
                        "--prior-buckets, long cards included) instead of the benchmark reviews; array metrics only")
    parser.add_argument("--deleted-cards", choices=("keep", "flags", "neighbour"), default="keep",
                        help="SM71: inputs of reviews of cards missing from the cards table (deleted before the export): "
                        "keep = today's inputs; flags = *_is_nan flags 0; neighbour = flags 0 + deck/preset of the "
                        "nearest existing card by card_id (scripts/sm71_leak.py)")
    parser.add_argument("--seed-offset", type=int, default=0, help="SM71 noise control: id/day codes drawn with seed "
                        "2025 + user + N (0 = today's seed)")
    parser.add_argument("--nonfinite-rows", action="store_true", help="SM131: a non-finite evaluation (e.g. the int4 "
                        "card state of a very long card overflowing float32) is written as a row with 'nonfinite' "
                        "(no 'benchmark', no 'error': counted as done, not retried) and scoring goes on; without the "
                        "flag it stops the run as before")
    parser.add_argument("--split-existing", action="store_true", help="SM71: also store benchmark metrics restricted "
                        "to reviews of cards in the cards table (benchmark_existing) and of deleted cards "
                        "(benchmark_deleted)")
    parser.add_argument("--start-of-day", action="store_true", help="SM81: also score the instant head from the state "
                        "at the start of each review's day (scripts/sm81_sod.py); row entry start_of_day, --dump "
                        "writes p_curve / p_instant / p_sod")
    parser.add_argument("--prior-buckets", default="", help="SM136: comma-separated lower edges of buckets of the card's "
                        "number of prior answers, e.g. 0,32,128,300,1000; rows get prior_buckets (count + LogLoss sum per "
                        "head and bucket). Off = unchanged rows")
    parser.add_argument("--inputs", default="normal", choices=("normal", "e2s-query", "e2s-all", "passfail", "notime",
                                                               "passfail-notime"),
                        help="SM31 / SM29: input variant (scripts/sm31_inputs.py); labels get the suffix @VARIANT")
    args = parser.parse_args()
    cpu = args.device == "cpu"
    prior_edges = [int(e) for e in args.prior_buckets.split(",")] if args.prior_buckets else None
    if prior_edges is not None and (prior_edges[0] != 0 or prior_edges != sorted(set(prior_edges))):
        raise SystemExit("--prior-buckets: increasing edges starting at 0")
    if prior_edges is not None and (args.legacy_metrics or args.window):
        raise SystemExit("--prior-buckets: array metrics and full-history scoring only")
    if args.dump_scope == "all" and (not args.dump or args.legacy_metrics or args.window or args.start_of_day):
        raise SystemExit("--dump-scope all: needs --dump, array metrics, full-history scoring, no --start-of-day")
    if SM201_PROBES and (args.inputs != "e2s-query" or args.lanes > 1 or args.start_of_day or args.window
                         or args.dump or not os.environ.get("SM201_GRADE_OUT")):
        raise SystemExit("SM201_GRADE_PROBES: --inputs e2s-query, one lane, no --start-of-day / --window / --dump, "
                         "and SM201_GRADE_OUT set")
    if cpu:
        torch.set_num_threads(2)
        args.workers = 0
    else:
        from scripts import compress_wkv_cuda, small_model_wkv
        compress_wkv_cuda.register_cuda()
        errors = {**{f"fork/bits{b}": e for b, e in compress_wkv_cuda.self_test().items()}, **small_model_wkv.self_test()}
        print(f"[small-model] CUDA recurrences vs float32 reference, max abs error: {errors}", flush=True)
        if max(e for key, e in errors.items() if key.endswith("0")) > 1e-4:
            raise SystemExit("CUDA recurrence disagrees with the reference")
    import lmdb
    from scripts.compress_metrics import metrics, read_labels
    from scripts.experiment_provenance import process_provenance
    from scripts.full_run_metrics import evaluate_with_predictions

    device = torch.device(args.device)
    if not cpu:
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("HELDOUT_GPU_MEMORY_FRACTION", "0.8")))
    run = cc.run_info()
    counts = run["review_counts"]
    users = heldout_users(counts, args.pool)
    if args.users_file:
        wanted = set(json.loads(Path(args.users_file).read_text())["users"])
        users = [u for u in users if u in wanted]
    if args.max_reviews:
        users = [u for u in users if counts[str(u)] <= args.max_reviews]
    users = users[args.start:args.start + args.count] if args.count else users[args.start:]
    specs = {}
    for item in args.model:
        tag, _, rest = item.partition("=")
        kind, arch, path = rest.split(":", 2)
        specs[tag] = (kind, arch, path)
    grid = [f"{tag}/{v}" for tag in specs for v in args.variants.split(",")]
    if args.only:
        grid = args.only
    if args.window:
        grid = [f"{label}@w{args.window}" for label in grid]
    if args.inputs != "normal":
        if args.window or args.start_of_day:
            raise SystemExit("--inputs: full-history scoring without --window / --start-of-day")
        grid = [f"{label}@{args.inputs}" for label in grid]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        bad = 0
        for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
            try:   # SM131: an incomplete or NUL-filled line (a crash mid-write) is skipped and counted, not fatal
                row = json.loads(line)
                row["user_id"], row["label"]
            except (ValueError, KeyError, TypeError):
                bad += bool(line.strip())
                continue
            if "error" not in row:  # an OOM row is retried (e.g. with more memory or expandable segments)
                done.setdefault(row["user_id"], set()).add(row["label"])
        if bad:
            print(f"[small-model] {out.name}: {bad} unparseable line(s) skipped", flush=True)
    todo =[u for u in users if not set(grid) <= done.get(u, set())]

    def make_model(tag):
        """(kind, model on device, base state, linear names), layout: one lane's copy of model `tag`."""
        kind, arch, path = specs[tag]
        base = {k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
        layout = None
        if kind == "fork":
            model = cq.load_model(state=base, reference_wkv=cpu)
            for module in model.rwkv_modules:
                for block in module.blocks:
                    block.time_mixer.use_reference_wkv = True
            if lowrank_grid or sm148_grid:   # SM147 / SM148 (PYTORCH_JIT=0): wrap the reference WKV, name the mixers
                from scripts import state_lowrank
                state_lowrank.install_fork(model)
        else:
            model = build_expertium(arch, base)
            from scripts import state_vq
            # CPU: the Hooks path (reference WKV + shift gather); CUDA: the eager model's state-VQ slots (SM44)
            layout = (state_vq.install(model) if cpu and not args.emulate_gpu_path
                      else state_vq.install_scoring(model))
            if SM201_PROBES:   # SM201 measure: keep the head outputs of each evaluation
                from scripts import sm201_measure
                sm201_measure.install_capture(model)
            if os.environ.get("SM189_WRITERS"):   # SM189 top-down write-back (opt-in; unset = this scorer unchanged)
                if cpu and not args.emulate_gpu_path:
                    raise SystemExit("SM189_WRITERS: the GPU scoring path only (on CPU add --emulate-gpu-path)")
                from expertium.model import sm189_writeback
                print(f"[small-model] SM189 {sm189_writeback.install_scorer(model, os.environ['SM189_WRITERS'])}",
                      flush=True)
        return (kind, model.to(device), base, cq.linear_weight_names(base)), layout

    from scripts import state_lowrank
    lowrank_grid = any(isinstance(parse_variant(label.split("@")[0].split("/", 1)[1])[1], state_lowrank.LowRankState)
                       for label in grid)
    if lowrank_grid and (not cpu or args.emulate_gpu_path):
        raise SystemExit("SM147 low-rank labels (+lr<r>, +lrsv): CPU reference path only")
    sm148_grid = any(isinstance(parse_variant(label.split("@")[0].split("/", 1)[1])[1], state_lowrank.LowRankCodec)
                     for label in grid)
    if sm148_grid and (args.emulate_gpu_path or args.lanes > 1):
        raise SystemExit("SM148 low-rank codec labels: no --emulate-gpu-path, no --lanes")
    models, states, layouts, codecs = {}, {}, {}, {}
    for label in grid:
        tag, variant = label.split("@")[0].split("/", 1)
        scheme, _ = parse_variant(variant)
        if tag not in models:
            models[tag], layouts[tag] = make_model(tag)
        kind, model, base, names = models[tag]
        if (tag, scheme) not in states:
            bits, group = cq.WEIGHT_SCHEMES[scheme]
            states[(tag, scheme)] = (cq.quantize_state_dict(base, names, bits, group),
                                     cq.weight_bytes(base, names, bits, group)["total"],
                                     sum(t.numel() for t in base.values()))
    # SM48 --lanes N: N users scored concurrently, each lane a thread with its own model copies and CUDA stream (the
    # per-user arithmetic is unchanged); lane 0 holds the models built above.
    n_lanes = 1 if cpu else max(1, args.lanes)
    if cpu and os.environ.get("HELDOUT_CPU_LANES_TEST"):
        # scheduler logic check only: the CPU state path (state_vq.Hooks) is process-global, so only variants without
        # state quantization are thread-safe here
        if any(parse_variant(label.split("@")[0].split("/", 1)[1])[1] for label in grid):
            raise SystemExit("HELDOUT_CPU_LANES_TEST: variants without state quantization only (fp32, w8, w4)")
        n_lanes = max(1, args.lanes)
    lanes = [{"models": models, "layouts": layouts, "stream": None}]
    for _ in range(n_lanes - 1):
        built = {tag: make_model(tag) for tag in models}
        lanes.append({"models": {t: m for t, (m, _) in built.items()},
                      "layouts": {t: lay for t, (_, lay) in built.items()}, "stream": None})
    if n_lanes > 1 and not cpu:
        for lane in lanes:
            lane["stream"] = torch.cuda.Stream(device)
    vq_lock = threading.Lock()   # lanes: +vq runs one at a time (state_vq.SCORE is process-global)
    if args.legacy_metrics:
        evaluate, bench_metrics = evaluate_with_predictions, metrics
    else:
        from scripts.heldout_fast_metrics import evaluate_with_arrays as evaluate
        from scripts.heldout_fast_metrics import metrics_arrays as bench_metrics
    scorer_mode = {"metrics": "dict" if args.legacy_metrics else "array", "lanes": n_lanes}
    env = lmdb.open(str(cc.RUN / "label-db"), readonly=True, lock=False, map_size=10_000_000_000)
    # SM187: HELDOUT_EXTRA_LABEL_DB = a second label LMDB (same builder, rwkv/find_equalize_test_reviews.py), read only
    # for users the run's label DB lacks (its train users, e.g. the Big decisive users); unset = as before
    extra = os.environ.get("HELDOUT_EXTRA_LABEL_DB", "")
    extra_env = lmdb.open(extra, readonly=True, lock=False, map_size=10_000_000_000) if extra else None

    def user_labels(user):
        with env.begin() as txn:
            found = read_labels(txn, user)
        if found is None and extra_env is not None:
            with extra_env.begin() as txn:
                found = read_labels(txn, user)
        return found
    prov = process_provenance()
    print(f"[small-model] {len(users)} users, {len(todo)} to score, grid {grid}, scorer {scorer_mode}", flush=True)
    WindowBatches.window = args.window
    if args.start_of_day:
        if args.window or args.legacy_metrics or len(grid) != 1 or (not cpu and max(1, args.lanes) > 1):
            raise SystemExit("--start-of-day: full history, array metrics, one label, one lane")
        dataset = SodBatches(todo, cc.data_path(run), counts, args.deleted_cards, args.seed_offset)
    elif args.deleted_cards != "keep" or args.seed_offset or args.inputs != "normal":
        if args.window:
            raise SystemExit("--deleted-cards / --seed-offset are for full-history scoring")
        dataset = LeakBatches(todo, cc.data_path(run), counts, args.deleted_cards, args.seed_offset, args.inputs)
    else:
        dataset = (WindowBatches if args.window else UserBatches)(todo, cc.data_path(run), counts)
    sm71_fields = {**({"deleted_cards": args.deleted_cards} if args.deleted_cards != "keep" else {}),
                   **({"seed_offset": args.seed_offset} if args.seed_offset else {}),
                   **({"inputs": args.inputs} if args.inputs != "normal" else {})}
    loader = torch.utils.data.DataLoader(dataset, batch_size=1,
                                         num_workers=args.workers, collate_fn=first,
                                         prefetch_factor=1 if args.workers else None)

    def score_user(lane, user, batch, error, prep_seconds, labels):
        """Rows for one user (every grid label not done yet) and the review-evaluations scored."""
        rows, scored = [], 0
        if batch is None or labels is None:
            return [{"user_id": user, "label": "error", "error": error or "no labels"}], 0
        sod_batch = None
        if isinstance(batch, tuple):   # SM81 --start-of-day: (normal, start of day)
            batch, sod_batch = batch
        gpu_batch = batch.to(device)
        prior = card_prior_answers(cc.data_path(run), user) if prior_edges is not None else None
        for label in grid:
            if label in done.get(user, set()):
                continue
            tag, variant = label.split("@")[0].split("/", 1)
            kind, model, _, _ = lane["models"][tag]
            lane_layouts = lane["layouts"]
            scheme, state_bits = parse_variant(variant)
            state, nbytes, params = states[(tag, scheme)]
            model.load_state_dict(state)
            vq_info = vq_path = None
            vq_held = False
            lowrank = isinstance(state_bits, state_lowrank.LowRankState)
            state_lowrank.SPECTRUM.reset()
            state_lowrank.SPECTRUM.tag = tag
            sm148 = isinstance(state_bits, state_lowrank.LowRankCodec)
            if kind == "fork" and (lowrank_grid or sm148_grid):
                state_lowrank.set_fork(state_bits if lowrank or sm148 else None)
            if kind == "fork" and sm148 and state_bits.float_shift:   # SM148 proof label x0: float state path
                cq.set_state_bits(model, 0)
            elif kind == "fork" and sm148:   # SM148: REF's int8 shift vectors (state_bits > 0), the wrapped WKV codes
                cq.set_state_streams(model, (state_bits.rows_bits, state_bits.shift_bits),
                                     (state_bits.rows_bits, state_bits.shift_bits))
            elif sm148 and cpu:   # SM148, expertium CPU: Hooks with REF's shift codec, the WKV loop replaced
                set_expertium_state_bits(model, 0)
                state_lowrank.configure_expertium_sm148(lane_layouts[tag], state_bits)
            elif sm148:   # SM148, expertium CUDA: the state-VQ slots with the low-rank codec (torch step loop)
                from scripts import state_vq
                set_expertium_state_bits(model, 0)
                state_vq.set_scoring(lane_layouts[tag], {s: state_lowrank.LowRankScoreCodec(state_bits)
                                                         for s in state_vq.STATE_STREAMS})
                vq_path = f"SM148 low-rank codec {state_bits.spec} {state_bits.quant}, torch step loop"
            elif kind == "fork" and lowrank:   # SM147: float int-state path, the wrapped reference WKV truncates
                cq.set_state_bits(model, 0)
            elif lowrank:   # SM147, expertium CPU: state_vq.Hooks with the low-rank callables
                set_expertium_state_bits(model, 0)
                state_lowrank.configure_expertium(lane_layouts[tag], state_bits)
            elif kind == "fork":
                if isinstance(state_bits, tuple):   # SM131: int4 cards + int8 notes, SM47 / SM49 formats on the fork model
                    cq.set_state_streams(model, *fork_streams(state_bits))
                else:
                    cq.set_state_bits(model, state_bits)
            elif isinstance(state_bits, IntState):   # SM47
                from scripts import state_vq
                set_expertium_state_bits(model, 0)
                if cpu and not args.emulate_gpu_path:
                    state_vq.configure(lane_layouts[tag], None, state_bits.wkv_bits, state_bits.shift_bits)
                else:
                    if n_lanes > 1 and not cpu:   # state_vq.SCORE is process-global: one at a time, like +vq
                        vq_lock.acquire()
                        vq_held = True
                    codecs_int = state_vq.int_score_codecs(state_bits.wkv_bits, state_bits.shift_bits)
                    state_vq.set_scoring(lane_layouts[tag], codecs_int)
                    vq_path = state_vq.score_path(codecs_int)
            elif cpu and args.emulate_gpu_path:
                raise SystemExit("--emulate-gpu-path is for the SM47 int variants (h / x8) only")
            elif cpu:
                from scripts import state_vq
                set_expertium_state_bits(model, 0)  # the GPU kernel's bits; CPU state goes through state_vq
                if isinstance(state_bits, str):
                    if state_bits not in codecs:
                        path = ROOT / args.vq_codebooks
                        books = state_vq.Codebooks.load(path) if path.exists() else state_vq.Codebooks()
                        codecs["sha256"] = state_vq.file_sha256(path) if path.exists() else None
                        codecs[state_bits] = {s: state_vq.StateCodec(rec, books)
                                              for s, rec in zip(lane_layouts[tag], state_vq.recipe(state_bits))}
                        print(f"[small-model] {state_bits}: {state_vq.describe(state_bits, lane_layouts[tag])}",
                              flush=True)
                    state_vq.configure(lane_layouts[tag], codecs[state_bits])
                    vq_info = state_vq.describe(state_bits, lane_layouts[tag])
                else:
                    state_vq.configure(lane_layouts[tag], None, state_bits)
            else:
                from scripts import state_vq
                if isinstance(state_bits, str):   # SM44: GPU +vq
                    if n_lanes > 1:
                        vq_lock.acquire()
                        vq_held = True
                    set_expertium_state_bits(model, 0)
                    if state_bits not in codecs:
                        path = ROOT / args.vq_codebooks
                        books = state_vq.Codebooks.load(path)
                        codecs["sha256"] = state_vq.file_sha256(path)
                        codecs[state_bits] = state_vq.score_codecs(state_bits, books, device,
                                                                   getattr(torch, args.vq_factor_dtype))
                        print(f"[small-model] {state_bits}: {state_vq.describe(state_bits, lane_layouts[tag])}; "
                              f"{state_vq.score_path(codecs[state_bits])}", flush=True)
                    state_vq.set_scoring(lane_layouts[tag], codecs[state_bits])
                    vq_info = state_vq.describe(state_bits, lane_layouts[tag])
                    vq_path = state_vq.score_path(codecs[state_bits])
                else:
                    if n_lanes > 1:   # this lane's slots only: another lane may be running +vq on state_vq.SCORE
                        _vq_slots_off(lane_layouts[tag])
                    else:
                        state_vq.set_scoring(lane_layouts[tag], None)
                    set_expertium_state_bits(model, state_bits)
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    values, predictions = evaluate(model, [{"batch": gpu_batch}])
                    if sod_batch is not None:
                        gpu_sod = sod_batch.to(device)
                        _, sod_predictions = evaluate(model, [{"batch": gpu_sod}])
                        del gpu_sod
                if vq_held:   # the lane's own work must be finished before another lane changes state_vq.SCORE
                    torch.cuda.current_stream(device).synchronize()
            except (torch.OutOfMemoryError, RuntimeError) as oom:
                if (args.nonfinite_rows and not isinstance(oom, torch.OutOfMemoryError)
                        and "Non-finite evaluation loss" in str(oom)):
                    # SM131: the same on CPU and GPU (deterministic), so a result row, not an error to retry
                    rows.append({"user_id": user, "label": label, "tag": tag, "variant": variant, "kind": kind,
                                 **state_fields(state_bits), "reviews": counts[str(user)],
                                 "nonfinite": str(oom)[:300], **sm71_fields})
                    print(f"[small-model] user {user} {label}: non-finite evaluation, row 'nonfinite' written",
                          flush=True)
                    continue
                if not isinstance(oom, torch.OutOfMemoryError) and "out of memory" not in str(oom):
                    raise  # TorchScript wraps a CUDA OOM in a plain RuntimeError
                torch.cuda.empty_cache()
                rows.append({"user_id": user, "label": label, "error": f"OOM: {oom}"[:300]})
                continue
            finally:
                if vq_held:
                    _vq_slots_off(lane_layouts[tag])
                    vq_lock.release()
            if not cpu:
                if n_lanes > 1:
                    torch.cuda.current_stream(device).synchronize()   # this lane only
                else:
                    torch.cuda.synchronize()
            model_seconds = round(time.perf_counter() - t0, 3)
            sm201_fields = {}
            if SM201_PROBES:   # SM201 measure: the probed reviews' button intervals -> <SM201_GRADE_OUT>/<label>/<user>.npz
                from scripts import sm201_measure
                sm201_fields = {"sm201_probes": sm201_measure.record(model, user, label, gpu_batch.labels,
                                                                     counts[str(user)], os.environ["SM201_GRADE_OUT"])}
            rows.append({"user_id": user, "label": label, "tag": tag, "variant": variant, "kind": kind, **sm201_fields,
                         "arch": specs[tag][1], "checkpoint": specs[tag][2], "parameters": params,
                         "weight_bytes": nbytes, **state_fields(state_bits), "reviews": counts[str(user)],
                         **({"state_vq": vq_info, "vq_codebooks": args.vq_codebooks,
                             "vq_codebooks_sha256": codecs.get("sha256")} if vq_info else {}),
                         **({"state_vq_path": vq_path} if vq_path else {}),
                         "prepare_seconds": round(prep_seconds, 2),
                         "model_seconds": model_seconds, **values,
                         "benchmark": bench_metrics(user, labels, predictions), "scorer": scorer_mode, **sm71_fields})
            if lowrank and state_bits.spectrum:   # SM147: aggregates over this user's writes (no ids)
                rows[-1]["lowrank_spectrum"] = state_lowrank.SPECTRUM.export(tag)
            state_lowrank.SPECTRUM.reset()
            if args.split_existing:
                import numpy as np
                from scripts import sm71_leak
                gone = sm71_leak.deleted_review_ths(cc.data_path(run), user)
                ths = np.asarray(labels[0], dtype=np.int64)
                is_gone = np.isin(ths, gone)
                for key, keep in (("benchmark_existing", ~is_gone), ("benchmark_deleted", is_gone)):
                    sub = ([t for t, k in zip(labels[0], keep) if k], [b for b, k in zip(labels[1], keep) if k])
                    rows[-1][key] = bench_metrics(user, sub, predictions)
            if prior is not None:   # SM136
                rows[-1]["prior_buckets"] = prior_bucket_fields(prior_edges, prior, labels, predictions)
            if sod_batch is not None:
                rows[-1]["start_of_day"] = sod_fields(user, labels, cc.data_path(run), predictions, sod_predictions,
                                                      bench_metrics, getattr(sod_batch, "sod_leading_fixed", None))
            if args.dump and args.dump_scope == "all":   # SM145
                dump_all_scope(ROOT / args.dump, user, label, predictions)
            elif args.dump and sod_batch is not None:
                dump_sod(ROOT / args.dump, user, label, labels, predictions, sod_predictions)
            elif args.dump:
                dump_predictions(ROOT / args.dump, user, label, labels,
                                 predictions if args.legacy_metrics else predictions.to_dicts())
            scored += counts[str(user)]
        del gpu_batch
        return rows, scored

    started = time.perf_counter()
    scored = 0
    completed = 0

    def write(user, rows, n):
        nonlocal scored, completed
        for row in rows:
            row["provenance_commit"] = prov["git_commit"]
            row["provenance_dirty"] = prov["git_dirty"]
        text = "".join(json.dumps(row) + "\n" for row in rows)
        # SM131: one write of complete lines, flushed to disk; a torn last line (crash) is closed first
        with out.open("ab") as f:
            if f.tell() > 0:
                with out.open("rb") as g:
                    g.seek(-1, 2)
                    if g.read(1) != b"\n":
                        text = "\n" + text
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        scored += n
        completed += 1
        elapsed = time.perf_counter() - started
        print(f"[small-model] {completed}/{len(todo)} user {user} ({counts[str(user)]} reviews) | {elapsed:.0f}s, "
              f"{scored / max(elapsed, 1e-9):,.0f} review-evals/s", flush=True)

    if n_lanes == 1:
        for index, (user, batch, error, prep_seconds) in enumerate(loader):
            if time.perf_counter() - started > args.time_limit:
                print(f"[small-model] time limit reached after {index} users", flush=True)
                break
            labels = user_labels(user)
            write(user, *score_user(lanes[0], user, batch, error, prep_seconds, labels))
    else:
        import queue
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        free = queue.Queue()
        for lane in lanes:
            free.put(lane)
        pending = {}   # future -> (user, reviews held against the in-flight budget)

        def run_lane(lane, *item):
            try:
                with torch.cuda.stream(lane["stream"]):
                    return score_user(lane, *item)
            finally:
                free.put(lane)

        def collect(block):
            if not pending:
                return
            finished, _ = wait(list(pending), timeout=None if block else 0, return_when=FIRST_COMPLETED)
            for future in finished:
                user, _ = pending.pop(future)
                write(user, *future.result())

        def inflight():
            return sum(reviews for _, reviews in pending.values())

        with ThreadPoolExecutor(n_lanes, thread_name_prefix="lane") as executor:
            for index, (user, batch, error, prep_seconds) in enumerate(loader):
                if time.perf_counter() - started > args.time_limit:
                    print(f"[small-model] time limit reached after {index} users", flush=True)
                    break
                labels = user_labels(user)
                reviews = counts[str(user)]
                collect(False)
                # GPU memory: start a user only while the reviews in flight stay within the budget (a user above
                # the budget runs alone), and only on a free lane
                while pending and (inflight() + reviews > args.lane_review_budget or len(pending) >= n_lanes):
                    collect(True)
                lane = free.get()
                pending[executor.submit(run_lane, lane, user, batch, error, prep_seconds, labels)] = (user, reviews)
                del batch
            while pending:
                collect(True)
    env.close()


def _vq_slots_off(layout):
    """state_vq.set_scoring(layout, None) for one model's card/note slots, without clearing the global SCORE."""
    for info in layout.values():
        for module in info["time"] + info["channel"]:
            module.state_vq_slot = -1


if __name__ == "__main__":
    main()

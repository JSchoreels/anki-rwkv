"""ID-leak audit (SM192): the scorer of the run tree (scripts/small_model_heldout.py, unedited, imported read-only)
with the 68 random input columns of every review row replaced, to test whether a model memorised card / note / deck /
preset identities through the random ID codes it saw during training.

  SM192_CODES=train|redraw|all|torch python sm192_codes.py <the scorer's own arguments, --inputs e2s-query>

What the modes put in the 68 random columns (40 ID columns: card 12, note 12, deck 8, preset 8; 28 day columns: 7
periods x sin / cos of day_offset and of day_offset_first):

  train  : the codes the training runs of the base lineage fed for this user on every one of their 27 epochs
           (state-carry training, scripts/state_carry_train.py consistent_id_table / consistent_baseline with the user
           seed 2025 + user, entity ids as int64 the way the state-carry sample builder keys them).
  redraw : the ID codes from another user seed (2025 + user + 1,000,000,007), same generator; day columns as train.
  all    : ID codes and day baselines both from the other user seed.
  torch  : the scorer's own draws again (torch.manual_seed(2025 + user), per-ID randint in set order, as
           rwkv/prepare_batch.py), recomputed here: must equal the stock scorer bit for bit (proof of the column layout).

Everything else of the batch (raw features, labels, gathers, selects) is the stock scorer's (rwkv.prepare_batch.prepare
on scripts/sm31_inputs.samples' frame). The run tree is TREE (default wt/sm189-run, never edited by this file).
"""
import os
from pathlib import Path
import sys
import time

import numpy as np

TREE = Path(os.environ.get("SM192_TREE", r"C:\Users\jonat\workspace\wt\sm189-run"))
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import torch  # noqa: E402

MODES = ("train", "redraw", "all", "torch")
REDRAW = 1_000_000_007
ID_STREAMS = ("card_id", "note_id", "deck_id", "preset_id")
RANDOM_COLUMNS = 68


def mode_of():
    mode = os.environ.get("SM192_CODES", "")
    if mode not in MODES:
        raise SystemExit(f"SM192_CODES must be one of {MODES}, got {mode!r}")
    return mode


def frame_and_samples(data, user, inputs, deleted_cards):
    """Exactly scripts/sm31_inputs.samples (the scorer's LeakBatches path), also returning the frame."""
    from scripts import compress_common as cc
    from scripts import sm31_inputs, sm71_leak
    frame = sm31_inputs.load_frame(data, user, inputs)
    if deleted_cards != "keep":
        frame, _ = sm71_leak.neutralise(frame, deleted_cards, data, user)
    frame = sm31_inputs.apply_frame(frame, inputs)
    with sm31_inputs.query_patch(inputs):
        samples = cc.make_samples(frame, user, len(frame))
    return frame, samples


def int64_ids(frame, sample):
    """Per sample row (query rows included), the int64 entity id of each ID stream, keyed as the state-carry sample
    builder keys them (torch.tensor(column, dtype=int64), scripts/gpu_r01_samples.py): the scorer's int32 ids overflow
    for the placeholder note ids of deleted cards. Each card has one note / deck / preset (checked); card ids are small
    and exact in int32, so each row's entities follow from its card id."""
    card = sample.ids["card_id"].numpy().astype(np.int64)
    cards = torch.tensor(frame["card_id"].to_numpy(), dtype=torch.int64).numpy()
    out = {"card_id": card}
    order = np.argsort(cards, kind="stable")
    sorted_cards = cards[order]
    unique_cards, first = np.unique(sorted_cards, return_index=True)
    pos = np.searchsorted(unique_cards, card)
    if not (pos < len(unique_cards)).all() or not (unique_cards[np.minimum(pos, len(unique_cards) - 1)] == card).all():
        raise ValueError("sample card ids missing from the frame")
    for name in ID_STREAMS[1:]:
        values = torch.tensor(frame[name].to_numpy(), dtype=torch.int64).numpy()[order]
        if not (np.minimum.reduceat(values, first) == np.maximum.reduceat(values, first)).all():
            raise ValueError(f"{name}: a card has more than one value")
        per_card = values[first]
        out[name] = per_card[pos]
    return out


def torch_codes(sample, seed):
    """rwkv/prepare_batch.py add_encodings for one sample, recomputed (the scorer's own draws)."""
    from rwkv.config import DAY_OFFSET_ENCODE_PERIODS, ID_ENCODE_DIMS, ID_SPLIT, RWKV_SUBMODULES
    torch.manual_seed(seed)
    dtype = sample.card_features.dtype
    gather = []
    for submodule in RWKV_SUBMODULES:
        if submodule == "user_id":
            continue
        ids = sample.ids[submodule]
        encode = {i: torch.randint(low=0, high=ID_SPLIT, size=(ID_ENCODE_DIMS[submodule],)).to(dtype)
                  - ((ID_SPLIT - 1) / 2) for i in set(ids.tolist())}
        gather.append(torch.stack([encode[i] for i in ids.numpy()]))
    for period in DAY_OFFSET_ENCODE_PERIODS:
        baseline = torch.randint(low=0, high=period, size=(1,))
        gather.extend(day_columns(sample, baseline, period, dtype))
    return torch.cat(gather, dim=-1)


def day_columns(sample, baseline, period, dtype):
    f = 2 * np.pi / period
    a = (baseline + sample.day_offsets) % period
    b = (baseline + sample.day_offsets_first) % period
    return [torch.stack((torch.sin(f * a).to(dtype), torch.cos(f * a).to(dtype)), dim=-1),
            torch.stack((torch.sin(f * b).to(dtype), torch.cos(f * b).to(dtype)), dim=-1)]


def consistent_codes(sample, ids64, id_seed, day_seed):
    """The state-carry training's columns (scripts/state_carry_train.py, via scripts/gpu_optimizations.prepare_fast
    consistent_seed): ID code = f(user seed, stream, int64 id), day baseline = f(user seed, period)."""
    from rwkv.config import DAY_OFFSET_ENCODE_PERIODS, ID_ENCODE_DIMS
    from scripts.state_carry_train import consistent_baseline, consistent_id_table
    dtype = sample.card_features.dtype
    gather = []
    for name in ID_STREAMS:
        table, inverse = consistent_id_table(torch.from_numpy(ids64[name]), ID_ENCODE_DIMS[name], dtype, id_seed, name)
        gather.append(table[inverse])
    for period in DAY_OFFSET_ENCODE_PERIODS:
        gather.extend(day_columns(sample, consistent_baseline(day_seed, period), period, dtype))
    return torch.cat(gather, dim=-1)


def columns_for(mode, user, frame, sample, seed_offset=0):
    if mode == "torch":
        return torch_codes(sample, 2025 + user + seed_offset)
    ids64 = int64_ids(frame, sample)
    id_seed = 2025 + user + (REDRAW if mode in ("redraw", "all") else 0)
    day_seed = 2025 + user + (REDRAW if mode == "all" else 0)
    return consistent_codes(sample, ids64, id_seed, day_seed)


def replace_columns(batch, sample, columns):
    n = sample.card_features.shape[0]
    if batch.num_data != 1 or columns.shape != (n, RANDOM_COLUMNS):
        raise ValueError(f"unexpected batch: num_data {batch.num_data}, columns {tuple(columns.shape)}, rows {n}")
    width = batch.start.shape[1]
    if not torch.equal(batch.start[:n, :width - RANDOM_COLUMNS], sample.card_features):
        raise ValueError("raw feature columns are not the sample's card features")
    batch.start[:n, width - RANDOM_COLUMNS:] = columns
    return batch


def build_batch(data, user, inputs, deleted_cards, mode, seed_offset=0):
    from rwkv.prepare_batch import prepare
    frame, samples = frame_and_samples(data, user, inputs, deleted_cards)
    batch = prepare(samples, seed=2025 + user + seed_offset)
    return replace_columns(batch, samples[0], columns_for(mode, user, frame, samples[0], seed_offset))


from scripts import small_model_heldout as shm  # noqa: E402  (the scorer, imported read-only)


class CodesBatches(shm.LeakBatches):
    """The scorer's LeakBatches (the --inputs e2s-query path) with the 68 random columns replaced (MODE)."""

    def __getitem__(self, index):
        user = self.users[index]
        started = time.perf_counter()
        try:
            if self.inputs == "normal":
                raise ValueError("SM192 needs --inputs e2s-query (the LeakBatches inputs path)")
            batch = build_batch(self.data, user, self.inputs, self.mode, mode_of(), self.seed_offset)
        except Exception as error:  # recorded, not fatal (as LeakBatches)
            return user, None, repr(error), time.perf_counter() - started
        return user, batch, None, time.perf_counter() - started


if __name__ == "__main__":
    mode_of()
    import sm192_codes  # the importable copy, so that DataLoader workers unpickle sm192_codes.CodesBatches
    sm192_codes.shm.LeakBatches = sm192_codes.CodesBatches
    sm192_codes.shm.main()

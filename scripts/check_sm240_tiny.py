"""CPU-only synthetic tests and protocol checks for Tiny lapse memory."""
import json
import os
from pathlib import Path
import tempfile
import time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from unittest.mock import patch
import sm240_tiny as s


def history():
    # c, n, state, elapsed days, rating. Eighth qualifying failure at index 12.
    rows = [(0, 1, 0, -1, 1), (0, 1, 1, 1, 1), (0, 1, 2, 0, 1), (0, 1, 3, 1, 1),
            (1, 1, 2, 1, 3)] + [(0, 1, 2, 1, 1)] * 8 + [(1, 1, 2, 1, 3), (2, 2, 2, 1, 4)]
    def emit(records, h=None):
        return (h or s.History()).transform(*zip(*records))
    out = emit(rows)
    assert not out[:13, 3].any() and out[13, 3] == 1 and not out[14].any()
    assert out[4, 4] == 0 and out[12, 6] == 0 and out[13, 6] == 1 and out[13, 2] == 0
    assert np.isclose(out[12, 1], np.log(8)) and np.isclose(out[13, 5], np.log(9))
    for k in range(len(rows)):
        for grade in range(1, 5):
            alt = rows[:k] + [(*rows[k][:2], 0, -1, grade)] + [(99, 99, 2, 1, 1)]
            np.testing.assert_array_equal(emit(alt)[:k+1], out[:k+1])
        if k:
            h = s.History()
            np.testing.assert_array_equal(np.vstack([emit(rows[:k], h), emit(rows[k:], h)]), out)
    assert not emit([(i % 2, 1, 2, 1, 1) for i in range(12)])[:, 3].any()
    for invalid in [[(1, 1, 2, 1, 1), (1, 2, 2, 1, 1)], [(1, None, 2, 1, 1)], [(1, 2, 2, 1, 0)]]:
        try:
            emit(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid event accepted")


def fixture(changed=False):
    from rwkv import data_processing as dp
    import pandas as pd
    triples = [(0, 0, 3), (1, 0, 3), (1, 2, 4)] + [(0, 2, 1)] * 8 + [(1, 2, 2), (0, 2, 3)]
    if changed:
        triples[10] = (0, 2, 4)
        triples[11:] = [(3, 0, 4), (3, 2, 2), (3, 2, 1)]
    n = len(triples)
    frame = pd.DataFrame(triples, columns=["card_id", "state", "rating"])
    frame["duration"] = 1200
    frame["elapsed_days"] = np.where(frame.state == 0, -1, 1)
    frame["elapsed_seconds"] = np.where(frame.state == 0, -1, 86400)
    frame["day_offset"] = np.arange(n)
    cards = pd.DataFrame(dict(card_id=[0, 1, 3], note_id=[5, 5, 6], deck_id=[7]*3, user_id=[1]*3))
    decks = pd.DataFrame(dict(deck_id=[7], preset_id=[4], parent_id=[0], user_id=[1]))
    with patch.object(dp, "read_user_metadata", side_effect=[cards, decks]), \
            patch.object(dp.pd, "read_parquet", return_value=frame), \
            patch.object(dp._extra_inputs, "_time_frame",
                         return_value=(np.arange(n)*86400000, np.full(n, 1200))):
        return dp.get_rwkv_data(s.ROOT, 1)


def model_check(torch):
    stock, models = s.make_models("cpu")
    batch, extra, event, labels = s.pack(fixture(), 1, 10)
    other, extras, events, _ = s.pack(fixture(True), 1, 10)
    s.compare_start(stock, models, batch, extra)
    # Force nonzero learned effects, checking real query scores as well as features.
    end = int((event <= 10).sum())
    assert np.array_equal(event[:end], events[:end])
    q, q2 = batch.labels[0, :, 6].bool(), other.labels[0, :, 6].bool()
    assert not extra[q][end-1, 3] and extra[q][end, 3] and not extras[q2][end, 3]
    assert torch.equal(batch.start[q][:end], other.start[q2][:end])
    masks = s.screening_masks(extra, q, event, np.arange(13) < 11, warmup=3)
    assert masks["leech"].sum() == 2 and not (masks["leech"] & masks["strict_clock"]).any()
    assert masks["difficult"].sum() == 6 and masks["sibling"].sum() == 10
    # Tiny initializes p_linear to zero. The first update reaches the readout
    # only, so comparing only first-step logits cannot detect a missing input.
    for i, model in enumerate([*models, stock]):
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        for seed in range(2000, 2003):
            s.step(model, batch, extra if i < 4 else None, torch.tensor(labels), i, opt, seed)
        if i == 4:
            with torch.no_grad():
                torch.testing.assert_close(s.predict(stock.eval(), batch),
                                           s.predict(models[0].eval(), batch, extra, 0), rtol=2e-5, atol=2e-5)
            break
        changed = model.features2card[0].weight[:, 98:].abs().sum(dim=0).ne(0)
        assert np.array_equal(changed.numpy(), s.MASK[i].astype(bool)), (i, changed)
        with torch.no_grad():
            a = s.predict(model.eval(), batch, extra, i)
            b = s.predict(model, other, extras, i)
            torch.testing.assert_close(a[:end], b[:end], rtol=2e-5, atol=2e-5)
    print("All four Tiny forwards, updates, masks and pre-outcome checks passed.")


def identity():
    import pandas as pd
    wide = 2 ** 32 + 3
    cards = pd.DataFrame(dict(card_id=[0, 1, 2], note_id=[3, wide, 3]))
    frame = pd.DataFrame(dict(card_id=[0, 1, 2, 4, 5, 4], deck_id=[1]*6, preset_id=[1]*6))
    s.unique_notes(frame, cards)
    s.dense_ids(frame)
    assert list(frame.note_id) == [0, 1, 0, 2, 3, 2]


def metrics():
    grades = np.array([1, 2, 3, 4, 1])
    scores = (np.array([.5, .2, .5, .4, .4]), np.full(5, 1.5),
              np.array([9., .5, .5, .5, 9.]), np.array([.2, .9, .8, .7, .3]))
    one = s.summarize(grades, scores, np.ones(5, bool))
    rows = np.tile(one, (s.TEST, 4, 1))
    rows[:, 1, 1] *= .99
    rows[:, 3, 1] *= .99
    rows[:, 3, 4] *= 1.02
    result = s.verdict(rows)
    assert result["events"] == s.TEST * 5 and result["recalled"] == s.TEST * 3
    a, b, c, d = result["arms"].values()
    assert np.isclose(a["logloss"], .4) and np.isclose(a["conditional"], .5)
    assert np.isclose(a["bias"], -.02) and np.isclose(a["calibration"], .22)
    assert np.allclose(b["interval_pct"], [-1., -1.])
    assert b["follow_up"] and not c["follow_up"] and not d["follow_up"]
    assert s.report(np.zeros_like(rows)) == {"events": 0, "histories": 0}
    for column in (0, 3):
        broken = rows.copy()
        broken[0, 1, column] -= 1
        try:
            s.verdict(broken)
        except ValueError:
            continue
        raise AssertionError("unmatched history accepted")


def paired_fixture():
    def fake_prefix(base, uid):
        return fixture(), np.ones(13, bool)
    with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            s, TRAIN=3, TEST=2, LENGTH=13, WARMUP=2, read_prefix=fake_prefix):
        path = Path(tmp)
        out = s.paired(path, None, [0, 1, 2], [3, 4], "cpu", time.monotonic())
        json.dumps(out, allow_nan=False)
        assert out["device"] == "cpu" and out["train_labels"] == 33
        assert out["primary"]["events"] == 22 and out["slices"]["leech"]["events"] == 4
        assert len(set(out["checkpoints"].values())) == 4
        assert len((path / "paired.jsonl").read_text().splitlines()) == 5
        for train, error in (([0, 1, 3], ValueError), ([0, 1, 2], FileExistsError)):
            try:
                s.paired(path, None, train, [3, 4], "cpu", time.monotonic())
            except error:
                continue
            raise AssertionError("bad split or duplicate attempt allowed")
    print("Paired receipt, checkpoints, denominators, overlap and duplicate guards passed.")


if __name__ == "__main__":
    history()
    identity()
    metrics()
    _, _, train, test = s.roster()
    assert not set(train).intersection(test)
    print("Verified disjoint pilot roster", len(train), len(test), s.digest([train, test]))
    torch = s.setup()
    model_check(torch)
    paired_fixture()
    assert not torch.cuda.is_initialized()

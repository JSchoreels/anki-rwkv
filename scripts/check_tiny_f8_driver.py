"""Two-clock Tiny state and ranking checks on invented events only."""
import math
import os
from pathlib import Path

from check_session_encoder import build, features
from check_session_evidence import rank_change
from check_session_meta_pipe import scalar_prefix
from check_session_pool import GRID
from check_session_updates import frame
from check_tiny_f8_seams import verify_tree
from check_tiny_gap_mask import MASKS
from session_adapter import Entity
from session_pool import RESET_MS, TARGETS, reduce_series


def check(clock, tree):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU and assertions required")
    tree = tree.resolve()
    verify_tree(tree)
    from scripts import small_model_wkv, state_lowrank, state_vq
    for module in (small_model_wkv, state_lowrank, state_vq):
        assert Path(module.__file__).resolve().is_relative_to(tree)
    torch, dp = clock.torch, clock.dp
    codec = state_lowrank.LowRankCodec("2.16.4", "q8")
    codec.set_ref(264, 264)
    quant = state_vq.int_row_quant(codec.shift_bits)
    assert (codec.qmax, codec.shift_width, codec.shift_bits) == (127, 8, 264)
    cards = [10, 11]
    known = {c: Entity(c, 21, 3, 5, 7) for c in cards}
    rows, end = [], 100000
    for i in range(34):
        gap = RESET_MS if i == 32 else 5000
        duration = 800 + i * 10
        rows.append((cards[i % 2], end + gap, duration, 0, 1 + i % 4))
        end += gap + duration
    data = [(c, 21, 3, 5, day) for c, _, _, day, _ in rows]
    prefix_type, periods = scalar_prefix(tree)
    prefix = prefix_type(29, data[:2])
    original = prefix.snapshot()
    df = frame(clock, rows, known)
    assert df.review_th.tolist() == list(range(1, 35))
    raw = torch.tensor(df[dp.CARD_FEATURE_COLUMNS].to_numpy(), dtype=torch.float32)
    answers = torch.cat([raw, torch.stack([prefix.vector(r, answer=True) for r in data])], 1)
    assert answers.shape == (34, 98) and answers[32, 28] == answers[0, 28] != answers[31, 28]

    # At the sixteenth write for each card, compare the stale boundary with a
    # question at every idle offset. All previous answers are in one session.
    views = []
    end = rows[31][1] + rows[31][2]
    for ms in GRID:
        pair = build(clock, rows[:32], prefix, known, periods, cards, ms, 0, 0)
        assert pair.shape == (2, 2, 98) and torch.isfinite(pair).all()
        assert torch.equal(pair[0], views[0][0] if views else pair[1])
        for c, x in zip(cards, pair[1], strict=True):
            oracle = features(clock, rows[:32], c, end + ms, 0)
            torch.testing.assert_close(x[:30], oracle, rtol=0, atol=1e-6)
        views.append(pair)
    queries = {}
    for i in range(2, len(rows)):
        c, when, _, day, _ = rows[i]
        gap = when - rows[i-1][1] - rows[i-1][2]
        queries[i] = build(clock, rows[:i], prefix, known, periods, [c], gap, day, 0)[:, 0]
    assert torch.equal(queries[32], views[GRID.index(RESET_MS)][:, 0])
    assert prefix.snapshot() == original

    def snapshot(states):
        return tuple((key, n, tuple(x.contiguous().numpy().tobytes() for x in tensors))
                     for key, (n, *tensors) in states.items())

    def observe(row, state, note):
        _, matrix, _, time, channel = state
        x = (row[:64] + row[34:] * .25).tanh()
        if note:
            x = x.roll(5) * .75
        v = x + time * .125 - channel * .25
        read = v + matrix.mean(-1).flatten() * .125
        assert torch.isfinite(read).all()
        return x, v.reshape(1, 4, 16), read

    def write(state, observation):
        n, matrix, left, _, _ = state
        x, v, read = observation
        next_matrix = matrix * .75 + v.unsqueeze(-1) * x.roll(1).reshape(1, 4, 1, 16)
        count = torch.tensor([n + 1])
        stored, factors = codec.encode(next_matrix, left, v, count, None)
        rank = 1 if n == 0 else 2 if n < 15 else 4
        assert min(n + 1, codec.kind_of(count).item()) == rank
        assert not torch.count_nonzero(factors[..., rank:]).item()
        return n + 1, stored, factors, quant(x), quant(read)

    def score(states, c, row):
        assert row[23].item() == 1
        reads = [observe(row, states[k], k == 21)[2] for k in (c, 21)]
        level = .79 + .002 * math.tanh(sum(float(r.mean()) for r in reads))
        # Opposing artificial slopes make a common-card swap observable.
        return level + (.046 if c == 10 else -.046) * math.tanh(float(row[24]))

    def idle(states, mask):
        frames = []
        for pair in views:
            both = [{c: score(states, c, row) for c, row in zip(cards, view, strict=True)}
                    for view in masked(pair, mask)]
            assert both[0] == (frames[0] if frames else both[1])
            frames.append(both[1])
        changes = crossings = 0
        for threshold in TARGETS:
            orders = [[c for c in sorted(cards, key=lambda k: (f[k], k)) if f[c] <= threshold]
                      for f in frames]
            fixed = reduce_series([orders[0]] * len(GRID), GRID)
            assert fixed["span"] == 0 and not any(s["added"] or s["removed"] for s in fixed["steps"])
            for i, step in enumerate(reduce_series(orders, GRID)["steps"], 1):
                ref = rank_change(frames[i-1], frames[i], threshold, GRID[i])
                assert (step["added"], step["removed"]) == (len(ref["added"]), len(ref["removed"]))
                assert step["reset"] == (GRID[i-1] < RESET_MS <= GRID[i])
                for group in ("eligible", "common"):
                    assert step[group]["top_changed"] == ref[group][0]
                changes += int(ref["common"][0] is True)
                crossings += step["added"] + step["removed"]
        return changes, crossings

    def masked(x, mask):
        result = x.clone()
        result[..., mask] = 0
        return result

    def replay(mask, probe):
        states = {k: (0, torch.zeros(1, 4, 16, 16), torch.zeros(1, 4, 16, 4),
                      torch.zeros(64), torch.zeros(64)) for k in (*cards, 21)}
        history, scores = [], []
        swaps = crossings = 0
        for i, row in enumerate(masked(answers, mask)):
            c = rows[i][0]
            assert states[c][0] == i // 2 and states[21][0] == i and row[23] == 0
            if probe and i in queries:
                before = snapshot(states)
                if i == 32:
                    swaps, crossings = idle(states, mask)
                scores.extend(score(states, c, x) for x in masked(queries[i], mask))
                assert snapshot(states) == before
            output = []
            for key in (c, 21):
                observed = observe(row, states[key], key == 21)
                output.append(observed[2].numpy().tobytes())
                states[key] = write(states[key], observed)
            history.append((i, c, tuple(output), snapshot(states)))
        assert [states[k][0] for k in (*cards, 21)] == [17, 17, 34]
        return history, scores, swaps, crossings

    writes = probes = swaps = crossings = 0
    for name, mask in MASKS.items():
        clean = replay(mask, False)[0]
        observed, scores, changes, movement = replay(mask, True)
        assert observed == clean and len(scores) == 64
        if name in ("gap", "both"):
            assert changes and movement
        writes += 2 * len(clean)
        probes += len(scores)
        swaps += changes
        crossings += movement
    verify_tree(tree)
    return dict(arms=len(MASKS), writes=writes, queries=probes, offsets=len(views), pools=4,
                common_rank_changes=swaps, crossings=crossings)

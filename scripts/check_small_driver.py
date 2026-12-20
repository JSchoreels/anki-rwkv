"""One synthetic Small driver for prefix, historical packing, both query clocks and idle ranks."""
import math
from textwrap import dedent
from types import SimpleNamespace

from check_session_contrasts import contrasts
from check_session_encoder import build
from check_session_evidence import rank_change
from check_session_guards import Entry
from check_session_meta_pipe import scalar_prefix
from check_session_pool import GRID
from check_session_updates import frame, history
from session_adapter import Entity
from session_identity_batch import gather
from session_pool import TARGETS, reduce_series


def check(clock, tree, masks):
    torch, dp = clock.torch, clock.dp
    prefix_type, periods = scalar_prefix(tree)
    known = {e.card: e for e in (Entity(10, 21, 3, 5, 7), Entity(11, 21, 3, 5, 7),
                                 Entity(12, 22, 4, 6, 7))}
    source = (tree / "expertium/model/variant_model.py").read_text(encoding="utf-8")
    code = compile(dedent("\n".join(source.splitlines()[439:444])), "mask", "exec")

    def apply(x, mask):
        stub = SimpleNamespace(zero_features_on=True, zero_features=mask, features2card=lambda v: v)
        env = dict(torch=torch, self=stub, batch_start=x.clone())
        exec(code, env)
        expected = x.clone()
        expected[:, mask] = 0
        assert torch.equal(env["x"], expected) and torch.isfinite(expected).all()
        return env["x"]

    def response(state, card, x):
        # Invented opposing slopes force the ranking reducer to see a swap.
        signal = math.tanh(float(x[24]))
        level = .79 + .002 * math.tanh(state[card] + float(x[2] + x[28] + x[29]))
        return level + (.05 if card == 12 else (1 if card == 10 else -1) * .028 * signal)

    def advance(state, card, row):
        assert not row[23].item()
        state[card] = math.tanh(.75 * state[card] + float(row.mean()) + .1 * float(row[9]))
        return row.numpy().tobytes(), tuple(state.items())

    def idle(prefix, state, features, mask):
        frozen = state.copy()
        roster = [Entry(c, "review", None, None) for c in sorted({r[0] for r in prefix})]
        frames = []
        for offset, views in zip(GRID, features, strict=True):
            scores = []
            for view in views:
                packed = apply(view, mask)
                scores.append({e.card: response(state, e.card, x)
                               for e, x in zip(roster, packed, strict=True)})
            if offset == 0:
                assert scores[0] == scores[1]
            assert scores[0] == (frames[0] if frames else scores[1])
            frames.append(scores[1])
        assert state == frozen
        changes = 0
        for threshold in TARGETS:
            orders = [[c for c in sorted(f, key=lambda k: (f[k], k)) if f[c] <= threshold]
                      for f in frames]
            series = reduce_series(orders, GRID)
            fixed = reduce_series([orders[0]] * len(GRID), GRID)
            assert fixed["span"] == 0 and not any(s["added"] or s["removed"] for s in fixed["steps"])
            for i, step in enumerate(series["steps"], 1):
                ref = rank_change(frames[i-1], frames[i], threshold, GRID[i])
                assert (step["added"], step["removed"]) == (len(ref["added"]), len(ref["removed"]))
                for group in ("eligible", "common"):
                    assert step[group]["top_changed"] == ref[group][0]
                changes += int(ref["common"][0] is True)
        return changes

    arms = {k.removeprefix("SM238-").lower(): v for k, v in masks.items() if k.startswith("SM238-")}
    assert set(arms) == {"none", "history", "gap", "both"}
    tables = {name: {arm: [] for arm in arms} for name in ("boundary", "live")}
    writes = queries = pools = changes = 0
    for case in ("base", "grade"):
        rows = history(case)
        data = [(c, known[c].note, known[c].deck, known[c].preset, day) for c, _, _, day, _ in rows]
        state = prefix_type(29, data[:3])
        frozen = state.snapshot()
        df = frame(clock, rows, known)
        packed = dp.add_queries(df.copy(), [])
        flags = torch.tensor(packed.skip.to_numpy(), dtype=torch.bool)
        sequence = packed.review_th.tolist()
        assert [i for i, flag in zip(sequence, flags) if flag] == list(range(4, 13))
        assert [i for i, flag in zip(sequence, flags) if not flag] == list(range(1, 13))
        identities = gather(state, known, [(known[int(c)], int(day)) for c, day in
                                          zip(packed.card_id, packed.day_offset, strict=True)], periods)
        answers = torch.cat([torch.tensor(packed[dp.CARD_FEATURE_COLUMNS].to_numpy(), dtype=torch.float32),
                             identities], 1)[~flags]
        raw = torch.tensor(df[dp.CARD_FEATURE_COLUMNS].to_numpy(), dtype=torch.float32)
        reference = torch.cat([raw, torch.stack([state.vector(d, answer=True) for d in data])], 1)
        assert reference.shape == (12, 98) and torch.equal(reference, answers)
        inputs = {}
        for i in range(3, len(rows)):
            c, t, _, day, _ = rows[i]
            gap = t - rows[i-1][1] - rows[i-1][2]
            inputs[i] = build(clock, rows[:i], state, known, periods, [c], gap, day, 0)[:, 0]
        views = [build(clock, rows[:7], state, known, periods, sorted(known), ms, rows[6][3], 0)
                 for ms in GRID]
        assert torch.equal(views[0][0], views[0][1])
        assert state.snapshot() == frozen
        for arm, mask in arms.items():
            clean, probed = dict.fromkeys(known, 0.), dict.fromkeys(known, 0.)
            baseline = [advance(clean, r[0], x) for r, x in zip(rows, apply(reference, mask), strict=True)]
            updates = apply(answers, mask)
            observed, losses = [], {name: [] for name in tables}
            for number, skip in zip(sequence, flags, strict=True):
                i = number - 1
                card, _, _, _, grade = rows[i]
                if not skip:
                    observed.append(advance(probed, card, updates[i]))
                    if i == 6:
                        swaps = idle(rows[:7], probed, views, mask)
                        if arm in ("gap", "both"):
                            assert swaps > 0
                        changes += swaps
                        pools += 1
                    continue
                before = probed.copy()
                for name, row in zip(tables, apply(inputs[i], mask), strict=True):
                    assert row[23].item() == 1
                    p = response(probed, card, row)
                    losses[name].append(((number, card, grade), -math.log(p if grade > 1 else 1-p)))
                    queries += 1
                assert probed == before
            assert observed == baseline
            writes += len(observed)
            for name in tables:
                keys, values = zip(*losses[name])
                assert keys == tuple((i+1, r[0], r[-1]) for i, r in enumerate(rows) if i >= 3)
                tables[name][arm].append(sum(values) / len(values))
    for table in tables.values():
        effect = contrasts(table, range(2))
        assert all(math.isfinite(x) for x in effect.values())
        assert math.isclose(effect["gap_with_history"] - effect["gap_without_history"],
                            effect["interaction"], abs_tol=1e-14)
    return dict(arms=len(arms), writes=writes, queries=queries, pools=pools, offsets=len(GRID),
                comparisons=len(tables), common_rank_changes=changes)

"""Preservation of synthetic completed answers when scheduling probes are inserted."""
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

from check_session_encoder import build
from check_session_meta_pipe import scalar_prefix
from session_adapter import Entity
from session_identity_batch import gather


def history(change):
    rows = []
    end = 100000
    for i, card in enumerate([10, 11, 12, 10, 11, 12, 10, 12, 11, 10, 12, 11]):
        gap = 1800000 if i == 8 else 5000
        duration = 800 + 100*i + (1700 if change == "duration" and i == 8 else 0)
        rating = 4 if change == "grade" and i == 8 else 1+i%4
        if change == "suffix" and i >= 10:
            card, duration, rating = 10, 400, 1
        rows.append((card, end+gap, duration, int(i >= 8), rating))
        end += gap+duration
    return rows


def frame(clock, rows, known):
    pd, dp = clock.pd, clock.dp
    last, records = {}, []
    for c, t, dur, day, grade in rows:
        first = c not in last
        records.append(dict(card_id=c, day_offset=day, rating=grade, duration=dur,
                            state=0 if first else 2, elapsed_days=-1 if first else day-last[c][0],
                            elapsed_seconds=-1 if first else (t+dur-last[c][1])//1000))
        last[c] = day, t+dur
    cards = pd.DataFrame([dict(user_id=e.user, card_id=e.card, note_id=e.note, deck_id=e.deck)
                          for e in known.values()])
    decks = pd.DataFrame(dict(user_id=[7, 7], deck_id=[3, 4], parent_id=[0, 0], preset_id=[5, 6]))
    times = tuple(clock.np.array([r[i] for r in rows]) for i in (1, 2))
    tables = {"cards": cards, "decks": decks}
    with patch.object(pd, "read_parquet", return_value=pd.DataFrame(records)), \
         patch.object(dp, "read_user_metadata", side_effect=lambda p, u: tables[p.name].copy()), \
         patch.object(clock.extra, "_time_frame", return_value=times):
        return dp.get_rwkv_data(Path("invented"), 7)


def check(clock, tree, masks):
    torch, dp = clock.torch, clock.dp
    prefix_type, periods = scalar_prefix(tree)
    known = {e.card: e for e in [Entity(10, 21, 3, 5, 7), Entity(11, 21, 3, 5, 7),
                                  Entity(12, 22, 4, 6, 7)]}
    source = (tree/"expertium/model/variant_model.py").read_text(encoding="utf-8")
    code = compile(dedent("\n".join(source.splitlines()[439:444])), "mask", "exec")

    def capture(x, mask):
        stub = SimpleNamespace(zero_features_on=True, zero_features=mask, features2card=lambda v: v)
        env = dict(torch=torch, self=stub, batch_start=x)
        exec(code, env)
        return env["x"]

    def verify(th, flags, packed, expected):
        assert packed.shape == (len(th), 98) and torch.isfinite(packed).all()
        assert torch.equal(flags, packed[:, 23].bool())
        assert th[~flags].tolist() == list(range(1, len(expected)+1))
        assert torch.equal(packed[~flags], expected)

    checked = rejected = batches = 0
    for change in ("base", "grade", "duration", "suffix"):
        rows = history(change)
        df = frame(clock, rows, known)
        assert df.review_th.tolist() == list(range(1, 13))
        data = [(c, known[c].note, known[c].deck, known[c].preset, day) for c, _, _, day, _ in rows]
        state = prefix_type(29, data[:3])
        frozen = state.snapshot()
        raw = torch.tensor(df[dp.CARD_FEATURE_COLUMNS].to_numpy(), dtype=torch.float32)
        identity = torch.stack([state.vector(row, answer=True) for row in data])
        reference = torch.cat([raw, identity], 1)
        assert state.snapshot() == frozen and reference.shape == (12, 98)
        assert reference[:, 9:13].argmax(1).add(1).tolist() == [r[4] for r in rows]
        assert reference[8, 28] == reference[0, 28] != reference[7, 28]
        # Independent historical packing. Only replace query slots, never
        # reconstruct a completed answer from the query clock.
        packed = dp.add_queries(df.copy(), [])
        flags = torch.tensor(packed.skip.to_numpy(), dtype=torch.bool)
        th = torch.tensor(packed.review_th.to_numpy(), dtype=torch.long)
        assert th[flags].tolist() == list(range(4, 13))
        base = torch.tensor(packed[dp.CARD_FEATURE_COLUMNS].to_numpy(), dtype=torch.float32)
        ids = gather(state, known, [(known[int(c)], int(day)) for c, day in
                     zip(packed.card_id, packed.day_offset, strict=True)], periods)
        unmasked = torch.cat([base, ids], 1)
        verify(th, flags, unmasked, reference)
        probes = []
        for i in range(3, len(rows)):
            c, t, _, day, _ = rows[i]
            gap = t-rows[i-1][1]-rows[i-1][2]
            probes.append(build(clock, rows[:i], state, known, periods, [c], gap, day, 0)[:, 0])
        queries = torch.stack(probes, 1)
        assert queries.shape == (2, 9, 98) and not torch.equal(queries[0], queries[1])
        if change == "base":
            baseline, first = reference.clone(), queries.clone()
        else:
            cut = 10 if change == "suffix" else 8
            assert torch.equal(reference[:cut], baseline[:cut])
            before = cut-3 if change == "suffix" else cut-2
            assert torch.equal(queries[:, :before], first[:, :before])
            if change == "grade":
                assert not torch.equal(reference[8, 9:13], baseline[8, 9:13])
            if change == "duration":
                assert reference[8, 8] != baseline[8, 8]
            assert not torch.equal(reference[cut:], baseline[cut:])
        for order in ((0, 1), (1, 0)):
            loc = torch.arange(len(th)).repeat_interleave(1+flags.long())
            seq, skips = th[loc], flags[loc]
            stream = unmasked[loc].clone()
            stream[skips] = queries[list(order)].transpose(0, 1).reshape(-1, 98)
            for mask in masks.values():
                expected = reference.clone()
                expected[:, mask] = 0
                for cuts in ((), (3, 4, 18, 19, 20, 27)):
                    chunks = torch.tensor_split(stream, cuts) if cuts else [stream]
                    observed = torch.cat([capture(chunk, mask) for chunk in chunks])
                    verify(seq, skips, observed, expected)
                    assert torch.equal(observed[:, mask], torch.zeros_like(observed[:, mask]))
                    checked += len(expected)
                    batches += 1
        assert state.snapshot() == frozen
        # Check each mutation independently using the least masked arm.
        mask = masks["SM238-BOTH"]
        answer = reference.clone()
        answer[:, mask] = 0
        valid = capture(stream, mask)
        verify(seq, skips, valid, answer)
        pos = torch.where(~skips)[0]
        for kind in ("query", "missing", "duplicate", "grade", "clock", "reset", "mask"):
            event, flag, bad = seq.clone(), skips.clone(), valid.clone()
            if kind == "query":
                flag[3] = False
            elif kind == "missing":
                event, flag, bad = event[:-1], flag[:-1], bad[:-1]
            elif kind == "duplicate":
                event[pos[-1]] = event[pos[-2]]
            elif kind == "grade":
                bad[pos[0], 9:13] = valid[pos[1], 9:13]
            elif kind == "clock":
                bad[pos[8], 24] = valid[pos[7], 24]
            elif kind == "reset":
                bad[pos[8], 28] = valid[pos[7], 28]
            else:
                bad[pos[0], 22] = 1
            assert not (torch.equal(event, seq) and torch.equal(flag, skips) and torch.equal(bad, valid))
            try:
                verify(event, flag, bad, answer)
            except AssertionError:
                rejected += 1
            else:
                raise AssertionError("Undetected "+kind)
    return dict(streams=4, batches=batches, masked_updates=checked, columns=98, rejected=rejected)

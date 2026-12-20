"""Synthetic full-width encoder inputs at the preceding answer and known question."""
from dataclasses import replace
from math import log1p
from textwrap import dedent
from types import SimpleNamespace

from check_session_meta_pipe import TRUTH, mapped, scalar_prefix
from session_identity_batch import gather


def features(clock, rows, card, moment, day):
    # Independent scalar counts. All completed answers in these fixtures
    # are in one session, in time order, before either query.
    answers = [r[1] + r[2] for r in rows]
    gap = moment - answers[-1]
    reset = gap >= 1800000
    recent = rows[-10:]
    raw = [gap / 1000, sum(moment-t <= 600000 for t in answers),
           sum(moment-t <= 3600000 for t in answers),
           0 if reset else (moment-rows[0][1])/60000,
           0 if reset else len(rows),
           0 if reset else sum(r[-1] == 1 for r in recent) / len(recent)]
    ordinary = clock.reference(rows, card, moment, day)
    fields = []
    for i, name in enumerate(clock.extra.SESSION):
        mean, scale = clock.extra.SCALE[name]
        fields.append(((log1p(raw[i]) if i < 5 else raw[i]) - mean) / scale)
    return clock.torch.tensor([*ordinary, *fields], dtype=clock.torch.float32)


def build(clock, prefix, state, known, periods, cards, gap, day, suffix):
    np, torch = clock.np, clock.torch
    end = prefix[-1][1] + prefix[-1][2]
    # The next grade, duration and following identity vary without changing
    # the specified show clock. Only the completed prefix supplies identity.
    tail = [(cards[0], end+gap, 200+300*suffix, day, 1+suffix),
            (777+suffix, end+gap+2000, 100, day, 2+suffix)]
    all_rows = prefix + tail
    context = clock.context(all_rows)
    session = clock.extra.session_values(clock.show, clock.ans-clock.show,
                                         np.array([r[4] for r in all_rows]))
    for name in clock.extra.SESSION:
        m, scale = clock.extra.SCALE[name]
        context["f"][name] = (session[name]-m)/scale
    prev = {row[0]: i for i, row in enumerate(prefix)}
    prior = np.array([prev[c] for c in cards])
    k = np.full_like(prior, len(prefix)-1)
    result = []
    for time, raw in ((prefix[-1][3], clock.prospective(k, prior)),
                      (day, clock.show_features(context, k+1, prior))):
        identities = gather(state, known, [(known[c], time) for c in cards], periods)
        result.append(torch.cat([raw[:, :30], identities], dim=1))
    return torch.stack(result)


def check(clock, tree, masks):
    torch = clock.torch
    prefix_type, periods = scalar_prefix(tree)
    source = (tree/"expertium/model/variant_model.py").read_text(encoding="utf-8")
    code = compile(dedent("\n".join(source.splitlines()[439:444])), "mask", "exec")

    def capture(x, mask):
        stub = SimpleNamespace(zero_features_on=True, zero_features=mask, features2card=lambda v: v)
        env = dict(torch=torch, self=stub, batch_start=x)
        exec(code, env)
        return env["x"]

    def verify(got, expected):
        assert got.shape == expected.shape and got.shape[-1] == 98
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got[..., :30], expected[..., :30], rtol=0, atol=1e-6)
        assert torch.equal(got[..., 30:], expected[..., 30:])

    high = 9007199254740993
    meta = [(high, high-1, 30), (100, high-1, 10), (200, high, 20), (300, 999, 40)]
    decks = [(20, 22), (30, 11), (10, 11)]
    order = [100, 150, 151, 200, 150, high, 300, 151, 100, 300, 150, 200]
    probes = [100, 150, high, 200, 300, 151]
    checked = rejected = batches = 0
    for user, seed, ids in ((7, 29, order), (8, 103, order[::-1])):
        known, actual, literal, prefix = {}, [], [], []
        for i, (entity, missing) in enumerate(mapped(ids, meta, decks)):
            card = ids[i]
            assert missing == TRUTH[card][3:]
            e = replace(entity, user=user)
            assert known.setdefault(card, e) == e
            actual.append((e.card, e.note, e.deck, e.preset, 7))
            literal.append((card, *TRUTH[card][:3], 7))
            prefix.append((card, 100000+i*3000, 1000, 7, 1+i%4))
        assert actual == literal
        state, oracle = prefix_type(seed, actual), prefix_type(seed, literal)
        before = state.snapshot()
        end = prefix[-1][1] + prefix[-1][2]
        sentinels = torch.arange(1, 1+30*len(ids), dtype=torch.float32).reshape(-1, 30)
        sentinels[:, 23] = 0
        updates = torch.cat([sentinels, gather(state, known, [(known[c], 7) for c in ids], periods)], 1)
        original = updates.clone()
        assert torch.equal(updates[:, 30:], torch.stack([oracle.vector(row) for row in literal]))
        for gap, day in ((0, 7), (5000, 7), (1800000, 8)):
            expected = torch.stack([torch.stack([
                torch.cat([features(clock, prefix, c, moment, when),
                           oracle.vector((c, *TRUTH[c][:3], when))])
                for c in probes]) for moment, when in ((end, 7), (end+gap, day))])
            first = None
            for reverse in (False, True):
                cards = probes[::-1] if reverse else probes
                for width in (1, 4, 6):
                    for suffix in (0, 1):
                        blocks = [build(clock, prefix, state, known, periods,
                                        cards[j:j+width], gap, day, suffix)
                                  for j in range(0, len(cards), width)]
                        inputs = torch.cat(blocks, dim=1)
                        if reverse:
                            inputs = inputs.flip(1)
                        verify(inputs, expected)
                        if first is None:
                            first = inputs.clone()
                        assert torch.equal(first, inputs)
                        batches += 1
                        for mask in masks.values():
                            packed = torch.cat([updates, inputs.flatten(0, 1)])
                            observed = capture(packed, mask)
                            reference = torch.cat([original, expected.flatten(0, 1)])
                            reference[:, mask] = 0
                            verify(observed, reference)
                            assert torch.equal(observed[:len(ids)], reference[:len(ids)])
                            checked += len(probes)*2
            assert state.snapshot() == before == oracle.snapshot()
            assert torch.equal(original, updates)
            if gap == 5000:
                baseline = capture(first, masks["SM238-BOTH"])
                faults = [baseline.flip(0), baseline.clone(), baseline.clone(),
                          capture(first, masks["SM238-NONE"])]
                faults[1][..., [2, 23]] = baseline[..., [23, 2]]
                faults[2][..., 30:70] = baseline.flip(1)[..., 30:70]
                for bad in faults:
                    assert not torch.equal(bad, baseline)
                    try:
                        verify(bad, baseline)
                    except AssertionError:
                        rejected += 1
                    else:
                        raise AssertionError("Undetected input substitution")
    return dict(histories=2, batches=batches, masked_queries=checked, columns=98, rejected=rejected)

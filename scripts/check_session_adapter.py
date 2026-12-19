"""Exercise endpoint identity and mask propagation with invented prefix rows only."""
import ast
from dataclasses import replace
from types import SimpleNamespace
import textwrap

from session_adapter import Entity, pair


def check(clock, tree, masks):
    import torch
    import numpy as np
    from rwkv import config, extra_inputs

    def source(name):
        return (tree/name).read_text(encoding="utf-8")

    # Extract the real historical encoding and mask expressions. Stop at encoder entry.
    node, = [f for f in ast.walk(ast.parse(source("rwkv/prepare_batch.py")))
             if isinstance(f, ast.FunctionDef) and f.name == "add_encodings"]
    env = dict(vars(config), torch=torch, np=np)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<encode>", "exec"), env)
    mask_source = source("expertium/model/variant_model.py").splitlines()[439:444]
    mask_code = compile(textwrap.dedent("\n".join(mask_source)), "<mask>", "exec")
    assert config.RWKV_SUBMODULES == ["card_id", "note_id", "deck_id", "preset_id", "user_id"]
    assert sum(config.ID_ENCODE_DIMS.values()) == 40
    expected_masks = {"NONE": [22,24,25,26,27,28,29], "HISTORY": [22,24,25,26,27],
                      "GAP": [22,25,26,27,28,29], "BOTH": [22,25,26,27]}
    assert masks == {f"{study}-{arm}": mask for study in ("SM238", "SM239")
                     for arm, mask in expected_masks.items() if study == "SM238" or arm in ("HISTORY", "NONE")}

    def session_reference(ms):
        reset = ms >= 1800000
        raw = [ms/1000, 0 if reset else 6, 6, 0 if reset else (16000+ms)/60000,
               0 if reset else 6, 0 if reset else 2/6]
        scaled = []
        for i, name in enumerate(extra_inputs.SESSION):
            mean, scale = extra_inputs.SCALE[name]
            value = np.log1p(raw[i]) if i < 5 else raw[i]
            scaled.append((value-mean)/scale)
        return np.asarray(scaled, dtype=np.float32)
    entities = [Entity(10, 100, 8, 41, 5), Entity(11, 100, 8, 41, 5),
                Entity(12, 103, 9, 42, 5, True), Entity(13, 104, 8, 41, 5)]
    prefix = [*entities, entities[0], entities[2]]
    rows = [(e.card, 100000+i*3000, 1000, 7, 1+i%4) for i, e in enumerate(prefix)]
    answer = rows[-1][1]+1000
    k = np.array([len(rows)-1])
    records, faults = [], 0
    for card in (entities[0], entities[2]):
        prior = np.array([max(i for i, e in enumerate(prefix) if e == card)])
        clock.context(rows)
        boundary = clock.prospective(k, prior)[0, :30].clone()
        for gap, day in ((0, 7), (5000, 7), (1800000, 8)):
            full = [*rows, (card.card, answer+gap, 2000, day, 2)]
            context = clock.context(full)
            session = extra_inputs.session_values(clock.show, clock.ans-clock.show,
                                                   np.array([r[4] for r in full]))
            for name in extra_inputs.SESSION:
                mean, scale = extra_inputs.SCALE[name]
                context["f"][name] = (session[name]-mean)/scale
            live = clock.show_features(context, k+1, prior)[0, :30]
            assert torch.equal(boundary, clock.prospective(k, prior)[0, :30])
            np.testing.assert_allclose(live[24:], session_reference(gap), rtol=0, atol=1e-6)
            np.testing.assert_allclose(boundary[24:], session_reference(0), rtol=0, atol=1e-6)
            for features, moment, offset in ((live, answer+gap, day), (boundary, answer, 7)):
                np.testing.assert_allclose(features[:24], clock.reference(rows, card.card, moment, offset),
                                           rtol=0, atol=1e-7)
            if not gap:
                torch.testing.assert_close(live, boundary, rtol=0, atol=1e-6)
            clocks = dict(live=(card, day, live), boundary=(card, 7, boundary))
            # The known prefix supplies all IDs. Its answer inputs are fixed sentinels.
            base = torch.arange(1, 1+30*len(prefix), dtype=torch.float32).reshape(-1, 30)
            base[:, 23] = 0

            def encoded(items, days, features):
                ids = {key: torch.tensor([getattr(e, key[:-3]) for e in items], dtype=torch.int32)
                       for key in config.RWKV_SUBMODULES}
                torch.manual_seed(29)
                return env["add_encodings"](features, torch.tensor(days), torch.full((len(items),), 7), ids)

            updates = encoded(prefix, [7]*len(prefix), base)
            # Different cards on one note share only their note, deck and preset codes.
            assert torch.equal(updates[0, 42:70], updates[1, 42:70])
            assert not torch.equal(updates[0, 30:42], updates[1, 30:42])

            def encode(items, candidate, when, raw):
                values = encoded([*items, candidate], [7]*len(items)+[when], torch.cat([base, raw[None]]))
                assert torch.equal(values[:-1], updates)
                assert torch.equal(values[-1, 30:70], updates[prior.item(), 30:70])
                return values[-1]

            for arm, mask in masks.items():
                def capture(x):
                    expected = x.clone()
                    expected[:, mask] = 0
                    stub = SimpleNamespace(zero_features_on=True, zero_features=mask, features2card=lambda v: v)
                    state = dict(torch=torch, self=stub, batch_start=x)
                    exec(mask_code, state)
                    assert torch.equal(state["x"], expected)
                    return state["x"]

                out = pair(prefix, card, updates, clocks, encode, capture)
                changed = (out["live"][-1] != out["boundary"][-1]).nonzero().flatten().tolist()
                assert not set(changed).intersection(mask)
                days = [out[name][-1, 70:].view(7, 4) for name in ("live", "boundary")]
                assert torch.equal(days[0][:, 2:], days[1][:, 2:])
                assert ((days[0][:, :2] != days[1][:, :2]).any(dim=1) == (day != 7)).all()
                if gap == 5000:
                    assert (24 in changed) == ("GAP" in arm or "BOTH" in arm)
                if day == 8:
                    assert any(j >= 70 for j in changed)
                records.append([arm, card.card, gap, changed])
            for field in ("card", "note", "deck", "preset", "user", "substituted"):
                bad = replace(card, **{field: not card.substituted if field == "substituted" else 999})
                try:
                    pair(prefix, card, updates, dict(clocks, live=(bad, day, live)), encode, capture)
                except ValueError:
                    faults += 1
                else:
                    raise AssertionError("metadata drift accepted")
    return dict(records=records, faults=faults)

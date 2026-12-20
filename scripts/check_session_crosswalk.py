"""Join synthetic review identities through historical membership and query clocks."""
from types import SimpleNamespace

import check_session_equalize as benchmark
from check_session_encoder import features


# Independent authority. Each row gives source key, original card, answer
# offset in ms, grade and the previous event of that card. Two answers tie.
EVENTS = (
    (71, 901, 0, 3, None), (43, 606, 0, 2, None),
    (55, 901, 300000, 4, 71), (92, 606, 600000, 3, 43),
    (16, 606, 600500, 2, 92), (61, 901, 900000, 2, 55),
    (34, 606, 1200000, 3, 16), (87, 901, 1500000, 4, 61),
    (14, 606, 1800000, 2, 34), (82, 901, 2100000, 3, 87),
    (31, 606, 2400000, 4, 14), (26, 901, 2700000, 2, 82),
    (96, 606, 3000000, 3, 31), (42, 901, 3300000, 4, 26),
    (67, 606, 3600000, 2, 96),
)
# Original export with remapped cards, in two physical segments.
SEGMENTS = (
    (0, ((71, 2, 3, 0), (43, 9, 2, 0), (55, 2, 4, 300), (92, 9, 3, 600),
         (16, 9, 2, 0), (61, 2, 2, 600), (34, 9, 3, 599))),
    (7, ((87, 2, 4, 600), (14, 9, 2, 600), (82, 2, 3, 600), (31, 9, 4, 600),
         (26, 2, 2, 600), (96, 9, 3, 600), (42, 2, 4, 600), (67, 9, 2, 600))),
)
# Timestamped export in a different storage order. Only the explicit
# crosswalk supplies the original sequence. All durations are 100 ms.
TIMED = (
    (43, 606, -100, 2), (92, 606, 599900, 3), (16, 606, 600400, 2),
    (34, 606, 1199900, 3), (14, 606, 1799900, 2), (31, 606, 2399900, 4),
    (96, 606, 2999900, 3), (67, 606, 3599900, 2), (71, 901, -100, 3),
    (55, 901, 299900, 4), (61, 901, 899900, 2), (87, 901, 1499900, 4),
    (82, 901, 2099900, 3), (26, 901, 2699900, 2), (42, 901, 3299900, 4),
)
EPOCH = 1700000000000
SELECTED = (61, 34, 87, 14, 82, 31, 26, 96, 42, 67)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def align(segments, timed):
    index = {x[0]: x[1:] for x in timed}
    require(len(index) == len(timed), "ambiguous key")
    require(set(index) == {e[0] for e in EVENTS}, "missing source")
    rows, raw, previous = [], [], {}
    for offset, segment in segments:
        require(offset == len(rows), "segment offset")
        for key, mapped, grade, seconds in segment:
            expected, card, answer, rating, prior = EVENTS[len(rows)]
            require(key == expected, "source order")
            origin, show, actual = index[key]
            require({2: 901, 9: 606}[mapped] == origin == card, "card identity")
            require(actual == grade == rating, "grade")
            require(show + 100 == answer, "answer clock")
            last, end = previous.get(card, (None, answer))
            require(last == prior and (answer-end)//1000 == seconds, "predecessor")
            previous[card] = key, answer
            rows.append((card, EPOCH+show, 100, 0, grade))
            raw.append(dict(card_id=mapped, rating=grade, elapsed_days=0,
                            elapsed_seconds=seconds, day_offset=0, source_id=key))
    require(len(rows) == len(EVENTS), "coverage")
    return rows, raw


def verify_keys(keys, ids):
    require(tuple(keys) == tuple(range(6, 16)), "original ordinal")
    require(tuple(ids) == SELECTED, "filtered order")


def check(clock):
    from sklearn.model_selection import TimeSeriesSplit

    if not __debug__:
        raise RuntimeError("Assertions required")
    np, torch = clock.np, clock.torch
    rows, raw = align(SEGMENTS, TIMED)
    code, membership = benchmark.compile_sources()
    scope = dict(vars(benchmark), pd=clock.pd, np=np, torch=torch, Config=SimpleNamespace)
    for definition in code:
        exec(definition, scope)
    args = scope["create_parser"]().parse_args([])
    assert (args.max_seq_len, args.two_buttons, args.equalize_test_with_non_secs) == (64, False, False)
    config = SimpleNamespace(model_name="FSRS-6", include_short_term=True, use_secs_intervals=True,
                             max_seq_len=64, two_buttons=False, equalize_test_with_non_secs=False)
    df = scope["create_features"](clock.pd.DataFrame(raw), config)
    assert df.review_th.tolist() == [3, 4, *range(6, 16)]
    env = dict(scope, df=df, TimeSeriesSplit=TimeSeriesSplit)
    exec(membership, env)
    keys = env["review_ths_tensor"].tolist()
    selected = df.iloc[2:]
    verify_keys(keys, selected.source_id.tolist())
    # No lapses or elapsed days. The 300-second warmup supplies a distinct
    # zero bin. Compare semantic bin tuples, since integer codes are local.
    bins = {value: key for key, value in env["bins_ind"].items()}
    assert set(bins.values()) == {(0, 0., 2.), (0, .01, 2.)}
    assert [bins[k] for k in env["rmse_bins_tensor"].tolist()] == [(0, .01, 2.)]*10
    by_id = {event[0]: i for i, event in enumerate(EVENTS)}
    positions = np.array(keys)-1
    prior = np.array([by_id[EVENTS[i][4]] for i in positions])
    assert prior[1] == 4 and 5 not in keys  # excluded from scoring, retained as an update
    context = clock.context(rows)
    session = clock.extra.session_values(clock.show, clock.ans-clock.show,
                                         np.array([row[4] for row in rows]))
    for name in clock.extra.SESSION:
        mean, scale = clock.extra.SCALE[name]
        context["f"][name] = (session[name]-mean)/scale
    boundary = clock.prospective(positions-1, prior)
    live = clock.show_features(context, positions, prior)
    oracle = [(c, EPOCH+t-100, 100, 0, grade) for _, c, t, grade, _ in EVENTS]
    for j, i in enumerate(positions):
        key, card, end, grade, _ = EVENTS[i]
        assert selected.iloc[j]["rating"] == grade and key == SELECTED[j]
        for encoded, moment in ((boundary, EVENTS[i-1][2]), (live, end-100)):
            expected = features(clock, oracle[:i], card, EPOCH+moment, 0)
            torch.testing.assert_close(encoded[j, :30], expected, rtol=0, atol=1e-6)

    def reject(reason, fn, *values):
        try:
            fn(*values)
        except ValueError as exc:
            assert str(exc) == reason
        else:
            raise AssertionError(reason)

    first, second = SEGMENTS
    head = first[1]
    reject("segment offset", align, (first, (6, second[1])), TIMED)
    reject("source order", align, ((0, (head[1], head[0], *head[2:])), second), TIMED)
    reject("ambiguous key", align, SEGMENTS, (TIMED[1], *TIMED[1:]))
    reject("missing source", align, SEGMENTS, tuple(t for t in TIMED if t[0] != 16))
    reject("grade", align, SEGMENTS, ((43, 606, -100, 4), *TIMED[1:]))
    reject("card identity", align, SEGMENTS, ((43, 901, -100, 2), *TIMED[1:]))
    reject("answer clock", align, SEGMENTS, ((43, 606, -99, 2), *TIMED[1:]))
    reject("predecessor", align, ((0, (*head[:6], (34, 9, 3, 600))), second), TIMED)
    reject("original ordinal", verify_keys, range(3, 13), SELECTED)
    reject("filtered order", verify_keys, keys, (34, 61, *SELECTED[2:]))
    return dict(raw=len(rows), folds=5, matched=len(keys), clocks=2*len(keys),
                bins=len(bins), rejected=10)

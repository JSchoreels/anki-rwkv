"""Session inputs (SM179): optional extra input columns, gated by the environment variable SM179_INPUTS.

Unset or empty (the default) = no extra column anywhere: CARD_FEATURE_COLUMNS, add_queries, the fast sample builder
and the model width (92) are exactly today's, bit for bit. Set it to one mode for the whole process tree (the training
workers and the scorer inherit it, and read it when they import this module):

  session : 6 session and fatigue columns, computed from the revlog's show time (review_time) and answer time
            (review_time + duration) of this user's reviews, all known when the card is shown:
            sm179_gap       ln(1 + seconds from the previous review's answer of ANY card to this show), 0 on the first
            sm179_n10       ln(1 + reviews answered in the 10 minutes before this show)
            sm179_n60       ln(1 + reviews answered in the 60 minutes before this show)
            sm179_sess_min  ln(1 + minutes since the session's first show); a session starts at the user's first
                            review and at every review whose gap (above) is >= 30 minutes
            sm179_sess_pos  ln(1 + earlier reviews in this session)
            sm179_sess_again Again share of the last <= 10 earlier reviews of this session (0 when there is none)
            each z-scored with the constants below (the 944 training users of the screen, update rows).
  state   : 4 card-state columns (the information of input 22, which the model zeroes): one-hot of the revlog review
            kind of THIS review, known before the answer: learning (state 1), review (2), relearning (3), filtered or
            other (>= 4); all 0 on a card's first review (state 0, already flagged by elapsed = -1).

The columns are inserted after the 24 deterministic features (input indices 24 .. 24 + n - 1), so the card / note /
deck / preset codes and the calendar move to 24 + n .. 91 + n; the model's first Linear gets n more input columns
(sm179_prepare.py inserts zero columns there, so step 0 equals the release model). Every column has the same value on
the query row and the update row of a review (add_queries keeps it): it describes the moment the card is shown.

review_time is not in the training dataset (anki-revlogs-10k-original-20261011, answer-time layout); it is read from
the show-time export of the same revlogs (SM179_TIME_DATA, default <data_path>/../anki-revlogs-10k), aligned by the
parquet row index (shared by both exports), and checked against rating and duration of every row.
"""
import os
from pathlib import Path

import numpy as np

ENV = "SM179_INPUTS"
TIME_ENV = "SM179_TIME_DATA"
SESSION_GAP_SECONDS = 1800
AGAIN_WINDOW = 10

SESSION = ["sm179_gap", "sm179_n10", "sm179_n60", "sm179_sess_min", "sm179_sess_pos", "sm179_sess_again"]
STATE = ["sm179_st_learn", "sm179_st_review", "sm179_st_relearn", "sm179_st_other"]
MODES = {"session": SESSION, "state": STATE}

# (mean, std) of the raw transformed value over the update rows of the 944 training users of the screen
# (sm179_prepare.py stats; design.md "Inputs"). The state columns are plain 0/1.
SCALE = {
    "sm179_gap": (0.5174, 1.6065),
    "sm179_n10": (3.3827, 1.2234),
    "sm179_n60": (4.1561, 1.3916),
    "sm179_sess_min": (2.9301, 1.3054),
    "sm179_sess_pos": (4.2047, 1.5089),
    "sm179_sess_again": (0.1575, 0.2165),
}


def mode():
    value = os.environ.get(ENV, "") or ""
    if value and value not in MODES:
        raise ValueError(f"{ENV}={value!r}: expected one of {sorted(MODES)} or unset")
    return value


MODE = mode()
COLUMNS = list(MODES.get(MODE, []))

# ---------------------------------------------------------------------------------------------------------------- SM193
# obezag's free inputs (SM193), gated by SM193_INPUTS (unset or empty = nothing changes, bit for bit). Needs
# SM179_INPUTS=session (the show times come from the same export). The columns go after the session columns (input
# indices 30 .. 30 + n - 1); the codes and the calendar move by n. Every value describes the moment review k is shown
# and only reads the reviews j < k of the user (revlog = answer order): show(j) = review_time, answer(j) = show(j) +
# duration(j) (end-to-start). Query row and update row of a review get the same values.
#   clock : the wider clock (obezag's v2-xa extension): time since the last answer of the same NOTE, DECK and PRESET
#           (the user-level clock is sm179_gap already; the card-level one is the interval input):
#             sm193_{note,deck,preset}_gap  ln(1 + max(s, 300)), s = max(0, show(k) - answer(last j < k of the entity))
#                                           / 1000; gaps under 5 minutes are clamped to 5 minutes (hidden), z-scored;
#                                           0 when the entity has no earlier review
#             sm193_{note,deck,preset}_new  1 when the entity has no earlier review, else 0
#           note / deck / preset are the ids the model uses (after the deleted-card transform, so this is computed in
#           finish_frame, which scripts/sm31_inputs.apply_frame calls after the deleted-card transform).
#   hist  : card history summaries (obezag's v2-xabdfhijklmn), from the card's earlier reviews j < k; the interval of
#           review j is end-to-start, show(j) - answer(card's review before j), so the card's first review has none:
#             sm193_last_ok   ln(1 + seconds) of the interval of the card's most recent successful (rating > 1)
#                             review, z-scored; 0 when there is none
#             sm193_max_ok    the same for the longest interval of any successful review
#             sm193_days      ln(1 + distinct day_offset values of the card's earlier reviews), z-scored
#             sm193_ok_none   1 when the card has no successful review with an interval yet, else 0
SM193_ENV = "SM193_INPUTS"
SM193_HIDE_SECONDS = 300
SM193_CLOCK = ["sm193_note_gap", "sm193_deck_gap", "sm193_preset_gap", "sm193_note_new", "sm193_deck_new",
               "sm193_preset_new"]
SM193_HIST = ["sm193_last_ok", "sm193_max_ok", "sm193_days", "sm193_ok_none"]
SM193_MODES = {"clock": SM193_CLOCK, "hist": SM193_HIST}
SM193_ENTITIES = (("note", "note_id"), ("deck", "deck_id"), ("preset", "preset_id"))
# (mean, std) of the transformed value over the rows where it exists, 200 gate training users (sm193_check.py stats);
# the 0/1 flags are not scaled.
SM193_SCALE = {
    "sm193_note_gap": (9.5544, 3.7196),
    "sm193_deck_gap": (5.9906, 1.2265),
    "sm193_preset_gap": (5.8, 0.6686),
    "sm193_last_ok": (10.6525, 3.6274),
    "sm193_max_ok": (11.4931, 3.4624),
    "sm193_days": (1.1859, 0.8771),
}
SM193_SHOW = "_sm193_show_ms"   # show times carried from add_columns to finish_frame (dropped there)


def sm193_mode():
    value = os.environ.get(SM193_ENV, "") or ""
    if value and value not in SM193_MODES:
        raise ValueError(f"{SM193_ENV}={value!r}: expected one of {sorted(SM193_MODES)} or unset")
    if value and MODE != "session":
        raise ValueError(f"{SM193_ENV}={value!r} needs SM179_INPUTS=session")
    return value


SM193_MODE = sm193_mode()
SM193_COLUMNS = list(SM193_MODES.get(SM193_MODE, []))
COLUMNS = COLUMNS + SM193_COLUMNS

# ---------------------------------------------------------------------------------------------------------------- SM194
# obezag's creation-time inputs (SM194), gated by SM194_INPUTS (unset or empty = nothing changes, bit for bit). Needs
# SM179_INPUTS=session (show times) and excludes SM193_INPUTS. Columns after the session columns (input indices
# 30 .. 30 + n - 1). Creation times come from the "-id" export of the same dataset (SM179_TIME_DATA, default
# <data_path>/../anki-revlogs-10k): Anki ids are creation times in epoch ms. The -id revlog rows are aligned with the
# training export by the shared parquet row index (as the show times), the -id cards and decks tables row by row with
# the training export's tables (sm194_join.py: exact for all 10,000 users). For review k (show time show(k)) only
# show(k), the card's first show (<= show(k)) and creation times <= show(k) are used:
#   create (obezag's v2-xab + the batch part of v2-xabdf), 4 columns:
#     sm194_first_delay  ln(1 + max(0, first show of the card - card creation) / 1 s), z-scored; 0 when the card id is
#                        not a creation time at show(k) (before 2006, or after show(k))
#     sm194_card_bad     1 when the card id is not such a creation time
#     sm194_batch_gap    ln(1 + ms between the card's note and the nearest other note created <= show(k)), z-scored;
#                        0 when there is none
#     sm194_batch        1 when that gap is <= 10 ms (notes created in one batch: an import or a generator)
#   (no deck input: the dataset's deck is the final one, created after show(k) for 16% of existing-card reviews and 86%
#    of deleted-card reviews; its creation time would carry later moves and deletions into the inputs.)
#   sib (obezag's v2-xabd), 3 columns:
#     sm194_sib_n        ln(number of the note's cards created <= show(k), the card itself included), z-scored
#     sm194_sib_rank     ln(1 + number of the note's cards created before this card (and <= show(k))), z-scored
#     sm194_sib_trust    1 when all of those cards were created within 1 s of each other (one creation event, so the
#                        rank is the template order); 1 for a one-card note
# Deleted cards (not in the cards table) have no note: their note is the card itself (created at the card id), as the
# loader's placeholder already gives each one its own note; the deck is the one the deleted-card transform assigns.
SM194_ENV = "SM194_INPUTS"
SM194_CREATE = ["sm194_first_delay", "sm194_card_bad", "sm194_batch_gap", "sm194_batch"]
SM194_SIB = ["sm194_sib_n", "sm194_sib_rank", "sm194_sib_trust"]
SM194_MODES = {"create": SM194_CREATE, "sib": SM194_SIB}
SM194_LO_MS = 1136073600000          # 2006-01-01 UTC: ids before this are not creation times
SM194_BATCH_MS = 10
SM194_TRUST_MS = 1000
SM194_CARD = "_sm194_card_ms"        # per row: the -id card id (creation time); dropped in finish_frame
SM194_NOTE = "_sm194_note_ms"        # per row: the -id note id (NaN for a deleted card); dropped in finish_frame
# (mean, std) of the transformed value over the rows where it exists, 200 gate training users (sm194_stats.py);
# the 0/1 flags are not scaled.
SM194_SCALE = {
    "sm194_first_delay": (14.5585, 3.7669),
    "sm194_batch_gap": (7.8323, 4.7854),
    "sm194_sib_n": (0.1985, 0.5239),
    "sm194_sib_rank": (0.1105, 0.4028),
}
_SM194_META = {}                      # user -> metadata (add_columns -> finish_frame, same process; last 4 users)


def sm194_mode():
    value = os.environ.get(SM194_ENV, "") or ""
    if value and value not in SM194_MODES:
        raise ValueError(f"{SM194_ENV}={value!r}: expected one of {sorted(SM194_MODES)} or unset")
    if value and MODE != "session":
        raise ValueError(f"{SM194_ENV}={value!r} needs SM179_INPUTS=session")
    if value and SM193_MODE:
        raise ValueError(f"{SM194_ENV} and {SM193_ENV} cannot be combined")
    return value


SM194_MODE = sm194_mode()
SM194_COLUMNS = list(SM194_MODES.get(SM194_MODE, []))
COLUMNS = COLUMNS + SM194_COLUMNS
DIMS = len(COLUMNS)


def _time_frame(data_path, user_id):
    import pandas as pd
    root = Path(os.environ.get(TIME_ENV) or (Path(data_path).parent / "anki-revlogs-10k"))
    a = pd.read_parquet(Path(data_path) / "revlogs" / f"user_id={user_id}", columns=["rating", "duration"])
    b = pd.read_parquet(root / "revlogs" / f"user_id={user_id}", columns=["rating", "duration", "review_time"])
    if not (a.index.is_unique and b.index.is_unique and len(a) == len(b)):
        raise ValueError(f"SM179: user {user_id}: the two exports do not share a unique row index")
    b = b.reindex(a.index)
    if b["review_time"].isna().any() or not ((a["rating"].to_numpy() == b["rating"].to_numpy()).all()
                                             and (a["duration"].to_numpy() == b["duration"].to_numpy()).all()):
        raise ValueError(f"SM179: user {user_id}: rows of the two exports differ (rating / duration)")
    return b["review_time"].to_numpy().astype(np.int64), a["duration"].to_numpy().astype(np.int64)


def session_raw(show_ms, duration_ms):
    """Raw (untransformed) session values per review, in revlog order: gap s, n10, n60, minutes, position, again share
    needs ratings -> see session_values. Pure numpy; review k only reads reviews j < k."""
    show = np.asarray(show_ms, dtype=np.int64)
    answer = show + np.asarray(duration_ms, dtype=np.int64)
    n = len(show)
    k = np.arange(n)
    gap = np.zeros(n, dtype=np.float64)
    if n > 1:
        gap[1:] = np.maximum(show[1:] - answer[:-1], 0) / 1000.0
    start = np.ones(n, dtype=bool)
    start[1:] = gap[1:] >= SESSION_GAP_SECONDS
    first = np.maximum.accumulate(np.where(start, k, 0))        # index of the session's first review
    # earlier answers in the window [show - W, show]: answers are in revlog (answer) order; a running maximum keeps the
    # search exact if two answers are out of order (count of j < k with max(answer[0..j]) >= show - W).
    run = np.maximum.accumulate(answer)

    def within(window_ms):
        lo = np.searchsorted(run, show - window_ms, side="left")
        return np.maximum(k - lo, 0).astype(np.float64)

    minutes = np.maximum(show - show[first], 0) / 60000.0
    position = (k - first).astype(np.float64)
    return gap, within(600_000), within(3_600_000), minutes, position, first


def session_values(show_ms, duration_ms, rating):
    gap, n10, n60, minutes, position, first = session_raw(show_ms, duration_ms)
    again = (np.asarray(rating) == 1).astype(np.int64)
    c = np.concatenate([[0], np.cumsum(again)])
    k = np.arange(len(gap))
    m = np.minimum(k - first, AGAIN_WINDOW)
    share = np.where(m > 0, (c[k] - c[k - m]) / np.maximum(m, 1), 0.0)
    return {"sm179_gap": np.log1p(gap), "sm179_n10": np.log1p(n10), "sm179_n60": np.log1p(n60),
            "sm179_sess_min": np.log1p(minutes), "sm179_sess_pos": np.log1p(position), "sm179_sess_again": share}


def state_values(state):
    s = np.asarray(state)
    return {"sm179_st_learn": (s == 1).astype(np.int64), "sm179_st_review": (s == 2).astype(np.int64),
            "sm179_st_relearn": (s == 3).astype(np.int64), "sm179_st_other": (s >= 4).astype(np.int64)}


def add_columns(df, data_path, user_id):
    """The mode's columns on get_rwkv_data's frame (one row per revlog row, review_th = row + 1)."""
    if not COLUMNS:
        return df
    th = df["review_th"].to_numpy()
    if not (th == np.arange(1, len(df) + 1)).all():
        raise ValueError("SM179: frame rows are not in revlog order")
    if MODE == "session":
        show, duration = _time_frame(data_path, user_id)
        if len(show) != len(df) or not (duration == df["duration"].to_numpy()).all():
            raise ValueError(f"SM179: user {user_id}: frame and time export differ")
        values = session_values(show, duration, df["rating"].to_numpy())
        for name in SESSION:
            mean, std = SCALE[name]
            if mean is None:
                raise RuntimeError("SM179: session scale constants are not set")
            df[name] = (values[name] - mean) / std
        if SM193_COLUMNS or SM194_COLUMNS:   # SM193 / SM194: the show times travel to finish_frame
            df[SM193_SHOW] = show
        if SM194_COLUMNS:
            df = sm194_attach(df, data_path, user_id)
    else:
        for name, value in state_values(df["state"].to_numpy()).items():
            df[name] = value
    return df


# ---------------------------------------------------------------------------------------------------------------- SM193
def _previous_in_group(values, keys):
    """values[j] of the latest earlier row j < k with keys[j] == keys[k] (NaN when none), revlog order."""
    import pandas as pd
    return pd.Series(np.asarray(values, dtype=np.float64)).groupby(np.asarray(keys)).shift(1).to_numpy()


def clock_raw(show_ms, duration_ms, ids):
    """Seconds from the last answer of the same entity (ids) to this show, before hiding; NaN when there is none."""
    show = np.asarray(show_ms, dtype=np.int64)
    answer = show + np.asarray(duration_ms, dtype=np.int64)
    prev = _previous_in_group(answer, ids)
    return np.maximum(show - prev, 0.0) / 1000.0


def clock_values(show_ms, duration_ms, entity_ids):
    """entity_ids: {"note": ids, "deck": ids, "preset": ids} -> the six clock columns, untransformed flags / log gaps."""
    out = {}
    for name, _ in SM193_ENTITIES:
        gap = clock_raw(show_ms, duration_ms, entity_ids[name])
        none = np.isnan(gap)
        out[f"sm193_{name}_gap"] = np.where(none, np.nan, np.log1p(np.maximum(np.nan_to_num(gap), SM193_HIDE_SECONDS)))
        out[f"sm193_{name}_new"] = none.astype(np.int64)
    return out


def hist_values(show_ms, duration_ms, card_ids, rating, day_offset):
    """The card history summaries of review k from the card's reviews j < k (untransformed: log values, NaN = none)."""
    import pandas as pd
    card = np.asarray(card_ids)
    interval = clock_raw(show_ms, duration_ms, card)          # interval of review j (NaN on the card's first review)
    ok = (np.asarray(rating) > 1) & ~np.isnan(interval)
    ok_interval = pd.Series(np.where(ok, interval, np.nan))
    last = ok_interval.groupby(card).shift(1).groupby(card).ffill().to_numpy()
    running_max = pd.Series(np.where(ok, interval, -np.inf)).groupby(card).cummax()
    mx = running_max.groupby(card).shift(1).to_numpy()
    mx = np.where(np.isfinite(mx), mx, np.nan)
    day = pd.Series(np.asarray(day_offset, dtype=np.int64))
    new_day = (day != day.groupby(card).shift(1)).astype(np.int64)   # first review of a card counts its day
    days = new_day.groupby(card).cumsum().groupby(card).shift(1).fillna(0).to_numpy()
    return {"sm193_last_ok": np.log1p(last), "sm193_max_ok": np.log1p(mx), "sm193_days": np.log1p(days),
            "sm193_ok_none": np.isnan(last).astype(np.int64)}


def sm193_values(frame):
    """The mode's untransformed values on a frame that still carries SM193_SHOW."""
    show = frame[SM193_SHOW].to_numpy().astype(np.int64)
    duration = frame["duration"].to_numpy().astype(np.int64)
    if SM193_MODE == "clock":
        return clock_values(show, duration, {name: frame[col].to_numpy() for name, col in SM193_ENTITIES})
    return hist_values(show, duration, frame["card_id"].to_numpy(), frame["rating"].to_numpy(),
                       frame["day_offset"].to_numpy())


def finish_frame(frame):
    """SM193 columns on the finished frame (after the deleted-card transform); drops SM193_SHOW. No-op when unset."""
    if SM194_COLUMNS:
        return sm194_finish(frame)
    if not SM193_COLUMNS:
        return frame
    if SM193_SHOW not in frame.columns:
        raise RuntimeError("SM193: the frame has no show times (SM179_INPUTS=session add_columns did not run)")
    th = frame["review_th"].to_numpy()
    if not (th == np.arange(1, len(frame) + 1)).all():
        raise ValueError("SM193: frame rows are not in revlog order")
    frame = frame.copy()
    values = sm193_values(frame)
    for name in SM193_COLUMNS:
        v = values[name]
        if name in SM193_SCALE:
            if SM193_SCALE[name] is None:
                raise RuntimeError("SM193: scale constants are not set")
            mean, std = SM193_SCALE[name]
            v = np.where(np.isnan(v), 0.0, (v - mean) / std)
        frame[name] = v.astype(np.float64)
    return frame.drop(columns=[SM193_SHOW])


# ---------------------------------------------------------------------------------------------------------------- SM194
def _id_root(data_path):
    return Path(os.environ.get(TIME_ENV) or (Path(data_path).parent / "anki-revlogs-10k"))


def _table(root, table, user_id, columns):
    import pandas as pd
    part = Path(root) / table / f"user_id={user_id}"
    if not part.is_dir():
        return pd.DataFrame({c: np.zeros(0, dtype=np.int64) for c in columns})
    return pd.read_parquet(part, columns=columns)


def sm194_meta(data_path, user_id, frame_card_ids):
    """Creation-time metadata of one user from the -id export, joined to the training export (checked here).

    Returns (card_ms per frame row, note_ms per frame row (NaN = deleted card), meta) with meta = {card_ms / note_ms:
    the -id cards table, notes: sorted known note creation times (the cards table's notes plus one per deleted card,
    at its card id)}."""
    import pandas as pd
    root = _id_root(data_path)
    a = pd.read_parquet(Path(data_path) / "revlogs" / f"user_id={user_id}", columns=["card_id", "rating"])
    b = pd.read_parquet(root / "revlogs" / f"user_id={user_id}", columns=["card_id", "rating"])
    if not (a.index.is_unique and b.index.is_unique and len(a) == len(b)):
        raise ValueError(f"SM194: user {user_id}: the two exports do not share a unique row index")
    b = b.reindex(a.index)
    if b["card_id"].isna().any() or not (a["rating"].to_numpy() == b["rating"].to_numpy()).all():
        raise ValueError(f"SM194: user {user_id}: revlog rows of the two exports differ")
    a_card, b_card = a["card_id"].to_numpy().astype(np.int64), b["card_id"].to_numpy().astype(np.int64)
    if len(frame_card_ids) != len(a_card) or not (np.asarray(frame_card_ids).astype(np.int64) == a_card).all():
        raise ValueError(f"SM194: user {user_id}: frame and revlog card ids differ")
    pairs = pd.DataFrame({"a": a_card, "b": b_card}).drop_duplicates()
    if not (pairs["a"].is_unique and pairs["b"].is_unique):
        raise ValueError(f"SM194: user {user_id}: card ids of the two exports are not one to one")
    ca = _table(data_path, "cards", user_id, ["card_id", "note_id", "deck_id"])
    cb = _table(root, "cards", user_id, ["card_id", "note_id", "deck_id"])
    if len(ca) != len(cb):
        raise ValueError(f"SM194: user {user_id}: cards tables of the two exports differ in length")
    cmap = dict(zip(pairs["a"].tolist(), pairs["b"].tolist()))
    ca_ids, cb_ids = ca["card_id"].to_numpy().astype(np.int64), cb["card_id"].to_numpy().astype(np.int64)
    if any(cmap.get(x, y) != y for x, y in zip(ca_ids.tolist(), cb_ids.tolist())):
        raise ValueError(f"SM194: user {user_id}: cards tables are not row-aligned")
    note_of_card = dict(zip(cb_ids.tolist(), cb["note_id"].to_numpy().astype(np.int64).tolist()))
    note_ms = np.array([note_of_card.get(c, np.nan) for c in b_card.tolist()], dtype=np.float64)
    deleted = np.unique(b_card[np.isnan(note_ms)])
    notes = np.unique(np.concatenate([cb["note_id"].to_numpy().astype(np.int64), deleted]))
    meta = {"card_ms": cb_ids, "note_ms": cb["note_id"].to_numpy().astype(np.int64), "notes": notes}
    return b_card, note_ms, meta


def sm194_attach(df, data_path, user_id):
    card_ms, note_ms, meta = sm194_meta(data_path, user_id, df["card_id"].to_numpy())
    df[SM194_CARD] = card_ms
    df[SM194_NOTE] = note_ms
    if len(_SM194_META) >= 4:
        _SM194_META.pop(next(iter(_SM194_META)))
    _SM194_META[int(user_id)] = meta
    return df


def _segment_counts(group, value, sorted_keys, shift=41):
    """Per query: number of keys (group, ms) with the same group and ms <= value (vectorised over a sorted key array)."""
    cap = (1 << shift) - 1
    g = np.asarray(group, dtype=np.int64) << shift
    lo = np.searchsorted(sorted_keys, g, side="left")
    hi = np.searchsorted(sorted_keys, g + np.clip(np.asarray(value, dtype=np.int64), -1, cap), side="right")
    return np.maximum(hi - lo, 0)


def sm194_values(show_ms, card_ms, note_ms, card_key, meta, mode=None):
    """Untransformed SM194 values (log values; NaN = none) of each row, revlog order. Pure numpy / pandas.

    show_ms: show time per row; card_ms / note_ms (NaN = deleted): -id ids per row; card_key: the training card id per
    row (groups a card's rows); meta: sm194_meta's (only creation times <= show(k) are used)."""
    import pandas as pd
    mode = mode or SM194_MODE
    show = np.asarray(show_ms, dtype=np.int64)
    card = np.asarray(card_ms, dtype=np.int64)
    note = np.asarray(note_ms, dtype=np.float64)
    first = pd.Series(show).groupby(np.asarray(card_key)).transform("first").to_numpy().astype(np.int64)
    card_ok = (card >= SM194_LO_MS) & (card <= show)
    out = {}
    if mode == "create":
        out["sm194_first_delay"] = np.where(card_ok, np.log1p(np.maximum(first - card, 0) / 1000.0), np.nan)
        out["sm194_card_bad"] = (~card_ok).astype(np.int64)
        # nearest other note created <= show(k); the note of a deleted card is the card itself
        n = np.where(np.isnan(note), card, np.nan_to_num(note).astype(np.int64))
        notes = np.asarray(meta["notes"], dtype=np.int64)
        left = np.searchsorted(notes, n, side="left")
        right = np.searchsorted(notes, n, side="right")
        gap_lo = np.where(left > 0, n - notes[np.maximum(left - 1, 0)], np.iinfo(np.int64).max)
        nxt = notes[np.minimum(right, len(notes) - 1)] if len(notes) else np.zeros_like(n)
        gap_hi = np.where((right < len(notes)) & (nxt <= show), nxt - n, np.iinfo(np.int64).max)
        gap = np.minimum(gap_lo, gap_hi)
        n_ok = (n >= SM194_LO_MS) & (n <= show) & (gap < np.iinfo(np.int64).max)
        out["sm194_batch_gap"] = np.where(n_ok, np.log1p(np.minimum(gap, 1 << 50).astype(np.float64)), np.nan)
        out["sm194_batch"] = (n_ok & (gap <= SM194_BATCH_MS)).astype(np.int64)
        return out
    # sib: the note's cards created <= show(k) (snapshot cards table); a deleted card is a one-card note
    cn, cm = np.asarray(meta["note_ms"], dtype=np.int64), np.asarray(meta["card_ms"], dtype=np.int64)
    uniq, inv = np.unique(cn, return_inverse=True)
    cap = (1 << 41) - 1
    keys = np.sort((inv.astype(np.int64) << 41) + np.clip(cm, 0, cap))
    live = ~np.isnan(note)
    nn = np.nan_to_num(note).astype(np.int64)
    gi = np.clip(np.searchsorted(uniq, nn), 0, max(len(uniq) - 1, 0))
    if live.any() and not (uniq[gi[live]] == nn[live]).all():
        raise ValueError("SM194: a card's note is not in the cards table")
    own_le = (card <= show)
    count = _segment_counts(gi, show, keys) - own_le.astype(np.int64) + 1          # the card itself always counts
    rank = _segment_counts(gi, np.minimum(card - 1, show), keys)                   # created before it, and <= show(k)
    # one creation event: the earliest and the latest of the note's cards created <= show(k) (and the card itself)
    # are at most 1 s apart
    g = gi.astype(np.int64) << 41
    lo = np.searchsorted(keys, g, side="left")
    hi = np.searchsorted(keys, g + np.clip(show, -1, cap), side="right")
    some = hi > lo
    own = np.clip(card, 0, cap)
    earliest = np.where(some, keys[np.clip(lo, 0, max(len(keys) - 1, 0))] - g, own) if len(keys) else own
    latest = np.where(some, keys[np.clip(hi - 1, 0, max(len(keys) - 1, 0))] - g, own) if len(keys) else own
    trust = np.maximum(latest, own) - np.minimum(earliest, own) <= SM194_TRUST_MS
    out["sm194_sib_n"] = np.where(live, np.log(np.maximum(count, 1)), 0.0)
    out["sm194_sib_rank"] = np.where(live, np.log1p(np.maximum(rank, 0)), 0.0)
    out["sm194_sib_trust"] = np.where(live, trust, True).astype(np.int64)
    return out


def sm194_frame_values(frame, meta=None):
    """sm194_values on a frame that still carries the helper columns (after the deleted-card transform)."""
    user = int(frame["user_id"].iloc[0])
    meta = meta if meta is not None else _SM194_META.get(user)
    if meta is None:
        raise RuntimeError(f"SM194: no metadata for user {user} (add_columns did not run in this process)")
    return sm194_values(frame[SM193_SHOW].to_numpy(), frame[SM194_CARD].to_numpy(), frame[SM194_NOTE].to_numpy(),
                        frame["card_id"].to_numpy(), meta)


def sm194_finish(frame):
    for col in (SM193_SHOW, SM194_CARD, SM194_NOTE):
        if col not in frame.columns:
            raise RuntimeError(f"SM194: the frame has no {col} (SM179_INPUTS=session add_columns did not run)")
    th = frame["review_th"].to_numpy()
    if not (th == np.arange(1, len(frame) + 1)).all():
        raise ValueError("SM194: frame rows are not in revlog order")
    frame = frame.copy()
    values = sm194_frame_values(frame)
    for name in SM194_COLUMNS:
        v = np.asarray(values[name], dtype=np.float64)
        if name in SM194_SCALE:
            if SM194_SCALE[name] is None:
                raise RuntimeError("SM194: scale constants are not set")
            mean, std = SM194_SCALE[name]
            v = np.where(np.isnan(v), 0.0, (v - mean) / std)
        frame[name] = v
    return frame.drop(columns=[SM193_SHOW, SM194_CARD, SM194_NOTE])

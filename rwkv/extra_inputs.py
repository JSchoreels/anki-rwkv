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
        if SM193_COLUMNS:   # SM193: the show times travel to finish_frame (after the deleted-card transform)
            df[SM193_SHOW] = show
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

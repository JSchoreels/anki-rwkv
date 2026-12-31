"""Review-level duplicate detection for the donated collections (DQ06 in docs/DATA_QUALITY.md); CPU only.

The donor grouping (scripts/donor_inventory.py) already counts each review id once per donor (the union of the
donor's files). Three kinds of duplicates survive that exact-id union:

  (b) near-duplicate rows inside one donor: the same card answered with the same rating twice within NEAR_MS
      (1 s); re-imports and double-logged answers. One row per cluster is kept (a millisecond id before a whole-second
      id, then the earliest).
  (c) millisecond vs whole-second copies of the same review inside one donor (one collection, or two of its
      files): one copy has the review id in ms, the other the same id truncated to whole seconds, with the same
      rating and the same answer duration (ms); the card id may differ (an import or an exporter remaps it). Two
      different reviews < 1 s apart with the same rating and duration are common when durations are rounded, and
      one id in 1,000 is a whole second by chance, so the rule applies only to a donor with a systematic copy:
      >= COPY_MIN matches and >= COPY_LIFT times the chance count. The whole-second copy is dropped.
  (a) inherited review history across donors (DQ05 on the 10k dataset): a shared deck exported with its history
      carries its author's reviews into other people's collections. Event identity = (answer second, rating,
      answer duration in ms), so ms and whole-second copies match; card ids are left out (an import can remap them)
      and so is the interval (it differs in about 20% of the exact-id copies between donors). Two donors share
      inherited history when they hold an uninterrupted common block of >= MIN_BLOCK such events: DQ02's strict
      block (consecutive in both histories, scripts/review_relations.py's compare_histories) or consecutive in one
      history and in the same order in the other (the author studied other decks in between). Every event the two
      donors share then counts once, and so does any event with the same ms id, rating and duration in two donors
      (the inventory's earlier cross_donor_copies rule: never chance). Matches without either (same second, rating
      and duration by chance, mostly rounded durations) stay separate reviews. A copy is kept by one holder: the
      donor with most of its own (not shared) reviews within OWNER_WINDOW_MS (30 days) of the event, i.e. the
      author who was studying then, not the recipient whose own history starts later; ties go to the bigger donor.

Used by scripts/donor_inventory.py (the published reviews_after_review_dedup figure) and
scripts/donations_to_dataset.py (each review once in the training data). Tests: scripts/check_review_dedup.py.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import review_relations as rr  # noqa: E402

NEAR_MS = 1_000              # (b): same card and rating within 1 s
SECOND_MS = 1_000            # (c), (a): a whole-second id is within 1 s of the ms id
MIN_BLOCK = 20               # (a): DQ02's default minimum uninterrupted block
CHANCE_WHOLE = 2 / 1000      # (c): one of two ms ids is a multiple of 1,000 by chance
COPY_MIN, COPY_LIFT = 50, 10  # (c): a whole-second copy = >= 50 matches and >= 10x the chance count
OWNER_WINDOW_MS = 30 * 86_400_000
EVENT_DT = np.dtype([("id", np.int64), ("cid", np.int64), ("ease", np.int8), ("time", np.int64), ("known", np.bool_)])
CROSS_DT = np.dtype([("id", np.int64), ("ease", np.int8), ("time", np.int64)])  # cross_donor input


def donor_union(parts):
    """Exact-id union of one donor's files, each review id once: parts = arrays with an "id" field (and optionally
    "known" = the file holds the row's card) in priority order. A repeated id keeps the row of the first file that
    holds the card, else of the first file (scripts/donations_to_dataset.py's merge rule). Returns (rows sorted by
    id, the part index of each row)."""
    if not parts:
        return np.zeros(0, EVENT_DT), np.zeros(0, np.int32)
    rows = np.concatenate(parts)
    rank = np.concatenate([np.full(p.size, r, np.int32) for r, p in enumerate(parts)])
    known = rows["known"] if "known" in rows.dtype.names else np.ones(rows.size, bool)
    order = np.lexsort((rank, ~known, rows["id"]))
    sid = rows["id"][order]
    first = np.r_[True, sid[1:] != sid[:-1]] if sid.size else np.zeros(0, bool)
    return rows[order[first]], rank[order[first]]


def cross_rows(ev):
    """The fields cross_donor reads (CROSS_DT), packed: a donor's kept rows without the card id."""
    out = np.empty(ev.size, CROSS_DT)
    for name in CROSS_DT.names:
        out[name] = ev[name]
    return out


def _clusters(flag):
    """Cluster index per sorted row: a row whose flag[k-1] is True joins the previous row's cluster."""
    return np.cumsum(np.r_[True, ~flag]) - 1


def within_donor(ev):
    """(b) and (c) inside one donor. ev: the donor's exact-id union (EVENT_DT fields id, cid, ease, time; any
    order). Returns (drop_c, drop_b): boolean masks aligned with ev (disjoint)."""
    n = ev.size
    drop_c = np.zeros(n, bool)
    drop_b = np.zeros(n, bool)
    if n < 2:
        return drop_c, drop_b
    whole = ev["id"] % 1000 == 0
    # (c): rows sorted by (rating, duration, id); a whole-second id equal to the truncated ms id of the next or
    # previous row with the same rating and duration is a copy of that review. Two different reviews < 1 s apart
    # with the same rating and duration (common when durations are capped or rounded) have a whole-second id by
    # chance 1 time in 1,000: only a donor with many more matches than that holds a whole-second copy
    o = np.lexsort((ev["id"], ev["time"], ev["ease"]))
    s_id, s_whole = ev["id"][o], whole[o]
    close = (ev["ease"][o][1:] == ev["ease"][o][:-1]) & (ev["time"][o][1:] == ev["time"][o][:-1])         & (np.diff(s_id) < SECOND_MS)
    lo, hi = s_id[:-1], s_id[1:]  # lo < hi: a truncated copy is the lower id
    match = close & s_whole[:-1] & ~s_whole[1:] & (lo == hi // SECOND_MS * SECOND_MS)
    both_ms = int((close & ~s_whole[:-1] & ~s_whole[1:]).sum())
    if match.sum() >= COPY_MIN and match.sum() >= COPY_LIFT * CHANCE_WHOLE * both_ms:
        drop_c[o[:-1][match]] = True
    # (b): remaining rows sorted by (card, id); a run of rows of one card with the same rating, each <= 1 s after
    # the previous, keeps one row: a ms id before a whole-second id, then the earliest
    keep = np.flatnonzero(~drop_c)
    o = keep[np.lexsort((ev["id"][keep], ev["cid"][keep]))]
    s_id, s_cid, s_ease = ev["id"][o], ev["cid"][o], ev["ease"][o]
    link = (s_cid[1:] == s_cid[:-1]) & (s_ease[1:] == s_ease[:-1]) & (np.diff(s_id) <= NEAR_MS)
    if link.any():
        cl = _clusters(link)
        pick = np.lexsort((s_id, whole[o], cl))  # per cluster: ms first, then earliest
        first = np.r_[True, cl[pick][1:] != cl[pick][:-1]]
        drop_b[o[pick[~first]]] = True
    return drop_c, drop_b


def _identity(ev):
    """Loose cross-donor identity of each event as review_relations' EVENT_DTYPE: the answer second in place of the
    ms id, rating and duration; card_id 0 (an import can remap card ids, and the interval is left out: it differs
    in about 20% of the exact-id copies between donors)."""
    out = np.empty(ev.size, dtype=rr.EVENT_DTYPE)
    out["revlog_id"] = ev["id"] // SECOND_MS
    out["card_id"] = 0
    out["rating"] = ev["ease"]
    out["duration"] = ev["time"]
    return out


def _hash(identity):
    return rr.event_hashes(identity)


def _gather(donor_events, donors, rows):
    """Identity and ms id of the events (donors[k], rows[k])."""
    out = np.empty(donors.size, dtype=rr.EVENT_DTYPE)
    ids = np.empty(donors.size, np.int64)
    for d in np.unique(donors):
        m = donors == d
        ev = donor_events[int(d)][rows[m]]
        out[m] = _identity(ev)
        ids[m] = ev["id"]
    return out, ids


def _longest_ordered_run(group, pos, other):
    """Per group (donor pair): the longest run of matches at consecutive positions `pos` of one donor whose
    positions `other` in the second donor increase (in order, gaps allowed). Rows are sorted by donor id, so
    positions are the review order."""
    n_groups = int(group.max()) + 1 if group.size else 0
    out = np.zeros(n_groups, np.int64)
    if not group.size:
        return out
    o = np.lexsort((pos, group))
    g, p, q = group[o], pos[o], other[o]
    step = (g[1:] == g[:-1]) & (np.diff(p) == 1) & (np.diff(q) > 0)
    run = _clusters(step)
    length = np.bincount(run)
    np.maximum.at(out, g[np.flatnonzero(np.r_[True, ~step])], length)
    return out


def run_pairs(h, donor, row):
    """Holder pairs of the runs of equal hashes. h: hashes sorted stably (equal hashes in donor, then row order), with
    the donor and row of each. Returns (pairs of runs of two holders, pairs of bigger runs), each (pa, pb, pra, prb) in
    run order; orient_pairs joins them. Running this on hash ranges one after the other and joining the parts in
    range order gives the same pairs in the same order as one run over all hashes."""
    empty = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0, np.int64))
    if h.size < 2:
        return empty, empty
    eq = h[1:] == h[:-1]
    # candidate pairs: adjacent entries of one hash run held by two donors (runs are short: one entry per holder)
    run = _clusters(eq)
    size = np.bincount(run)
    idx = np.flatnonzero(size[run] > 1)
    donor, row, run = donor[idx], row[idx], run[idx]
    del eq, size, idx
    # every pair of holders of a run (runs of k > 2 holders are rare: a deck shared by several donors)
    starts = np.flatnonzero(np.r_[True, run[1:] != run[:-1]]) if run.size else np.zeros(0, np.int64)
    ends = np.r_[starts[1:], run.size]
    two = (ends - starts) == 2
    s2 = starts[two]
    pairs2 = (donor[s2], donor[s2 + 1], row[s2], row[s2 + 1])
    # bigger runs: every (i, j), i < j, in run order, then i, then j (vectorized; a deck shared by many donors makes
    # tens of millions of such pairs)
    ms, me = starts[~two], ends[~two]
    if not ms.size:
        return pairs2, empty
    lens = me - ms
    first = np.repeat(ms, lens)
    idx = first + (np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens))  # every entry of the runs
    cnt = np.repeat(me, lens) - idx - 1  # partners after it in its run
    a = np.repeat(idx, cnt)
    b = a + 1 + (np.arange(a.size) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    return pairs2, (donor[a], donor[b], row[a], row[b])


def orient_pairs(*parts):
    """Join run_pairs outputs: all runs of two holders first, then the bigger runs (each in the order given), drop
    pairs inside one donor and put the lower donor first. parts: run_pairs results (pairs2, pairs_multi), in order."""
    two = [p[0] for p in parts]
    multi = [p[1] for p in parts]
    pa, pb, pra, prb = (np.concatenate([x[k] for x in two] + [x[k] for x in multi]) for k in range(4))
    same = pa == pb
    pa, pb, pra, prb = pa[~same], pb[~same], pra[~same], prb[~same]
    swap = pa > pb
    pa, pb = np.where(swap, pb, pa), np.where(swap, pa, pb)
    pra, prb = np.where(swap, prb, pra), np.where(swap, pra, prb)
    return pa, pb, pra, prb


def cross_donor(donor_events, min_block=MIN_BLOCK, owner_window_ms=OWNER_WINDOW_MS, progress=None,
                candidates=None, strict_cache=None, donor_keys=None):
    """(a) across donors. donor_events: list of per-donor EVENT_DT arrays (after within_donor; None or empty for a
    donor without reviews). Returns (drops, stats): drops[d] = boolean mask over donor_events[d] of the copies that
    donor d gives up (each shared event stays with one holder), stats = aggregate counts (no ids). candidates: the
    oriented holder pairs (orient_pairs) when the caller built them itself (scripts/donations_incremental.py does, by
    hash range, to bound memory); donor_events may then be any sequence that loads a donor's array on access.
    strict_cache: dict (donor_keys[a], donor_keys[b]) -> strict block length of that pair, read and filled (the
    block depends only on the two donors' events, so a caller keying donors by content can reuse it)."""
    sizes = [0 if e is None else int(e.size) for e in donor_events]
    drops = [np.zeros(s, bool) for s in sizes]
    stats = {"candidate_pairs": 0, "related_pairs": 0, "events_shared": 0, "copies_dropped": 0,
             "donors_giving_up_copies": 0, "donors_holding_shared": 0, "longest_block": 0,
             "related_pairs_strict_block": 0, "unrelated_loose_matches": 0, "unrelated_loose_max_per_pair": 0,
             "copy_pairs_exact_id": 0, "copy_pairs_block_only": 0}
    live = [d for d, s in enumerate(sizes) if s]
    if len(live) < 2:
        return drops, stats
    if candidates is None:
        h = np.concatenate([_hash(_identity(donor_events[d])) for d in live])
        donor = np.concatenate([np.full(sizes[d], d, np.int32) for d in live])
        row = np.concatenate([np.arange(sizes[d], dtype=np.int64) for d in live])
        o = np.argsort(h, kind="stable")
        candidates = orient_pairs(run_pairs(h[o], donor[o], row[o]))
        del h, donor, row, o
    pa, pb, pra, prb = candidates
    # verify on the original fields (hash collisions only add candidates)
    ia, ida = _gather(donor_events, pa, pra)
    ib, idb = _gather(donor_events, pb, prb)
    ok = ia == ib
    exact = ok & (ida == idb)
    del ia, ib, ida, idb
    pa, pb, pra, prb, exact = pa[ok], pb[ok], pra[ok], prb[ok], exact[ok]
    # related donor pairs: an uninterrupted common block of >= min_block shared events. DQ02's strict block
    # (consecutive in both histories, scripts/review_relations.py's compare_histories on the loose identity) or an
    # ordered block: consecutive in one donor's history and in the same order in the other's. The recipient holds
    # inherited history as one block; the author, who studied other decks at the same time, has the same events in
    # order with its own reviews between them, which the strict block misses.
    key = pa.astype(np.int64) * len(donor_events) + pb
    ukey, inv_key, cnt = np.unique(key, return_inverse=True, return_counts=True)
    inv_key = inv_key.reshape(-1)
    ordered = np.maximum(_longest_ordered_run(inv_key, pra, prb), _longest_ordered_run(inv_key, prb, pra))
    strict = np.zeros(ukey.size, np.int64)
    canon = {}  # canonical histories of the current pair (pairs come sorted by their first donor)
    for k in np.flatnonzero(cnt >= min_block):
        a, b = divmod(int(ukey[k]), len(donor_events))
        ck = (donor_keys[a], donor_keys[b]) if strict_cache is not None else None
        if ck is not None and ck in strict_cache:
            strict[k] = strict_cache[ck]
            continue
        canon = {d: canon[d] if d in canon else rr._canonical_array(_identity(donor_events[d])) for d in (a, b)}
        rel = rr.compare_histories(canon[a], canon[b], min_segment=min_block)
        strict[k] = rel["longest_segment"]
        if ck is not None:
            strict_cache[ck] = int(rel["longest_segment"])
        if progress:
            progress(f"candidate pair: shared {rel['shared_reviews']}, ordered block {int(ordered[k])}, "
                     f"strict block {rel['longest_segment']}")
    related = (cnt >= min_block) & ((ordered >= min_block) | (strict >= min_block))
    stats["candidate_pairs"] = int((cnt >= min_block).sum())
    stats["related_pairs"] = int(related.sum())
    stats["related_pairs_strict_block"] = int((related & (strict >= min_block)).sum())
    stats["longest_block"] = int(np.maximum(ordered, strict).max()) if ukey.size else 0
    copy = related[inv_key] | exact
    # matches left apart: same second, rating and duration in two donors without a common block (chance; mostly
    # durations rounded to whole seconds) and without the same ms id
    loose = ~copy
    stats["unrelated_loose_matches"] = int(loose.sum())
    stats["unrelated_loose_max_per_pair"] = int(np.bincount(inv_key[loose]).max()) if loose.any() else 0
    stats["copy_pairs_exact_id"] = int(exact.sum())
    stats["copy_pairs_block_only"] = int((copy & ~exact).sum())
    pa, pb, pra, prb, exact = pa[copy], pb[copy], pra[copy], prb[copy], exact[copy]
    if not pa.size:
        return drops, stats
    # shared events: connected holders of one event (pairs of one hash run); owner = most own reviews nearby
    shared = [np.zeros(s, bool) for s in sizes]
    for d in np.unique(pa):
        shared[int(d)][pra[pa == d]] = True
    for d in np.unique(pb):
        shared[int(d)][prb[pb == d]] = True
    da = np.empty(pa.size, np.int64)
    db = np.empty(pa.size, np.int64)
    # one donor's own ids at a time: keeping them for every donor took 9 GB at 1.1 billion reviews
    for d in np.union1d(pa, pb):
        ids = donor_events[int(d)]["id"]
        own = np.sort(ids[~shared[int(d)]])
        for side, rows, out in ((pa, pra, da), (pb, prb, db)):
            m = side == d
            x = ids[rows[m]]
            out[m] = (np.searchsorted(own, x + owner_window_ms, side="right")
                      - np.searchsorted(own, x - owner_window_ms))
    ids = own = None
    size_a = np.array(sizes, np.int64)[pa]
    size_b = np.array(sizes, np.int64)[pb]
    a_wins = (da > db) | ((da == db) & ((size_a > size_b) | ((size_a == size_b) & (pa < pb))))
    # the pair's loser drops its copy; with k holders every holder but the best one loses at least one pair
    for d in np.unique(pb[a_wins]):
        m = a_wins & (pb == d)
        drops[int(d)][prb[m]] = True
    for d in np.unique(pa[~a_wins]):
        m = ~a_wins & (pa == d)
        drops[int(d)][pra[m]] = True
    stats["events_shared"] = int(sum(int(s.sum()) for s in shared))
    stats["copies_dropped"] = int(sum(int(x.sum()) for x in drops))
    exact_row = [np.zeros(n, bool) for n in sizes]  # rows with the same ms id in another donor
    for side, rows in ((pa, pra), (pb, prb)):
        for d in np.unique(side[exact]):
            exact_row[int(d)][rows[exact & (side == d)]] = True
    stats["copies_dropped_exact_id"] = int(sum(int((x & e).sum()) for x, e in zip(drops, exact_row)))
    stats["donors_giving_up_copies"] = int(sum(1 for x in drops if x.any()))
    stats["donors_holding_shared"] = int(sum(1 for s in shared if s.any()))
    return drops, stats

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
PAIR_CHUNK = 8_000_000  # candidate pairs compared at a time by cross_donor (about 1 GB)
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


def _runs(d):
    """(donor, start, end) of each run of equal values in the sorted array d."""
    if not d.size:
        return []
    st = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    return list(zip(d[st].tolist(), st.tolist(), np.r_[st[1:], d.size].tolist()))


def _gather(donor_events, donors, rows):
    """Identity and ms id of the events (donors[k], rows[k])."""
    out = np.empty(donors.size, dtype=rr.EVENT_DTYPE)
    ids = np.empty(donors.size, np.int64)
    o = np.argsort(donors, kind="stable")
    for d, s, e in _runs(donors[o]):
        k = o[s:e]
        ev = donor_events[d][rows[k]]
        out[k] = _identity(ev)
        ids[k] = ev["id"]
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
    empty = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, row.dtype), np.zeros(0, row.dtype))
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


class _Store:
    """Arrays grown by appending: in memory, or as files of the folder `root` (read back as memory maps, which do
    not count against the computer's memory limit)."""

    def __init__(self, root=None):
        self.root, self.parts, self.maps = root and Path(root), {}, {}

    def add(self, name, x):
        if self.root is None:
            self.parts.setdefault(name, []).append(x)
            return
        self.parts[name] = (self.parts.get(name, (0,))[0] + x.size, x.dtype)
        with open(self.root / name, "ab") as f:
            np.ascontiguousarray(x).tofile(f)

    def get(self, name):
        if name not in self.maps:
            if self.root is None:
                x = self.parts[name]
                self.maps[name] = x[0] if len(x) == 1 else np.concatenate(x)
                self.parts[name] = None
            else:
                n, dtype = self.parts[name]
                self.maps[name] = np.memmap(self.root / name, dtype, "r", shape=(n,)) if n else np.zeros(0, dtype)
        return self.maps[name]

    def empty(self, name, n, dtype):
        if self.root is None or not n:
            return np.empty(n, dtype)
        self.maps[name] = np.memmap(self.root / name, dtype, "w+", shape=(n,))
        return self.maps[name]

    def drop(self, name):
        self.parts.pop(name, None)
        self.maps.pop(name, None)
        if self.root is not None:
            try:
                (self.root / name).unlink()
            except OSError:  # still mapped (Windows): the caller deletes the folder at the end
                pass


def _related_copies(donor_events, key, pra, prb, min_block, stats, store, canon, progress, strict_cache, donor_keys):
    """cross_donor's comparison for the candidate pairs of a few lower donors (key = lower donor x donors + higher
    donor, with every pair of those lower donors): adds to stats and appends the copies to the store (pa, pb, ra, rb,
    exact), sorted by donor pair. Returns the canonical histories of the last pair."""
    n = len(donor_events)
    o = np.argsort(key, kind="stable")
    key, pra, prb = key[o], pra[o], prb[o]
    del o
    # verify on the original fields (hash collisions only add candidates)
    ok = np.zeros(key.size, bool)
    exact = np.zeros(key.size, bool)
    for s in range(0, key.size, PAIR_CHUNK):
        w = slice(s, s + PAIR_CHUNK)
        da, db = np.divmod(key[w], n)
        ia, ida = _gather(donor_events, da, pra[w])
        ib, idb = _gather(donor_events, db, prb[w])
        ok[w] = ia == ib
        exact[w] = ok[w] & (ida == idb)
        del da, db, ia, ib, ida, idb
    key, pra, prb, exact = key[ok], pra[ok], prb[ok], exact[ok]
    # related donor pairs: an uninterrupted common block of >= min_block shared events. DQ02's strict block
    # (consecutive in both histories, scripts/review_relations.py's compare_histories on the loose identity) or an
    # ordered block: consecutive in one donor's history and in the same order in the other's. The recipient holds
    # inherited history as one block; the author, who studied other decks at the same time, has the same events in
    # order with its own reviews between them, which the strict block misses.
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if key.size else np.zeros(0, np.int64)
    ukey, cnt = key[first], np.diff(np.r_[first, key.size])
    ordered = np.zeros(ukey.size, np.int64)
    g = 0
    while g < ukey.size:  # whole donor pairs, about PAIR_CHUNK matches at a time
        h = max(g + 1, int(np.searchsorted(first, first[g] + PAIR_CHUNK, side="right")) - 1)
        w = slice(int(first[g]), int(first[h]) if h < ukey.size else key.size)
        grp = np.repeat(np.arange(h - g), cnt[g:h])
        ordered[g:h] = np.maximum(_longest_ordered_run(grp, pra[w], prb[w]), _longest_ordered_run(grp, prb[w], pra[w]))
        g = h
    strict = np.zeros(ukey.size, np.int64)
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
    stats["candidate_pairs"] += int((cnt >= min_block).sum())
    stats["related_pairs"] += int(related.sum())
    stats["related_pairs_strict_block"] += int((related & (strict >= min_block)).sum())
    stats["longest_block"] = max(stats["longest_block"], int(np.maximum(ordered, strict).max()) if ukey.size else 0)
    copy = np.repeat(related, cnt) | exact
    # matches left apart: same second, rating and duration in two donors without a common block (chance; mostly
    # durations rounded to whole seconds) and without the same ms id
    loose = ~copy
    stats["unrelated_loose_matches"] += int(loose.sum())
    if loose.any():
        stats["unrelated_loose_max_per_pair"] = max(stats["unrelated_loose_max_per_pair"],
                                                    int(np.add.reduceat(loose, first, dtype=np.int64).max()))
    stats["copy_pairs_exact_id"] += int(exact.sum())
    stats["copy_pairs_block_only"] += int((copy & ~exact).sum())
    for name, x in (("pa", (key[copy] // n).astype(np.int32)), ("pb", (key[copy] % n).astype(np.int32)),
                    ("ra", pra[copy]), ("rb", prb[copy]), ("exact", exact[copy])):
        store.add(name, x)
    return canon


def cross_donor(donor_events, min_block=MIN_BLOCK, owner_window_ms=OWNER_WINDOW_MS, progress=None,
                candidates=None, strict_cache=None, donor_keys=None, scratch=None):
    """(a) across donors. donor_events: list of per-donor EVENT_DT arrays (after within_donor; None or empty for a
    donor without reviews). Returns (drops, stats): drops[d] = boolean mask over donor_events[d] of the copies that
    donor d gives up (each shared event stays with one holder), stats = aggregate counts (no ids). candidates: the
    oriented holder pairs (orient_pairs) when the caller built them itself, or an iterator of them by hash range
    (scripts/donations_incremental.py, to bound memory); donor_events may then be any sequence that loads a donor's
    array on access. scratch: an empty folder for the pairs (the caller deletes it); without it they stay in memory.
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
    # memory: there are hundreds of millions of pairs (12-31: 14.8 GB when every step held all of them). Each part is
    # stored sorted by donor pair; then the pairs of a few lower donors at a time (about PAIR_CHUNK) are compared,
    # and the copies resolved one donor at a time
    n = len(donor_events)
    store = _Store(scratch)
    per_donor, n_parts = np.zeros(n, np.int64), 0
    for pa, pb, pra, prb in ([candidates] if isinstance(candidates, tuple) else candidates):
        key = pa.astype(np.int64) * n + pb
        per_donor += np.bincount(pa, minlength=n)
        o = np.argsort(key, kind="stable")
        for name, x in (("key", key), ("pra", pra), ("prb", prb)):
            store.add(f"{name}{n_parts}", x[o])
        n_parts += 1
    candidates = pa = pb = pra = prb = key = o = x = None
    total = np.r_[0, np.cumsum(per_donor)]
    edges = [0]
    while edges[-1] < n:
        edges.append(max(edges[-1] + 1, int(np.searchsorted(total, total[edges[-1]] + PAIR_CHUNK, side="right")) - 1))
    canon = {}  # canonical histories of the current pair (pairs come sorted by their first donor)
    for d0, d1 in zip(edges, edges[1:]):
        if total[d1] > total[d0]:
            cuts = [np.searchsorted(store.get(f"key{p}"), [d0 * n, d1 * n]) for p in range(n_parts)]
            key, pra, prb = (np.concatenate([store.get(f"{name}{p}")[a:b] for p, (a, b) in enumerate(cuts)])
                             for name in ("key", "pra", "prb"))
            canon = _related_copies(donor_events, key, pra, prb, min_block, stats, store, canon, progress,
                                    strict_cache, donor_keys)
    key = pra = prb = canon = None
    for p in range(n_parts):
        for name in ("key", "pra", "prb"):
            store.drop(f"{name}{p}")
    if not (stats["copy_pairs_exact_id"] + stats["copy_pairs_block_only"]):
        return drops, stats
    pa, pb, pra, prb, exact = (store.get(name) for name in ("pa", "pb", "ra", "rb", "exact"))
    # each donor's matches: a slice of the pairs as lower donor (sorted by it), the entries ob[slice] as higher donor
    ob = np.argsort(pb, kind="stable")
    if ob.size < 2**31:
        ob = ob.astype(np.int32)
    side_a = {d: (s, e) for d, s, e in _runs(pa)}
    side_b = {d: (s, e) for d, s, e in _runs(pb[ob])}
    donors = sorted(side_a.keys() | side_b.keys())

    def matches(d):
        s, e = side_a.get(d, (0, 0))
        s2, e2 = side_b.get(d, (0, 0))
        return slice(s, e), ob[s2:e2]

    # shared events: connected holders of one event (pairs of one hash run); owner = most own reviews nearby
    da = store.empty("da", pa.size, np.int32)
    db = store.empty("db", pa.size, np.int32)
    for d in donors:
        ka, kb = matches(d)
        shared = np.zeros(sizes[d], bool)
        shared[pra[ka]] = True
        shared[prb[kb]] = True
        stats["events_shared"] += int(shared.sum())
        stats["donors_holding_shared"] += 1
        ids = donor_events[d]["id"]
        own = np.sort(ids[~shared])
        for k, rows, out in ((ka, pra, da), (kb, prb, db)):
            x = ids[rows[k]]
            out[k] = (np.searchsorted(own, x + owner_window_ms, side="right")
                      - np.searchsorted(own, x - owner_window_ms))
    ids = own = shared = x = None
    a_wins = np.asarray(da > db)
    tie = np.flatnonzero(da == db)
    size = np.array(sizes, np.int64)
    ta, tb = pa[tie], pb[tie]
    a_wins[tie] = (size[ta] > size[tb]) | ((size[ta] == size[tb]) & (ta < tb))
    del da, db, tie, ta, tb, out
    # the pair's loser drops its copy; with k holders every holder but the best one loses at least one pair
    exact_dropped = 0
    for d in donors:
        ka, kb = matches(d)
        drops[d][pra[ka][~a_wins[ka]]] = True
        drops[d][prb[kb][a_wins[kb]]] = True
        exact_row = np.zeros(sizes[d], bool)  # rows with the same ms id in another donor
        exact_row[pra[ka][exact[ka]]] = True
        exact_row[prb[kb][exact[kb]]] = True
        exact_dropped += int((drops[d] & exact_row).sum())
    stats["copies_dropped"] = int(sum(int(x.sum()) for x in drops))
    stats["copies_dropped_exact_id"] = exact_dropped
    stats["donors_giving_up_copies"] = int(sum(1 for x in drops if x.any()))
    return drops, stats

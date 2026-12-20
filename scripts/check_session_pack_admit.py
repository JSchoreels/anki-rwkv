"""Synthetic admission audit for required probes before the historical CPU packer."""
from copy import deepcopy
import os
from types import SimpleNamespace as NS

from check_session_endpoints import Review, table
from check_session_shift_restore import SHIFT, PINS, isolate, manifest, packed, packer
from check_session_shift_select import LAYERS, expected

CARDS = (9, 7, 8, 7, 10, 7, 8, 7, 8, 7, 9, 10)
REASONS = ("new", "new", "new", "paired", "new", "outside benchmark",
           "unknown show", "overlap", "no Instant label", "paired", "paired", "paired")
LIVE, BOUNDARY, ANSWER = 2, 3, 1


def source(user, move=None):
    rows = []
    for i, card in enumerate(CARDS, 1):
        ids = dict(user_id=user, card_id=card, deck_id=7, preset_id=7,
                   note_id=9 if card == 9 else 7)
        if move and user == 2 and i == 10:
            ids[move] = 77
        event = Review(card, i*1000, {7: None, 8: 1001}.get(i, 100),
                       benchmark=i != 6, instant=i not in (1, 2, 3, 5, 9))
        rows.append((event, ids))
    return rows


def make(rows, order):
    packet = []
    for history in rows:
        stream = []
        endpoints = table([e for e, _ in history])
        for (review, ids), (i, card, previous, sub, why) in zip(history, endpoints, strict=True):
            tag = ids["user_id"]*1000 + i*10
            for role in (*order, ANSWER):
                if role == BOUNDARY and why != "paired" or role == LIVE and not review.instant:
                    continue
                stream.append(NS(tag=tag+role, ids=ids.copy(), skip=role != ANSWER, why=why))
        packet.append(stream)
    return packet


def admit(rows, cut, order, packet, saved):
    # Reconstruct prefix ownership from source answers, never from the packet.
    if len(packet) != len(rows):
        raise ValueError("roster")
    for user, (history, stream) in enumerate(zip(rows, packet, strict=True), 1):
        last, metadata = {}, {}
        active = {key: record[0] for key, record in saved.items() if key[0] == user}
        j = 0
        for i, (review, ids) in enumerate(history, 1):
            tag = user*1000 + i*10
            owners = [(user, layer, ids[name]) for layer, name in enumerate(LAYERS)]
            if i > cut:
                reason = REASONS[i-1]
                # Independent fixture specification, including live-only rows.
                roles = order if reason == "paired" else (
                    (LIVE,) if reason in ("outside benchmark", "unknown show", "overlap") else ())
                for role in (*roles, ANSWER):
                    if j >= len(stream) or stream[j].tag != tag+role:
                        raise ValueError("coverage")
                    r = stream[j]
                    j += 1
                    if r.why != reason or r.ids != ids or r.skip != (role != ANSWER):
                        raise ValueError("binding")
                    for key in owners:
                        if key not in last and r.skip:
                            raise ValueError("cold probe")
                        if active.get(key) != last.get(key):
                            raise ValueError("prior slot")
                    if r.skip and metadata.get(review.card) != ids:
                        raise ValueError("changed metadata")
                for key in owners:
                    active[key] = tag+ANSWER
            for key in owners:
                last[key] = tag+ANSWER
            metadata[review.card] = ids
        if j != len(stream):
            raise ValueError("coverage")


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare, env = packer(torch, np), isolate(torch)
    rows = [source(1), source(2)]
    reads = probes = writes = packets = faults = 0

    def tail(data, cut, order):
        return [[r for r in stream if r.tag % 1000 // 10 > cut] for stream in make(data, order)]

    for order in ((LIVE, BOUNDARY), (BOUNDARY, LIVE)):
        bare = make(rows, ())
        _, _, all_writes, end = packed(torch, np, prepare, env, bare, {}, {}, set())
        for cut in (3, 5, 8):
            head = [stream[:cut] for stream in bare]
            _, _, done, saved = packed(torch, np, prepare, env, head, {}, {}, set())
            packet = tail(rows, cut, order)
            admit(rows, cut, order, packet, saved)
            actual, _, after, final = packed(torch, np, prepare, env, packet, saved,
                                             manifest(head), {tag for _, tag in done})
            assert done.isdisjoint(after) and done | after == all_writes and final == end
            for layer, name in enumerate(LAYERS):
                oracle, _ = expected(packet, name, head)
                assert {tag: prior for (s, tag), prior in actual.items() if s == layer} == oracle
            for user in (1, 2):
                assert actual[0, user*1000+110+LIVE] == user*1000+11
                if cut == 3:
                    # New sibling can write a fresh card but must inherit the note.
                    assert actual[0, user*1000+51] == user*1000+51
                    assert actual[2, user*1000+51] == user*1000+41
            reads += len(actual)
            writes += len(after)
            probes += sum(r.skip for stream in packet for r in stream)
            packets += 1

            def reject(reason, data=rows, candidate=packet, slots=saved):
                nonlocal faults
                try:
                    admit(data, cut, order, candidate, slots)
                except ValueError as exc:
                    assert str(exc) == reason
                    faults += 1
                    return
                raise AssertionError("Undetected "+reason)

            for layer, owner in enumerate((9, 7, 9, 7, 2)):
                k = (2, layer, owner)
                bad = saved.copy()
                del bad[k]
                reject("prior slot", slots=bad)
                reject("prior slot", slots={**saved, k: saved[1, layer, 1 if layer == 4 else owner]})
            for field in ("deck_id", "preset_id"):
                moved = [source(1), source(2, field)]
                reject("cold probe", moved, tail(moved, cut, order))
            changed = deepcopy(rows)
            changed[1][9][1]["note_id"] = 9
            reject("changed metadata", changed, tail(changed, cut, order))
            for fault in ("omit", "swap", "write", "reason", "owner"):
                bad = deepcopy(packet)
                seq = bad[1]
                j = next(i for i, r in enumerate(seq) if r.tag == 2100+order[0])
                if fault == "omit":
                    del seq[j]
                elif fault == "swap":
                    seq[j], seq[j+1] = seq[j+1], seq[j]
                elif fault == "write":
                    seq[j+2].skip = True
                elif fault == "reason":
                    seq[j].why = "overlap"
                else:
                    seq[j].ids["user_id"] = 1
                reject("coverage" if fault in ("omit", "swap") else "binding", candidate=bad)
    assert not torch.cuda.is_initialized()
    return dict(packets=packets, probes=probes, reads=reads, writes=writes,
                rejected=faults, sources={**PINS, **SHIFT})

"""Synthetic cache ownership under same-card undo. No application or model calls."""
from itertools import permutations

# A full result contains both an Instant and a Curve value. The hypothetical
# prior result should never be observable through the live or Curve route.
LIVE = (.81, .73)
PRIOR = (.64, None)
RESTORED = (.77, .70)


def check():
    if not __debug__:
        raise RuntimeError("Cache comparisons require assertions")
    # A minimal counterexample to putting a third stream in the shared
    # prediction map. The two inputs have identical values in every field.
    query = (19, 10, None)
    prediction, curve = {query: LIVE}, {query: LIVE}
    prediction[query] = PRIOR
    assert prediction[query][0] != LIVE[0] and curve[query][1] == LIVE[1]

    # Candidate contract only. Writes and reads are atomic operations.
    # At start, an old scheduling result awaits installation. Undo switches
    # generation even if the answer timestamp, card and input all match.
    cases = rejected = accepted = restored_reads = 0
    actions = ("schedule", "live", "other", "undo", "late", "read_schedule", "read_live", "read_curve")
    for show in (None, 10001, 10002):
        key = (19, 10, show)
        for events in permutations(actions):
            cases += 1
            epoch = 0
            shared, curves, scheduling = {}, {}, {}
            expected_live = expected_prior = None
            for event in events:
                if event == "undo":
                    epoch += 1
                    shared.clear()
                    curves.clear()
                    scheduling.clear()
                    shared[key] = curves[key] = RESTORED
                    expected_live, expected_prior = RESTORED, None
                elif event == "late":
                    if epoch != 0:
                        rejected += 1
                    else:
                        accepted += 1
                        scheduling[(epoch, key)] = PRIOR
                        expected_prior = PRIOR
                elif event == "schedule":
                    scheduling[(epoch, key)] = PRIOR
                    expected_prior = PRIOR
                elif event == "live":
                    shared[key] = curves[key] = LIVE
                    expected_live = LIVE
                elif event == "other":
                    other = (19, 10, 10003)
                    shared[other] = curves[other] = (.23, .36)
                    scheduling[(epoch, other)] = (.12, None)
                elif event == "read_schedule":
                    previous = next((e for e in reversed(events[:events.index(event)])
                                     if e == "undo" or e == "schedule" or
                                     (e == "late" and events.index(e) < events.index("undo"))), None)
                    assert scheduling.get((epoch, key)) == (PRIOR if previous in ("schedule", "late") else None)
                else:
                    cache = shared if event == "read_live" else curves
                    previous = next((e for e in reversed(events[:events.index(event)])
                                     if e in ("live", "undo")), None)
                    assert cache.get(key) == {"live": LIVE, "undo": RESTORED, None: None}[previous]
                    restored_reads += previous == "undo"
                assert shared.get(key) == curves.get(key) == expected_live
                assert scheduling.get((epoch, key)) == expected_prior
    assert cases == 120960 and rejected == accepted == 60480
    # For each of the two readers, undo is the most recent writer in
    # two of the six relative orderings of live, undo and that read.
    assert restored_reads == cases * 2 // 3
    return dict(cases=cases, stale_rejections=rejected, accepted_delayed=accepted,
                restored_reads=restored_reads, shared_collision=True)


if __name__ == "__main__":
    print(check())

# Refresh consistency (CADENCE-PACK)

Use the isolated packing functions from the session-opening and periodic studies on invented streams only. Compare the same 128 previously seen cards under sparse and dense query insertion at a common session opening and through 200 synthetic answers. Exclude answered cards at every refresh. Bind probes by session, step and card, independent of generated row numbers. Keep the same invented query tensors at shared endpoints. Preserve the source and verify the overlap between the two layouts.

Record per-card input digests, logical state predecessors, skip flags, true update order and threshold margins. Resolve gathered indices to original rows before comparing arms. Explicitly handle the first update of a stream. Verify the recorder with injected input, state and threshold differences. Report the first changed key and field or the limit of agreement. A matched synthetic layout cannot explain the earlier count discrepancy or prove numerical equality of model outputs.

One detached CPU-heavy ticket for Factory Log. Reserve five minutes with a 275-second worker limit and one numerical thread. No model, original cohort, prediction files, application or GPU. No scoring or replay. Stop on pause, unexpected code, missing identities, unaccounted layout changes or timeout. Never retry. Verify the private cadence-pack folder's queue.log, terminal history, runner and source hashes, saved trace digests and passed.json or preserve STOP. Confirm release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`.

## Completed check

Ticket 002762-cadencepack exited cleanly on December 19. All 579 shared probes at steps 0, 1, 10, 50, 100 and 200 matched. The dense trace contained 14,944 probes. Both layouts preserved all 1,200 updates and the recorder detected four injected faults. This excludes a packing difference on this fixture only. The historical count discrepancy remains unexplained.

## Background refresh (DUE-ASYNC)

In [build 126](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/reviewer.py#L1236-L1297), with Instant order and precompute enabled, an ordinary interval hit at answer N defers the refresh until question N+1 is shown. N+1 uses the old order. The earliest affected choice is **N+2** if installation succeeds in time. Required refreshes, the last queued card or review, and precompute off take the before-next route, so N+1 can change. Empty queue recovery can consume the deferred request first.

- The interval uses the number of valid session answer IDs, including repeats (review_queue.py 891–913). The reviewer checks deferred request identity (1736–1755 and 1819–1839) and rebuilds around the displayed card after successful installation (1610–1669).
- Deck, day, configuration and queue generation enter the context (queue_context.py 123–156). State and backend checks also gate installation (review_queue.py 571–768). A stale required install can trigger a retry. The remaining-count callback separately checks card and display generation, and redraws only in question state (reviewer.py 1696–1724). Deck identity alone is absent from that final redraw guard.
- Run `.venv/Scripts/python.exe -B scripts/check_refresh_events.py` for five synthetic event tests. From [1, 2, 3], the deferred example gives [1, 4, 3] with unchanged count or [1, 3, 2] with unchanged membership. The synchronous example starts with 4. The model rejects a stale queue generation after undo, a backend generation change after another answer and a deck switch. The redraw test isolates same-card reuse after undo.

These are source-derived examples. They assume the indicated invalidations occur. They cannot establish actual completion timing, token advancement on every undo or deck switch, or freedom from races. No application or model ran.

## Stale count invalidation (DUE-INVALIDATION)

Two additional synthetic sequences passed in the same event test. Source references use [build 126 reviewer.py](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/reviewer.py).

- Undo begins by blocking actions (455–470). Neither that step nor the QA transition flag (421–427) increments the card generation. A delayed count arriving while the old question and generation are still current can pass the local redraw guard (1696–1724). Whether such a result can actually arrive in this interval depends on installation and runtime ordering.
- A queue refresh for a pending undo calls nextCard (281–290). It increments the generation before restoring a card (508–536), rejecting old count callbacks even on reuse of the same ID. The [undo handler](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/undo.py#L250-L278) clears transient score state and marks the change handled. [Generic invalidation](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/invalidation.py#L304-L365) can then return before advancing the study queue generation. Do not rely on that increment alone.
- Exiting review to the deck browser calls cleanup (main.py 1021–1027). Cleanup, show and nextCard each advance the display generation (reviewer.py 221–255, 514). A callback captured before that path fails on re-entry. This does not cover a deck change that bypasses cleanup, or establish an observed stale display. No app execution.

## Deck browser and reviewer counts (DUE-SCOPE)

Compare the same selected study scope at the same clock, scores, target, spacing history, daily counters and settings. Wait for the browser scope to resolve. The [browser](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/deck_counts.py#L98-L135) requests disjoint enabled scopes and prioritizes the selected branch. The [tree](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/decks/tree.rs#L198-L288) evaluates a supplied scope before updating displayed children.

| Display | Comparison rule |
| --- | --- |
| Available reviews | Compare capped review counts in the same scope. Apply interday learning first, exclude exempt repeats from slot use, then account for reviews, new cards and minimum pulls in the configured order. |
| Uncapped total | Count eligible reviews and minimum pulls before the final display cap, including descendants. Compare the same tree scope. This is not a forecast of later eligibility. |
| Potential ≤N | Add remaining review slots to available reviews. Pinned or already reserved new cards must not use a slot twice. With no headroom the UI can show the uncapped total instead. The reviewer can additionally describe spacing-held cards in the tooltip. |

The first structural divergence is scope. In the [parent minimum example](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/decks/tree.rs#L1050-L1107), two children each show one review while their parent shows one. Respecting subdeck minimums raises the parent to two. At fixed scope the [new-card capacity example](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/decks/tree.rs#L943-L995) has three review slots, minimum two, and two new cards. Giving new cards priority over minimum pulls changes available reviews from two to one and new cards from one to two. Uncapped reviews stay at two.

See [reviewer slot accounting](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/mod.rs#L480-L505) and [potential label](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv_review_potential.py#L11-L26). Source and existing test expectations only. No desktop execution, runtime synchronization or measured disagreement.

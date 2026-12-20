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

## Project displayed review counts (DUE-CAPACITY)

The [fixed-scope projection](../../scripts/check_due_capacity.py) checks examples from the pinned [build 126 tree](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/decks/tree.rs#L943-L1196). Under two slots, one interday learning card consumes the first slot and a same-day repeat is exempt. Swapping the sole eligible ordinary card leaves two displayed reviews. Growing that eligible set to three leaves two displayed and raises uncapped reviews from two to four. Eligibility alone cannot recover the displayed count.

With a limit of three and minimum two, moving new cards ahead of the minimum changes reviews and new cards from 2 and 1 to 1 and 2. At limit ten, six remaining slots give potential eight with or without a pinned new card. Selecting each child can give one each while the parent gives one total, or two with child minimums. An exhausted ancestor can reduce the selected capped count to zero while three uncapped pulls remain. Six malformed inputs stopped. These examples supply the eligible set, minimum choices and scope explicitly. They do not model simultaneous desktop reads or general tree selection.

## Timer-driven queue refresh (DUE-DEADLINES)

The [reviewer read](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/reviewer.py#L567-L575) fetches queued cards. The [queue accessor](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/mod.rs#L496-L542) checks deadlines on access. None of these predicates schedules a redraw by itself.

| Condition | Trigger on a queue read |
| --- | --- |
| Deferred review | The current time in seconds must reach the configured eligibility time and any required intervening review count must be met. Elapsed time alone cannot satisfy that count. |
| Intraday learning | The front entry is due and non-new cards are ordered by retrievability. |
| Review step | The earliest tracked review step has reached its due second. The builder queries the next step from active decks. |

Rebuilding tries to preserve the shown card. A failed lookup or rebuild falls back to an ordinary build, so unconditional preservation is unproven. The [builder](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/mod.rs#L295-L310) can reuse installed scores for the deck or a covering same-day scope. The deadline check does not itself run model inference. The [browser](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/deckbrowser.py#L182-L235) reads a deck tree and separately requests count preparation. That path does not establish a simultaneous reviewer read.

Stop at desktop callback timing. To establish idle reopening, observe a fixed scope across a deadline with no answers, logging the first browser refresh, reviewer queue read, installed score generation, shown card and counts on both sides. A one-time score calculation cannot prove that the displayed queue stays fixed. No runtime test or app change.

## Small fallback undo storage (STATE-UNDO-COST)

The [rollback limit](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv_backend.py#L83-L117) is 30 entries per list. A [batch](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/reviewer_backend.py#L294-L318) can contain many frames. Saving a new answer clears redo. Undo and redo move entries between lists and restore before or after snapshots. A single uninterrupted sequence of 30 ordinary one-frame entries therefore retains 60 snapshots. There is no 60-snapshot bound for batches.

The [resident snapshot](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/engine.rs#L5417-L5434) serializes the touched card, note, deck, preset and global modules when present. For one additional stream with at most S total serialized module bytes per touched snapshot, the extra module payload across F frames is at most 2 × F × S. Thirty single frames with all five modules on both sides would store 300 module payloads. Runtime feature snapshots, curve values and Python objects add separate costs.

The [paired format](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/paired.rs#L15-L41) adds 19 bytes per pair to the two serialized lengths. Constructing that pair from two owned buffers can temporarily hold both inputs plus the new output. The [full map writer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/engine.rs#L6034-L6060) instead sorts references and writes each matched pair with an eight-byte ID and four-byte length. An in-memory stash moves maps aside. The spill path covers card and note modules only. Temporary replay can still grow a second state while the original is stashed.

**Open cost.** The [runtime](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/runtime.rs#L1606-L1620) joins two streams. A third stream has no established owner or serialization route. Stop before estimating resident bytes or peak memory. Those require a defined route, actual module lengths, a batch bound and measured allocation lifetimes. No native run or fallback recommendation.

## Last answer clock (DUE-ANCHOR-CLOCK)

The [completed update](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/scheduling_states.py#L825-L840) reconstructs show time from answer time and logged duration when available. [Session state](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/session_inputs.rs#L173-L214) records the previous answer in milliseconds and separately tracks a running maximum. The [engine](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/engine.rs#L3396-L3429) copies session state into a review snapshot and restores it on rollback. Session cache write and read also exist at lines 3695 and 3719. None of these proves that a specific reopened queue used the restored answer.

Two clock inputs can still change with no new answers.

- [Cached and fresh queue batches](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/input_batches.py#L306-L393) both recalculate elapsed seconds using integer wall time. They update only cards with an elapsed origin. For new cards this also affects elapsed days. A missing per-card origin cannot identify the shared last answer.
- The [native bridge](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/pylib/rsbridge/lib.rs#L1656-L1695) supplies wall-clock milliseconds to live queries missing a show timestamp. An input cache hit alone cannot guarantee a common scheduling timestamp across calls.

A decision-time comparison must bind both clocks to the same completed answer and state generation. Preserve actual presentation timestamps for live prediction and real time for eligibility guards. Stop before claiming parity across reopen or undo. That needs the answer ID, restored session timestamp, actual input timestamps and generation observed on both sides, including cards without elapsed origins. No app or model ran.

## Partial refresh coverage (DUE-PARTIAL)

At fixed ascending ranks, [candidate selection](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_scores.py#L102-L166) keeps B − p leaders and rotates at most eight adjacent blocks of p = floor(B / 4) cards. The final block may overlap the previous block. Across every rotation, at most B + 7p ranked cards are reachable, plus the current card if distinct. With B = 100 and 1,000 fixed cards that is at most 275 plus the current card. A positive batch below four has no rotating block. There is no finite all-card refresh guarantee from this rotation alone.

| Path | Consequence for the old map |
| --- | --- |
| [Synchronous](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_scores.py#L42-L100) | Copy previous scores and targets. Remove both on a missing candidate score. If a candidate gets a fresh score without a new target, the old target can remain in the merged dictionary. |
| [Asynchronous](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/review_queue.py#L461-L482) | Copy previous scores and targets. Remove a candidate target unless both a fresh score and a target are present. Unselected entries survive both merge paths. |
| [Exact order](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/review_queue.py#L125-L240) | When precomputation is off, this preparation path bypasses candidate work and requests deck inputs without the batch cache. The separate synchronous route falls through to deck scoring if no candidate result exists. |

The score map lookup checks collection and deck configuration. Missing scores or disabled candidate refresh prevent a partial update. Answer count modulo the configured interval controls refresh eligibility. A current asynchronous work generation does not establish that every retained score was calculated in that generation. To verify actual persistence across answers, capture map invalidation, candidate IDs, before and after score and target generations, and the final installation. This is a source-level possibility only. No observed stale score, app change or accuracy claim.

## Live prediction cache isolation (DUE-CACHE)

The [input key](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv_types.py#L89-L123) includes optional show milliseconds. It has no field for a third prediction role. Within one backend the [full prediction writer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv_backend.py#L1450-L1530) fills both the general and Curve maps. The queue cache writer at lines 726–731 updates only the general map. The [asynchronous installer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/review_queue.py#L775-L825) checks backend and state generations. A generation check alone cannot distinguish two roles in the same generation. A hypothetical third scorer sharing that map and key could overwrite the live result.

One detached cpu-heavy [synthetic test](../../scripts/check_due_cache.py). First require an intentional collision under naive sharing. Then isolate the prior scheduling map by role and generation. Enumerate all eight-action orders for three show times including a missing time. Exercise identical keys, different show times, a same-card undo, delayed work issued before the trace and reads of each role. Require 120,960 cases, 60,480 stale rejections, 60,480 current writes and 80,640 reads of restored values. Stop on any unexpected cross-read. The candidate contract assumes atomic actions and a generation change on undo. It excludes native scheduling, card-only lookup fallback, model execution and actual callback races. No deployment claim.

One numerical thread, five minutes reserved, 275-second worker limit. Stop at changed pins, pause, mismatch or timeout. Private due-cache queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, then compare the receipt against pins and counts. No retry.

**Result, December 19.** Shared cache keys reproduced the intended collision. Separate roles passed all 120,960 synthetic cases, rejecting 60,480 stale writes, accepting 60,480 current writes and returning 80,640 restored reads. This assumes identical values for a given role and generation. It does not test conflicting values within a generation or establish desktop behavior.

## Minimum-pull identity (DUE-PULLS)

Check [build 126 gathering](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/gathering.rs#L435-L604) and [deck limits](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/decks/limits.rs#L479-L565) with [invented cards](../../scripts/check_due_pulls.py). Compare a depth-first minimum pass against exhaustive subset selection at each depth. Maximize the number fitting each level, then prefer lower recall and lower card ID. Require identical pulled IDs, final review order, first choice and counts. Check capped review and new counts against the prior capacity projection using the explicit pull set. Do not infer uncapped totals.

One selected root respects both child minima. Each review has a distinct note. In the [AfterReviews merge](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/mod.rs#L555-L594), ordinary reviews come first. New-card priority puts the new card before minimum-only reviews. Without priority the new card comes last. Compare the entire merged queue, including the priority example with new card 8 before pulled card 4. One root new card competes for a review slot before or after minimum pulls. Use Ascending R, target 82%, optional ordinary and exempt reviews, an exempt blocked repeat, tied siblings and a lower score whose spacing may defer it. No steps, learning, pinning, burying, filtered decks or preview. Sweep four due sets, two spacing states, two reservation orders, two input orders, nine child capacities, four positive remaining root capacities and 27 remaining floor combinations. Expect 31,104 cases and three hand-worked examples. Stop on ambiguity or mismatch.

One detached cpu-heavy ticket, one thread, five minutes reserved, 275-second worker limit. No app, model, real inputs or GPU. Keep private due-pulls queue.log and passed.json or STOP. Check terminal history, release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, both source pins, runner and expected counts. Stop on pause, change, error or timeout. No retry.

**Result, December 19.** All 31,104 synthetic configurations and three hand-worked examples agreed on order and capacity. Under new-card priority, the example shows new card 8 before minimum-only card 4, even with AfterReviews. Without that priority, the same example shows reviews 3 and 4 and no new card. This is a source-derived consistency check. It cannot establish native behavior or uncapped counts.

## Small serialized state bytes (STATE-MODULE-BYTES)

Build 126 uses the same [Small layout](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/architecture.rs#L116-L118) for prior Small (SM113), Small Curve (SM195) and session-aware Small (SM205). Checked all three architecture exports. The [runtime](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/engine.rs#L1021-L1028) applies compact six-bit state to card and note only under this policy. The [packed writer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/precision.rs#L390-L450) uses a 19-byte header, 12 length bytes per layer, 66 bytes per shift and a [matrix block](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/lowrank.rs#L85-L164) of 2 + 112 × rank bytes. The other three modules use the [float writer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/engine.rs#L5925-L5975).

| Module | Serialized bytes | Maximum |
|---|---|---:|
| Card | 245 + 224 × card rank | 1,141 |
| Note | 165 + 112 × note rank | 613 |
| Deck | 17,986 | 17,986 |
| Preset | 13,110 | 13,110 |
| Global | 13,110 | 13,110 |

The [invented byte writer](../../scripts/check_small_state_bytes.py) matched all five lengths at stored answer counts 0, 1, 2, 15, 16 and 255, including independent card and note ranks. Missing pairs add no bytes. Asymmetric presence was rejected. With all modules present at maximum default rank four, the two current streams take 92,015 bytes including five pair headers. An extra separate Small stream would add up to 45,960 module bytes per touched snapshot, or 2,757,600 across both sides of 30 single-frame entries. There is no third-stream format here. Batch counts, feature and curve storage, allocator costs and resident memory remain outside this calculation.

## Atomic queue publication (DUE-PUBLISH)

Compare [a proposed publication rule](../../scripts/check_due_publication.py) against a full four-card rebuild on invented scores. Stage four scores and four targets for one answer, generation, deck and timestamp. Require both query clocks to match that answer. Until complete, expose no decision. Keep the true spacing deadline independent. The expected Ascending R order changes from cards 2 and 4 to cards 1, 2 and 4 at that deadline. Verify the entire tuple and all ordered IDs. Stale scores or stale targets alone would each put card 3 first in a naive merge.

Cover all 256 field splits and 24 orders of two current pieces and two delayed pieces. Change answer ID at the same time, generation after rollback, deck, answer timestamp, elapsed origin or show time. Expect 36,864 traces, 73,728 rejections and 552,960 reads, including partial and complete coverage. Also reject missing anchors and malformed fields. This assumes atomic packet handling and trusted tags. No app, real prediction, synchronization timing or deployment claim.

One detached cpu-heavy ticket with one thread, five minutes reserved and a 275-second worker limit. Stop on pause, missing pins, mismatch or timeout. Private due-publish queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, compare source and runner pins and confirm all counters. No retry.

The earlier timestamp example also changes both query clocks. It does not isolate a timestamp-only guard. Malformed examples cover conflicting duplicate fields and invalid indices.

**Result, December 19.** The proposed rule passed 36,864 synthetic traces, rejecting 73,728 stale pieces across 552,960 reads. No incomplete snapshot was exposed. Once complete, the first card switched from 2 to 1 at the spacing deadline with no new score. This establishes consistency under the stated assumptions only.

## Restored review prediction (DUE-RESTORE-ROLE)

Build 126 has two distinct routes after undo.

- [Capture and restore](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv_backend.py#L1509-L1526). Before an answer, the backend saves the most recent Curve cache entry for the card (line 1207). Undo restores that full input and a separate card-only fallback (line 1285). A full prediction populates both maps. The queue cache writer at lines 726–731 writes only the general map.
- [Question presentation](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/reviewer.py#L653-L662). Undo retrieval rebuilds around the restored card. Normal retrieval starts its timer. [Live input construction](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/scheduling_states.py#L208-L232) takes milliseconds from a valid timer on the identical card object. A [full-key Curve hit](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/reviewer_backend.py#L59-L123) wins first. On a miss, a timed presentation discards the fallback. An untimed request can consume the restored prediction and write it into both caches. The retrievability-only branch requests an uncached prediction.
- [Display and logging](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/scheduling_states.py#L110-L184). The scheduling hook checks backend identity and generation before storing the prediction. Card diagnostics and answer metadata use the current card and display generation (lines 757–798 and 1032–1045). If review prediction is enabled, valid recall can reach the [review log prediction cache](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/answering/mod.rs#L546-L557).

A separate scheduling estimator must stay outside the full prediction writer, rollback fallback and reviewer metadata. A general queue write alone does not populate that fallback. Source cannot establish actual callback timing, timestamp presence on every restore or a wrong recorded value. No app or model ran.

## Rollback batch capacity (STATE-BATCH-BOUND)

A normal [reviewer answer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/reviewer_backend.py#L230-L245) creates at most one saved frame. Grade Now can put many frames in a single entry.

1. The [browser](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/browser/browser.py#L1179-L1199) passes its selected card IDs. Selection uses all selected rows. In note mode, [one note can expand to several cards](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/browser/table/state.py#L41-L43).
2. The [operation](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/operations/scheduling.py#L101-L137) materializes the sequence and reconciles once. The [native transaction](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/reviews.rs#L182-L235) loops over those IDs.
3. [Reconciliation](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/mutations.py#L547-L666) deduplicates valid IDs. Lines 787–808 reject duplicate review rows or a mismatched suffix and omit unavailable inputs. The [batch writer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/reviewer_backend.py#L292-L318) builds one tuple of rated inputs. Without an undo counter the tuple is not retained.

For S distinct selected valid cards, successful incremental reconciliation can retain at most S frames. The path has no fixed per-batch frame limit. The 30-entry limit does not give a 30-frame bound. For F total frames the additional Small module payload is at most 91,920 × F bytes under the preceding format assumptions. No allocation or peak memory measurement.

## Float32 eligibility (DUE-F32)

The [idle report](../../scripts/session_pool.py) compares raw scores with Python thresholds. Build 126 [publishes](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_publish.py#L206-L225) both score and valid target as [protobuf floats](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/proto/anki/scheduler.proto#L1103-L1112). The [service](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/service/mod.rs#L105-L124) rejects invalid supplied probabilities. A missing target uses the metadata value. [Eligibility](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/rwkv.rs#L973-L1006) includes equality unless overridden by a review step. Assume spacing is satisfied, no limits or burial and the same configured threshold as metadata.

One [CPU diagnostic](../../scripts/check_due_f32.py) observes the existing report's ordered IDs before reduction. Use all four-card combinations of the nearest float32 to each threshold and its two immediate neighbors. Test 80%, 82% and 85%. Check IDs and first choice against independently enumerated lower and equal groups, including card-ID ties. At 80% and 85% the float32 threshold is above the Python literal. Expect 130 membership differences out of 243 constructed pools, including 30 empty versus nonempty changes and no first change when both sides have a choice. Require 21 additional controls for metadata, overrides, review steps, Python omission and malformed direct targets. Stop at unexplained disagreement. No real predictions, native execution or prevalence estimate. No scoring or change to the report.

One detached cpu-heavy ticket, one thread, five minutes reserved, 275-second worker limit. Stop at changed pins, pause, mismatch or timeout. Private due-f32 queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, compare all five source pins, the runner and all counters. No retry.

Also pin the [probability helper](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv_recall.py#L118-L124) as a fifth read-only source. Scores already use float32 values. These cases isolate threshold rounding and do not test distinct raw scores collapsing to a tie.

**Result, December 19.** All 21 controls passed. At 80% and 85%, converting the target to float32 included cards exactly at the rounded threshold that the Python report omitted. Each threshold produced 65 differing memberships in 81 constructed pools, including 15 empty versus nonempty queues. At 82% all 81 matched. Across the 243 pools the first card always agreed when both queues were nonempty. This isolates a comparison convention. It does not estimate frequency in real decks or change previous results.

## Sibling suppression (DUE-SIBLINGS)

In build 126, [gathering](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/gathering.rs#L62-L82) processes interday learning before ascending reviews and then new cards with minimums disabled. The [note flags](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/burying.rs#L75-L94) incorporate the current preset before returning the previous flags. The [addition check](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/gathering.rs#L920-L975) applies the previous flags. Even a denied sibling can contribute flags that suppress a later card. A card above target bypasses that check. [Display order](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/mod.rs#L723-L754) is separate.

The [synthetic comparison](../../scripts/check_due_siblings.py) uses one selected root, unrestricted child limits, one unrelated ordinary review, two sibling reviews across presets, one sibling new card and at most one interday learning card. No filtering, intraday cards, steps, spacing, minimum pulls, same-day exemptions or pins. New cards count toward the review limit. Hold the target at 82%. Sweep 64 review and new burial flag combinations across three presets, 16 score pairs, three learning cases (absent, same note or different note), five shared limits and four display orders. Interday burial cannot apply to the sole learning card gathered first. Require identical visible IDs, first choice and counts against direct sibling conditions and six hand-worked examples in 61,440 configurations. Stop at unexplained disagreement. No app, real cards or model execution.

One detached cpu-heavy ticket, one thread, five minutes reserved, 275-second worker limit. Stop at changed pins, pause, mismatch or timeout. Private due-siblings queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, compare source pin, runner and both counters. No retry.

**Result, December 19.** All 61,440 synthetic configurations and six worked examples matched on visible IDs, first choice and capped counts. In one example card 2 suppressed review 3. Card 3 still contributed its preset's rule hiding new card 5. Reversing the review order changed the visible list from [2, 4] to [3, 2, 4]. This covers before and after display modes and at most one interday learning card. No native run or frequency estimate.

## Day rollover at a fixed answer (DUE-ROLLOVER)

Build 126 has separate checks for a stale queue and a change of scheduler day.

- **Existing queue.** At the next [queue read](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/mod.rs#L495-L577), a day mismatch discards undo and study queues and unburies cards. [Daily counts](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/decks/counts.rs#L50-L56) return zero studied on a new day. With two daily slots already used and one otherwise due card, a new day can move the available count from zero to one. An unburied second eligible card on a different note could raise it to two, even at unchanged scores.
- **No built queue.** The stale-queue test alone cannot trigger unburying. A [scheduler timing request](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/service/mod.rs#L126-L133) separately [checks the last unburied day](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/bury_and_suspend.rs#L32-L50). Python queue context reads this timing through the scheduler. No fixed wall-clock callback is implied.
- **Delayed results.** [Queue context](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_context.py#L130-L156) includes scheduler day and next rollover. The [installer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/review_queue.py#L725-L750) rejects a changed context. Already installed [score maps](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/collection/rwkv_scores.rs#L657-L680) are filtered by day. The setter assigns the day at write time (lines 525–540). The source does not establish whether a rollover can intervene between the final context check and the write in a real client.

Treat day rollover as a new scheduling context. Compare idle stability within a day with unchanged limits, roster and spacing guards. No runtime observation, claim of a stale install or guarantee of immediate screen refresh.

## Empty queue recovery (DUE-EMPTY)

A zero count needs a coverage check. The build 126 paths below can produce different answers with the same model.

| Condition | Effect visible in source |
|---|---|
| Busy backend in the [synchronous refresh](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/review_queue.py#L941-L1013) | Failure to acquire prediction access returns false without replacing installed scores on this path. |
| Backend unavailable, warmup fails or synchronous scoring throws | The code requests a clear via the [publisher](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_publish.py#L555-L561). Collection identity and setter availability still matter. |
| Successful installation of an empty list | The [native setter](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/collection/rwkv_scores.rs#L310-L322) removes the queue score map. This allows other gathering rules. It does not certify that all candidates exceeded their targets. |
| Missing card in a [candidate refresh](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_scores.py#L56-L98) | A requested card with no returned score loses its score and target. Unrequested cards retain their previous entries. |
| Nonempty but incomplete map | [Review gathering](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/gathering.rs#L124-L224) ranks the supplied scores. [Deck counts](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/decks/counts.rs#L82-L202) can use separate deck maps before the queue map. For a supported nonfiltered scope, ordinary review counts are reset and rebuilt from scored cards with metadata. Missing a due card can therefore look like zero. |

When no card is fetched, the [reviewer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/reviewer.py#L533-L550) checks deferred work before guarded state recovery. Lines 1756–1864 distinguish a deferred callback that requests another card if still current from recovery that requires a successful install. Callback timing and actual retries remain unobserved. To certify a genuine zero, match the candidate IDs to scores and targets, verify current scope and successful installation, then check spacing, burial, learning and available limits. No backend calls or live counters were used.

## Dynamic target fallback (DUE-TARGET-FALLBACK)

[Build 126](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_context.py#L185-L385) resolves targets over the combined input build unless already resolved. It needs a batch API and a valid current Good target. With one such card, a valid single-card response wins. Otherwise the ID batch route is preferred over loading cards. A missing or invalid response leaves a valid input target intact. [Differences up to 0.000001](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_context.py#L451-L501) also preserve the original target.

Ten [fixed-score examples](../../scripts/check_due_target_fallback.py) matched hand-derived target maps and queue orders. Cards 1 and 2 have recall 81% and 83%. Base targets of 80% and 85% admit only card 2. A complete override to 82% and 80% admits only card 1. Returning only the second override leaves neither eligible. The count alone can hide a replacement.

A [candidate merge](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_scores.py#L75-L96) with a fresh score and no valid input target can keep an older target. A full rebuild with no target uses native metadata. A missing provider response alone is different when a valid base exists, because the base then replaces an old override. This assumes both scores exist and the old map is still admissible. No external provider behavior, real fallback frequency or generation change was observed.

## Shown card after refresh (DUE-PIN)

In build 126 an in-scope [current card is reserved before gathering](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/mod.rs#L778-L800). The [reservation](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/builder/mod.rs#L361-L452) can take a charged review slot for a new card or a review now above target. An exempt repeat does not spend that slot. The [rebuilt queue](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/mod.rs#L303-L319) moves the current card to the front. The rebuild response at lines 408–431 contains counts and no card payload. That empty response alone cannot identify the next card.

Compare [ordinary and preserving rebuilds](../../scripts/check_due_pin.py) in a single ordinary deck with one shown card and five other reviews. Use an 82% target, Ascending R, new cards after reviews and counting against the review limit, burial of review and new siblings, no learning, spacing restrictions or minimums. Only cards 1 and 2 can share a note. The shown card is new, a charged review or an exempt same-day repeat. Review scores cover both sides of the target and ties. Check original order, displayed ID, immediate successor, full tail, new and review counts and charged slots against separate score-band calculations. The successor is the second entry in this rebuild, before any future answer. No assertion about which card is shown after another update.

Require 17,010 pairs (seven shown cases, 243 other score assignments, five positive limits, two note arrangements), 34,020 orders and seven worked checks. One detached cpu-heavy ticket, one thread, five minutes reserved, 275-second worker limit. Stop at changed pins, pause, mismatch or timeout. Private due-pin queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, compare source pin, runner and three totals. No retry. Invented values only. No app, real cards or model execution.

Assume a complete review score map and one available new-card slot before charging the shared limit. The current card belongs to the selected deck.

**Result, December 19.** All 17,010 synthetic pairs (34,020 orders) and seven worked cases matched. With two charged slots the ordinary order [2, 3] became [1, 2] when preserving either an above-target review or a new card. An exempt repeat yielded [1, 2, 3]. If the shown review buried sibling 2 the order was [1, 3]. These are entries in one rebuilt queue, before any subsequent answer. No native test was run.

## Recover the last completed answer (DUE-HISTORY)

Use the last timed update actually applied to the session state for the same retained history. A collection-wide maximum review ID and a card's last elapsed-time origin are both insufficient.

- **Incremental.** [The pending answer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/scheduling_states.py#L820-L848) reconstructs show time from the answer timestamp less the logged duration. Lines 988–995 permit a wall-clock fallback for a missing timestamp. The [engine](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/engine.rs#L3633-L3642) updates the session only when it has show time. [Session storage](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/session_inputs.rs#L174-L198) adds nonnegative duration. For normal matching values this recovers the answer millisecond.
- **Cold replay.** [Selection](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/storage/revlog/mod.rs#L796-L852) applies ignored IDs, per-card resets and retention from the latest learning start. The ordered query at lines 891–1020 uses rated rows of types 0 through 5 except type 3 with zero factor. Forget markers are boundaries, not answers. [Replay](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/rwkv/history.rs#L49-L59) uses review ID less duration as show time. With valid nonnegative durations, the answer anchor is the last retained timed row's ID.
- **Order matters.** For invented completed times 12000 then 11000, incremental state stores 11000 as the last answer and 12000 as the running maximum for windows. An ascending replay of both would end at 12000. A reset removing the newer event can leave only 11000. An empty timed prefix has no last answer.

Before binding both scheduling clocks, require matching event identity, application order, retained prefix and reconstructed timestamp. If a timestamp was synthesized, the stored ID differs or the prefix is empty, the source cannot prove a common answer. Do not silently substitute wall time. No real history or desktop session was inspected.

## Full refresh work (STATE-REFRESH)

In build 126, the synchronous [reviewer fallback](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/review_queue.py#L1052) and [browser count](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/deck_counts.py#L657) can both reach [deck scoring](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/queue_scores.py#L417-L452). It resolves targets and visits each input group. A full rebuild requires a value valid at the same answer for every eligible input. The partial refresh bound above does not guarantee that coverage.

For each group of N inputs with H valid hits, M = N − H candidates need inference. Sum these counts separately for each actual rebuild.

- [Resident inputs](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv_backend.py#L865-L939) use one batch call for all M misses if M is positive, zero otherwise.
- [Split requests](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/prediction_batches.py#L68-L111) use ceil(M/B) calls. For retrievability the default 512 becomes B = 2048. A custom size remains unchanged. With 2047, 2048 and 2049 misses the split counts are 1, 1 and 2, while resident counts are 1, 1 and 1. One valid hit among 2049 inputs saves one split call. A backend without either interface cannot supply this path.
- [Paired routing](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/runtime.rs#L1354-L1374) uses Instant alone with no blend weight and both streams when blended. In the proposed separate design, the previous Small model (SM113) would score the M scheduling misses. An uncached question for one shown card would add one current Small (SM205) live query. Different roles cannot share scores by card ID alone. All participating states still need true updates.

These counts stop at the request interface. They exclude target preparation, background overlap and model-internal batching. They provide no latency measurement.

## Fallback persistence (STATE-REOPEN)

Build 126 has no third snapshot stream for previous Small (SM113). [Paired bytes and chunk IDs](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/paired.rs#L15-L41) divide the payload between Curve and Instant. The [snapshot writer](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/runtime.rs#L1606-L1621) passes just those two owners. The current Small pair (SM195 and SM205) cannot supply a previous Small state by matching dimensions alone.

1. [Metadata validation](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/cache_metadata.py#L369-L402) checks collection, model key, preset semantics, replay configuration and history fields. The legacy embedded-model compatibility path at lines 722–751 accepts filename and size under specific conditions. That exception provides no independent identity proof for a third model.
2. [Prefix validation](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/cache_metadata.py#L472-L515) accounts for ignored IDs, replay key, last ID, count and ordered history hash. Equal last IDs alone cannot authorize reuse.
3. [File-backed restoration](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/qt/aqt/rwkv/cache_read.py#L1304-L1331) checks snapshot ID, hash and replay key, then applies bounded deltas and requires matching final ID, count and hash.

A separate scorer would need its own verified model and prefix before applying a suffix. Without such a checkpoint it would require replay from the beginning of the retained history. Suppress mixed scores until all streams agree on the prefix and answer clock. This is a source review only. No desktop restart, cache migration or persistence change was attempted.

## Stable queue requirements (DUE-CONTRACT)

**December 20 source review.** For the same-model option, reuse one authenticated Curve and Instant state pair. This avoids a third recurrent state. It still requires a separate scheduling result tied to the last completed answer. Keep question-time prediction, answer logging and the restored prediction fallback isolated from that result. A previous Small scorer would require its [own checkpoint or replay](#fallback-persistence-state-reopen).

Before comparing the reviewer with the deck browser, resolve the [same deck scope](#deck-browser-and-reviewer-counts-due-scope), settings, counters, spacing and generation. Compare eligible card IDs, capped available count and uncapped count separately. Compare the first choice and Ascending R order on the same eligible set where observable. A parent count can differ from the sum of child counts.

| Transition | Required behavior for both consumers | Minimum evidence still needed |
| --- | --- | --- |
| Answer | Use the [last retained timed update](#recover-the-last-completed-answer-due-history), including repeats. Bind elapsed time and query time to that answer for scheduling. Keep actual show time for live prediction. | Expose answer ID, generation and both resolved input clocks per scope. An empty timed prefix has no verified anchor. |
| Idle timer | Hold scheduling scores and targets at their common generation. Apply actual spacing, learning and day deadlines on reads. Allow a count or first choice to change for those reasons. | Record the [triggering deadline](#timer-driven-queue-refresh-due-deadlines) and before/after eligible IDs. A read predicate alone does not establish a redraw. |
| Undo | Invalidate abandoned work, restore the retained prefix and issue a new generation even at the same timestamp. Prevent scheduling values from reaching the [card-only prediction fallback](#restored-review-prediction-due-restore-role). | Observe restored answer, prediction role, card identity and live timer at the cache read and answer writer. |
| Reopen | Check paired model identity, replay key, ordered prefix hash, count and deltas. Rebuild when they disagree. Do not infer identity from the final timestamp. | Compare the cold and incremental anchors, session state and query clocks after replay, including missing per-card origins. |
| Delayed completion | Install scores and targets [together](#atomic-queue-publication-due-publish) for the same scope and generation. Reject late pieces. Preserve an already shown card. | Record request, install and display generations. An ordinary [deferred refresh](#background-refresh-due-async) after answer N may first affect choice N+2. Verify which snapshot each consumer read. |

The synthetic publication test assumed atomic installation. The existing build 126 source traces cannot show runtime callback order, actual cache roles or cross-view parity. Stop at that evidence boundary. No new fixtures, app execution, app change or release recommendation.

## Queue candidate identities (DUE-ROSTER)

Run the [four-card check](../../scripts/check_due_roster.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/due-roster/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, two source pins, queue history and release. Stop on pause, discrepancy, missed control, source drift or timeout. No retry.

At a fixed answer and deck after the spacing deadline, bind each fragment to the full candidate set. Compare two invented rosters at a fixed 82% target and at varying card targets. Independently permute four scores, four targets and the four two-card deliveries. Compare all 55,296 completions with full rebuilds. Require 16 missing-fragment holds, 96 rejected offers and one rejected duplicate roster. At 82%, replacing card 42 with card 65 must preserve three eligible cards but change the first choice from 42 to 17. A positional merge would choose 65. This synthetic contract assumes a trusted roster per fragment. No native calls or desktop parity claim.

**Outcome, December 20.** Queue candidate identities (002867-dueroster) matched the full rebuild in all 55,296 invented cases. The check withheld 16 incomplete updates and rejected 96 invalid offers and one duplicate roster. At 82%, the eligible order changed from 42, 17, 23 to 17, 23, 65. Reusing the old scores by position would have selected 65 while still showing three eligible cards. Correctly labeled inputs and trusted roster tags are assumptions. This does not establish app behavior. Receipt SHA256 `b3c051931fd742209466f6069b71183ade8db2209b3efae019cfa341510cfb6e`.

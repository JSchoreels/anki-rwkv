# Instant labels before reduction (SESSION-SELECTOR)

Completed December 19 under 002760-sessionselector. One invented history of 32,791 rows produced 32,787 labeled Instant queries. Processing it as one sample or as two samples cut at 32,768 preserved the packed order and all query keys and grades. The benchmark intersection included 7,287 of 7,288 selected rows. One first review had no Instant query. This is the same history twice, with no model or scoring. Aggregate SHA256 `186689bbb5beba28a7f8a210b0cf91ea60071477ee601b3f509749538fda930d`. No rerun.

The original review number is one-based in input order. Capture it before batch preparation. On a labeled query the target is the current grade, converted to zero-based for loss. An update can instead carry the following review's label. The array collector keeps the last value for each duplicate key per head. Check ordered identity before that reduction and report the benchmark intersection separately. See the [matched comparisons](COMPARISONS.md) for what each denominator supports.

Run the pinned [Small preprocessing path](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/sm31_inputs.py) on invented records only. Use in-memory review, card, deck and time tables. No actual file reads for these inputs. Cover first reviews, all four grades, a deleted card with neighbour substitution, tied times, repeats, a benchmark split and a 32,768-review seam. Check the original one-based review number and grade before and after query insertion and batch preparation, against an independent stream reference.

Extract the Instant selector from the pinned source without running the model. Compare it to the scorer mask. Test the benchmark intersection separately using fabricated values for collection, check the zero-based grade conversion and document duplicate-key behavior. Preserve ordered identity before reducing by key. No model, predictions, checkpoint access or new scoring. This is a label trace only.

One detached CPU-heavy ticket in the private session-selector directory. Use one numerical thread, a five-minute reservation and a 275-second worker limit. Stop on pause, unexpected code, missing identities, mismatches or timeout. Never retry. Verify queue.log against terminal history, exit and lane release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. Check passed.json, source pins, runner and individual receipts, or preserve STOP with the earliest failed stage. Real scoring requires a separate decision.

## Ordered evidence writer (SESSION-EXPORT)

The [writer](../../scripts/session_export.py) accepts one event per source review in the agreed order. Preserve the one-based original review index before packing. Exclude update rows from the Instant predictions. Use an independently authenticated manifest with the Instant and benchmark masks and grade, plus independently counted Instant labels, passing labels and benchmark intersection. Send each selected query’s four logits alongside its event. Write masked rows with null losses. Verify the returned digest and full coverage before using the output. Discard any failed write. Keep row evidence private.

Run `.venv/Scripts/python.exe -B scripts/check_session_export.py`. The two invented histories contain five source rows, four Instant labels, three passes and two benchmark matches. All six chunk boundaries gave the same bytes. Four-grade cross-entropy and clamped binary loss reconstructed the pooled costs and their difference. Two extreme logits exercised the binary clamp. Sixteen malformed inputs or denominators failed without publishing rows. This scalar reference has no scorer integration or device precision guarantee. It cannot admit an evaluation.

## Historical grade cost compatibility (SESSION-LOSS)

Compare the pinned historical Instant loss expressions and pooled grade calculation with the scalar evidence writer. Use only isolated source expressions and invented FP32 logits, two unequal histories, masked rows, passing grades and clamp edges. Verify ordered identity, masks, label counts and sums. Distinguish exact equality from roundoff. Record the first difference including any difference in conditional cost. Stop immediately on a mask, denominator, nonfinite or other incompatible result. For diagnosis use an absolute bound of 0.000002 per label for ordinary values and 0.002 at the binary clamp edge. The latter allows observing how FP32 subtraction near one changes the logarithm. Never adopt those bounds as scorer parity or promotion gates.

One detached CPU-heavy ticket under Factory Log, five-minute reservation and 275-second worker limit. One numerical thread. Check the pinned preprocessing revision and writer identity. No model import, real data, GPU or evaluation. No retries. Verify release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, history, the private session-loss queue.log, source pins and passed.json or STOP. A passed collection can still report a numerical discrepancy.

## Restore original query order (SESSION-UNPACK)

Use three distinct invented histories of 1,031, 607 and 311 reviews and the pinned preprocessing revision. Split at 512, pack unequal chunks from different histories in changed order, and test the original one-based ordinals, label masks, benchmark intersections, review grades and padding. Give every eligible position an invented logit token tied to its source identity. Retain every original event in manifest order, with no prediction for updates, first reviews or padding. Compare the ordered writer output byte for byte with the independently assembled source manifest. Reject duplicate or missing queries, incorrect history or grade, update contamination and nonempty padding. Stop at an unaccounted identity. No score, model, real example or GPU.

Reserve one detached CPU-heavy ticket for five minutes with a 275-second worker limit and one numerical thread. Check the source, writer, and runner hashes. Preserve all receipts and STOP. Never retry. Verify actual release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, terminal history, private session-unpack queue.log and passed.json or failure record.

### Grade cost outcome (SESSION-LOSS)

Grade cost compatibility (002770-sessionloss) exited successfully after 2.6 seconds. Seven synthetic labels from two unequal histories included four passes, four benchmark matches and three clamp cases. Source identities and masks matched. On ordinary rows the largest absolute difference was 1.15 × 10⁻⁷. The first difference was four-grade cross-entropy on the first review.

| Historical FP32 minus scalar, summed on all seven labels | Difference |
| --- | ---: |
| Four-grade cross-entropy | +0.000007302 |
| Binary loss | −0.001357698 |
| Conditional cost, four-grade minus binary | +0.001365000 |

On the extreme Again example the FP32 upper clamp is 0.9999899864. The binary log term changed by −0.001357396, and four-grade rounding added 0.000001450. Together they changed that row’s conditional cost by +0.001358846. The difference is within the diagnostic bound, but exact equality failed. Keep the historical reductions and preserve their original totals before aggregation. No real predictions, uncertainty estimate or model comparison. Receipt SHA256 `2b7eab2b8535fc1df9596ad87fe6ae083c4f6177accba0eb7c56bb006b9764f1`. No rerun.

### Original order verified (SESSION-UNPACK)

Ordered evidence (002772-sessionunpack) finished in 3.6 seconds. Six chunks from 1,949 invented events restored 1,937 labels, 1,453 passing answers and 435 benchmark matches. All 2,242 padding slots stayed empty. The [unpacker](../../scripts/session_unpack.py) reproduced the independently assembled original bytes, SHA256 `cfad9b2af80fc355beb87d9bc5909a32e0c9597122637da475dd51c92e815d95`. Ten faults were rejected. No real predictions or accuracy measurement. Preserve receipt `7eda3d58b81834daf5777deb300c57e4ed52c2a7c471da1c21256ebf98c92df2` and do not replay.

### Preserve original grade reductions (SESSION-COST)

One detached CPU-heavy check with three new invented histories of 17, 39 and 73 records. Use the same isolated historical expressions as the grade cost comparison. [Preserve](../../scripts/session_cost.py) every selected pair of FP32 losses and the original per-history means and denominators through serialization. Verify the trusted payload digest, ordered event manifest, masks, grades, upper and lower clamps, and exact historical pooled grade and conditional sums. Demonstrate where summing the stored individual losses diverges. Reject nine corruptions per history. This verifies transport against trusted inputs only. No scoring, actual models, GPU, private data or real users.

Reserve five minutes, one numerical thread and 275 seconds for the child. Stop at pause, a changed source, timeout, unaccounted identity, cost mismatch or a missed fault. Inspect the private session-cost queue.log and passed.json or STOP. Confirm terminal history and release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Original grade totals verified (SESSION-COST)

Preserve grade reductions (002774-sessioncost) exited successfully in 2.8 seconds and released the CPU lane. All 87 selected labels, including 65 passes, retained their exact cost pairs and original reductions. The historical pooled sums were 717.3476476669312 for grade loss and 583.0230550765991 for grade minus binary loss. Adding individual losses across the three histories shifted the grade sum by −0.0000377521 and the binary sum by +0.0000014678. Keep the original history reductions. All 27 faults were rejected. Receipt SHA256 `2d5a8776bdbaf99f5bd806cbb6cd7f6b26932a9916c20485ca7d9c5bbc56d576`. This was a transport check with the same arm in both report positions. Preserve it without rerunning.

### Effective card and note formats (SESSION-SLOTS)

Use one CPU thread on fabricated slots with the [isolated configuration check](../../scripts/check_session_slots.py). Pin the four historical sources at `7b7a86c7`. Select the eager dispatch branch with inert replacements for state updates, factorization and quantizers. No CUDA, model weights, real records, scoring or timing. Run the two format descriptors sequentially with 17 stored writes and two skips per slot. Require slots 0 and 2, factor limits 31 and 127 respectively by format, rank two at write 15 and four at 16, eight-bit previous-review shifts and empty state between formats. Reject fused shift, missing slots, residual bindings and wrong factors. This only tests route selection.

Reserve five minutes for one detached CPU-heavy ticket with a 275-second worker limit. Stop on pause, changed inputs, bypass, any mismatch or timeout. Preserve the private session-slots queue.log, passed.json or STOP. Verify ticket exit and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Card and note routes verified (SESSION-SLOTS)

Card and note formats (002776-sessionslots) exited cleanly in 3.9 seconds. Both card and note slots switched from rank two to rank four at the sixteenth stored write. Two skips left the write count unchanged. Six-bit and eight-bit factor limits were 31 and 127. Both shift roles used eight bits with the FP16 scale flag and bindings cleared between formats. Six faults were rejected. Receipt SHA256 `73683f4e347c4f10606f52b7ad75220f2c9551a444464c1e638517f544577daa`. This was a synthetic eager dispatch check. It cannot certify numerical parity, trained weights or actual inference. Preserve the receipt without rerunning.

### Assemble paired recall evidence (SESSION-JOIN)

Exercise a one-pass join on three invented histories of 31, 513 and 32,769 events. The longest crosses the carry boundary. Use an independent source manifest and two ordered streams of fabricated FP32 probabilities. Keep all Instant grades and the benchmark intersection distinct from the known-card paired endpoint. Count new cards, overlap, missing clocks and non-benchmark or unlabeled rows separately. Preserve the metadata substitution flag, including paired counts with and without those rows. Excluded events still update the known-card prefix. Match a separate small endpoint reference, independently accumulated denominators and exact paired bytes across the final seam. Reject changed labels, keys, masks, clocks, substitutions, endpoints, probabilities, duplicates, omissions and denominator drift. No real roster, scoring, cost arithmetic, GPU or model.

One detached CPU-heavy ticket, one thread, five minutes reserved and a 275-second worker limit. Stop at pause, a changed source, timeout, mismatch or a missed fault. Preserve private session-join queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Paired evidence outcome (SESSION-JOIN)

Paired recall evidence (002778-sessionjoin) exited successfully after 2.2 seconds. All five source pins and the runner matched. An independent reconstruction of the [joined stream](../../scripts/session_join.py) matched SHA256 `e38cae192aa367dc239a0e8898bd8557f4fc9e190bc2a7050d833c1c662f1356`. The 33,313 invented events included 30,287 labeled queries, 22,715 passes and 27,258 benchmark matches. The known-card comparison retained 21,188 pairs, including 18,162 without metadata substitution. It excluded 21 new cards and 3,026 rows each for missing labels, non-benchmark rows, unknown shows and overlap. All 26 injected faults were rejected. Crossing ordinal 32,768 verified event identity only. No recurrent state or model was evaluated. Preserve receipt `8f9e6152035558062b1df6bb851a8a7294762db105aafd0d2cc9285aeba05182` without rerunning.

### Paired grade limits (SESSION-GRADE)

One detached CPU-heavy check with two distinct, independently pinned synthetic arms, two and eight labeled events per history and masked positions. The [reader](../../scripts/session_grade.py) must restore original totals against trusted manifests. Compare both pooled sums and displayed changes to the isolated [historical report](https://github.com/JSchoreels/anki-rwkv/blob/164ceed2/artifacts/small-model/sm226/sm226_report.py#L99-L138) and independent exact totals. Test strict four-grade and conditional deterioration limits (0.5% and 1%) at equality, just below, just above and in opposite directions. A rounded percentage cannot decide equality. Reject swaps, altered grades, masks, totals, missing histories and nonpositive reference sums. This checks gate arithmetic only. No scoring, protocol selection or GPU use.

Reserve five minutes, one numerical thread and a 275-second worker limit. Stop on pause, changed sources, mismatched totals, missed faults or timeout. Preserve private session-grade queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Paired query adapter (SESSION-ADAPTER)

Use one synthetic prefix of six completed updates, four cards including two sharing a note, two decks and two presets. Compare two known cards including flagged substituted metadata at zero gap, five seconds and a 30-minute reset with day rollover. Bind the real historical identity and day encoding expression at `7b7a86c7`, the pinned live and preceding-answer builders and all six approved feature masks through the point where the encoder receives its input. Use fixed sentinels for completed update vectors and capture the masked inputs before model computation. No model weights, real histories, prediction, device or application changes.

The [adapter](../../scripts/session_adapter.py) must preserve the identity block, every completed update and the substitution flag. Reject metadata drift for all six fields. Check day and session features at their own clocks and reject unaccounted changes. The [fixture](../../scripts/check_session_adapter.py) covers 36 arm and clock cases. Stop at any unexpected difference, missed fault, source change, pause or timeout. This tests adapter inputs only. Recurrent updates and prediction parity remain unverified.

One detached CPU-heavy ticket, one numerical thread, five minutes reserved, 275-second worker limit. Verify terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. Preserve private session-adapter queue.log, passed.json or STOP. No retry.

### Paired grade limits outcome (SESSION-GRADE)

Paired grade limits (002780-sessiongrade) exited cleanly in 1.6 seconds. The five synthetic comparisons matched the historical percentages and independent pooled totals. Both strict limits rejected exact equality (0.5% for all four grades, 1% for the conditional component). Both passed just below and failed just above. The two opposite-direction cases each failed the deteriorating component alone. All ten injected faults were rejected. Use full-precision sums when deciding the limits. This confirms arithmetic only. Preserve receipt `c75a86e7a86d8e72cec98cbe120e8512bdf5a4a2a28cbb960fcfed6cc73bff38` without rerunning.

### Paired query input outcome (SESSION-ADAPTER)

Paired query inputs (002782-sessionadapter) passed 36 synthetic cases and rejected 36 metadata corruptions. At zero delay both inputs matched. At five seconds ordinary elapsed columns 2 through 7 changed across all six masks. Only the gap-enabled Small arms also changed column 24. At reset with day rollover the current day, session history where enabled and ordinary time inputs changed as expected. Entity codes, first days and completed answer sentinels stayed fixed. A change across clocks cannot isolate the gap feature. This single prefix does not establish persistent encoding, recurrent parity or accuracy. Preserve receipt `d5a00e5c8010b065ff5ddba1c23cef19c818f14cd334534b2d193cf8a906f6e4`.

### Paired session report (SESSION-REPORT)

One detached CPU-heavy check with three invented histories in roster order 9, 3, 4. Use two synthetic cells for the primary history comparison. Require trusted per-arm digests, independently specified event identities, masks and population counts. Separate all labeled grade costs, the live benchmark and eligible known-card scheduling pairs. Include substitutions and a single-class history. Check equal-history losses, paired live resampling (2,000 fixture draws), pooled grade arithmetic and within-history AUC. Reject coverage changes, arm swaps and attempted verdicts. The [reader](../../scripts/session_report.py) and [fixture](../../scripts/check_session_report.py) use invented evidence only. No weights, data files, device, model scoring, calibration choice or promotion.

One numerical thread, five minutes reserved, 275-second worker limit. Stop on pause, unexpected evidence, missed faults, changed source or timeout. Preserve private session-report queue.log, passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Persistent identity encoding (SESSION-ID)

Use the [frozen prefix](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/prefix.py) with the historical encoder at `7b7a86c7` and invented entities only. The [check](../../scripts/check_session_identity.py) keeps the same three-answer warm-up, then adds five answers under four combinations of chunking and query order. Keep distinct card, note, deck and preset relationships. Require unchanged codes for past answers, first days and calendar phases. Unknown entity probes must leave no trace before an answer. Verify both clocks on known cards. Stop on mutation or unexplained differences. No scoring, study data, model, GPU or application changes.

One detached CPU-heavy ticket, one numerical thread, five minutes reserved, 275-second worker limit. Stop on pause, changed source, timeout or mismatch. Preserve private session-id queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Paired session report outcome (SESSION-REPORT)

The paired report (002784-sessionreport) retained 12 labeled queries including nine passes, nine live benchmark rows and six known-card pairs including three substitutions. The two AUC calculations excluded the same single-class history and gave opposite changes as designed. All 11 injected faults were rejected. Receipt `c15b332eeaf1d3201fe078186f39e4fa5bd1ac8e979483be42b84868e0b9f489` is final.

The invented grade and recall streams were pinned independently. A control probability of 0.5 coexisted with a binary cost of 0.75 even though the corresponding loss is about 0.6931. The check proves separate population arithmetic only. Require a common source and per-query consistency before interpreting joint evidence. The current reader also discards substitution flags after counting and the small-test AUC oracle enumerates every pair. Keep these limitations visible until addressed. No real prediction, accuracy or policy conclusion.

### Live cost consistency (SESSION-LINK)

One detached CPU-heavy check with two invented logit sequences of seven and thirteen rows. The [fixture](../../scripts/check_session_link.py) runs isolated, pinned historical CPU expressions and compares every labeled probability and both costs against the same source, including labels outside the live benchmark. Require both clamp extremes, exact FP32 per-query agreement and the original masked reductions. Inject nine corruptions per history including inconsistent but re-pinned cost packets, a changed source, invalid clipping and altered non-benchmark rows. This tests single-batch synthetic consistency only. No weights, real histories, scoring admission or device work.

One numerical thread, five minutes reserved, 275-second worker limit. Stop at a changed pin, mismatched cost, missed fault, timeout or pause. Preserve private session-link queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Persistent identity outcome (SESSION-ID)

Persistent encoding (002786-sessionidentity) preserved past identity bytes, first days and calendar phases through five updates under four schedules. Unknown entity probes left dictionaries unchanged. This check covered synthetic, sequential, in-memory state copies. Batch execution, disk restoration, recurrent prediction and metadata provenance remain unverified. Receipt `86cb904de8d67a84758fe4970fd8f19571644e727baa2553b9240b7fa879cf44` is final.

### Scalable paired discrimination (SESSION-AUC-SCALE)

One detached CPU-heavy check with a [sorted rank reader](../../scripts/session_auc.py) and [invented inputs](../../scripts/check_session_auc_scale.py). Compare both endpoints to the exhaustive oracle on unequal histories in order 9, 3 and 4. Require the same ties, single-class exclusions, concordance counts and equal-history change. Reject 16 unmatched or invalid cases. In a separate constructed 200,000-row history, require exactly ten billion pairs, with five billion tied and five billion concordant on the candidate. AUC must be 0.5 and 0.75. Never call the exhaustive oracle on the long history. No measured predictions, scoring admission or speed claims.

One thread, five minutes reserved and 275-second worker limit. Stop at any mismatch, missed fault, source change, pause or timeout. Preserve private session-auc-scale queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Live cost consistency outcome (SESSION-LINK)

Live cost consistency (002788-sessionlink) failed at the [fixture precondition](../../scripts/check_session_link.py#L80). With a logit of −90 the first probability is about 1.75 × 10⁻⁴⁰, which FP32 can represent as a subnormal value. Requiring exact zero was incorrect. The worker exited 1 after the first positive comparison, before fault injection and pooled verification. Preserve STOP and the original log. No retry. No consistency or model verdict. A future separately admitted test would need to check the clipped endpoints independently of the raw tails and retain every original cost and corruption check.

### Metadata provenance (SESSION-META)

Use one synthetic CPU-heavy ticket. The [fixture](../../scripts/check_session_meta.py) isolates the historical metadata join and neighbour substitution at `7b7a86c7` with invented tables only. Capture all three missing flags before clearing them. Preserve the reason for each substitution separately from the input IDs. Test six reviews, two shared-note cards, a missing card, a missing preset, a nearest-neighbour tie, repeated queries and a later answer. A closer unreviewed card in a changed export is a negative control. It should change the deck and preset on exactly two earlier rows and bar causal admission. Reject that comparison, altered flags, truncated coverage and changed provenance. Stop on any other drift. The fixture isolates logic with exact placeholder-bearing identifiers. It does not evaluate export storage types or establish which metadata was available in a real session.

One numerical thread, five minutes reserved and a 275-second worker limit. Stop at changed pins, pause, mismatch or timeout. Preserve private session-meta queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry. No actual metadata, weights, scoring or application changes.

### Scalable paired discrimination outcome (SESSION-AUC-SCALE)

Scalable paired discrimination (002790-sessionaucscale) passed the exhaustive comparison for both clocks on small invented histories and rejected all 16 invalid cases. In a separate constructed history, 100,000 remembered and 100,000 forgotten cards formed ten billion pairs. The reader counted ten billion ties for the control and five billion ties plus five billion concordant pairs for the candidate. AUC matched the designed values of 0.50 and 0.75. This verifies counting and tie handling only. No measured model or timing comparison. Preserve receipt `24963fc4d9b1d467c020178bf76363c5a6d17bb781aa12eb995c859ce88ed6fc` without replay.

### Batched entity codes (SESSION-ID-BATCH)

One detached CPU-heavy check with a [batch reader](../../scripts/session_identity_batch.py) and [synthetic comparison](../../scripts/check_session_identity_batch.py). Use independent lookup maps for card, note, deck and preset IDs. Reuse the pinned scalar prefix implementation and the historical day periods. Compare all 68 identity and day features byte for byte over three prefixes, both probe orders and four chunk sizes. Include repeated cards, shared notes across decks, distinct presets, an ID shared across namespaces and first days that differ from query days. Hold the original five probes fixed through both prefix extensions. Only completed answers may extend the dictionaries. Reject unknown, mutated, empty or pre-first-day queries. Stop at any unexplained byte or state change. No real data, weights, scoring, time comparison or inference about the historical availability of the supplied identifiers.

One numerical thread, five minutes reserved, 275-second worker limit. Stop at changed pins, pause, mismatch or timeout. Preserve private session-id-batch queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry.

### Metadata provenance outcome (SESSION-META)

Metadata provenance (002793-sessionmeta) exited cleanly. The historical replacement rule changed the deck and preset on reviews 2 and 5 of the same missing card after a closer, unreviewed card appeared in the invented export. Adding a later answer alone left all earlier rows unchanged. Two other reviews lacked only a preset. All four incompatible comparisons were rejected.

Preserve the original missing-field flags before substitution. An export-derived neighbour cannot establish which deck or preset was available at an earlier answer. Keep causal interpretation closed without independent evidence. These six synthetic reviews establish a mechanism only. Real prevalence and impact on model accuracy remain unknown. Preserve receipt `ee40b10e3d2302c5a15c4582ae3196a1e7168d6ac9ebdb35d17a0861c28a6aaf`.

### Paired idle scheduling report (SESSION-POOL)

One detached CPU-heavy check with three invented histories and [paired idle traces](../../scripts/session_pool.py). Hold each prefix and roster fixed. Compare two synthetic score streams over 19 clocks from zero through the 30-minute reset at 82%, then 80% and 85%. Use raw ascending recall with card ID for ties, equality eligible. Compare moving and frozen scores both with and without the [guard reference](../../scripts/check_session_guards.py). Apply guards to the threshold-selected pool with no shown card, lookahead or new answer. This is a diagnostic ordering of operations, without native scheduler or queue parity claims.

The [fixture](../../scripts/check_session_pool.py) must agree with the prior two-snapshot oracle on unguarded transitions. Count repeated crossings per card, equal-count replacements, empty-to-nonempty transitions and changes among common cards separately. Leave top-1 undefined on empty sides and top-10 overlap undefined when either side has fewer than ten cards. Require a score-driven reopening at five seconds in one case and an independent timer-driven reopening at 90 seconds in another. Check an additional 4,096-card pool. Reject 12 incompatible inputs including a changed score under the same prefix pin. This checks supplied packet identity, not how the original scores were produced.

Five minutes reserved, one numerical thread and 275-second worker limit. Stop on pause, unexpected discrepancy, missed fault, timeout or changed source. Preserve private session-pool queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No retry. No real histories, scoring, policy change or speed claim.

### Batched entity outcome (SESSION-ID-BATCH)

Batched entity codes (002795-sessionidbatch) matched all 68 identity and day features byte for byte across 24 comparisons covering 168 probe rows. The first five probes stayed fixed through both prefix extensions. All 23 invalid inputs were rejected. This confirms synthetic lookup parity for supplied identities. It cannot establish when those identities were known, or how the model would score them. No timing comparison. Preserve receipt `816f6774c161be0b983b40d9aafb1d7cbab1580a980b50dab39facb56698010b`.

### Paired idle scheduling outcome (SESSION-POOL)

The synthetic check (002797-sessionpool) passed. At 82% the count stayed at 12 after 200 ms, yet one card replaced another. The first eligible card changed while the first among common cards stayed the same. Two crossings reversed by 500 ms. Separate fixtures reopened at five seconds from score changes and at 90 seconds from a timer. The reset appeared at 30 minutes. All 12 incompatible inputs were rejected. This verifies reporting on invented inputs only. Preserve receipt `6cc61dd6722f13ec0724e6925b576bdcaba4cd7c2bd7c2c1f8eab25d2cc5032e`.

### Four-cell Small recall collector (SESSION-FACTORIAL)

Run the [synthetic check](../../scripts/check_session_factorial.py) once under cpu-heavy. The [collector](../../scripts/session_factorial.py) receives the three source histories in roster order 91, 3, 56. Check each ordered mask and separately pinned control, history, gap and combined packet. Require every labeled live Instant query, including those outside the benchmark. Reduce only the intersection, with 7, 12 and 22,471 reviews respectively. Match four equal-history means and six contrasts against the full ordinal reference including 2,000 joint draws with seed 41. Check 97.5% for history and 95% for secondary contrasts. These are fixture settings only. Reject 23 corruptions. Packet digests detect changes after pinning. They cannot establish original model identity.

One CPU thread, five minutes reserved, 275-second worker limit. Stop on pause, discrepancy, missed fault, timeout or source change. No retry. Preserve private session-factorial queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, then compare the receipt with the source pins and counts above. No training, grade merge, model scoring, real roster or verdict.

### Four-cell recall outcome (SESSION-FACTORIAL)

The [Small collector](../../scripts/session_factorial.py) matched the full-table reference on three synthetic histories with 7, 12 and 22,471 included reviews (002799-sessionfactorial). All six contrasts agreed over 2,000 shared draws. All 23 faulty comparisons stopped. The references share contrast and interval helpers, so agreement checks pairing and reduction only. No model result or scoring decision. Preserve receipt `8dbe0ce8c193aabd3a78f9dd0658fcf0ebb04dee3d9ff29d148075659639d16a`.

### Prior metadata (SESSION-META-PREFIX)

One detached cpu-heavy [synthetic check](../../scripts/check_session_meta_prefix.py). Compare every completed update against a fixed identity, missing flags and 98 single-precision sentinels. An assignment needs a matching stamp available by that update. Its first possible effect via shared state is the following query. Report that uncertainty for every later row, without predicting its effect. Preserve the three paired indices 3, 8 and 9 across nine invented updates. Reject causal use for each missing or late stamp, even if the update was excluded. Missing proof on updates 4 and 6 must flag both later paired rows 8 and 9. Require 25 rejections including six structural faults. This tests the prefix rule only. It cannot authenticate original metadata, establish current query availability or demonstrate a numerical model effect.

One numerical thread, five minutes reserved, 275-second worker limit. Stop on pause, discrepancy, missed fault, timeout or source change. No retry. Preserve private session-meta-prefix queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, then compare the receipt against source pins and counts above. No imputation, model execution, real histories or policy change.

### Prior metadata outcome (SESSION-META-PREFIX)

The synthetic trace (002801-sessionmetaprefix) preserved all three paired rows across 18 individual variants and rejected 25 faults. When evidence was missing on excluded updates 4 and 6, the uncertainty extended from update 5 through 9, including paired rows 8 and 9. Keep the descriptive denominator intact and withhold causal interpretation. This checks an inherited uncertainty rule only. Preserve receipt `079db92279d31065f055797aa6d3bd78b1f82ae66e6e206b9a6a71228186708c`.

### Restored identities (SESSION-ID-RESTORE)

Run the [synthetic restore check](../../scripts/check_session_restore.py) once under cpu-heavy. Use the same pinned prefix and CPU encoder as the identity check. Serialize exact ordered tables, phases, first days and prefix rows before and after the first appearance of a new card. Send the two JSON checkpoints to a fresh interpreter, with parent digests checked separately. Compare against replay from warm-up. Roll back to the earlier checkpoint, branch for three updates and verify that the undone card first appears on day 11 instead of day 8. Require exact agreement on five complete states and 32 vectors of 68 values. Reject nine faults including stale context, changed seed, truncation and lossy or reordered 64-bit IDs.

One detached ticket, one numerical thread, five minutes reserved, 275-second worker limit including a 160-second subprocess limit. Stop at changed pins, pause, mismatch, missed rejection or timeout. Preserve private session-id-restore queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, then compare the receipt against pins and counts above. No retry. This covers invented identity state only. It excludes production persistence, model states, app changes, real histories, scoring and timing.

### Restored identities outcome (SESSION-ID-RESTORE)

The fresh interpreter reproduced all five synthetic states and 32 vectors of 68 features (002803-sessionidrestore). After rolling back the first appearance on day 8 and taking a different branch, the first day for that card was 11. Nine faulty checkpoints or contexts were rejected. This covers the fixture format and identity encoder only. Preserve receipt `7df0f0baa01b3b38673482ec471c1216622f7d1f3ba63bd12fba48971a14c025`.

### Stream paired recall rankings (SESSION-RANK-STREAM)

One detached cpu-heavy [synthetic check](../../scripts/check_session_rank_stream.py) of the [history reader](../../scripts/session_rank_stream.py). Consume two pinned joined streams in roster order 9, 3, 4, 5. Retain the source masks and endpoint keys. Compare the 14 live and 10 boundary rows to the exhaustive oracle, including tie counts, unequal history lengths and rank differences hidden by clipping. Give each included history equal weight. Exclude single-class histories 4 at question time and 4 and 5 at the preceding answer. Reject 21 invalid cases, including no defined AUC and altered re-pinned records. Check a separate 65,536-row paired history with 1,073,741,824 boundary pairs analytically. No exhaustive comparison on that block.

One numerical thread, five minutes reserved, 275-second worker limit. Stop at changed pins, pause, mismatch, missed rejection or timeout. Preserve private session-rank-stream queue.log and passed.json or STOP. Confirm terminal history and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, then compare the receipt against pins and counts above. No retry. No grade merge, model scoring, real roster or scheduling verdict.

### Stream paired recall rankings outcome (SESSION-RANK-STREAM)

Paired rankings (002805-sessionrankstream) matched exhaustive comparisons across 14 live and ten boundary rows in four invented histories. The separate large case counted 1,073,741,824 boundary pairs. All 21 faulty cases stopped. This reader trusts the supplied eligibility flags and holds one history for sorting. It does not establish a model result or constant memory usage. Preserve receipt `2095f848282e32dd799bd88d684edfd5c96167b4800d7c7e92dd7e74f6324dbc`.

### Deleted card metadata precision (SESSION-META-DTYPE)

One detached CPU reservation, single thread, at most five minutes. Run the [integer join check](../../scripts/check_session_meta_dtype.py) once. Use the join and grouping statements at trainer revision 5bacb654 with six invented rows. The two known cards share note 1. Two adjacent missing cards each occur twice and require distinct placeholder offsets 150 and 151. Check the nullable integer control first, with three total groups and zero-based lookup positions [1, 4] and [2, 5] for the missing cards. Repeat on ordinary signed integer columns and compare as exact integers.

Report the joined types, offsets, group count and lookups. Reject a lossy schema and stop there. A failed control, unsupported type or inconsistent lookup stops the check without retry. A successful diagnostic may identify a rejected schema. No inference about exported types, affected histories or trained accuracy. No real tables, model, GPU, fixes or new scoring.

**Outcome, December 20.** Deleted card precision (002819-sessionmetadtype) finished with exit 0. The private runbook is `artifacts/factory-page/codex/session-meta-dtype/fixtures.py`. The same directory holds `queue.log` with the ticket and exit and `passed.json` with receipt SHA256 `4289e5d288c0bc5c5784511b70092ac959d1730175c0a034112bb580d8359587`. Check the ticket against queue history and compare the receipt's SHA256, script and source pins. Do not rerun.

With pandas 3.0.6 and NumPy 2.5.4, ordinary int64 columns became float64 after the left join. Both placeholder offsets rounded to 133 and the missing cards shared positions [1, 2, 4, 5]. Nullable Int64 kept offsets 150 and 151 and the two separate lookups. Reject the lossy schema for identity checks. This six-row example does not identify the schema or frequency in training data.

### Review clock identity (SESSION-TIME-JOIN)

Run the [pinned clock join](../../scripts/check_session_time_join.py) once with invented tables only. The private runbook `artifacts/factory-page/codex/session-time-join/fixtures.py` records the generated ticket and terminal status in `queue.log` and the outcome with source and runner pins in `passed.json` in that directory. Check queue history against those files. One detached cpu-heavy reservation, one thread, five minutes including a 275-second worker limit. Stop on pause, unexpected error, drift or timeout. No retry.

Four events have sparse indices, identical grades and durations, three distinct cards and four distinct times. Compare every permutation of physical order against every index assignment. Expect 24 safe reorderings and 552 misassignments accepted by the historical check. In 24 of those misassignments even card IDs agree. Require independent synthetic event identity to separate them, reject missing identity and verify five structural or value faults. Do not infer errors in actual exports or derive a scoring clock from unverified identity.

**Outcome, December 20.** Review clock identity (002821-sessiontimejoin) passed its controls. Receipt SHA256 `40b8f585ed13fdefdf5b4b0eb47f49cf32a2928c5d6dfc786992149c16edc35f`. All 24 order-only permutations aligned. The historical index, grade and duration checks accepted 552 deliberately reassigned timestamp arrangements. In 24, even the card sequence matched because the same card occurred twice. All five structural or value faults were rejected. Require an independently preserved event key before trusting the alignment. These arrangements are constructed examples and do not estimate the error rate of any export.

### Exact metadata joins (SESSION-META-EXACT)

Run the [isolated integer reference](../../scripts/check_session_meta_exact.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-meta-exact/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy, unsupported type or timeout. No retry.

Compare 720 permutations of six invented card IDs plus two repeats per order against an independent literal table. Require all 5,760 rows, their missing flags, order and all four group lookups to match. The two adjacent missing cards must preserve distinct note keys while sharing the missing deck and preset. Include a known shared note, a missing preset, a key above 2^53 and the highest safe generated note. Require 13 rejections including float inputs, overflow, ambiguous keys and reserved collisions. No export reader, training, scoring or change to the active jobs. A pass cannot detect floats already recast to integers upstream.

**Outcome, December 20.** Exact metadata joins (002823-sessionmetaexact) matched the literal reference on all 5,760 rows across 720 orders. Separate missing notes, shared groups, order and flags survived both joins. All 13 unsafe cases were rejected. Receipt SHA256 `ea35fecc6b86896165180cf0570d247ebfdeba79bb880b4342580245b048ef2b`. This isolated reference does not establish how real metadata was stored or whether any earlier rounding occurred. No trainer change.

### Reader eligibility (SESSION-META-ADMIT)

Run the [independent reader check](../../scripts/check_session_meta_admit.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-meta-admit/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy, unsupported type or timeout. No retry.

Use temporary invented Parquet partitions and the reader and join at trainer revision 5bacb654. Separate two users sharing a card ID. Require two schema-preserving empty results for a third user. Record stored, read and joined types. The complete three-row control must preserve all identities. Test five rows including two adjacent missing cards against independent literal truth. Reject that path if a key changes or an integer widens. Reject four deliberately corrupted metadata tables including a rounded key recast to an integer. A negative schema finding is a valid diagnostic. No production exports or weights, no scoring, no repair.

**Outcome, December 20.** Reader eligibility (002825-sessionmetaadmit) verified eight invented Parquet schemas with PyArrow 26.0.0 and pandas 3.0.6. Reading the requested partition preserved signed 64-bit keys despite conflicting metadata in another partition. Both empty-table checks passed and all four damaged tables were rejected. Receipt SHA256 `2e9bf8a569fd99870024e2d51bf4a2fe5c662e0470ea4f2146f7604ccd80328a`.

All three complete rows stayed exact. When two cards lacked metadata, note, deck and preset keys widened to float64. Four of five rows lost at least one key, including a known card whose note ID exceeded 2^53. Reject this mixed join for identity-sensitive work. The independent literal map caught a previously rounded integer that its stored type alone would miss. No real data was examined.

### Clock provenance (SESSION-TIME-SOURCE)

Run the [independent event map](../../scripts/check_session_time_source.py) once under the detached cpu-heavy lane, one thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-time-source/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy or timeout. No retry.

Two invented revisions share four retained events and exclude a fifth. Require matching user scope, both row keys, a fixed independent event map, separate card mapping, unchanged review values and checked nonnegative signed 64-bit display time plus duration. Compare all 576 independent order combinations, 2,304 event positions, against literal display times. Require 19 specific rejections including a repeated-card swap, a circular index map and reinstatement of an excluded row. This assumes a trusted source record. A map derived solely from the proposed pairing cannot independently verify it. No actual provenance, real clock admission, scoring or training change.

**Outcome, December 20.** Clock provenance (002827-sessiontimesource) matched all 2,304 positions across 576 order combinations and rejected 19 faults for their intended reasons. Receipt SHA256 `8188cfcc91f513dbfde2f6c46c1725ee8c551feff2704bb5181f19171277574f`. The test assumes a trusted source map. It cannot verify the independence of a real map or detect every error common to both exports.

### Clock ownership through preprocessing (SESSION-TIME-FRAME)

Run the [stage trace](../../scripts/check_session_time_frame.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-time-frame/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy or timeout. No retry.

Use selected statements at 5bacb654 for ordinal creation, two metadata merges, segment index resets, six session columns and NumPy query insertion. Supply four invented events, aligned times and an independent audit marker. Fill unused columns with zeros and omit optional transforms. Expect six packed positions. Check the original reset at event 31, exactly 30 minutes after the last answer. Require rejection of displaced ordinals and a duration discrepancy. Then deliberately exchange the last two events and regenerate ordinals. Check whether event 98 inherits the reset and four query or update positions change ownership despite identical session columns by position. The injected swap is a negative control. No claim that normal processing reorders events, no trainer or scorer execution, no real data.

**Outcome, December 20.** Clock ownership through preprocessing (002829-sessiontimeframe) preserved the original order in the selected normal stages. Both invalid inputs were rejected. After an injected swap and regenerated ordinals, the 30-minute reset moved from event 31 to 98. Four of six packed positions referred to the wrong event even though their six session features still matched by position. Receipt SHA256 `3c8f9759792a6039f0e0023390e69fea7dbce78ba989ce7ca05c8092374d7b8d`. This is a counterexample to relying on regenerated ordinals alone. It does not show reordering in ordinary training.

### Optimizer ownership (SESSION-MUON-MAP)

Run the [storage-free layout check](../../scripts/check_session_muon_map.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-muon-map/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check queue history, release and both pins. Stop on pause, missing or unsupported metadata, source drift, disagreement or timeout. No retry.

Use the clean trainer at 5bacb654. The launcher changes only the feature mask across the four Small and two Tiny arms within each size. Both control configurations specify the same iter53 optimizer. The trainer constructs its FP32 master before loading continuation state. Build only PyTorch meta tensors, twice per mask. Compare ordered parameter names, shapes, dtypes, groups and serialized slot indices in both AdamW and Muon. Check coverage of 332,279 Small or 185,825 Tiny parameter elements and a common layout per size. Require 12 independently detected same-shape sentinel swaps, one per optimizer per arm. Synthetic name sentinels are external to the optimizer. This checks an ownership guard, not automatic detection by the optimizer or real checkpoint contents. No weights or checkpoint reads, optimizer steps, forward pass, GPU or training changes.

**Outcome, December 20.** Optimizer ownership (002831-sessionmuonmap) verified 12 storage-free layouts across the six masks. Small had 420 tensors covering 310,656 Muon and 21,623 AdamW elements. Tiny had 210 tensors covering 175,232 Muon and 10,593 AdamW elements. The external name check detected all 12 same-shape sentinel swaps. Receipt SHA256 `b084b28bedeed595508ab673a8ebbaf41eae20491063eefbaaf08319eb762afb`. No saved optimizer state was loaded or validated.

### State ownership across chunks (SESSION-CARRY-KEY)

Run the [carry table trace](../../scripts/check_session_carry_key.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-carry-key/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy, ambiguous ownership or timeout. No retry.

Use the CPU table and strided layout at 5bacb654 with 16 lanes and two invented users sharing the same large integer entities. Each has 34 two-row windows with a short last window. The final update uses lanes 14 and 15. Check 340 window and stream pairs across 68 windows against an independent table keyed by user, stream, lane and entity. Require 16 recoveries after a window without that entity. Verify padding, first-lane flags and cleared state at user change. Synthetic tags exercise the deployed storage option only. No model layers, checkpoints, training, GPU or claim about actual hidden state values.

**Outcome, December 20.** State ownership across chunks (002833-sessioncarrykey) matched all 340 synthetic lookups across 68 windows for two users, including 16 after an intervening window without the key. Receipt SHA256 `ed7a9cac952cd1d6b83adb46ae0546014178b17ebe9b4b202c09db29fb022759`. No model or checkpoint claim.

### Effective optimizer rates (SESSION-MUON-RATE)

Run the [inert rate check](../../scripts/check_session_muon_rate.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-muon-rate/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, missing evidence, discrepancy or timeout. No retry.

Use the 5bacb654 group builders with inert constructors, the pinned rate expressions and the installed, hash-checked aspect adjustment. Compare six groups across 44,012 synthetic update positions against an uninterrupted analytic schedule. Divide 579,585,986 presentations evenly across 22,006 positions per pass, rounding cumulative counts down. Round-trip group settings through JSON at the seam. Require rejection of six changes to offsets, mode, scale or decay. Check the first resumed AdamW and Muon rates before shape adjustment. This tests group arithmetic only. No real packing trace, optimizer step, model, checkpoint, training or GPU.

**Outcome, December 20.** Effective optimizer rates (002835-sessionmuonrate) matched the analytic schedule for all 44,012 synthetic positions across six groups and rejected all six injected faults. The first resumed rates were 0.000205025253169417 for AdamW and 0.000732233047033631 for Muon before shape adjustment. Receipt SHA256 `6df48e8fe2086b105c37b3f828214c706ca6a8af6d5195bd1e1fbe186845891a`. Inert settings only.

### Low-rank factor arithmetic (SESSION-FACTOR-CODEC)

Run the [factor check](../../scripts/check_session_factor_codec.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-factor-codec/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy, device dependence or timeout. No retry.

At 7b7a86c7 use six invented vectors along each factor axis at six and eight bits. Compare 24 vector results to scalar binary16 scale storage and integer rounding, including zero, subnormal, underflow, clipping and ties. Check the pinned CPU solver and reconstruction on ten signed matrices with known singular values. Expect effective ranks 1, 2, 2, 4 and 4 at writes 1, 2, 15, 16 and 17. These independent cases test storage arithmetic only. No recurrent trajectory, model, scoring, training, GPU or claim about device parity.

**Outcome, December 20.** Low-rank factor arithmetic (002837-sessionfactorcodec) matched 24 vectors and ten signed matrices across six and eight bits. Both formats produced ranks 1, 2, 2, 4 and 4 for the five tested counts. Receipt SHA256 `6285783cb873e87362865751779b91f31a6eb2cbadf4dc8cb7949b080798f064`. CPU storage cases only. Device parity remains untested.

### Matched endpoint provenance (SESSION-PAIR-PINS)

Run the [comparison binding check](../../scripts/check_session_pair_pins.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-pair-pins/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check all source pins, queue history and release. Stop on pause, discrepancy or timeout. No retry.

Use invented records downstream of the independent pass reader. Bind the six required session arms and two optional full-input arms in the [comparison plan](COMPARISONS.md) to their tickets, receipt bytes, last checkpoints, sizes and masks. Require matching starts, settings and pass orders by size. Verify all four availability combinations for descriptive controls. Reject 114 invalid inputs including six missing required arms, 28 swaps and ten corruptions per arm. Synthetic pins exercise the binding logic only. Real approval, checkpoint verification and scoring remain separate. No real data, GPU or training.

**Outcome, December 20.** Matched endpoint provenance (002839-sessionpairpins) kept all six required roles intact across four combinations of the two descriptive endpoints. It rejected 114 invalid cases. Receipt SHA256 `9aaa87c1520e6d5717f90594840fe883f28bec943165cac5523c60ffcff998c7`. The inputs were invented. No trained endpoint is certified by this test.

### Clock evidence feasibility (SESSION-CLOCK-EVIDENCE)

**December 20 finding.** The first missing proof is the link between the two export revisions, before preprocessing. The documented evidence does not establish a shared, independently issued event key for the original rows. Stop clock-sensitive admission there. This is a limit on verification. No mismatch in actual records was observed or tested.

| Stage | Available evidence | Limit |
| --- | --- | --- |
| Original export (75299740) | The [documented comparison](../DATA_QUALITY.md#dq08-fixed-training-exclusion) found agreement on ordered indices and review values for a particular interval. Card identifiers differ. | The original-side reader requests rating and duration, without an independent review ID. Tied repeated events remain ambiguous. |
| Timestamped export (93a7e824) | [Builder documentation](https://github.com/JSchoreels/anki-rwkv/blob/b9de36c3/docs/DATA_QUALITY.md#L298-L326) gives a collection-scoped stored ID from signed 64-bit review time plus duration. | This recovers an ID on one side. Copying that ID onto its proposed partner cannot prove the pairing. |
| Training filter | [Fixed exclusion](https://github.com/JSchoreels/anki-rwkv/blob/b9de36c3/scripts/training_exclusion.py#L42-L49) concatenates retained slices. | Retention preserves row values. It cannot supply missing cross-export identity. |
| Clock join | [Time reader](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/rwkv/extra_inputs.py#L68-L80) checks unique indices, length, reindexed times, ratings and durations. | These are consistency checks. Reassigning tied rows can preserve them. |
| Packing and scoring | [Training frame](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/rwkv/data_processing.py#L213-L221) generates one-based ordinals. [Sample columns](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/scripts/gpu_r01_samples.py#L15-L27) retain review and label positions. [Historical scorer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L166-L198) exports review positions. | The positions refer to the current frame. They cannot reconstruct an independent original event key. |

Resume only with documented common lineage or an independently issued mapping from both pinned exports to the same user, card and event, including filter membership. Verify that identity through packed query and update positions before any separate scoring decision. Source and documentation only, no export read, training change or new validation.

### Training cost collection (SESSION-PASS-COST)

Run the [cost accounting check](../../scripts/check_session_pass_cost.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-pass-cost/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy or timeout. No retry.

Use invented normalized receipts only. Counts must come from separate input verification and update offsets start at zero. Each pass has 579,585,986 presentations. Divide total presentations by total training seconds. Keep the 600-second wait separate from 42,000 seconds occupied, including 16,000 and 24,000 seconds training and 2,000 seconds residual. Expect 25 rejected cases including reversed or incomplete passes, repeated or misbound tickets, label denominators and invalid times. No measurement of actual training speed, real input, device or scoring.

**Outcome, December 20.** Training cost collection (002841-sessionpasscost) divided combined presentations by 40,000 invented training seconds and kept 600 waiting seconds and 2,000 other occupied seconds separate. All 25 invalid inputs were rejected. Receipt SHA256 `b3830304bf74fda30c5858856005a1accaf5af88704055b9e4259d60cfa309a7`. This was a synthetic accounting check. No speed was measured.

### Receipt handoff (SESSION-RECEIPT-BRIDGE)

Run the [receipt adapter](../../scripts/check_session_receipt_bridge.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-receipt-bridge/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check all source pins, queue history and release. Stop on pause, missing evidence, discrepancy or timeout. No retry.

Use the synthetic writer portion of the pinned fixtures to issue six distinct tickets and endpoints in temporary roots. Freeze the original completion bytes at issuance, before verification. Use isolated copies of the unchanged two-pass reader with the synthetic launcher, protocol and options. Validate launch settings, initial state, masks, orders and endpoint digests against the fixture specification. Pass the original verification record and exact receipt bytes to the comparison binder. Expect six bound roles, no descriptive controls and 48 rejections including cross-ticket substitutions and changed serialization. No real inputs, training, scoring or approval of real checkpoints.

**Outcome, December 20.** Receipt handoff (002843-sessionreceiptbridge) preserved the reader's original verification records and exact completion bytes for six invented endpoints. No descriptive control was supplied. All 48 invalid handoffs were rejected. Receipt SHA256 `d1cc4119a2b364cd5fec1e55f0ed11bb8b770adacc938668b099071ae7f3e36c`. No real checkpoint was validated.

### Primary recall comparison (SESSION-PRIMARY)

Run the [shared recall check](../../scripts/check_session_primary.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-primary/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check all source pins, queue history and release. Stop on pause, discrepancy or timeout. No retry.

Compare the two-arm report with the four-cell collector using the same ordered invented live stream. Three histories contribute 3, 4 and 2 live rows. Expect nine clamped probabilities across both primary arms. Keep six boundary rows, 12 grade labels, nine passing grades and calibration strata separate. Check mean losses and the primary relative change to 1e-12 absolute or relative tolerance. Check one-based interval ranks 25 and 1,975 using 2,000 paired draws and seed 41. No grade linkage, calibration gate, real scoring, training, GPU or model verdict.

**Outcome, December 20.** Primary recall comparison (002845-sessionprimary) matched the two reporting paths on three invented histories. Both agreed on the live loss, primary change and interval endpoints at ranks 25 and 1,975 of 2,000 paired draws. The receipt confirms nine live rows, six boundary rows, 12 labels, nine passing grades and exactly nine clamped probabilities. Receipt SHA256 `f7374c6686102403b3f2f576302230a3250e5be89c1f41b95c0cc82b753a5e3b`. Only calibration counts were checked. No grade linkage or model verdict.

### Stateful factor storage (SESSION-FACTOR-CHAIN)

Run the [split history check](../../scripts/check_session_factor_chain.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-factor-chain/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check all source pins, queue history and release. Stop on pause, discrepancy, device dependence or timeout. No retry.

Use the historical CPU codec at 7b7a86c7. Feed 34 invented rank-one increments through two alternating cards and their shared note. Insert four skipped queries. Compare every position with three isolated streams of 17, 17 and 34 writes. The rank limit rises to four at write 16. The constructed input adds one direction at a time, so expect two, three and four nonzero factors at writes 15, 16 and 17. Restore the exact float32 matrix, left factors and count in a new codec at each of 37 interior cuts for both widths. Require byte equality at all subsequent positions, including skipped queries. These are 74 synthetic restores. No native persistence format, model, scoring, training, GPU or claim about device parity.

**Outcome, December 20.** Stateful factor storage (002847-sessionfactorchain) passed. Two alternating cards received 17 writes each and their shared note received 34. Four skipped queries left storage unchanged. Nonzero directions rose from two through three to four on writes 15 through 17. All 37 interior splits at each of six and eight bits restored the same stored matrices and left factors as uninterrupted synthetic CPU execution. Native persistence and device parity remain untested. Receipt SHA256 `3d36eead11f27e09b7809be42c005f6bae6265a8b8e118e572876535d6421a08`.

### Mixed metadata through encoding (SESSION-META-PIPE)

Run the [isolated check](../../scripts/check_session_meta_pipe.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-meta-pipe/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, source pins, queue history and release. Stop on pause, discrepancy, unsafe input, identity collision, dependency change or timeout. No retry.

Read only temporary invented Parquet partitions using the pinned reader. Use the exact integer join in isolation, preserving three missing flags before reducing to the existing substitution indicator. Compare all 68 identity and day features from the batch lookup against the scalar encoder on independent literal keys. Include adjacent notes at and above 2^53, repeated missing cards, shared notes and presets, two prefix orders, two seeds and three query widths. Require 24 comparisons covering 192 query rows, unchanged frozen dictionaries and 12 rejected metadata faults. No change to training, no scoring, no historical assignment or clock evidence.

**Outcome, December 20.** Mixed metadata through encoding (002855-sessionmetapipe) passed all 24 comparisons. All 68 identity and day features matched the literal-key scalar reference across 192 invented query rows. The isolated exact join preserved separate missing-card notes, shared groups and substitution flags. The check rejected 12 faults. This establishes synthetic feature agreement only. Historical assignments and independent clock evidence remain unresolved. No changes to the production join. Receipt SHA256 `c32765ec3cb118abb849a27eb319c1d4e2295a2be076f3a2128e34574c94f6d8`.

### Streaming paired recall (SESSION-REPORT-STREAM)

Run the [synthetic report check](../../scripts/check_session_report_stream.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-report-stream/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, source pins, queue history and release. Stop on pause, discrepancy, coverage mismatch, retained prior blocks, quadratic ranking or timeout. No retry.

Compare the [one-history reader](../../scripts/session_report_stream.py) against exhaustive ranking on four small invented histories. Check raw AUC, clipped equal-history LogLoss, pooled ten-bin calibration by metadata source and a live interval with 2,000 paired draws at seed 41. Expect 14 benchmark live rows, ten boundary rows and 15 rejected faults. Process three unequal histories separately with sorting only, including 65,536 paired reviews in the middle history. Require 1,073,741,850 total boundary pairs and release of both packet buffers and sampled event objects after each block. This checks object lifetimes, excluding allocator and process memory. No real inputs, grade linkage, model verdict or scoring admission.

**Outcome, December 20.** Streaming paired recall (002857-sessionreportstream) matched the small references for raw AUC and clipped LogLoss at both clocks, calibration by metadata source and a live interval from 2,000 paired draws. The four invented histories yielded 14 live and ten boundary rows, including four substituted pairs. All 15 injected faults were rejected. The separate three-block check counted 1,073,741,850 boundary pairs by sorting. Both input buffers and sampled event objects were released after each history. No process memory measurement, grade linkage, real scoring or model verdict. Receipt SHA256 `d08d8475b7fed434471dd5e49b87e61ba7d2a8101c41e966673d4c58902f7a45`.

### Sparse scheduling coverage (SESSION-COVERAGE)

Run the [source coverage check](../../scripts/check_session_coverage.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-coverage/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, 11 source pins, queue history and release. Stop on pause, discrepancy, missed fault, source drift or timeout. No retry.

Before constructing either synthetic prediction stream, use four invented histories to derive 20 Instant labels, 11 passes, 16 benchmark live rows and six boundary rows, including three substitutions. Expect one history without a boundary row, two with single-class boundary outcomes and one with both classes there. Test the strict reader with 30 independently rehashed faults, including misplaced predictions and swapped exclusion reasons at constant totals. The full roster and the separate boundary-single-class fixture must each stop. A prespecified positive fixture must report the expected AUC memberships and no verdict. No automatic exclusion, real inputs, grade linkage, scoring or rule change.

**Outcome, December 20.** Sparse scheduling coverage (002865-sessioncoverage) passed on four invented histories with 20 labels, 11 passes, 16 live rows and six boundary rows, including three substitutions. One history had no eligible boundary outcome and two had only one outcome class at that clock. Both undefined comparisons stopped as required. All 30 missing, misplaced or incorrectly classified predictions were rejected. The positive fixture returned the expected ranking membership and no model verdict. This checks packets against fixed source masks. No real coverage estimate or change to exclusion rules. Receipt SHA256 `8ffb3e6701bfbd9617099623ebab840b85130226807f4559a37fc96ff35beb55`.

### Benchmark membership (SESSION-MASK-BIND)

Run the [source binding check](../../scripts/check_session_mask_bind.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-mask-bind/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, 12 source pins, queue history and release. Stop on pause, discrepancy, missed control, retained prior block, source drift or timeout. No retry.

Freeze independent source and projected row digests in roster order before issuing invented joined predictions. Exchange benchmark membership on first-seen cards with the same passing grade and different scores. Require unchanged prediction hashes and counts but a changed unguarded live loss. Reject that exchange, a matching source and packet rewrite and a reordered input before loading predictions. Compare valid results exactly with the existing reader, check release of both histories and preserve two sparse stops. Expect eight labels, six passes, six live rows and four boundary rows including two substitutions. No real inputs, scoring admission, grade linkage or model verdict.

**Outcome, December 20.** Benchmark membership (002869-sessionmaskbind) passed. Exchanging the benchmark flags of first-seen cards changed unguarded synthetic live loss despite identical packet hashes, counts and exclusion reasons. The boundary result stayed fixed. The guard rejected that exchange, a matching source and packet rewrite and a reordered input before loading predictions. Both valid history blocks released their buffers, the full report matched the reference and both sparse stops held. Eight labels, six passes, six live rows, four boundary rows and two substituted pairs. This only tests synthetic evidence handling. Receipt SHA256 `484374822a0fcd5f901e55e2393cd693038134fca899df41eb6f6c3a9265ee36`.

### Scoring packet identity (SESSION-SCORE-PINS)

Run the [synthetic verifier](../../scripts/check_session_score_pins.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-score-pins/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, five source pins, four historical source hashes, queue history and release. Stop on pause, discrepancy, missed control, source drift or timeout. No retry.

Batch six required and two optional roles in one ticket. Use the synthetic training receipt binder. Require both card and note routes at each clock, checkpoint, mask, scorer revision and ordered file hashes against independent original pins. Expect four combinations of optional controls in each of two format policies. Test 16 faults per role per policy, 256 in total, including rehashed swaps. The route evidence and file contents are fabricated. This checks verification logic only. No trained weights, native scoring, grade linkage, format selection or scoring admission.

**Outcome, December 20.** Scoring packet identity (002871-sessionscorepins) passed all eight combinations of format policy and optional control availability. Across eight roles, both policies rejected all 256 invalid inputs. The historical scorer revision and four source hashes matched. This verifies synthetic packet checks only. The route evidence and file contents were invented. No actual scorer behavior, scoring admission or format choice follows. Receipt SHA256 `97ba8b31017173559af71f0488e22a73a69ca4c76a74e25dae2ee5202d02f4be`.

### Previous-answer shift storage (SESSION-SHIFT)

Run the [synthetic shift comparison](../../scripts/check_session_shift.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-shift/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, two script pins, historical source digests, queue history and release. Stop on pause, discrepancy, missed control, ambiguous semantics, source drift or timeout. No retry.

Compare isolated historical CPU arithmetic with a scalar reference on 64-value FP32 vectors. Two alternating cards share a note. Test both mixers and five query orders including repeated probes. Require 720 reads across 20 streams, all 700 interior splits, and 16 effective owner, scale, self-selection and probe-write faults. The synthetic split restores raw FP32 vectors into separate prefix slots before quantizing on read. This is an explicit test assumption, with no claim about native persistence, the real selector, model scores or device behavior.

**Outcome, December 20.** Previous-answer shift storage (002873-sessionshift) matched all 720 reads and 700 splits on four synthetic routes across 20 streams. It caught all 16 faults. The check used supplied previous-answer indices and restored FP32 prefix slots. Native storage and actual selector behavior remain unverified.

### Matched reports from scoring files (SESSION-SCORE-REPORT)

Run the [synthetic adapter](../../scripts/check_session_score_report.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-score-report/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, 17 source pins, queue history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP and discard partial reports. No retry.

Require four paired reports for primary Small and Tiny roles across two format policies. Each covers two synthetic histories, eight labels, six passes, six live and four boundary observations including two substituted pairs. Check file hashes at consumption, join, source masks, matched counts, loss, AUC, calibration and paired intervals against fixture references. Require 28 rejections including changed probabilities, size and clock swaps and changed masks. No real data, model scoring, grade linkage, format selection or scoring admission.

**Outcome, December 20.** Matched reports from scoring files (002875-sessionscorereport) reproduced all four synthetic paired reports and rejected 28 faulty inputs. Counts, loss, AUC change and calibration matched at both clocks. Paired intervals covered question-time loss only. The files and observed routes were invented. Real scoring and format choice remain on hold.

### Small gap effects at both clocks (SESSION-GAP-CLOCK)

Run the [four-arm comparison](../../scripts/check_session_gap_clock.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-gap-clock/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, 18 source pins, queue history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Compare all live reviews, the live subset eligible at the previous answer, and that same subset at the previous answer. Use 2,000 common paired draws per format with seed 41. Expect 24 estimates across two format policies, two invented reversals due to membership and 20 rejected cases. Independent log ratios check both gap effects and the interaction. Frozen bytes detect changed arms or clocks after issuance. Rehashed truncation must fail ordered coverage. This does not verify how a real scorer obtains its clocks. No real data, selection, scoring or device admission.

**Outcome, December 20.** Small gap effects at both clocks (002877-sessiongapclock) matched all 24 estimates under two format policies with 2,000 common paired draws each. Including new cards only at question time reversed the apparent gap effect in both constructed examples. All 20 faults were rejected. These fixtures establish why matched membership matters. They give no evidence of an effect in real histories or of how an actual scorer obtains its clocks.

### Remaining session clocks (SESSION-FULL-CLOCK)

Run the [optional comparison](../../scripts/check_session_full_clock.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-full-clock/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, 17 source pins, queue history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Compare full-input Small (SM234-STOCK) against Small gap and history (SM238-BOTH) for the remaining clocks. Compare full-input Tiny (SM226-STOCK) against Tiny history (SM239-HISTORY) for the gap and clocks together. Use two unequal invented histories with three and six live observations, two and five matched observations. Require unchanged primary loss reports under all four combinations of optional control availability, separately for both formats. Use 2,000 paired draws with seed 41. Expect eight configurations, 24 optional loss checks covering 12 distinct format, control and view combinations twice each, and 40 rejected injections. No AUC, calibration, real scoring, grade linkage, format selection or deployment.

**Outcome, December 20.** Remaining session clocks (002881-sessionfullclock) preserved primary loss reports under all eight synthetic configurations. The 24 optional loss checks covered 12 distinct combinations twice each with 2,000 paired draws. Missing controls suppressed only their own comparison. All 40 faults were rejected. No model was scored or selected.

### Scheduling accuracy at matched review times (SESSION-BOUNDARY-RISK)

Run the [synthetic uncertainty check](../../scripts/check_session_boundary_risk.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-boundary-risk/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, 15 source pins, queue history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Compare history against no session on three unequal invented histories with the primary roles and both format policies. Each of four cases uses all 27 ordered resamples to check clipped loss, raw AUC, absolute bias and ten-bin error. Compare full live, matched live and matched previous-answer estimates, then separate timing and membership changes. Require four invented reversals, one single-class history at the matched endpoints and one undefined draw per affected interval. Withhold all 16 affected ranking intervals. Require 20 rejections including rehashed clock swaps checked against independent ordinal arithmetic. No real input, precision choice, scoring admission or model verdict.

**Outcome, December 20.** Scheduling accuracy at matched review times (002883-sessionboundaryrisk) matched the independent reference for all 27 ordered resamples per case. One history contained only a single outcome class on the matched reviews. The draw selecting it three times made ranking undefined, so the report withheld all 16 affected intervals. Review membership reversed the apparent timing effect in the four constructed examples. All 20 faults were rejected, including rehashed clock swaps. No model verdict or scoring admission.

### Previous-answer ownership through packed queries (SESSION-SHIFT-SELECT)

Run the [packed query comparison](../../scripts/check_session_shift_select.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-shift-select/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper hash, two script pins, three historical source hashes, queue history and release. Stop on pause, unexpected discrepancy, ineffective control, source drift or timeout. Preserve any STOP. No retry.

Use the historical batch builder at `7b7a86c7` on two invented post-insertion samples, five layers and both probe orders. Compare 350 warm sentinel reads against the completed-answer map and 270 reads after restoring three context rows per history. Require unchanged true updates. Check padding and reject eight owner, write, padding and index faults. The first skipped row can alias the previous answer. Expect precisely 64 wrong reads for paired probes before any answer and 96 for a cut without prior context, including the first actual update per entity. These two negative controls must remain inadmissible. Restoring rows here tests index ownership only. No weights, recurrent replay, device, model scoring or release.

**Outcome, December 20.** Previous-answer ownership through packed queries (002889-sessionshiftselect) matched all 350 warm and 270 restored reads. The first skipped query could stand in for the previous answer. This caused exactly 64 wrong reads at cold starts and 96 at cuts without context, including the first true update for each entity. All eight injected faults were detected. Keep both unsupported cases excluded. Three context rows covered every entity in these invented histories only. Receipt `1b32579344064797cc47a075f4f958ccbc508a20f3309847bc3b04e5210c52fa`. No rerun.

### Match idle queue scores to recorded scheduling predictions (SESSION-POOL-BRIDGE)

Run the [synthetic comparison](../../scripts/check_session_pool_bridge.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-pool-bridge/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, 20 script pins, terminal history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Freeze 13-card pools before revealing divergent suffixes in two invented histories. Cover both primary size pairs and format policies. Require 32 exact raw zero-offset matches, 32 exclusions for new or overlapping reviews, 1,728 fixed and moving transitions at 82%, 80% and 85%, and 120 rejections. Include event-side swaps across arms, sizes and formats, and a rehashed zero-time score swap that preserves counts. Only the recorded card has a supplied outcome. No real data, scoring, model selection or release.

**Outcome, December 20.** Matched queue scores (002891-sessionpoolbridge) passed all eight synthetic cases. The raw queue score at zero offset matched each of 32 eligible predictions. The check excluded 32 new or overlapping observations. All 1,728 transitions matched. All 120 injected faults were detected, including a rehashed score swap that preserved the initial count at every threshold. Require the exact raw score for the same card and previous answer before combining the reports. This does not establish model accuracy, behavior on real decks or outcomes for alternative choices. Receipt `5f71136a2bf2e8becc88c410ed0b7041aa234c4a939b742f1ae00982d380241a`. No rerun.

### Complete batched scheduling inputs (SESSION-ENCODER)

Run the [encoder input comparison](../../scripts/check_session_encoder.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-encoder/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, 28 pins including the clock sources, prefix and six mask approvals, terminal history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Compare 98 input fields at the previous answer and question show time across two invented histories, six arms with four distinct masks, three widths, both orders and divergent suffixes. Include missing metadata, a five-second gap and a 30-minute reset with rollover. Require 72 batches, 5,184 masked query rows and eight rejected clock, field, identity and mask faults. The first 30 update fields are fixed sentinels. Check unchanged masked updates and frozen prefixes. Capture ends before projection. No weights, model scoring, real histories or device access.

**Outcome, December 20.** Complete batched scheduling inputs (002895-sessionencoder) matched all 98 fields across 5,184 masked synthetic queries in 72 batches. Changes in batch width, order and future suffixes preserved query inputs and frozen prefixes. The check rejected all eight injected faults. The first 30 answer fields used fixed sentinels. Verify [completed-answer features](../decisions/DECISIONS-full.md#d-1220-35---preserve-completed-answers-through-scheduling-probes-agent) separately. No projection or model accuracy verdict. Receipt `7c812821f8ad5aad3425fffd0aa09c5df21c8ca64e19c6ec26a463ef639ce59a`. No rerun.

### Restore previous answers across packed batches (SESSION-SHIFT-RESTORE)

Run the [synthetic slot comparison](../../scripts/check_session_shift_restore.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-shift-restore/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, four script pins, five historical source hashes, terminal history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Compare 12 cuts across both query orders in two invented unequal histories. Restore raw shifts for each history, layer and entity using private gather positions without replaying prior updates. Include siblings, a dormant card, padding and cuts before and between queries. Require 2,100 owner checks, 1,680 eight-bit mixer reads and 1,260 layer updates against uninterrupted and answer-only controls. Reject 60 missing, stale, cross-user, duplicate or cold-start faults. No real data, native persistence, recurrent prediction, scoring or device claim.

**Outcome, December 20.** Previous answers across packed batches (002897-sessionshiftrestore) passed all 12 synthetic cuts. The 2,100 owner checks, 1,680 mixer reads and 1,260 layer updates matched uninterrupted processing. A card absent for eight answers still read its own previous answer. All 60 injected faults were detected. Counts include repeated comparisons across cuts. Keep the prior context requirement and test [joint restoration](../decisions/DECISIONS-full.md#d-1220-36---restore-a-consistent-prefix-for-both-scheduling-clocks-agent) separately. No native persistence or prediction verdict. Receipt `8da7ed206c045252a633d2de3c63be2c951c22b8252b90f1f4721a8f88c0b1a4`. No rerun.

### Completed answers through scheduling probes (SESSION-UPDATES)

Run the [completed-answer comparison](../../scripts/check_session_updates.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-updates/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, script and historical source pins, six mask approvals, terminal history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

At 7b7a86c7 use only invented in-memory tables. Check 98 fields by source update against the uninterrupted answer-only reference, before projection. Test shared notes, all grades, changed durations, rollover and session reset, altered suffixes, both probe orders, whole and split batches and six mask assignments. Require 96 comparisons across four streams, 1,152 masked answer rows and 28 rejected faults. Preserve prefix, clock, metadata and cold-start restrictions. No weights, model scoring, real inputs or device access.

**Outcome, December 20.** Completed answers through scheduling probes (002903-sessionupdates) matched all 98 fields on 1,152 masked answer rows. The 96 comparisons repeat four invented streams across six mask assignments, two orders and whole or split batches. All 28 injected faults were rejected. Both scheduling clocks can use the same completed-answer inputs in these cases. No prediction or state restoration verdict. Receipt `b78baad48f837b61a051a01b0e78c5e7fd841be6e1ce12cb24b3e652b77faee6`. No rerun.

### Joint scheduling state restoration (SESSION-STATE-RESTORE)

Run the [joint restoration check](../../scripts/check_session_state_restore.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-state-restore/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, seven scripts, two previous receipts, three historical sources, terminal history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Compare recovery with uninterrupted answer-only updates on two invented users with shared numeric IDs. Test both clocks in both orders, six- and eight-bit factors, sibling cards, their shared note and a dormant card. At ten cut positions per format and order, verify two raw shifts, matrix, factors and count against a trusted registry of previous answers. Include writes 15 through 17 for both card and note. Require 40 cut comparisons, 400 owner checks, 1,920 mixer reads, 160 subsequent writes and 280 rejected faults. These are isolated CPU arithmetic checks with explicit prior context. No cold-start admission, native persistence, model scoring or device claim.

**Outcome, December 20.** Joint scheduling state restoration (002905-sessionstaterestore) passed 40 synthetic cut comparisons across six- and eight-bit factors and both query orders. The 400 owner checks, 1,920 mixer reads and 160 subsequent writes matched uninterrupted answer-only processing. The test rejected all 280 injected faults, including components from different answers that were individually intact. The test assumes a trusted last-answer registry and supplied prior slots. Verify required context before admitting a paired packet. No cold-start, native persistence or prediction verdict. Receipt `901e4af140e00af26bfc517397d8b8ef2c937b6fe7ab91df4cc6969785341647`. No rerun.

### Scheduling context admission (SESSION-PACK-ADMIT)

Run the [synthetic admission check](../../scripts/check_session_pack_admit.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/session-pack-admit/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, six scripts, previous shift receipt, five historical source hashes, terminal history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Compare the historical CPU packer with independent source keys and reasons across two invented users, both probe orders and cuts after answers 3, 5 and 8. Require six packets, 104 mandatory probes, 920 layer reads, 400 answer writes and 108 rejected faults. Include a dormant card, a new sibling, repeated IDs and a known card moved to an unseen deck or preset. Reject a packet before packing if a mandatory probe lacks context. No silent exclusions, real histories, scoring or device use.

**Outcome, December 20.** Scheduling context admission (002909-sessionpackadmit) passed. Six synthetic packets preserved all 104 mandatory probes, 920 layer reads and 400 answer writes. The guard rejected 108 faults before packing. A previously reviewed card can lack the required prior slots after a move to an unseen deck or preset. Preserve the context requirement. Receipt `ada657f4aed8def6ea1845159e02626c03026a304597792988998f420b40e604`. No rerun.

### Accuracy on changed due decisions (SESSION-DISAGREE)

Run the [synthetic decomposition](../../scripts/check_session_disagree.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. Use `artifacts/factory-page/codex/session-disagree/fixtures.py` with SHA256 `7dfa2310828f2e94b9bcfe60d5184cb21cc0814d19893c7f2d360493f2fd0022`. Verify all 21 source pins including checker `7c59aad3658aef0bcfa9961e5c0f1677a4e9addad675a31aeffe2480f9ab8028`, generated ticket and terminal status in `queue.log`, release and `passed.json`. Preserve any STOP. No retry.

Compare three invented histories for each size at 82%, then 80% and 85%. Check each due group against integer cutoffs and independent loss arithmetic for the original sample and all 27 ordered history resamples. Report descriptive paired intervals for each contribution and the combined change. Each group records count, equal-history loss contribution, then deferred misses and due passes for control and history arms. Require six constructed reversals, 12 empty-group checks, 24 rejected faults and no real verdict. Stop on pause, discrepancy, missed control, source drift or timeout. No real data, scoring, retention inference or device work.

**Outcome, December 20.** Accuracy on changed due decisions (002911-sessiondisagree) caught the constructed reversal in all six synthetic cases. At 82%, each size had nine recorded outcomes across three invented histories. Two decisions switched. The history arm deferred one missed card and marked one remembered card due. The control made neither error on those two cards. The contribution from changed decisions to the equal-history LogLoss difference was +0.07061 for each size (descriptive 95% interval 0 to +0.21182). Overall differences were −0.34947 and −0.31990. All 27 ordered resamples per case reconciled, 12 empty-group checks passed and 24 faults were rejected. Keep the breakdown alongside the overall result. These are constructed examples only. Receipt `6b9529ae80f22b1b89d13c92920b6e8d8c315856a9b3e959c18247ec2cf27a5c`. No rerun.

### Separate live and scheduling decisions (SESSION-DECISION)

Run the [synthetic decision check](../../scripts/check_session_decision.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. Use `artifacts/factory-page/codex/session-decision/fixtures.py` with SHA256 `0e44a226b4fcfe490428057737f86b53d526b39284b5cbd748ca07f2a485ac10`. Verify all 26 source pins including checker `001e689f538d18164eeb93f91d68ef5715045e66c737223338af2d3623256588`, generated ticket and terminal status in `queue.log`, release and `passed.json`. Preserve any STOP. No retry.

Require 24 hand-specified combinations, 32 evidence holds, 16 rejected invalid comparisons and no verdict from the report reader. Test the live threshold, paired upper limit, strict pooled grade costs, preceding-answer loss and AUC ties and regressions. Use synthetic calibration flags only. Preserve the grade-link stop and real calibration, precision, roster and scoring holds. Stop on pause, discrepancy, missed control, source drift or timeout. No real data or device work.

**Outcome, December 20.** Separate live and scheduling decisions (002913-sessiondecision) matched all 24 expected combinations across the two sizes. A live gain could coexist with worse previous-answer loss or ranking. The check withheld both judgments in 32 cases with incomplete evidence and rejected 16 invalid inputs. Calibration flags were invented. The grade-link stop remains in effect and the reader issued no model verdict. Receipt `c0d034e758c11a38fd6114430c48df6a3fb4254b76fb3ab11fc984e18516e7aa`. No rerun.

### Live gain retained without the gap (SESSION-RETAIN)

Run the [synthetic comparison](../../scripts/check_session_retain.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. Use `artifacts/factory-page/codex/session-retain/fixtures.py` with SHA256 `2f0ccba2e8ae732339f7b2b73347bf2927cd5155bbb32f30e30c6a99f49311f9`. Verify all 18 source pins including checker `ab2a12ed5b72cf7c5caf03347816675822e0c5e9942be6d6a3d33435a28db90f`, generated ticket and terminal status in `queue.log`, release and `passed.json`. Preserve any STOP. No retry.

Require 32 invented comparisons across both sizes and formats, 2,000 shared history draws with seed 41, 16 interpretable fractions and eight rejected swaps with recomputed hashes. Compare equal-history live gains over the same no-session control. Report the difference between history and full loss separately. Suppress the fraction for a missing, zero, negative or uncertain full gain using a descriptive 95% paired interval. Preserve primary reports, grade-link stop and real scoring holds. Stop on pause, discrepancy, missed control, source drift or timeout. No real data or device work.

**Outcome, December 20.** Live gain retained without the gap (002915-sessionretain) passed 32 synthetic cases across both sizes and formats. Sixteen fractions matched the constructed values of 0%, 50%, 133⅓% and −50%. Sixteen were withheld because the full gain was missing, zero, negative or uncertain. The 50% example had a descriptive 95% paired interval from 25% to 100%. All eight swaps were rejected, with primary reports unchanged. These are arithmetic checks only. Receipt `5d4eeae115ab7f00ce3ae9dad6b7f814084cf8cba0b809bac387249bcf08cf65`. No rerun.

The [full-pass calibration review](COMPARISONS.md#calibration-rules-for-full-pass-comparisons-session-cal-scope) left all four comparisons on hold. Earlier pilots used clipped probabilities. No full-pass tolerance was established.

### Sensitivity of the live accuracy screen (SESSION-POWER)

Run the [synthetic simulation](../../scripts/check_session_power.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. Use `artifacts/factory-page/codex/session-power/fixtures.py` with SHA256 `bc19d0c63a999120b6164408d8550bce9ce9dac34c46e86f954bd86673b2d48b`. Verify three source pins including checker `785bc2cbc26cbf68794958e5025e31e79fca62e4b6172e9509e6c5cf3126fef2`, generated ticket and terminal status in `queue.log`, release and `passed.json`. Preserve any STOP. No retry.

Require 18 cases with 4,096 trials, 2,000 paired draws, seed 20261220, three rejected pairing faults and no model verdict. Compare exact binomial probabilities against simulations at 32, 100 and 250 histories for true gains of 0, 5 and 10 basis points over identical reference losses. Zero-mean noise is either ±50 basis points with equal probability or −5 with 98% probability and +245 otherwise. Keep the 0.05% improvement threshold and strict negative upper bound of a two-sided 97.5% interval. Report Wilson 95% simulation intervals. Stop on a discrepancy exceeding six Monte Carlo standard errors plus three trials, failed controls, pause, drift or timeout. No roster choice, threshold changes, scoring or device work.

**Outcome, December 20.** Live accuracy screen sensitivity (002917-sessionpower) passed all 18 comparisons to exact binomial probabilities and rejected three pairing faults. With zero true gain and rare harm, the screen passes whenever a 32-history sample misses the harmed group. That occurs with probability 0.98 raised to the 32nd power, or 52.39%. In this example the favorable histories land exactly on the inclusive improvement threshold. Resampling cannot recover a missing group. With symmetric noise the corresponding probability is 1.01%.

The table gives the probability of passing the loss screen alone. All percentages describe invented distributions. Wilson limits quantify simulation error only.

| Noise | Histories | True gain | Exact pass | Simulated pass | Wilson 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| symmetric | 32 | 0.00% | 1.01% | 0.95% | 0.70% to 1.30% |
| symmetric | 32 | 0.05% | 5.36% | 5.66% | 5.00% to 6.41% |
| symmetric | 32 | 0.10% | 17.76% | 18.29% | 17.13% to 19.50% |
| symmetric | 100 | 0.00% | 1.08% | 1.05% | 0.78% to 1.41% |
| symmetric | 100 | 0.05% | 9.39% | 9.01% | 8.17% to 9.92% |
| symmetric | 100 | 0.10% | 37.27% | 38.18% | 36.71% to 39.68% |
| symmetric | 250 | 0.00% | 1.14% | 1.05% | 0.78% to 1.41% |
| symmetric | 250 | 0.05% | 25.86% | 25.10% | 23.79% to 26.45% |
| symmetric | 250 | 0.10% | 80.90% | 80.76% | 79.53% to 81.94% |
| rare harm | 32 | 0.00% | 52.39% | 52.27% | 50.74% to 53.80% |
| rare harm | 32 | 0.05% | 52.39% | 52.08% | 50.54% to 53.60% |
| rare harm | 32 | 0.10% | 52.39% | 54.25% | 52.72% to 55.77% |
| rare harm | 100 | 0.00% | 13.26% | 12.77% | 11.78% to 13.83% |
| rare harm | 100 | 0.05% | 13.95% | 14.23% | 13.20% to 15.34% |
| rare harm | 100 | 0.10% | 44.73% | 44.21% | 42.70% to 45.74% |
| rare harm | 250 | 0.00% | 0.64% | 0.51% | 0.34% to 0.78% |
| rare harm | 250 | 0.05% | 43.75% | 44.48% | 42.97% to 46.01% |
| rare harm | 250 | 0.10% | 87.83% | 87.70% | 86.65% to 88.67% |

Keep roster choice and actual model quality unresolved. No change to thresholds or scoring admission. Receipt `203738f11e8e494ac5d4a24b220f649d5aacf28f43002e967764cf98eddb7e70`. No rerun.

### Scorer request integrity (SESSION-REQUEST)

The [historical request parser](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L562-L599) can change roster order, filter users, overwrite repeated tags and count prior rows without checking the checkpoint. A [nonfinite row](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L821-L835) need not have an error field. The [label fallback](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L674-L685) can use a second store. Require an independent manifest and fresh output before any future request.

Run the [request validator](../../scripts/check_session_request.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. Use `artifacts/factory-page/codex/session-request/fixtures.py` with SHA256 `e7fcdc8da4756152cac2e6cb32de7b04b164d4886881c87cce622b0d58b888ad`. Check two script pins including checker `3a5c823d030c84d57ebca2504d0c962cf8caf69d7ddeca7bb1cce5f92b5d8154`, source digest `8117f45097217a81636438c9e36cb57a7f6be014489066d8356b09658ac324c1`, generated ticket and terminal status in `queue.log`, release and `passed.json`. Preserve any STOP. No retry.

Require ten static source markers, two invented requests, 12 ordered user/model pairs, 62 rejected faults and no model verdict. The normalized input assumes independently verified flags and identities. No scorer invocation, actual inputs, integration or scoring admission. Stop on pause, discrepancy, missed control, source drift or timeout.

**Outcome, December 20.** Scorer request integrity (002919-sessionrequest) found all ten pinned source markers. Two invented requests accepted exactly 12 ordered user and model pairs and rejected 62 faults including reordered membership, alternate labels, stale output and incomplete results. The validator assumes independently supplied identities and effective flags. No scorer integration or actual scoring occurred. Receipt `9768792fd3fd9241afd644fc31d621213b6f5018157ed6dbb2b5ba0eab1f5ac4`. No rerun.

The [grade source trace and admission review](COMPARISONS.md#shared-grade-evidence-session-grade-source) identified the last common observation point before returning variant statistics. All four comparisons remain on hold.

## Mask-safe compressed projection (SESSION-W8-MASK)

Use the [six launcher masks](../../scripts/factory_live_train.py#L33-L42) and only the pinned [int8 row quantizer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_export.py) on invented 98-column inputs. The [synthetic comparison](../../scripts/check_session_w8_mask.py) covers a unique disabled maximum, a tied maximum, zero weights, rounding ties and an entirely disabled row. Check active coefficient and scale bytes, decoded values and an FP32 control. Clearing weights first must change two row scales and one active row per arm. Expect six arms, 30 rows, 12 scale changes and six active row changes. This cannot establish native parity or the behavior of any trained model.

Use the private session-w8-mask fixture once with the cpu-heavy claim, one thread and five minutes reserved. Stop at 275 seconds or on a pause, pin mismatch, missed control or discrepancy. Wrapper SHA256 `cb4dfaaeb86513ff93b87409ee70fc9a772f2a88107fd6ace3b57485ce7040a5`, checker `12e3118a644cc7629c013aae2e3e286cacc5e004789ceabb82878fd0469a7a2d`. Verify terminal history, release and receipt against both script pins. Preserve any stop without retry. No inference, export or app change.

**Outcome, December 20.** Mask-safe compressed projection (002921-sessionw8mask) passed once. The runbook `artifacts/factory-page/codex/session-w8-mask/fixtures.py` recorded the ticket and exit in `artifacts/factory-page/codex/session-w8-mask/queue.log`. The output `artifacts/factory-page/codex/session-w8-mask/passed.json` has SHA256 `4d1e8db279d846261bab452b64274dca999dd547f9f38ba5accb5951d3ee2254`. All 30 invented rows across six arms retained the scale bytes and active coefficients when disabled integer codes were cleared after quantization. Clearing weights first changed 12 scales and six active rows. The FP32 control passed. This does not establish native parity. No rerun.

## Common-source grade capture (SESSION-GRADE-CAPTURE)

Run the [new CPU recorder](../../scripts/check_session_grade_capture.py) once with invented logits and packed labels at the pinned historical loss and metric expressions (7b7a86c7). Keep the failed live consistency comparison (002788) closed. No reconstructions from separately written packets, model, scoring, data or device access. Compare each original reduction to independent scalar costs and distinguish pooled from equal-history changes. Exercise both clipping limits and require a positive representable subnormal probability.

The private runbook `artifacts/factory-page/codex/session-grade-capture/fixtures.py` takes one detached cpu-heavy ticket and records its ID and exit in `artifacts/factory-page/codex/session-grade-capture/queue.log`. Confirm release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. Verify terminal history and `artifacts/factory-page/codex/session-grade-capture/passed.json` against the wrapper SHA256 `390d27821bfa4c5da77d06657a3c61d71a68109cb8c0783a3904ca267283eeea`, checker `236665aa57517304405fb8e038e45ae7ff2e189ee6f79c7c4b88336eb66e148a` and both source digests in the wrapper. Require 28 labeled queries across two arms and two unequal histories, 18 outside the benchmark subset and 52 rejected corruptions. One thread, five CPU minutes reserved, worker limit 275 seconds. Preserve any STOP in the same directory on pause, discrepancy, missed control or timeout. No retry or model verdict.

**Stopped December 20.** Common-source grade capture (002923-sessiongradecapture) exited 1 in three seconds and released the CPU claim. The [extractor](../../scripts/check_session_grade_capture.py#L117-L119) treated [two indentation levels](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/expertium/model/variant_model.py#L581-L588) as one block. Lines 581–585 are nested inside the hard-label branch. Lines 586–588 start outside it. Removing only the common indentation left an unexpected indent in the generated Python. The fixture never reached a numerical check. No evidence for or against the grades or any model. Preserve the STOP and original source. No retry. Queue log SHA256 `490399f16ec2c2f2948543743a3420f0794c4545823367a730f712c6aa5b0d94`. No pass receipt. For future independent source extractions check the generated syntax before dispatch.

## Benchmark membership reconstruction (SESSION-EQUALIZE)

Trace the [historical generator](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/find_equalize_test_reviews.py#L49-L90) on invented raw rows only. The [training preparation](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/run_full_training.py) uses FSRS-6 with short-term and seconds enabled. Check the original parser defaults for the sequence cap, buttons and day-based equalization. Keep original input order through invalid-rating removal, card grouping, the per-card cap and positive-second filtering. Compare each actual split to an expanding prefix with test size equal to the filtered count divided by six and rounded down. Check original review numbers and independent source IDs. Do not equate contiguous filtered positions with original review numbers.

For any future cache evidence require an independently authenticated ordered input revision, stable row identities, user and source role, generator and feature versions, actual arguments, split boundaries, ordered review IDs, bin mapping and both cache value digests. The [cache lookup](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/find_equalize_test_reviews.py#L39-L50) skips existing pairs of keys. Presence alone cannot verify their provenance.

Use the [synthetic reconstruction](../../scripts/check_session_equalize.py) with the private runbook `artifacts/factory-page/codex/session-equalize/fixtures.py` once. The ticket and exit go to `artifacts/factory-page/codex/session-equalize/queue.log`. Verify terminal history and release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. Inspect `artifacts/factory-page/codex/session-equalize/passed.json` or STOP in the same folder. Require 11 cases, 55 temporal splits and 240 selected invented reviews. Cross-check all mappings. Wrapper SHA256 `c4dca78731a3f2daca99da919046aaeaf74ce5585afc4d45290fe2cd6677b404`, checker `5170b4f76d7bbc85a57837c0509bf0e20ba1e0b1e8a85accfda81312962b7f75`, combined source pin `c7f415b6f37c6f8c448530c3d10c9c4f0a956cca899d05b7dc83f04fee416403`. The generated blocks compiled in preflight without running the comparison. One detached cpu-heavy ticket, one thread, five minutes reserved, 275-second cap. Stop on pause, missing identity, ambiguity, source drift, disagreement or timeout. No retry, real data, cache reads or writes, scoring or model execution.

**Outcome, December 20.** Benchmark membership reconstruction (002925-sessionequalize) passed. The independent check matched all 240 original review numbers and source IDs from 55 temporal test folds across 11 invented histories. With 132 positive intervals on one card, two earlier valid entries consumed two sequence slots before interval filtering. That left 126 eligible rows. Cached membership on real histories remains unverified. Receipt SHA256 `869f33ae9acc252c19e3aa98677faac905579a1b2603ac465a75e0d480af7eeb`. No rerun.

## Session resets and scheduling loss (SESSION-RESET-LOSS)

Use the [paired cost check](../../scripts/check_session_reset_loss.py) on invented records only. Bind the full ordered source manifest, including answer time and duration, before joining either probability stream. Preserve actual prior answers even on excluded rows. Apply the [historical reset rule](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/extra_inputs.py) to the interval between the previous answer and current show. Exactly 1,800,000 ms is a reset. Use realized intervals only to describe recorded results. Neither prediction sees the timing or subsequent membership.

Compute history-arm minus control mean binary loss at the question and at the preceding answer. Within each history divide each stratum sum by the full matched count for that history. Give histories equal weight. An absent stratum contributes zero to that total but has no conditional mean. Require the sums over the two strata to match both direct contrasts and their boundary-minus-live difference. Expect nine pairs across three histories, four after resets and five within sessions. Exclude three first visits, one unknown show and one overlap. Require two absent strata and four rejected faults covering switched or changed timestamps, permuted evidence and truncation.

Run the private `artifacts/factory-page/codex/session-reset-loss/fixtures.py` once under cpu-heavy. Read the ticket and exit in `artifacts/factory-page/codex/session-reset-loss/queue.log`. Verify terminal history and release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, then `artifacts/factory-page/codex/session-reset-loss/passed.json` or STOP. Check all five script pins, wrapper SHA256 `3a0b18bc42c179405c10bdd47d5fde2479ce2a8124e75b718c4cce9f456e5db2` and checker `769df52e3cfef398c27731bcbd9ed4d8954def8d980d9e3fc2cccd2c2fb50d66`. One thread, five CPU minutes reserved, 275-second cap. Stop on pause, missing identity, ambiguity, source drift, disagreement or timeout. No retry, real data or model verdict.

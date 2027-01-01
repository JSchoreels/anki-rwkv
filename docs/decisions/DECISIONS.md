# Decision log (short)

One line per decision, newest first. **You** = decided by Jonathan; **Agent** = obvious call taken by the agent
and logged here for review. Details, evidence and how to undo each one: [DECISIONS-full.md](DECISIONS-full.md).

## 2027-01-01

- **You** - [Train MIT Big for 15 to 20 epochs while it still improves (D-0101-01)](DECISIONS-full.md#d-0101-01---train-mit-big-for-15-to-20-epochs-while-it-still-improves-you). At least 10, at most 20; it ends after four epochs without a new best.

## 2026-12-31

- **You** - [Merge donors strictly, never by study time (D-1231-01)](DECISIONS-full.md#d-1231-01---merge-donors-strictly-never-by-study-time-you). The campaign page counted about 1,200 people too few. Now: same donor ID, or at least 95% identical reviews.

## 2026-12-30

- **You** - [Train MIT Big for 10 epochs, not 5 (D-1230-06)](DECISIONS-full.md#d-1230-06---train-mit-big-for-10-epochs-not-5-you). About as many as the original big model; the cooldown comes after them.

- **You** - [Next MIT model milestones: 20k, 50k and 100k users (D-1230-05)](DECISIONS-full.md#d-1230-05---next-mit-model-milestones-20k-50k-and-100k-users-you). Added after the three reached ones; the MIT dataset milestones are unchanged.

- **You** - [Two Hugging Face datasets, private and public (D-1230-04)](DECISIONS-full.md#d-1230-04---two-hugging-face-datasets-private-and-public-you). Training data stays inside the organization; uploads with public consent go to the public one under MIT.

- **Agent** - [Test the learning rate before MIT Big's epochs (D-1230-03)](DECISIONS-full.md#d-1230-03---test-the-learning-rate-before-mit-bigs-epochs-agent). The crash repeated exactly at the old rate, so it is the training, not the GPU. Epoch 1 restarted from zero at a quarter of that rate.

- **Agent** - [MIT Small's RWKV-Instant is slightly behind Anki Small on donors (D-1230-02)](DECISIONS-full.md#d-1230-02---mit-smalls-rwkv-instant-is-slightly-behind-anki-small-on-donors-agent). 0.15% worse on donors, 0.82% on public users. Kept; no release.

- **You** - [Train MIT Big, and never teach the MIT family with an Anki model (D-1230-01)](DECISIONS-full.md#d-1230-01---train-mit-big-and-never-teach-the-mit-family-with-an-anki-model-you). Up to 5 epochs from zero, donations only (SM249).

## 2026-12-29

- **You** - [Test whether tired or careless stretches can be detected (D-1229-02)](DECISIONS-full.md#d-1229-02---test-whether-tired-or-careless-stretches-can-be-detected-you). **Agent** - No useful signal: bad stretches are no more common than chance.

- **Agent** - [MIT Small is slightly behind Anki Small on donors (D-1229-01)](DECISIONS-full.md#d-1229-01---mit-small-is-slightly-behind-anki-small-on-donors-agent). Curve 0.08% worse, instant 0.22% worse. Its RWKV-Instant model continues as planned.

## 2026-12-28

- **Agent** - [MIT Tiny's RWKV-Instant is nearly level with Anki Tiny on donors (D-1228-03)](DECISIONS-full.md#d-1228-03---mit-tinys-rwkv-instant-is-nearly-level-with-anki-tiny-agent). 0.07% worse as the app uses it, 0.77% worse on public users. MIT Small continues.

- **Agent** - [MIT Small's long cooldown starts from epoch 6 (D-1228-02)](DECISIONS-full.md#d-1228-02---mit-smalls-long-cooldown-starts-from-epoch-6-agent). Epoch 6 is clearly better than the last epoch, 10, by the rule set beforehand.

- **You** - [MIT RWKV-Instant models for Tiny, then Small (D-1228-01)](DECISIONS-full.md#d-1228-01---mit-rwkv-instant-models-for-tiny-then-small-you). One after the other, the MIT family ideally ready in one to two weeks (SM248).

## 2026-12-27

- **Agent** - [MIT Tiny matches Anki Tiny's two-head model on donors (D-1227-03)](DECISIONS-full.md#d-1227-03---mit-tiny-matches-anki-tiny-on-donors-agent). Curve 0.15% better, instant level. MIT Small continues.

- **You** - [MIT Tiny's long cooldown starts from epoch 15 (D-1227-02)](DECISIONS-full.md#d-1227-02---the-long-cooldown-starts-from-epoch-15-you). Epochs 11 and 15 are level, and 15 has seen more reviews.

- **Agent** - [MIT Tiny levels off after about 10 epochs (D-1227-01)](DECISIONS-full.md#d-1227-01---mit-tiny-levels-off-after-about-10-epochs-agent). Epoch 11 is the best. The long cooldown is ready and waits for Jonathan.

## 2026-12-26

- **You** - [About 15 epochs per MIT model before any cooldown (D-1226-07)](DECISIONS-full.md#d-1226-07---15-epochs-before-any-cooldown-you). MIT Tiny continues from epoch 3, then MIT Small.

- **Agent** - [First MIT Tiny: under 1% behind Anki Tiny on donors (D-1226-06)](DECISIONS-full.md#d-1226-06---first-mit-tiny-agent). MIT Small runs overnight, then one of them gets the long training.

- **Agent** - [Donated data fits today's users better than public data (D-1226-05)](DECISIONS-full.md#d-1226-05---donated-data-fits-todays-users-better-than-public-data-agent). 0.16% better on donors, 0.57% worse on public users, from two matched pairs.

- **You** - [Focus on the MIT family; new model names; Tiny switched on in the fork (D-1226-03)](DECISIONS-full.md#d-1226-03---the-mit-family-comes-first-you). MIT = donations only, Anki = public dataset, Mixed = both.

- **Agent** - [RWKV use can be read from existing uploads (D-1226-04)](DECISIONS-full.md#d-1226-04---rwkv-use-can-be-read-from-existing-uploads-agent). Our cleaning step drops it; the archived originals keep it.

- **Agent** - [Small with nearby cards misses its calibration rule (D-1226-02)](DECISIONS-full.md#d-1226-02---small-with-nearby-cards-misses-its-calibration-rule-agent). LogLoss is 0.10% to 0.15% better. Closed unless Jonathan approves a second run.

- **You** - [Compare public and donated data with Tiny trained from zero, scored on both kinds of users (D-1226-01)](DECISIONS-full.md#d-1226-01---public-against-donated-data-from-zero-you). Ready the same evening; nothing is published.

## 2026-12-25

- **Agent** - [Tiny passes its last two checks (D-1225-05)](DECISIONS-full.md#d-1225-05---tiny-passes-its-last-two-checks-agent). 0.12% better at the previous answer and on 761 other users. Switching it on waits for Jonathan.

- **Agent** - [The new Small is on Anki fork main (D-1225-04)](DECISIONS-full.md#d-1225-04---the-new-small-is-on-anki-fork-main-agent). All tests and the due-count check pass. Tiny is bundled, not a default: its answer-time head misses the limit by 0.008%.

- **You** - [Push the new Small and Tiny to Anki fork main (D-1225-03)](DECISIONS-full.md#d-1225-03---push-the-new-small-and-tiny-to-anki-fork-main-you). SM242 and SM243 replace the Instant models of Small and Tiny. No release.

- **Agent** - [The new Tiny pair is confirmed (D-1225-02)](DECISIONS-full.md#d-1225-02---the-new-tiny-pair-is-confirmed-agent). 0.12% better than today's pair on two seeds. Two evidence gaps to close before an export.

- **Agent** - [Small without session inputs is confirmed (D-1225-01)](DECISIONS-full.md#d-1225-01---small-without-session-inputs-is-confirmed-agent). Two seeds, two user sets. It is the candidate to replace the Small in the app. Export and app work wait for Jonathan.

## 2026-12-24

- **Agent** - [Confirm the new Small and Tiny with second seeds (D-1224-03)](DECISIONS-full.md#d-1224-03---confirm-the-new-small-and-tiny-with-second-seeds-agent). Small holds at 0.14% on 761 other users. The new Tiny blend is 0.12% better than today's. Nearby cards follow.

- **Agent** - [Test Tiny as the pair the app uses (D-1224-02)](DECISIONS-full.md#d-1224-02---test-tiny-as-the-pair-the-app-uses-agent). SM243 is 0.15% better than the app's Tiny Instant model but narrowly misses the calibration rule. No second seed yet.

- **Agent** - [Confirm Small without session inputs (D-1224-01)](DECISIONS-full.md#d-1224-01---confirm-small-without-session-inputs-agent). At 20% grade weight it beats the Small in the app by 0.15% at question time and 0.10% at the previous answer. Larger user set, then a second seed.

## 2026-12-23

- **Agent** - [Plan the next 72 hours (D-1223-09)](DECISIONS-full.md#d-1223-09---plan-the-next-72-hours-agent). Grade weight on models without session inputs, then a test of nearby cards. Good and bad streaks are closed.

- **Agent** - [Test the 20% grade weight without session inputs (D-1223-08)](DECISIONS-full.md#d-1223-08---test-the-20-grade-weight-without-session-inputs-agent). Small (SM242) is training, Tiny (SM243) follows by itself.

- **You** - [Set session inputs aside (D-1223-07)](DECISIONS-full.md#d-1223-07---set-session-inputs-aside-you). The due-count fix that needed two models is dropped for now.

- **Agent** - [Close Tiny with grade weight kept in its last pass (D-1223-06)](DECISIONS-full.md#d-1223-06---close-tiny-with-grade-weight-kept-in-its-last-pass-agent). Grades improve by 0.28%, but recall is 0.002% to 0.004% worse and the rule allowed no loss.

- **Agent** - [Score Tiny with grade weight kept in its last pass (D-1223-05)](DECISIONS-full.md#d-1223-05---score-tiny-with-grade-weight-kept-in-its-last-pass-agent). It was trained on December 17 and never scored. About 28 GPU minutes, cap 45.

- **Agent** - [Propose the separate queue model for Small (D-1223-04)](DECISIONS-full.md#d-1223-04---propose-the-separate-queue-model-for-small-agent). It adds 0.2 ms per answer in a release build. Saved state and full replay grow by about half, so the app version waits for Jonathan.

- **Agent** - [Confirm the 20% grade weight for Small (D-1223-03)](DECISIONS-full.md#d-1223-03---confirm-the-20-grade-weight-for-small-agent). A second seed repeats the 0.11% gain on both user sets. It becomes the recipe for the next session-input Small and counts for the stopping rule. Next is the fix for moving due counts.

- **Agent** - [Train a second seed of Small at 20% grade weight (D-1223-02)](DECISIONS-full.md#d-1223-02---train-a-second-seed-of-small-at-20-grade-weight-agent). The 0.11% gain holds on 761 users and at the previous answer. About 11.3 GPU hours. Prior Small still has to set the due queue.

- **Agent** - [Confirm Small at 20% grade weight, park Tiny at 10% (D-1223-01)](DECISIONS-full.md#d-1223-01---confirm-small-at-20-grade-weight-park-tiny-at-10-agent). Small gains 0.11% at question time inside the grade limits. Larger user set and previous answer are next. Tiny at 10% only ties the 20% recipe.

## 2026-12-22

- **Agent** - [Score the trained grade-weight arms (D-1222-15)](DECISIONS-full.md#d-1222-15---score-the-trained-grade-weight-arms-agent). The protocols differ only in grade weight and every update matches, so the evidence hold is lifted. About 100 GPU minutes on the reused 732 set.

- **You** - [Claude runs the factory until Codex has quota again (D-1222-14)](DECISIONS-full.md#d-1222-14---claude-runs-the-factory-until-codex-has-quota-again-you). Codex's dispatcher and alerts are paused. Existing limits stay.

- **Agent** - [Review priorities after Tiny history (D-1222-13)](DECISIONS-full.md#d-1222-13---review-priorities-after-tiny-history-agent). Both full-input references and grade comparisons lack independent training evidence. Leave the GPU idle.

- **Agent** - [Close Tiny history screening (D-1222-12)](DECISIONS-full.md#d-1222-12---close-tiny-history-screening-agent). The 0.0321% live gain fell short and calibration worsened. Keep current models unchanged.

- **Agent** - [Admit Tiny history scoring (D-1222-11)](DECISIONS-full.md#d-1222-11---admit-tiny-history-scoring-agent). One matched eight-bit pair on the same 723 reused histories. Estimate 210 GPU minutes, hard cap 300.

- **Agent** - [Check Tiny layer calls (D-1222-10)](DECISIONS-full.md#d-1222-10---check-tiny-layer-calls-agent). One reviewed direct observer check within the CPU allowance. Preserve both prior stops.

- **Agent** - [Hold the Tiny driver (D-1222-09)](DECISIONS-full.md#d-1222-09---hold-the-tiny-driver-agent). The interleaved model bypassed the outer observers. No full-driver verdict or scoring.

- **Agent** - [Check Tiny fixed positions (D-1222-08)](DECISIONS-full.md#d-1222-08---check-tiny-fixed-positions-agent). Verify each write against an independent recurrence while retaining all original positions. CPU only.

- **Agent** - [Isolate Tiny control shift changes (D-1222-07)](DECISIONS-full.md#d-1222-07---isolate-tiny-control-shift-changes-agent). One five-minute CPU diagnostic. Preserve the stop and exact equality requirement.

- **Agent** - [Hold Tiny scoring on shift mismatch (D-1222-06)](DECISIONS-full.md#d-1222-06---hold-tiny-scoring-on-shift-mismatch-agent). The first trained card stream failed exact equality with added reads. Preserve the stop and isolate the cause.

- **Agent** - [Prepare Tiny history measurement (D-1222-05)](DECISIONS-full.md#d-1222-05---prepare-tiny-history-measurement-agent). Check matched inputs and eight-bit state first. Allow 90 CPU minutes and no GPU time.

- **Agent** - [Close the Small gap screen (D-1222-04)](DECISIONS-full.md#d-1222-04---close-the-small-gap-screen-agent). Gap alone reduced live loss by 0.6739% but raised previous-answer loss by 0.2821%. No comparison passed all safeguards.

- **Agent** - [Admit the two Small gap arms (D-1222-03)](DECISIONS-full.md#d-1222-03---admit-the-two-small-gap-arms-agent). All 723 inputs and 1,446 saved control files matched. Allow one timed scoring ticket, 210 GPU minutes estimated and 300 maximum.

- **Agent** - [Close Tiny lapse memory and prepare the Small gap comparison (D-1222-02)](DECISIONS-full.md#d-1222-02---close-tiny-lapse-memory-and-prepare-the-small-gap-comparison-agent). No Tiny follow-up. Verify the two remaining trained Small arms against the same 723 histories before a separate scoring decision.

- **Agent** - [Close the first Small comparison (D-1222-01)](DECISIONS-full.md#d-1222-01---close-the-first-small-comparison-agent). No promotion. Live gain 0.01857% missed the 0.05% gate. The verified readout clears the sequencing requirement for the original Tiny lapse study.

## 2026-12-21

- **Agent** - [Admit the paired Small screen (D-1221-07)](DECISIONS-full.md#d-1221-07---admit-the-paired-small-screen-agent). All 723 reused histories passed input checks. Allow one timed comparison when the GPU is free, 210 minutes estimated and 300 maximum. Keep Tiny lapse memory behind the readout.

- **You** - [Measure trained arms first (D-1221-06)](DECISIONS-full.md#d-1221-06---measure-trained-arms-first-you). Use 723 reused public histories for a two-clock screen. Finish Tiny history, then prioritize Small history against its control. Defer Tiny lapse memory until the first scores. Treat 24 hours as a planning target.

- **Agent** - [Preserve the Tiny preset mask (D-1221-05)](DECISIONS-full.md#d-1221-05---preserve-the-tiny-preset-mask-agent). Both control checkpoints passed. Tiny history started automatically. Tiny lapse memory covers the remaining 65 unstarted GPU minutes.
- **Agent** - [Close Small training and keep scoring on hold (D-1221-04)](DECISIONS-full.md#d-1221-04---close-small-training-and-keep-scoring-on-hold-agent). All eight Small checkpoints matched their session masks. Keep the preset masked. The dispatcher started Tiny control under its existing permit. Tiny history and Tiny lapse memory cover 361 unstarted GPU minutes.
- **Agent** - [Keep the Small preset mask after the gap check (D-1221-03)](DECISIONS-full.md#d-1221-03---keep-the-small-preset-mask-after-the-gap-check-agent). Both Small gap passes matched the control order. Combined Small started under its existing permit. Accuracy remains unmeasured.
- **You** - [Plan offline comparisons at equal knowledge (D-1221-02)](DECISIONS-full.md#d-1221-02---plan-offline-comparisons-at-equal-knowledge-you). Keep [Reviews saved at equal knowledge (SM241)](../sm241/PLAN.md) as a scheduling idea. No participant assignments, compute allocation or queue changes.
- **Agent** - [Keep session training first and separate held work from the queue (D-1221-01)](DECISIONS-full.md#d-1221-01---keep-session-training-first-and-separate-held-work-from-the-queue-agent). Finish Small and Tiny session training before Tiny lapse memory. At the next ranking favor a credible size or speed improvement. Big proposals and January readiness still have unmet prerequisites.

## 2026-12-20

- **Agent** - [Verify Tiny checkpoint files before loading (D-1220-87)](DECISIONS-full.md#d-1220-87---verify-tiny-checkpoint-files-before-loading-agent). Test the four file hashes and arm assignments together on invented states. Preserve all four GPU slots.
- **Agent** - [Keep the four approved jobs in order (D-1220-86)](DECISIONS-full.md#d-1220-86---keep-the-four-approved-jobs-in-order-agent). The independent Tiny checks are complete. No new job qualified. The reserve remains 109 GPU minutes short.
- **Agent** - [Check Tiny evidence against independent references (D-1220-85)](DECISIONS-full.md#d-1220-85---check-tiny-evidence-against-independent-references-agent). Use invented records, states and logits to test event coverage, checkpoint structure and loss arithmetic. No GPU allocation.
- **Agent** - [Verify the Small history mask and Tiny evidence (D-1220-84)](DECISIONS-full.md#d-1220-84---verify-the-small-history-mask-and-tiny-evidence-agent). Small history completed both passes. Check the trained columns and prepare two independent Tiny validators on CPU. The GPU reserve is 109 minutes short.
- **Agent** - [Admit the paired Tiny screen (D-1220-83)](DECISIONS-full.md#d-1220-83---admit-the-paired-tiny-screen-agent). One automatic job after the four remaining session arms. Estimate 65 GPU minutes, 120 maximum. Public training histories only.
- **You** - [Benchmark lapse memory on Tiny first (D-1220-82)](DECISIONS-full.md#d-1220-82---benchmark-lapse-memory-on-tiny-first-you). Compare four past-only variants on matched public inputs after the existing session studies. Require CPU evidence and a bounded protocol before dispatch.
- **Agent** - [Keep the reserve shortfall visible (D-1220-81)](DECISIONS-full.md#d-1220-81---keep-the-reserve-shortfall-visible-agent). The source reviews are complete. Preserve all four remaining permits. Reassess on new evidence or the next wake.
- **Agent** - [Hold both Tiny compiler checks (D-1220-80)](DECISIONS-full.md#d-1220-80---hold-both-tiny-compiler-checks-agent). Preserve the isolation failure. Investigate event identity, native score routing and driver dependencies from source only.
- **Agent** - [Trace the fused cutoff decision (D-1220-79)](DECISIONS-full.md#d-1220-79---trace-the-fused-cutoff-decision-agent). Different retained ranks block arithmetic parity. Keep both offline speed checks and starting checkpoint exposure first. No additional device work.
- **Agent** - [Trace starting checkpoint exposure (D-1220-78)](DECISIONS-full.md#d-1220-78---trace-starting-checkpoint-exposure-agent). Synthetic masking preserved active codes. Check the cutoff and both offline speed proposals first. Document inherited exposure before scoring.
- **Agent** - [Check low-rank cutoff sensitivity (D-1220-77)](DECISIONS-full.md#d-1220-77---check-low-rank-cutoff-sensitivity-agent). Card signatures leave ambiguous identities. Keep scoring blocked. Test synthetic masked bytes first, then compare arithmetic near the rank cutoff.
- **Agent** - [Preserve the preset mask in export checks (D-1220-76)](DECISIONS-full.md#d-1220-76---preserve-the-preset-mask-in-export-checks-agent). Block unmasked Small export. Check public card identity first, then test masked bytes on synthetic tensors only.
- **Agent** - [Check card identity across exports (D-1220-75)](DECISIONS-full.md#d-1220-75---check-card-identity-across-exports-agent). Inspect the completed Small control first. Test card mapping on one fixed public training partition. No scoring or extra GPU time.
- **Agent** - [Compare Tiny normalization instructions offline (D-1220-74)](DECISIONS-full.md#d-1220-74---compare-tiny-normalization-instructions-offline-agent). Keep the benchmark crosswalk, completed control and recurrence checks first. No additional GPU minutes or scoring.
- **Agent** - [Check the completed control and offline arithmetic (D-1220-73)](DECISIONS-full.md#d-1220-73---check-the-completed-control-and-offline-arithmetic-agent). The public split provides no separate development cohort. Keep shared evidence and event mapping first. Defer real scoring.
- **Agent** - [Link benchmark events across both clocks (D-1220-72)](DECISIONS-full.md#d-1220-72---link-benchmark-events-across-both-clocks-agent). Keep the Tiny handoff, split feasibility and shared control checks first. Test event mapping only on invented exports.
- **Agent** - [Defer both Tiny gap candidates (D-1220-71)](DECISIONS-full.md#d-1220-71---defer-both-tiny-gap-candidates-agent). Preserve the original training schedule. Check Tiny clock effects in isolation, then resolve candidate handoff, split feasibility and shared control evidence.
- **Agent** - [Test both Tiny clocks and the candidate handoff (D-1220-70)](DECISIONS-full.md#d-1220-70---test-both-tiny-clocks-and-the-candidate-handoff-agent). Keep scoring on hold for roster and event provenance. Test control evidence in isolation first.
- **Agent** - [Bind Tiny controls to independent evidence (D-1220-69)](DECISIONS-full.md#d-1220-69---bind-tiny-controls-to-independent-evidence-agent). Keep the synthetic drivers and benchmark protocol first. Require independently verified control records before training admission.
- **Agent** - [Connect scheduling checks before scoring (D-1220-68)](DECISIONS-full.md#d-1220-68---connect-scheduling-checks-before-scoring-agent). The draft Tiny configurations matched. Keep the guard and driver work separate from training and scoring approval.
- **Agent** - [Require verified Tiny controls before launch (D-1220-67)](DECISIONS-full.md#d-1220-67---require-verified-tiny-controls-before-launch-agent). Check isolated preparation and packed shifts, then prototype the control guard and the two-clock driver. No new GPU allocation.
- **Agent** - [Check Tiny endpoints and packed shifts (D-1220-66)](DECISIONS-full.md#d-1220-66---check-tiny-endpoints-and-packed-shifts-agent). Add isolated preparation and decoded shift checks. Preserve the running Small comparison and four unused permits.
- **Agent** - [Verify Tiny query state before training admission (D-1220-65)](DECISIONS-full.md#d-1220-65---verify-tiny-query-state-before-training-admission-agent). Keep Small history running. The proposed Tiny pair needs evidence for state, control eligibility, endpoints and comparisons.
- **Agent** - [Prepare the two missing Tiny gap comparisons (D-1220-64)](DECISIONS-full.md#d-1220-64---prepare-the-two-missing-tiny-gap-comparisons-agent). Verify the masks, control dependencies, precision route and grade extraction before any new admission.
- **Agent** - [Separate scoring costs and peak replacement space (D-1220-63)](DECISIONS-full.md#d-1220-63---separate-scoring-costs-and-peak-replacement-space-agent). Keep Tiny gap feasibility and native state ownership first after the arithmetic check. Use published evidence only.
- **Agent** - [Check Tiny gap feasibility and native state ownership (D-1220-62)](DECISIONS-full.md#d-1220-62---check-tiny-gap-feasibility-and-native-state-ownership-agent). Keep shown-card recovery first. Verify whether the two missing Tiny contrasts can use existing controls. Trace repeat encoding without another answer.
- **Agent** - [Assess coverage before the next Small assignments (D-1220-61)](DECISIONS-full.md#d-1220-61---assess-coverage-before-the-next-small-assignments-agent). Keep the export check first. Rank existing GPU options before the next two assignments could exhaust the reserve margin.
- **Agent** - [Test recovery when a shown card cannot be kept (D-1220-60)](DECISIONS-full.md#d-1220-60---test-recovery-when-a-shown-card-cannot-be-kept-agent). Keep the cache and export work first. Identify when fresh counts and queue identity are required.
- **Agent** - [Bind exports to the final training pass (D-1220-59)](DECISIONS-full.md#d-1220-59---bind-exports-to-the-final-training-pass-agent). Keep the queue lifecycle and cache provenance first. Test source identity independently of exported values.
- **Agent** - [Test what exported bytes can prove (D-1220-58)](DECISIONS-full.md#d-1220-58---test-what-exported-bytes-can-prove-agent). Compare full synthetic exports and require independent mask evidence. Prepare queue lifecycle, cache provenance and wide reduction work.
- **Agent** - [Derive independent export schemas (D-1220-57)](DECISIONS-full.md#d-1220-57---derive-independent-export-schemas-agent). Check both model definitions without loading weights. Review native layers, shifts and Tiny kernel arithmetic.
- **Agent** - [Verify exported weights before native comparisons (D-1220-56)](DECISIONS-full.md#d-1220-56---verify-exported-weights-before-native-comparisons-agent). Test a strict reader on invented containers. Prepare clock and entity reviews and a Tiny storage calculation.
- **Agent** - [Review native state trajectories (D-1220-55)](DECISIONS-full.md#d-1220-55---review-native-state-trajectories-agent). Determine whether native tests cover independent state histories across rank changes and restores. Inspect pinned sources only.
- **Agent** - [Compare history features after replay (D-1220-54)](DECISIONS-full.md#d-1220-54---compare-history-features-after-replay-agent). Determine when session position and recent Again share agree again after earlier rows disappear. Use pinned sources only.
- **Agent** - [Trace native projection weights (D-1220-53)](DECISIONS-full.md#d-1220-53---trace-native-projection-weights-agent). Keep the queue and scheduling checks in order. Add a source review of disabled columns and precision through native loading.
- **Agent** - [Measure dependence on individual histories (D-1220-52)](DECISIONS-full.md#d-1220-52---measure-dependence-on-individual-histories-agent). Keep queue margins and next-card evidence first. Add a synthetic check of how many histories can change each scheduling criterion.
- **Agent** - [Bound queue changes and observed choice evidence (D-1220-51)](DECISIONS-full.md#d-1220-51---bound-queue-changes-and-observed-choice-evidence-agent). Retain local ranking and calibration first. Prepare queue sensitivity and limits of observed next-card evidence on invented inputs.
- **Agent** - [Distinguish local ranking and calibration (D-1220-50)](DECISIONS-full.md#d-1220-50---distinguish-local-ranking-and-calibration-agent). Keep session reset attribution and lane isolation first, then test within-session discrimination and threshold-local calibration on invented data.
- **Agent** - [Separate benchmark identity and scheduling evidence (D-1220-49)](DECISIONS-full.md#d-1220-49---separate-benchmark-identity-and-scheduling-evidence-agent). Preserve the grade stop. Follow the benchmark and masking work with reset attribution and a source review of scoring isolation.
- **Agent** - [Trace benchmark membership and masked training columns (D-1220-48)](DECISIONS-full.md#d-1220-48---trace-benchmark-membership-and-masked-training-columns-agent). Keep the existing grade and Tiny preparation first. No real scoring or training change.
- **Agent** - [Preserve session masks and isolate source dependencies (D-1220-47)](DECISIONS-full.md#d-1220-47---preserve-session-masks-and-isolate-source-dependencies-agent). Check compressed projection on invented matrices first. Keep real comparisons on hold.
- **Agent** - [Verify scoring requests and evidence requirements (D-1220-46)](DECISIONS-full.md#d-1220-46---verify-scoring-requests-and-evidence-requirements-agent). Test a strict request validator on invented inputs. Preserve scoring holds.
- **Agent** - [Trace clock inputs and native state formats (D-1220-45)](DECISIONS-full.md#d-1220-45---trace-clock-inputs-and-native-state-formats-agent). Check whether one export could supply all timing fields and which precision paths match native state. Calibration still needs explicit limits.
- **Agent** - [Trace native session mask compatibility (D-1220-44)](DECISIONS-full.md#d-1220-44---trace-native-session-mask-compatibility-agent). Check whether the six training masks survive export and native inference using source evidence only.
- **Agent** - [Trace calibration rules for full-pass comparisons (D-1220-43)](DECISIONS-full.md#d-1220-43---trace-calibration-rules-for-full-pass-comparisons-agent). Identify applicable rules and unresolved limits for each size and clock.
- **Agent** - [Measure live gain retained without the gap (D-1220-42)](DECISIONS-full.md#d-1220-42---measure-live-gain-retained-without-the-gap-agent). Test when the ratio to a full session gain is meaningful on invented histories.
- **Agent** - [Measure sensitivity of the live accuracy screen (D-1220-41)](DECISIONS-full.md#d-1220-41---measure-sensitivity-of-the-live-accuracy-screen-agent). Test the fixed live rules with invented paired losses and rare harm.
- **Agent** - [Separate live and scheduling decisions (D-1220-40)](DECISIONS-full.md#d-1220-40---separate-live-and-scheduling-decisions-agent). Verify the existing decision thresholds and missing evidence rules on invented reports.
- **Agent** - [Measure accuracy where due decisions change (D-1220-39)](DECISIONS-full.md#d-1220-39---measure-accuracy-where-due-decisions-change-agent). Separate gains on changed decisions from those on unchanged cards.
- **Agent** - [Check scheduling context before packing probes (D-1220-38)](DECISIONS-full.md#d-1220-38---check-scheduling-context-before-packing-probes-agent). Reject a paired packet if any required probe lacks prior context.
- **Agent** - [Check wide Tiny normalization launch arguments (D-1220-37)](DECISIONS-full.md#d-1220-37---check-wide-tiny-normalization-launch-arguments-agent). Verify the two calls share the right scratch buffer and write to separate outputs.
- **Agent** - [Restore a consistent prefix for both scheduling clocks (D-1220-36)](DECISIONS-full.md#d-1220-36---restore-a-consistent-prefix-for-both-scheduling-clocks-agent). Require the same generation for shifts and matrix factors during rank changes.
- **Agent** - [Preserve completed answers through scheduling probes (D-1220-35)](DECISIONS-full.md#d-1220-35---preserve-completed-answers-through-scheduling-probes-agent). Verify every update field after inserting probes under both clocks.
- **Agent** - [Test targeted Tiny snapshot reads (D-1220-34)](DECISIONS-full.md#d-1220-34---test-targeted-tiny-snapshot-reads-agent). Check exact partial recovery and include the owner index in storage costs.
- **Agent** - [Verify Tiny recurrence launch arguments (D-1220-33)](DECISIONS-full.md#d-1220-33---verify-tiny-recurrence-launch-arguments-agent). Check both host paths and the trainer length limit without launching kernels.
- **Agent** - [Restore previous answers across packed batches (D-1220-32)](DECISIONS-full.md#d-1220-32---restore-previous-answers-across-packed-batches-agent). Exclude cold starts and cuts without prior context. Check dormant cards without replaying answers.
- **Agent** - [Check complete batched scheduling inputs (D-1220-31)](DECISIONS-full.md#d-1220-31---check-complete-batched-scheduling-inputs-agent). Require all 98 fields to agree with scalar references across six masks.
- **Agent** - [Test safe replacement of shared Tiny snapshots (D-1220-30)](DECISIONS-full.md#d-1220-30---test-safe-replacement-of-shared-tiny-snapshots-agent). Keep full copies for dense updates. Check sparse savings under simulated interruptions.
- **Agent** - [Match idle queue scores to recorded scheduling predictions (D-1220-29)](DECISIONS-full.md#d-1220-29---match-idle-queue-scores-to-recorded-scheduling-predictions-agent). Verify the same score for a repeated card before reporting stability and accuracy together.
- **Agent** - [Trace previous-answer ownership through packed queries (D-1220-28)](DECISIONS-full.md#d-1220-28---trace-previous-answer-ownership-through-packed-queries-agent). Verify which prior update each synthetic probe reads, including cold starts.
- **Agent** - [Compare scheduling accuracy at matched review times (D-1220-27)](DECISIONS-full.md#d-1220-27---compare-scheduling-accuracy-at-matched-review-times-agent). Check uncertainty for the same synthetic reviews at both clocks and withhold unsupported intervals.
- **Agent** - [Check the remaining session clocks (D-1220-26)](DECISIONS-full.md#d-1220-26---check-the-remaining-session-clocks-agent). Keep the two optional full-input comparisons separate from the primary reports.
- **Agent** - [Verify Tiny gradients across capture boundaries (D-1220-25)](DECISIONS-full.md#d-1220-25---verify-tiny-gradients-across-capture-boundaries-agent). Compare uninterrupted recurrence gradients with sliced captures on four invented heads.
- **Agent** - [Separate Small gap effects at both clocks (D-1220-24)](DECISIONS-full.md#d-1220-24---separate-small-gap-effects-at-both-clocks-agent). Compare four Small arms on identical eligible reviews and retain the full live reference separately.
- **Agent** - [Verify matched reports from scoring files (D-1220-23)](DECISIONS-full.md#d-1220-23---verify-matched-reports-from-scoring-files-agent). Require the paired report to use exactly the verified synthetic files.
- **Agent** - [Verify previous-answer shift storage (D-1220-22)](DECISIONS-full.md#d-1220-22---verify-previous-answer-shift-storage-agent). Compare the next true read with and without extra synthetic scheduling probes.
- **Agent** - [Bind scoring packets to trained endpoints (D-1220-21)](DECISIONS-full.md#d-1220-21---bind-scoring-packets-to-trained-endpoints-agent). Require evidence of the checkpoint, mask and actual state format before reduction.
- **Agent** - [Authenticate benchmark membership (D-1220-20)](DECISIONS-full.md#d-1220-20---authenticate-benchmark-membership-agent). Test source mask changes that preserve prediction bytes and coverage totals.
- **Agent** - [Bind refreshes to exact candidate IDs (D-1220-19)](DECISIONS-full.md#d-1220-19---bind-refreshes-to-exact-candidate-ids-agent). Compare reordered score and target fragments with a full synthetic rebuild.
- **Agent** - [Recover Tiny snapshots from shared records (D-1220-18)](DECISIONS-full.md#d-1220-18---recover-tiny-snapshots-from-shared-records-agent). Test direct recovery and pruning on invented histories. Preserve the reverse test stop.
- **Agent** - [Check wide Tiny normalization addresses (D-1220-17)](DECISIONS-full.md#d-1220-17---check-wide-tiny-normalization-addresses-agent). Keep the failed snapshot test stopped and check cross-channel indexing on CPU.
- **Agent** - [Identify sparse scheduling coverage before scoring (D-1220-16)](DECISIONS-full.md#d-1220-16---identify-sparse-scheduling-coverage-before-scoring-agent). Test source-derived coverage and exclusion reasons on invented histories.
- **Agent** - [Trace Tiny gradient copies in the carried path (D-1220-15)](DECISIONS-full.md#d-1220-15---trace-tiny-gradient-copies-in-the-carried-path-agent). Trace layout changes in a synthetic CPU graph before considering any copy optimization.
- **Agent** - [Check Tiny recurrence indexing before compilation (D-1220-14)](DECISIONS-full.md#d-1220-14---check-tiny-recurrence-indexing-before-compilation-agent). Inspect the generated offsets and reductions using a CPU reference.
- **Agent** - [Keep the newest Tiny recovery point complete (D-1220-13)](DECISIONS-full.md#d-1220-13---keep-the-newest-tiny-recovery-point-complete-agent). Compare reverse patches against full and forward snapshots on invented histories.
- **Agent** - [Compare four Tiny heads within the capture limit (D-1220-12)](DECISIONS-full.md#d-1220-12---compare-four-tiny-heads-within-the-capture-limit-agent). Test a blockwise comparator under the existing 128 MiB limit.
- **Agent** - [Preserve mixed metadata through encoding (D-1220-11)](DECISIONS-full.md#d-1220-11---preserve-mixed-metadata-through-encoding-agent). Check whether exact integer joins survive batch encoding on invented histories.
- **Agent** - [Report paired recall one history at a time (D-1220-10)](DECISIONS-full.md#d-1220-10---report-paired-recall-one-history-at-a-time-agent). Combine loss, ranking and calibration in a memory-bounded synthetic report.
- **Agent** - [Account for retained Tiny snapshots (D-1220-09)](DECISIONS-full.md#d-1220-09---account-for-retained-tiny-snapshots-agent). Count retained bases, replacement peaks and replay depth at identical recovery points.
- **Agent** - [Assess Tiny backward memory layout (D-1220-08)](DECISIONS-full.md#d-1220-08---assess-tiny-backward-memory-layout-agent). Identify extra copies and scratch storage before any separate device proposal.
- **Agent** - [Connect session evidence across stages (D-1220-07)](DECISIONS-full.md#d-1220-07---connect-session-evidence-across-stages-agent). Bind verified receipts, reconcile recall estimates and compare split state storage on invented inputs.
- **Agent** - [Trace event keys and define queue requirements (D-1220-06)](DECISIONS-full.md#d-1220-06---trace-event-keys-and-define-queue-requirements-agent). Locate the earliest missing event identity proof and consolidate reviewer and browser requirements.
- **Agent** - [Bind comparison roles and training cost (D-1220-05)](DECISIONS-full.md#d-1220-05---bind-comparison-roles-and-training-cost-agent). Verify which endpoints belong together and separate training time from queue occupancy.
- **Agent** - [Check effective rates and factor arithmetic (D-1220-04)](DECISIONS-full.md#d-1220-04---check-effective-rates-and-factor-arithmetic-agent). Compare restored optimizer settings and isolate low-rank quantization on CPU.
- **Agent** - [Trace clock ownership (D-1220-03)](DECISIONS-full.md#d-1220-03---trace-clock-ownership-agent). Require an independent source map and trace event identity through preprocessing.
- **Agent** - [Protect exact metadata keys (D-1220-02)](DECISIONS-full.md#d-1220-02---protect-exact-metadata-keys-agent). Test a reference fix and check the reader independently on invented tables.
- **Agent** - [Verify session input and continuation keys (D-1220-01)](DECISIONS-full.md#d-1220-01---verify-session-input-and-continuation-keys-agent). Check metadata precision, clock alignment, optimizer ownership and state across chunks.

## 2026-12-19

- **Agent** - [Assess recovery and refresh costs (D-1219-27)](DECISIONS-full.md#d-1219-27---assess-recovery-and-refresh-costs-agent). Trace answer recovery, full refresh work and fallback persistence.
- **Agent** - [Check missing scores and queue recovery (D-1219-26)](DECISIONS-full.md#d-1219-26---check-missing-scores-and-queue-recovery-agent). Trace empty results, fallback targets and the displayed card during refresh.
- **Agent** - [Check threshold precision and queue changes (D-1219-25)](DECISIONS-full.md#d-1219-25---check-threshold-precision-and-queue-changes-agent). Separate numeric boundaries, sibling suppression and day rollover from model changes.
- **Agent** - [Trace restored predictions and rollback capacity (D-1219-24)](DECISIONS-full.md#d-1219-24---trace-restored-predictions-and-rollback-capacity-agent). Check card-only lookups and batch size limits in build 126.
- **Agent** - [Check answer clocks and queue coverage (D-1219-23)](DECISIONS-full.md#d-1219-23---check-answer-clocks-and-queue-coverage-agent). Verify the scheduling clock and partial refresh path, then check cache separation, minimum selections, state costs and publication.

- **Agent** - [Trace queue deadlines and undo storage (D-1219-22)](DECISIONS-full.md#d-1219-22---trace-queue-deadlines-and-undo-storage-agent). Use build 126 source to check timer behavior and bound Small fallback storage.

- **Agent** - [Check paired ranks and displayed counts (D-1219-21)](DECISIONS-full.md#d-1219-21---check-paired-ranks-and-displayed-counts-agent). Add two synthetic checks for paired discrimination and deck limits while the Small control trains.

- **Agent** - [Check prior metadata and restored identities (D-1219-20)](DECISIONS-full.md#d-1219-20---check-prior-metadata-and-restored-identities-agent). Track unsafe updates through a synthetic prefix and verify identity replay after restore and undo.

- **Agent** - [Prepare idle queue and four-cell reports (D-1219-19)](DECISIONS-full.md#d-1219-19---prepare-idle-queue-and-four-cell-reports-agent). Preserve the failed cost check. Prepare independent synthetic comparisons of idle scheduling and live recall.

- **Agent** - [Trace metadata and batch entity codes (D-1219-18)](DECISIONS-full.md#d-1219-18---trace-metadata-and-batch-entity-codes-agent). Check what was known at the last answer and preserve independent entity codes in synthetic batches.

- **Agent** - [Check paired evidence and ranking at scale (D-1219-17)](DECISIONS-full.md#d-1219-17---check-paired-evidence-and-ranking-at-scale-agent). Bind probabilities and grade costs, retain metadata strata and check sorted ranks against exhaustive comparisons. Synthetic CPU work only.

- **Agent** - [Preserve session identity codes (D-1219-16)](DECISIONS-full.md#d-1219-16---preserve-session-identity-codes-agent). Check that extending a synthetic history cannot rewrite past inputs. Keep training unchanged.

- **Agent** - [Prepare session inputs and budget evidence (D-1219-15)](DECISIONS-full.md#d-1219-15---prepare-session-inputs-and-budget-evidence-agent). Bind endpoint metadata, check applicable speed limits and keep paired metrics and exclusion evidence separate. CPU preparation only.

- **Agent** - [Verify split and trainer prerequisites (D-1219-14)](DECISIONS-full.md#d-1219-14---verify-split-and-trainer-prerequisites-agent). Prepare synthetic eligibility checks and read-only Tiny and Big source reviews. No scoring or device admission.

- **Agent** - [Align history order and grade comparisons (D-1219-13)](DECISIONS-full.md#d-1219-13---align-history-order-and-grade-comparisons-agent). Bind paired draws to roster order and test distinct grade packets against strict limits. Invented histories only.

- **Agent** - [Bind state formats and paired recall (D-1219-12)](DECISIONS-full.md#d-1219-12---bind-state-formats-and-paired-recall-agent). Verify effective card and note formats and assemble paired evidence on invented histories before any scoring.

- **Agent** - [Retain original loss and ranking evidence (D-1219-11)](DECISIONS-full.md#d-1219-11---retain-original-loss-and-ranking-evidence-agent). Preserve historical costs and prepare exact interval ranks and wide Tiny dispatch checks. CPU preparation only.

- **Agent** - [Bind recall and execution evidence (D-1219-10)](DECISIONS-full.md#d-1219-10---bind-recall-and-execution-evidence-agent). Trace raw recall, restore original packed order and distinguish Tiny recurrence routes. CPU preparation only.

- **Agent** - [Verify count and scorer implementations (D-1219-09)](DECISIONS-full.md#d-1219-09---verify-count-and-scorer-implementations-agent). Check deck count definitions, effective state formats and historical loss compatibility on CPU. Keep training and scoring gates unchanged.

- **Agent** - [Separate schedule eligibility from observed timing (D-1219-08)](DECISIONS-full.md#d-1219-08---separate-schedule-eligibility-from-observed-timing-agent). Prepare matched endpoints, delayed count invalidation checks and wide Tiny result collection on CPU only. Scoring stays on hold.

- **Agent** - [Preserve evidence before aggregation (D-1219-07)](DECISIONS-full.md#d-1219-07---preserve-evidence-before-aggregation-agent). Prepare query-level grade evidence, trace development eligibility and prepare long Tiny parity checks on CPU. No scoring or device admission.

- **Agent** - [Trace queue refresh differences (D-1219-06)](DECISIONS-full.md#d-1219-06---trace-queue-refresh-differences-agent). Keep explicit feature masks. Prepare diagnostics for query packing, delayed refreshes and non-session clocks on invented inputs.

- **Agent** - [Prepare session evidence before scoring (D-1219-05)](DECISIONS-full.md#d-1219-05---prepare-session-evidence-before-scoring-agent). Prioritize the two-pass receipt reader, an upstream trace of Instant labels and a matched comparison specification. Training stays unchanged.

- **Agent** - [Require session masks on reload (D-1219-04)](DECISIONS-full.md#d-1219-04---require-session-masks-on-reload-agent). Verify the masks independently of weights. Prepare session history, learning guards and recall discrimination checks on synthetic inputs. Continue the existing training schedule.

- **Agent** - [Keep the Tiny training control (D-1219-03)](DECISIONS-full.md#d-1219-03---keep-the-tiny-training-control-agent). The selector preserved exact results but did not clear timing noise. Keep the public session studies first. Prepare the long recurrence and normalization checks on CPU.

- **Agent** - [Refill the session research reserve (D-1219-02)](DECISIONS-full.md#d-1219-02---refill-the-session-research-reserve-agent). Separate the gap from position and recent lapses on Small and Tiny. Maintain a day of unstarted GPU work and three independent CPU milestones. Keep the operator responsible until replenishment is verified.

- **You** - [Automatic bounded speed comparisons (D-1219-01)](DECISIONS-full.md#d-1219-01---automatic-bounded-speed-comparisons-you). Proceed with the Tiny selector benchmark (W01-DEVICE). Remove per-round approval for speed experiments within budget that preserve correctness.

## 2026-12-17

- **Agent** - [Test anchored membership and order (D-1217-12)](DECISIONS-full.md#d-1217-12---test-anchored-membership-and-order-agent). Prior Small for the queue and current Small at presentation merit further testing. Keep build 126 unchanged.

- **You** - [Put session inputs and stable due counts first (D-1217-11)](DECISIONS-full.md#d-1217-11---put-session-inputs-and-stable-due-counts-first-you). Prioritize accurate recall at question time and stable membership and Ascending R between answers. Keep approved grade-weight work in the background.

- **Agent** - [Hold Tiny scoring and preserve the training reserve (D-1217-10)](DECISIONS-full.md#d-1217-10---hold-tiny-scoring-and-preserve-the-training-reserve-agent). Training counts matched. Grade identity is unverified. Three CPU checks are complete. Keep the approved order. The next dispatch would leave 16 hours 10 minutes in reserve.

- **Agent** - [Rank the live training reserve (D-1217-09)](DECISIONS-full.md#d-1217-09---rank-the-live-training-reserve-agent). Test Tiny final-pass grade retention (SM233), live Small weighting (SM234) and Tiny loss sensitivity (SM235). Refill before reaching the 24-hour floor. No automatic scoring or release.

- **You** - [Maintain a day of eligible GPU work (D-1217-08)](DECISIONS-full.md#d-1217-08---maintain-a-day-of-eligible-gpu-work-you). Keep 24 hours ready, dispatch approved work automatically and add an independent local watchdog. Approve one untimed Tiny coverage check (W01-ELIGIBLE).

- **You** - [Classify factory prerequisites (D-1217-07)](DECISIONS-full.md#d-1217-07---classify-factory-prerequisites-you). Create work the factory can do at each audit. Reserve Blocked for outside dependencies and On hold for a decision you can make now.

- **You** - [Test Big and Small in isolated scratch (D-1217-06)](DECISIONS-full.md#d-1217-06---test-big-and-small-in-isolated-scratch-you). Synthetic test adapters and execution approved. Preserve the unmodified baseline, production and data boundaries.

- **Agent** - [Prioritize work inside training updates (D-1217-05)](DECISIONS-full.md#d-1217-05---prioritize-work-inside-training-updates-agent). The saved training timeline (SM232-TIME) caps the benefit of eliminating gaps at 1.17% for Small and 1.81% for Tiny. Keep existing Tiny kernels pending long-sequence parity. No new timing round.

- **Agent** - [Keep scheduling on the rollback (D-1217-04)](DECISIONS-full.md#d-1217-04---keep-scheduling-on-the-rollback-agent). Causal Small (SM232) missed the prospective accuracy target. Keep the live gain as research evidence. Synthetic cold states and delayed labels passed after a first-answer fix. Hold native changes, confirmation and new training.

- **You** - [Test past-only session inputs and stable due counts (D-1217-03)](DECISIONS-full.md#d-1217-03---test-past-only-session-inputs-and-stable-due-counts-you). Start Causal Small (SM232) with four matched arms. Continue eligible work within the same wake. Source and compiler recovered for the isolated Big build (BIG-BINARY). Compilation only.

- **Agent** - [Keep live Small and hold scheduling (D-1217-02)](DECISIONS-full.md#d-1217-02---keep-live-small-and-hold-scheduling-agent). Current Small won at question time but failed at the last answer. Require separate native checks for Big.

- **Agent** - [Idle refresh and timing (D-1217-01)](DECISIONS-full.md#d-1217-01---separate-idle-refresh-from-the-primary-comparison-agent). Check finalized Small scores at two more thresholds and require separate evidence for Big.

## 2026-12-16

- **You** - [Campaign session inputs (D-1216-24)](DECISIONS-full.md#d-1216-24---study-campaign-session-inputs-you). Queue a separate internal comparison by prior scheduling history.

- **You** - [Overnight Small comparison (D-1216-23)](DECISIONS-full.md#d-1216-23---match-six-bit-state-overnight-you). Compare both Small generations with six-bit state on the standard public cohort. Keep campaign data separate.

- **Agent** - [Small scheduling screen (D-1216-22)](DECISIONS-full.md#d-1216-22---hold-both-scheduling-estimators-agent). Hold both estimators. Prior Small led this pilot. Investigate fallback cost before considering a release.

- **You** - [Small scheduling and Ascending R (D-1216-21)](DECISIONS-full.md#d-1216-21---prioritize-stable-scheduling-you). First priority for Thursday 17 December. Aim for a late-afternoon readiness recommendation. No automatic release.

- **Agent** - [Small clock controls (D-1216-20)](DECISIONS-full.md#d-1216-20---isolate-the-query-prefix-agent). Hold prospective scoring until earlier inputs are independent of later cards and the query time is defined.

- **Agent** - [Small timing controls and Tiny checks (D-1216-19)](DECISIONS-full.md#d-1216-19---separate-timing-effects-agent). Preserve observed inputs. Prepare synthetic clock controls before any further scoring.

- **You** - [Small query-gap sensitivity (D-1216-18)](DECISIONS-full.md#d-1216-18---benchmark-query-gaps-you). Benchmark the gap input on public held-out reviews. Review the first results before expanding.

- **Agent** - [Answer-time input consistency and Tiny speed and storage (D-1216-17)](DECISIONS-full.md#d-1216-17---consume-the-verified-training-bytes-agent). Require the prototype loader to consume the bytes it verifies. Keep training and the state format unchanged.

- **Agent** - [Tiny state headers and training order (D-1216-16)](DECISIONS-full.md#d-1216-16---retain-every-padding-contribution-agent). Keep all gradients and the current format. Test fixed-size indices in the stock trainer first.

- **Agent** - [Answer-time loader checks (D-1216-15)](DECISIONS-full.md#d-1216-15---keep-the-answer-time-loader-isolated-agent). Keep the patch isolated. Check padding gradients first, then compare smaller Tiny state headers and stable ordering without sorting.

- **Agent** - [Tiny padding and storage checks (D-1216-14)](DECISIONS-full.md#d-1216-14---investigate-duplicate-reads-in-tiny-training-agent). Investigate repeated reads of row zero. Keep current training and storage unchanged. Prepare the isolated answer-time loader.

- **You** - Count distinct campaign uploader groups over a rolling four hours on each existing hourly check. Log aggregates privately. Alert the discussion once per sharp drop under the [campaign monitoring rule](DECISIONS-full.md#d-1216-13---monitor-campaign-uploaders-hourly-you).

- **Agent** - [Tiny recurrence and pooled priors (d3a2a497)](https://github.com/JSchoreels/anki-rwkv/blob/d3a2a497e01732e138367d05e4a85eff99c80de7/docs/GPU_OPTIMIZATIONS.md). Short sequences can increase checkpoint storage. Establish their frequency before proposing a kernel change. Pooled answer-time rates matched both synthetic cases.

- **Agent** - [Teacher eligibility and input checks (41dd2d47)](https://github.com/JSchoreels/anki-rwkv/blob/41dd2d476c0d9b10458add1efd7595b1e6ee4b18/docs/GPU_OPTIMIZATIONS.md). Park teaching Curve from the next visit (ACC-NEXT) pending verified teacher ancestry. Check each filtered training export against an independently recorded digest. The synthetic worker rejected all three substitutions. Review memory held for backward and pooled answer-time priors.

- **Agent** - Keep the [eight-bit Tiny format (T24-SIZE)](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/paired.rs#L26-L55). Each paired card or note takes 637, 925 or 1,501 bytes depending on its own answer count. No demonstrated savings.

- **Agent** - [Tiny backward review (W05)](https://github.com/JSchoreels/anki-rwkv/blob/44ada2189ae8c67d015ccc373839ec2df885d2ec/artifacts/small-model/sm228/cpu-checks.md) found gaps in long-history kernel coverage. Keep the current trainer. CPU row ordering and synthetic worker guards passed. No device change.

- **Agent** - [Full Tiny update timing (SM228)](https://github.com/JSchoreels/anki-rwkv/blob/4659f62dc51c827635fc8b11476132278cf87b9a/artifacts/small-model/sm228/sm228-result.md) put about 68% of full-step time in backward. Review existing kernels and test worker bindings and carried row order on CPU. No measured speedup.

- **Agent** - Register [full Tiny update timing (SM228)](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/artifacts/small-model/sm228/design.md) after matching all 25 prepared batches and masks. One timing ticket capped at five GPU minutes. No evaluation or optimizer change.

- **Agent** - Close [synthetic six-bit arithmetic (SM227)](https://github.com/JSchoreels/anki-rwkv/blob/6ac2b10172d7777998d2f0a46a449a010001f793/artifacts/small-model/sm227/sm227-result.md) without a fix. Keep eight-bit factors. Time between updates (STEP-GAPS) is only 1.53–1.77% of training time. Prepare full-step timing and ordered mask checks. Require separate paths before an answer-time fit.

- **Agent** - Start [synthetic six-bit arithmetic (SM227)](https://github.com/JSchoreels/anki-rwkv/blob/b33df2e43b4541c6c50c3d23c76f25ddacefa55c/artifacts/small-model/sm227/design.md) with one GPU check capped at five minutes. Keep user scoring stopped. Measure gaps between updates and test answer-time input separation independently.

- **Agent** - Keep 20% grade weight as the [filtered Tiny control (SM226)](https://github.com/JSchoreels/anki-rwkv/blob/164ceed28849de5b962b81250e2d2fec668c91c0/artifacts/small-model/sm226/sm226-result.md). Instant loss fell 0.0855% on the matched pair but was 0.0090% above the previous mixed-weight pair (SM223). No new leader or exploration credit.

- **Agent** - Start the [filtered Tiny recipe comparison (SM226)](https://github.com/JSchoreels/anki-rwkv/blob/5a597d23942c13256d63e701e77c676dcea8c525/artifacts/small-model/sm226/design.md), 850 GPU minutes estimated and 1,000 maximum. Compare stock and 20% grade weighting on identical revised inputs. Require verified exports, matched exposures and parity before training. The timing review of the gradient trial (SM224) found 594 of 780 GPU minutes in the four cool-down passes.

- **You** - Keep independent work moving while a decision is open. Check eligible GPU work first, then CPU preparation including training-speed analysis. Keep explicit stops, budgets and approval limits.

- **You** - Close human anomaly review (DQ09) and resume the factory. Extend the fixed training exclusion (DQ08) in the same original history by 1,856,738 reviews. Keep its first 478,000 reviews, later additions and all other flagged intervals. Evaluation stays unchanged.

## 2026-12-14

- **You** - Publish the aggregate [long-session comparison (DQ10)](https://jschoreels.github.io/anki-rwkv/docs/data-quality/#sessions) and [rapid rating flags](https://jschoreels.github.io/anki-rwkv/docs/data-quality/#review-flags). With five-minute breaks, 197 public histories and 221 campaign groups had a four-hour session. Keep individual flags local. The human decision (DQ09) remains pending.

- **Agent** - [Public training anomaly checks (DQ09)](https://github.com/JSchoreels/anki-rwkv/blob/5c489f8f1e9dce17eab8d443da4e17637a490fb9/docs/DATA_QUALITY.md#december-14-review) covered 19 flagged intervals in 11 histories. CPU inspection is complete. Keep the fixed exclusion (DQ08) unchanged and await Jonathan’s decision before the next expensive training comparison.

- **You** - Move human anomaly review (DQ09) to the week of 14 December. Complete CPU detection and human review of public training histories before the next expensive training comparison. Keep the fixed exclusion (DQ08) unchanged and January donation-only readiness (SM176) separate.

- **Agent** - Hold [Six-bit Tiny states (SM225)](https://github.com/JSchoreels/anki-rwkv/blob/93ec2b331996736d7f4e1cbc6312925503be3f98/artifacts/small-model/sm225/sm225-result.md) after one CPU/GPU difference exceeded the strict limit. No quality verdict. January readiness (SM176) has a nominal margin of 921 donor groups. Eligibility and disjointness remain open. Human anomaly review (DQ09) tested on synthetic examples only.

- **Agent** - Stop [Separate recall and grade gradients (SM224)](https://github.com/JSchoreels/anki-rwkv/blob/f9ce151582fdbe55273da478c98dd406b38bc7b1/artifacts/small-model/sm224/sm224-result.md). Matched pair loss rose 0.1219% and conditional grade loss rose 0.6660%. Keep the confirmed ordinary recipe. Correct the earlier mix-up between six-bit factors and four-bit shifts. Run [Six-bit Tiny states (SM225)](https://github.com/JSchoreels/anki-rwkv/blob/d04d8a5d5d5c43f7e9af15604f162671afd14530/artifacts/small-model/sm225/design.md) on the same standard users, 40 GPU minutes estimated and 60 maximum. No change to Anki.

- **Agent** - [Mixed-weight Tiny confirmation (SM223)](https://github.com/JSchoreels/anki-rwkv/blob/d53c532f88f1822eee3ca47d1ac58976c3ea56a1/artifacts/small-model/sm223/sm223-result.md) passed on both seeds. Review integration separately. Start [Separate recall and grade gradients (SM224)](https://github.com/JSchoreels/anki-rwkv/blob/28ab01eece92b9f5beae18512d7ba0a3be3d5256/artifacts/small-model/sm224/design.md) with a fresh filtered ordinary control, seed 2026, 900 GPU minutes estimated and 1,000 budgeted. No export or change of defaults.

## 2026-12-13

- **You** - For future training, exclude the verified 500,000-review interval (DQ08) from the public history in [issue #10](https://github.com/JSchoreels/anki-rwkv/issues/10). Keep the first 2,334,738 reviews and any later additions. Require fresh filtered inputs, caches and targets on both sides of each new comparison. Preserve the active Mixed-weight Tiny confirmation (SM223). Add the January anomaly detector (DQ09) to January readiness (SM176) for human review only.

- **Agent** - Stop the tested correction for Surprising lapses (ACC-REVISION). Park Two weights for Tiny (ACC-RETRY) for lack of independent Tiny predictions. Both checks are accounted for. Separate recall and grade gradients (ACC-SPLIT) keeps the next eligible training slot after confirmation and the required reviews.

- **You** - Check Surprising lapses (ACC-REVISION) and Two weights for Tiny (ACC-RETRY) on saved predictions first. After both assessments and Mixed-weight Tiny confirmation (SM223), prioritize Separate recall and grade gradients (ACC-SPLIT) for the next eligible training slot. Teach Curve from the next visit (ACC-NEXT) remains a proposal.

- **Agent** - Mixed-weight Tiny (SM222) passed on its first seed. The fixed pair gained 0.0988% on Instant with both grade losses within limits. Run the same screen with cool-down seed 2026 (SM223). Keep Anki unchanged pending confirmation.

- **You** - Bring the other factory pages into the same frontend. **Agent** - Build all eight interactive pages with React, TypeScript and Vite. Keep the consent guides static and the generated data-quality report independent.

- **Agent** - Check the assembled factory pages in Chrome before publishing. The architecture review found navigation, filtering and missing plan status failures that the original tests missed.

- **You** - Adopt React, TypeScript and Vite for the factory overview and archive. **Agent** - Keep the existing GitHub Pages URLs, shared navigation, publisher and public JSON files. Check the actual React components before deployment.

- **You** - Keep the last 48 hours of results on the overview and separate the archive. Compare each recent model with the best of its size and Big two-head. **Agent** - Use the same percentage-point scale for both gaps and build each menu from its own page.

- **You** - Put a ranked list of recent models below Current leaders. **Agent** - Compare individual 8-bit models on 716 matched users. Small trained on labels alone (SM205) leads Instant and Big with session inputs (SM187) leads Curve. Separate the four historical rows with input leakage. Keep Anki defaults unchanged.

- **You** - Put the current family and accuracy first on the factory page, followed by live work and the plan. **Agent** - Compare the integrated opt-in and default pairs on 716 common users. Big has the lowest Curve loss. Small and Big are too close to call on Instant. No model selection change.

- **You** - Use English in chat and automated updates. **Agent** - Apply the proposed four-week planning targets as guidance. Review actual GPU hours weekly and milestones monthly within the current authorization.

- **You** - Keep factory work moving automatically within existing priorities and limits. Use a short name with each ID. The next screen is the mixed-weight Tiny Instant-Only (SM222, proposed as SM221-MIX). Keep the existing grade limits and stopping rule.

## 2026-12-12

- **Agent** - Recall-only Tiny cool-down (SM221) is a NO GO. The ensemble reduced Instant LogLoss by 0.1490%, but both grade losses exceeded their limits. Keep the SM217 pair at 0.68, skip a second seed and export, and exclude this result from the stopping-rule count.

- **You** - Codex took over factory supervision and audits during SM221. Claude paused its hourly check and completion waiter. Training and donation processing continued. The dashboard publisher now leaves unrelated local commits alone.

- **Agent** - Small recall-weighted seed check (SM220): NO GO by the pre-registered rule (seed 2026 decisive -0.0176%,
  short of -0.02%; 732 set -0.026% on both seeds). Real but small gain; kept the rule, no export. Not a stopping-rule go.

- **Agent** - SM219 export done: fork main + next-family fa5418b45 (sm217tth + sm217tio, weight 0.68; old pair still
  bundled). 489 rwkv tests pass in both builds; package parity f32/int8 <= 3.5e-6. Mac: pull + `just build`.

- **Agent** - Tiny recall-weighted export prep (SM219): READY, all gates pass (vs shipped ensemble -0.036%, heads better).
  Export sm217tio + sm217tth (weight 0.68) to the fork's next-family Tiny, replacing sm204tio + sm209tth. Decisive
  re-check target changed after launch to the 761 users SM217 scored (same 4 users OOM for every Tiny model).

- **Agent** - Recall-weighted Tiny instant pair (SM217): GO at the free bar, seed-checked (ensemble -0.034% / -0.036%,
  mean -0.035%; not a stopping-rule go). Export prep SM219 uses the seed 2026 pair (Instant-Only K 0 + two-head K 0.2;
  not selected among nine pairs). The Instant-Only's grade-split cost (+0.42%, guard +1.0%) is accepted. Small K 0
  (+one seed, -0.026%) waits for a second seed.

## 2026-12-10

- **Agent** - Next screen: recall-weighted loss on both Tiny instant models (SM217). A CPU pre-check showed about a
  third of SM216's Tiny gain is lost inside the shipped ensemble, so the two-head member (`sm209tth` recipe) gets the
  same loss change (K 0.2 / 0) and pairs are judged on the ensemble, with a second seed. New guard on the grade split
  (+1.0%), since the app shows grade probabilities and uses them for answer times.

- **Agent** - Recall-weighted instant loss (SM216): Tiny K 0.2 GO at the free bar (instant -0.0355% vs `sm204tio`, 732
  REF; -0.035% at T24, -0.026% decisive), single seed; Small no go (-0.018%). Not a stopping-rule go. No export until a
  second seed confirms it; the next screen follows the K trend with seeds.

- **Agent** - Next screen: recall-weighted instant loss (SM216), an Instant-Only extra pass with the unscored
  "which grade, given a pass" part of the loss down-weighted (K = 1 control, 0.5, 0.2); Tiny first, Small only if a
  Tiny arm reaches -0.01%. Free change (0.02% bar). Picked after CPU pre-checks ruled out cool-down soups, a curve-head
  ensemble member, learned stacking and seven new show-time inputs. G1 bitwise.

- **Agent** - The curve-weighted extra pass Tiny (`sm209tth`, SM209 arm X2) replaces `sm197tth` as the next family's
  Tiny two-head on fork main and next-family (aa68c49c6): answer-time head 0.14% better, recalibration go, Tiny instant
  ensemble weight 0.66 with `sm204tio` (-0.09% vs the Instant-Only alone). `sm197tth` stays bundled (SM214).

- **Agent** - Outside draft PR #6 (mcgrizzz, opt-in non-increasing curve) reviewed (SM215): default off is
  bit-identical, opt-in claims hold (one float32 floor to add). Review posted; merge with a follow-up once the author
  marks it ready (your "if we can merge something" of 12-10). Using it for a Big needs a separate port.

- **You** - Big app curve fix integrated and documented everywhere, crediting mcgrizzz (issue #5): the fork's PyTorch
  developer runners follow the same 1-day rule, fork and repository docs and the Hugging Face staging copies no longer
  say the app ignores the residual. Hugging Face upload blocked: no valid write credential on the PC.

- **Agent** - Big app curve scored (SM213): with the fork fix, Big's app curve is within 0.01% of the published curve
  (-0.21% vs the app curve before 12-09 on the 732 set, -0.12% on the decisive users). The package reference and
  integration notes are on main; the small-vs-big page says which curve the app uses. Results posted on issue #5.

- **Agent** - Small session-teacher cool-down + curve-weighted extra pass (SM210): no go. Instant -0.04% but curve
  +0.024% on the 732 set (limit +0.02%); one seed. No second seed: even a pass would gain under 0.05%. The next family
  keeps its Small two-head; Tiny's SM209 arm X2 is exported alone (answer-time head refit and ensemble weight first).

## 2026-12-09

- **You** - "ok to all": PR #4 merged with its provenance pins and the same guard in the packaged reference (7f79b0d2,
  CI vectors pass). Big's trained curve residual is now applied in the fork runtime, never rising after 1 day (fork
  main 55b007114; Small and Tiny bit-identical; 30-user CPU check -0.116% vs the old app curve). Big's app curve gets
  its own numbers in our tables after the full scoring (SM213, Thu morning).

- **Agent** - Outside PR #4 and issue #5 tested (your OK to test and comment): the interp() clamp (SM212) is
  bit-identical with 0% score effect, merge is yours. Issue #5 review (SM211): for Big only, the app's curve is
  0.15-0.24% worse than the curve we publish, because the runtime drops Big's trained residual. Proposed fix: apply the
  residual in the runtime with a running minimum from 1 day (no GPU); yours to decide. GPU replication on hold.

- **You** - F22 is the default training mode: PyTorch's deterministic mode is off in the trainer
  (`scripts/expertium_decay.py`) unless a run sets `"nondeterministic": false`. Bit-identical weights, 7-11% faster
  (SPEED0093, SPEED0094). Scorers stay in deterministic mode. Runs already in progress (SM210) keep their tree.

- **Agent** - Curve-weighted extra pass (SM209): go. The session-teacher Tiny two-head with the extra pass and the curve
  loss weighted twice (SM209 arm X2) gains 0.09% instant (0.10% decisive) vs the next-family Tiny two-head, curve
  unchanged; both seeds pass alone. It becomes the next family's Tiny two-head candidate. Week 50 has its first go of
  at least 0.05%, so the stopping rule resets. Next: the same recipe for Small (SM210), then one export of both.

- **Agent** - Next screen: curve-weighted extra pass on the session-teacher Tiny (SM209). SM207's Tiny two-head beat the
  next family on instant but missed the curve limit by 0.002%; SM209 gives it the next family's extra pass with the
  curve loss weighted twice or normally (free change, 0.02% bar). Running since 07:42, done about 18:00.

- **Agent** - Speed checks 0094: the longer exactness check passed. With deterministic mode off (F22), training stays
  bit-identical on Big (400 users, 1,958 updates), Tiny (1,200 users, 3,199 updates) and Small (400 users, 954 updates),
  and runs 7 to 11% faster. Making F22 the default training mode is proposed; yours to confirm.

- **Agent** - Speed checks 0093 (asked by you 12-08): turning off PyTorch's deterministic mode (F22) is 9-11% faster
  with bit-identical weights on Tiny and Small; TF32 no gain; BF16 autocast not runnable; CUDA Graphs (F05) not
  runnable as built. F22 becomes the default only after a longer exactness check (proposed, yours to confirm).

- **Agent** - Big without the review type (SM208): no go. Big pays about +0.05% instant (CI clear of the +0.02% bar on
  every set) and +0.03 to +0.08% curve for ignoring it, so Big keeps reading it. Not rerun for the one missing user:
  the decided cells already fail. Whether app consistency is worth +0.05% on Big is yours to decide.

## 2026-12-08

- **Agent** - The no-teacher Tiny and Small Instant-Only models (SM204 arm I `sm204tio`, SM205 `sm205sio`) with their
  refit answer-time heads and the Tiny ensemble weight 0.70 are on fork main and next-family (4a7997c87).

- **Agent** - A teacher with session inputs (SM207, from issue #2): no go on both arms. The Tiny two-head distilled
  from Big with session inputs gains 0.22% on instant vs SM183, but its curve is +0.021% on the decisive users, just
  over the +0.02% limit (the second seed failed it). The Tiny Instant-Only gains only 0.01-0.02% over no teacher
  (SM204 arm I), under the bar. The next family keeps the no-teacher Instant-Only models and SM183/SM197 two-heads.

## 2026-12-07

- **You** - Stopping rule: after two weeks in a row without a go worth at least 0.05%, no new exploration screens;
  the GPU goes to exports, the release and training on donated data. January: first fully MIT models on donations.

## 2026-12-06

- **Agent** - Does Big read the review type (SM206), report only: yes, heavily (zeroing it at evaluation costs +3.0%
  instant / +6.9% curve on Big, but zero means "ordinary review", so this overstates a retrain). A Big cool-down
  without the input (SM208) is proposed after SM207; yours to confirm.
- **Agent** - Labels-only cool-down for the Small Instant-Only (SM205): go, instant -0.25% vs SM185 and -0.07% vs the
  next-family `sm197sio`, which it replaces. Both Instant-Only models (SM204, SM205) now go to the fork together.
- **Agent** - The teacher only where it helps (SM204, from issue #2): go for the Tiny Instant-Only cooled down without
  the teacher (instant -0.20% vs SM183, -0.05% vs the next-family `sm189tio`, which it replaces); no go for the
  two-head with the teacher on the curve only (curve +0.05%). Export waits for SM205 (same for the Small
  Instant-Only) so the fork changes once.

## 2026-12-05

- **Agent** - Labels-only cool-down (SM203, from issue #2): no go for the two-head Tiny (curve +0.06%, limit +0.02%) but
  instant -0.25% vs the teacher cool-down (-0.11% vs the next family). Next: SM204, the Instant-Only Tiny without the
  teacher, and the two-head Tiny with the teacher on the curve head only.
- **Agent** - Wider card and note adapters (SM202, Logic's r16cn): no go, -0.003% (bar 0.05%) as an extra pass on the
  Tiny Instant-Only candidate. Next: labels-only extra pass without the teacher term (SM203, from issue #2).
- **Agent** - Grade order in training (SM201): no go. The penalty cuts pooling changes from about 18% to 0.3-0.4% of
  reviews but costs +0.37% (Tiny) / +0.45% (Small) curve, budget +0.15%. The app's pooling keeps the shown order 0%
  broken; next-family checkpoints and answer-time heads stay. kuma3 PR no longer waits on it.
- **You** - Shared write-back into the deck state (Logic's EXP-016 / EXP-020, our SM199 and its Rust port): no go,
  too much slowdown (replay about 0.5-0.7x on 4 threads, training about 0.45x) for too little accuracy. Speed is now
  a cost like size: working budget replay >= 0.9x and training >= 0.8x of the matched control (provisional, yours
  to change). The `shared-writer` fork branch stays unmerged.

## 2026-12-04

- **Agent** - Answer-time heads for the next family (SM200): all six pass (19.8-21.9% better than the user
  median, each better than its 11-28 head; recalibration go). Exported to fork main. Grade-order screen (SM201)
  started 19:41.
- **You** - Outside PR #1 (faster packaged NumPy reference, bit-identical) merged. Lessons: the hourly idle check
  lists PRs and issues waiting on you; package scripts are canonical in `release/package/`; a CI workflow checks
  the package test vectors on every PR and push; `CONTRIBUTING.md` for outside contributors and their agents.
- **Agent** - Five-layer Tiny with a shared write-back (SM199): no go (gain vanishes at T24: -0.013%). Six layers +
  the same shared writer: -0.26% at REF, -0.16% at T24 for +10% parameters, the new lead.

## 2026-12-03

- **Agent** - One extra training pass on Big (SM198): no go (Instant-Only -0.000%; two-head -0.008% instant, curve
  +0.069%). Big was already converged; next family keeps the existing Big models. SM199 started 18:45.
- **Agent** - Logic's five-layer Tiny with a shared write-back (EXP-016): matched from-scratch screen first (SM199,
  about 13 GPU hours, after SM198); the full 10-epoch recipe (69-87 GPU hours) only if it passes, with your OK.
- **Agent** - One extra training pass (SM197): go for all four Small and Tiny session-input candidates, instant
  -0.12% to -0.19% on both sets and the shipped formats, curve unchanged; the release Tiny does not move. Next family
  uses the extra-pass checkpoints. Next: Big (SM198).
- **Agent** - Donated reviews train as well as the 10k dataset (SM196, +0.028%, bound +0.05%); campaign uploads lack
  the timezone and rollover (fork exporter, Mac side). Next: extra-pass check (SM197).
- **Agent** - Write-back on Small (SM195): no go, instant -0.019% (bar 0.05%), curve unchanged; write-back helps
  Tiny (-0.090%) but not Small. Next: donated reviews vs the 10k dataset (SM196).

## 2026-12-02

- **Agent** - obezag's creation-time inputs (SM194): no go (-0.0075% and -0.005%, bar 0.02%); DQ07 needs no fix.
  obezag's inputs give at most about 0.01% on our base. Next: write-back on Small (SM195) overnight.
- **You** - Donation folders (Anki Data, Jarrett, Expertium) hold the revlog-only copies under the original names;
  the full collections move to D:/Dropbox/Collection Archive; Fushi unchanged; nothing deleted.
- **Agent** - obezag's free inputs (SM193): no go. Wider clock -0.009% (seed-noise size, bar 0.02%), card history
  summaries +0.002%. Next: his creation-time inputs (SM194) and the DQ07 scoring check.
- **Agent** - Revlog-only copies live (D-1202-05 done): all 3,506 donations conformed and checked, review data
  unchanged, campaign totals identical; inventory, page and training read only the copies; categories gone. Open for
  you: add-on and fork upload formats diverge, and whether notetype/field/template names may stay.
- **Agent** - ID-leak audit (SM192): the model does not memorise card identity: redrawing every ID code moves
  training users' instant LogLoss by +0.001% (held-out -0.001%; difference +0.002%, bound +0.05%). Next: obezag's free
  inputs (SM193).
- **Agent** - Seed-noise check (SM191): retraining with another seed moves instant LogLoss by at most 0.0075%
  (largest CI bound 0.012%), so the 0.02% bar for free changes (D-1202-01) now applies.
- **You** - The new FSRS Helper consent (MIT License notice, dx-consent-v2) counts as releasable next to the fork's
  dx-consent-v1; consent counted per upload, files without the header never released.
- **You** - Donations kept revlog-only (copyright, helper issue #667): every received collection is conformed to the
  add-on's revlog-only export (no card text, tags, templates, deck names, media); inventory, campaign page and training
  switch to the conformed copies; content categories dropped; originals kept a while, then removed by you; add-on and
  fork PRs done on the Mac against the shared rule set docs/REVLOG_ONLY_EXPORT.md.
- **Agent** - Five-layer Tiny with write-back (SM190): no go, +0.243% instant vs the six-layer control (732 set),
  +0.242% (decisive), +0.298% at T24. Removing deck:1 costs about +0.35%; the writers win back only about 0.10%.
  The six-layer Tiny with write-back (SM189) stays the candidate. Started the seed-noise check (SM191).
- **Agent** - Campaign page refreshes incrementally (per-file cache; only new files are read, cross-file steps from
  the cache, equal to a full run) and plots its history by upload time in 15-minute points of 5+ new donors each;
  the headline totals follow the last point (user approved 12-02).
- **You** - Public review-log dataset: new donors only, through an opt-in at upload; existing donations stay
  training-only for good (no opt-out window, no request to existing donors).
- **You** - Go threshold for FREE changes (no per-card bytes, negligible compute, e.g. obezag's flags and history
  summaries) lowered to 0.02%; costed changes keep 0.05%; CI below 0 on both sets and at T24. Applies after a one-off
  training-seed noise check (queued after SM190).

## 2026-12-01

- **Agent** - Top-down write-back (SM189): go, -0.090% instant (732 set) and -0.079% (757 decisive users) on the
  Tiny with session inputs (SM183), -0.058% at T24; reproduced on the release Tiny (SM130, -0.100%). Started the
  five-layer Tiny with write-back (SM190) to trade the gain for a 10% smaller Tiny.
- **Agent** - Data export design (DX00): premise of a dataset export of donations, review logs only (Tier A) first,
  card content only as filtered, reduced embeddings later (Tier B), media never; local skeleton on branch dx, nothing
  published or installed. Open for you: consent wording and opt-in (incl. asking existing donors), withdrawal policy,
  tier order, installs, where and when to publish (D-1201-03).
- **Agent** - Big Instant-Only with session inputs (SM188): go, -0.79% instant on the 732 set and -0.61% on 765
  held-out users vs the release Big Instant-Only (SM99); new best instant model (0.27127 on the Best card). All six
  released models (three sizes, two heads) now gain with session inputs. Top-down write-back (SM189) started 13:44.
- **Agent** - Top-down write-back (SM189): the GPU smoke caught a scorer bug (writers left on the CPU), fixed in the
  run tree (37b5561b); the zero-gate check's limit set to one rounding unit (1.5e-6, rows have 6 decimals; it failed at
  1.000000000001e-06); launcher `env` argument order fixed (training exit 127). Training since 14:40.

## 2026-11-30

- **Agent** - Fork: the six session inputs are in the Rust feature builder (fork main 5ea1e2612); released models
  unchanged bit for bit (1,750 tests pass); Rust matches Python within 2.4e-7 on synthetic histories. Left: Python must
  send show times, and a model key for the first session model.
- **Agent** - Session inputs (SM179) in the fork's Rust feature builder: merged into fork main (5ea1e2612). The model's
  input width (92 or 98) is the switch, cross-checked with its model key; released models unchanged (1,743 tests pass
  before and after, plus 7 new); parity with the training code within 2.4e-7. Python does not send show times yet.
- **Agent** - Big with session inputs (SM187): go on both sets, -0.61% instant (732 set) and -0.45% (765 held-out
  users), curve unchanged; all three sizes now gain with session inputs. Started Big Instant-Only with session inputs
  (SM188, ~15.5 GPU h, done ~13:30 Tue).
- **Agent** - Best card on one scale (best-rescore): every model rescored on the same 716 users (the old card's 722
  vs 723-user gap was one hard user); best now Big with session inputs (SM187) curve 0.29765 and Small Instant-Only with
  session inputs (SM185) instant 0.27176. Big with session inputs (SM187): -0.61% instant on the 732 set (held-out
  set rescoring after a 0-user bug); next: Big Instant-Only with session inputs (SM188).
- **You** - SM-2 vs FSRS workload study (WL01, CPU): SM-2 era = reviews before 2022-09 (date label); 3,433 users.
  At equal memorized FSRS needs 9% to 16% fewer answers (0.909 vs simulated SM-2, 0.841 vs actual; DR ~0.84-0.90);
  19% of users hit the 0.70 floor. py-fsrs 6.3.4 installed outside the locked venv (user OK). Branch wl01, 675d81fe.
- **Agent** - Small Instant-Only with session inputs (SM185): go, -0.62% instant (-0.60% on 761 more users) vs a
  matched control arm; all four small models now gain 0.5-0.6% instant. Session inputs join the next family's recipe.
- **Agent** - Next screen: Big two-head cool-down with session inputs (SM187), so Big keeps its lead on both heads;
  recipe reproduced bit for bit, so the release Big is the control; ~14 GPU h; held-out check on 765 users Big never
  saw (the small models' 761 decisive users are Big training users).

## 2026-11-29

- **Agent** - Session models at shipped formats (SM186): gains hold (-0.50 / -0.59 / -0.56% instant), budgets pass;
  Small two-head with session inputs beats Big int8 on instant.
- **You** - Small Instant-Only with session inputs: run with a matched control arm (~24 GPU h).
- **You** - Review-level dedup of the donations (DQ06): each review counted once and kept in one training user
  (inherited shared-deck history, near-duplicate rows, whole-second copies); 53,410,970 -> 53,394,549 reviews
  (-0.05%). The converter reads the Fushi folder too. The 10k dataset keeps its inherited reviews (DQ05).
- **Agent** - Data page: "Duplicates removed" (exact duplicate files only) replaced by duplicate reviews removed and
  files merged (on request).
- **Agent** - Donor grouping audit: the 10-minute-window rule chained different people (a 2-day file linked 4 heavy
  users; 4 more files attached to strangers); it now needs 30+ shared windows and 1.5x the overlap of a 1-3-day shift. No missed
  duplicates; reviews copied by shared decks are counted once. Donors 289 -> 297, unique reviews -10,265.

## 2026-11-28

- **Agent** - Tiny Instant-Only with session inputs (SM183): -0.589% instant; started the Small cool-down with session
  inputs (SM185).
- **Agent** - Tiny two-head full cool-down with session inputs (SM183): go, -0.499% instant / -0.029% curve vs the
  release Tiny on the 732 set (-0.474% / -0.040% on 761 more users); within-user instant AUC +0.25%.
- **Agent** - Session inputs confirmed (SM181): -0.063% instant on 761 more users, -0.065% for Small, AUC up slightly;
  they join the next family's recipe.
- **Agent** - AUC ceiling (SM182): ranking-only training gains at most +0.12% within-user AUC; LogLoss training leaves
  almost nothing; ranking losses dropped.
- **Agent** - 4-bit weights (SM180): free only for Small after a short retraining; not adopted now (weights are
  already small next to card states).
- **You** - Measure AUC too; run an AUC-ceiling screen (SM182, ranking loss).
- **Agent** - Queued the session-inputs confirmation (SM181, 765 more users + Small, AUC reported) and SM182.

## 2026-11-27

- **Agent** - Session inputs (SM179): go, -0.065% instant LogLoss on a short Tiny fine-tune; card state no go.
  Next: confirm on 1,500 users and Small; candidate input for the next family.
- **You** - Keep exploring features for LogLoss and model size while donors arrive (supersedes the idle-GPU note above).
- **Agent** - Started session inputs (SM179, LogLoss) and 4-bit weights (SM180, size).
- **You** - Keep the GPU idle until more donors arrive; then a first MIT Tiny run (Small 2,000-user rerun parked).
- **Agent** - Release models on donor data (SM178): donors about 20% / 27% harder (curve / instant), family ranking holds.
- **Agent** - Donor data: reviews dated before 2006 (a wrong clock, a zeroed id) are dropped by the converter; they
  crashed the scoring of the release models on donor data (SM178), which keeps its 218-donor snapshot, fixed in place.
- **You** - Fushi joins the data campaign as a fourth credited source; their first batch (3 donors, real data) is
  included with their OK. Format accepted (fetch_fushi_batch.py).
- **Agent** - GPU idle: started scoring the release models on all donor users (SM178), as recommended.
- **Agent** - Small data scaling (SM176): at 4,000 users without a teacher, +0.21% vs the same-budget teacher model;
  Milestone 2 (5,000 training users) is enough for an MIT Small.

## 2026-11-26

- **Agent** - GPU idle after SM174: started the Small data-scaling test (SM176) and the donations-to-training converter (SM177).
- **Agent** - Data scaling (SM174): a no-teacher Tiny comes within 1% at about 1,200 users and 0.5% at about 3,200;
  campaign milestones now show about 99.2% / 99.6% / 99.7% of today's accuracy.
- **You** - LMSherlock's shared collections (D:/Dropbox/Jarrett User Collections) join the data campaign, credited
  as author of FSRS; he is OK with MIT-licensed weights trained on them.
- **Agent** - Timed recalibration (SM175) merged into fork main 36c4f39d7 (1,614 Rust tests, parity 4.5e-9); Mac checks pending.
- **You** - Implement the per-user recalibration of the timed predictions in the fork now (SM175); recall predictions
  stay as they are (per-user recalibration gave nothing there: SM143, SM66, SM12).
- **You** - Goal: MIT-licensed weights trained only on donated data (from scratch, no teacher). Data campaign page
  with goals 732-user eval set, 7k users (5k/2k), 10k users (8k/2k); refreshed every 4 h.
- **Agent** - Started the data-scaling test (SM174): Tiny from scratch, no teacher, 500 to 4,000 users, to set the
  real donor goal.

## 2026-11-25

- **Agent** - Deleted-card note ids (SM173): harmless now (fork cost about +0.01% on existing cards); next family
  trains with correct 64-bit placeholder ids. No retrain screen.
- **Agent** - Started the deleted-card note ids check (SM173): measure first, retrain screen only if it matters.
- **Agent** - Sharpness-aware cool-down (SM172): no go (rank-2 cost shrinks at most 0.006%); dropped.
- **Agent** - Started the sharpness-aware cool-down screen (SM172, GPU), reusing SM171's control arm.
- **Agent** - State-energy penalty (SM171): no go; rank 2 gets cheaper only by losing about 0.3% at int8. Dropped.
- **You** - Published rwkv-family-2026-11-28 (13:14): six models, new weights notice (weights stay under Anki's terms);
  fork main 6cb164606 has the Tiny ensemble and the batched codec.
- **Agent** - Fork main 6cb164606: Tiny ensemble (SM170), batched codec (SM168) and the new weights notice merged
  (1,607 Rust tests each way); rc-2026-11 fast-forwarded. Release packages (SM166) rebuilt with the exact notice and
  the Tiny ensemble in the notes; all six pass from a clean extract; notes made publish-ready, nothing published.
- **You** - Tiny ensemble ships; everything goes to fork main (Mac retest later); release approved once the weights
  notice says clearly that the weights stay under Anki's terms.
- **Agent** - GPU idle since 10:06 with the release waiting on you: started the first next-family training screen, the
  state-energy penalty (SM171), which aims to make rank 2 nearly free.
- **Agent** - Tiny ensemble fork change ready on branch tiny-ensemble (62f10ed42, 1,605 Rust tests pass); not merged,
  waiting for your yes.
- **Agent** - Preparing the Tiny ensemble fork change on its own branch (SM170) so it is ready if you say yes; not merged.
- **Agent** - Tiny ensemble confirmed on 1,385 users (SM169): -0.062% [-0.066, -0.057], 82.8% of users improve;
  shipping it is still your call.
- **Agent** - Started the decisive 1,500-user check of the Tiny ensemble (SM169, GPU) so your ship decision has it.
- **Agent** - Batched codec (SM168) works: one-thread long-history gap Small -17.9% -> -3.2%, Tiny -24.2% -> -5.0%,
  bit-identical; fork branch codec-batch 39e8b308f, merged into fork main after the weekend release (AVX2 only).
- **Agent** - Started the batched low-rank codec (SM168) on its own fork branch; not merged before the release.
- **Agent** - Links between cards (SM167): no go; correction gains -0.0017% LogLoss (bar 0.05%); not pursued.
- **Agent** - Big long cards with 6-bit factors (SM165): inside the tolerance (at most +0.022%, CI upper +0.299%);
  no open accuracy check left before the release.
- **Agent** - Started the links-between-cards study (SM167, CPU only, reuses SM160 predictions) to answer your
  question on card connections; next family only.
- **Agent** - Weekend release packages (SM166) built, nothing published: six zips plus `INTEGRATION.md`, `WEIGHTS-NOTICE.md` and `SHA256SUMS`;
  answer-time heads included; weights identical to fork main; every zip passes its checks from a clean extract.
- **Agent** - Speed (SM163) is no release blocker: rebuild -3.9% vs int8 rows for Small and Tiny, Big +38.8%; codec
  batching (one-thread long cards trail 17-24%) waits until after the release.
- **Agent** - Started the Big long-card check with 6-bit factors (SM165, GPU) and the release packages (SM166, nothing published).
- **Agent** - Release-candidate re-check (SM164): all three final formats pass on both user sets; tightest
  Small two-head curve +0.412% (of +0.5%) and Tiny two-head curve +0.908% (of +1.0%).
- **Agent** - Hourly check found the GPU idle at 03:28 (re-check SM164 finished 02:40): started its read-out and the
  clean speed re-measure (SM163), as planned.
- **Agent** - 6-bit factors (SM162) merged into fork main (eda153ddb): Big and Small states -84.6% / -71.3% of int8 bytes,
  Tiny unchanged; 1,603 Rust tests pass. Mac Python/TS tests and the clean speed re-measure (SM163) still to do.

## 2026-11-24

- **Agent** - Instant ensemble (SM160): go for six-layer Tiny only (-0.067%, weight 0.69); Small and Big gain under 0.05%.
  The Tiny fork change waits for the 6-bit factor work (SM162); weekend inclusion is your call.
- **You** - Resume the 6-bit factor fork work (SM162).
- **Agent** - Hourly idle check (`scripts/factory_idle_check.py`, cron at :17) after the GPU sat idle 8 hours
  when a watcher died; started the ensemble test (SM160) read-out and the release-candidate re-check (SM164).
- **You** - Fork work goes straight to fork **main** (your Mac follows main only). The release candidate
  (rc-2026-11) is merged into fork main: fb9f59a18, Rust tests 1,596 passed. Release build and tags still need you.
- **Agent** - Old Tiny weights dropped from the weekend packages. The six-layer Tiny (SM130) replaces the
  13 Nov Tiny (SM106 two-head, SM101 Instant-Only); the 13 Nov release stays downloadable as it is. (You confirmed.)
- **You** - Per-user recalibration of the timed predictions (SM125, SM128, SM140) waits until after the
  state-minimization work; not in the weekend release.
- **Agent** - Training is done for this family; everything left before the release is fork work, checks and
  packaging. Training ideas (state-energy penalty, deleted-card note id fix, flatter cool-down) are for the next family.
- **Agent** - Clean speed re-measure of state building (SM163) after the format changes, on a quiet machine tonight.
- **You** - Big and Small move to T24 with 6-bit factors (−84.6% / −71.4% of int8 bytes, ≤ +0.023% beyond
  T24); Tiny stays on T24 because of a long-card warning. Fork work started (SM162).
- **You** - Learning-time fix merged into the fork release candidate (found by fork input parity, SM161):
  Learning cards shown on a later day got a whole-day interval instead of the real time (8% of show-time
  predictions, about +0.05% instant LogLoss for Small).
- **You** - Faster bit-identical low-rank codec (SM156) merged into the fork release candidate.
- **Agent** - Output-aware truncation (SM158) not adopted: −0.008% to −0.027% on instant heads, under the
  0.05% bar (pre-registered rule).
- **Agent** - Energy-triggered rank growth (SM159) not adopted: no better than T24 at equal bytes
  (pre-registered rule).
- **Agent** - 4-bit shift vectors not used: they break the Small and Tiny budgets (SM152).
- **Agent** - Started the instant-prediction ensemble test (SM160) and the fork input-parity check (SM161) to
  keep the GPU and CPU busy.

## 2026-11-23

- **You** - T24 (rank 2 below 16 answers, rank 4 after; int8 factors) for every size, post-training, no retrain.
  Merged into the fork release candidate.
- **You** - Rank 2 is acceptable for Anki (rank 1 failed every size, SM150).
- **You** - State-format budgets: Small ≤ +0.5% and Tiny ≤ +1.0% total vs the matching Big model at int8;
  Big ≤ +0.15% vs its own int8 (CI upper bound per head). Long-card and per-card checks are warnings only.
- **You** - No down time: explore rather than wait for answers.

## Earlier (backfilled)

- 11-22 **You** - Cards with 128+ answers may lose about 0.5% (point) / 1% (CI upper) under compressed tiers.
- 11-21 **You** - Weekend release date is soft: do things properly.
- 11-21 **You** - Release-candidate state format: int8 card rows + compact notes, for robustness (no user
  without a valid prediction).
- 11-21 **You** - Six-layer Tiny (SM130) replaces the previous Tiny in the family.
- 11-18 **You** - Tiny may cost up to +1% vs Small to become clearly smaller.
- 11-13 **You** - Family release `rwkv-family-2026-11-13` published.

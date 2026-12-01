# Top-down write-back to card and note states (SM189): result

Read out Tue 2026-12-01 after `SM189 DONE` (23:18). Design and rules: `design.md`. Tables: `sm189-result.json`, `sm189-result.md`.

**Verdict for the decision arm, the six-layer Tiny Instant-Only with session inputs (SM183): GO. The reproduction on the release six-layer Tiny Instant-Only (SM130) is "reproduced".**

The idea was suggested by Logic (Anki RWKV Discord), who also published the code and an experiment log. The writer code is ported from `Logiquo/anki-rwkv@e3ea08ff`.

## The question

Logic reports that a top-down write-back lowers the instant LogLoss of our released six-layer Tiny Instant-Only model (SM130) by 0.106% to 0.113% against a matched continued-training control, with no extra state per card or note. Three questions: does the gain reproduce in our pipeline (arm A, the release)? Does it add on top of the session inputs (arm B, six-layer Tiny Instant-Only with session inputs (SM183), the base of the next family)? Does it survive the shipped Tiny card-state format T24 (rank 2 below 16 answers, rank 4 after, int8 factors)?

## The rules (pre-registered)

The statistic is the same as for the session-input study (SM183): the instant head's LogLoss of the arm against its matched control, weighted by reviews and summed over users, with a paired user bootstrap (2,000 draws) for the 95% CI. A set passes if the change is at most -0.05% and the CI upper bound is below 0. The write-back is kept at T24 if the same holds on the 732 set at T24. Arm B decides: GO if it passes on both sets and is kept at T24, PARTIAL if it passes on one set or is not kept at T24, NO GO otherwise. Arm A is "reproduced" if it passes on the 732 set at the reference format.

## Results (instant LogLoss, arm with write-back vs matched control without)

| arm | set and format | users | control | with write-back | change | 95% CI |
|---|---|---|---|---|---|---|
| B (session inputs, SM183) | 732 set, reference int8 rows | 720 | 0.275332 | 0.275083 | -0.090% | [-0.103, -0.080] |
| B | decisive users, reference int8 rows | 757 | 0.277413 | 0.277195 | -0.079% | [-0.090, -0.069] |
| B | 732 set, shipped Tiny format T24 | 720 | 0.275564 | 0.275404 | -0.058% | [-0.066, -0.052] |
| A (release, SM130) | 732 set, reference int8 rows | 720 | 0.277334 | 0.277058 | -0.100% | [-0.113, -0.087] |
| A | 732 set, shipped Tiny format T24 | 720 | 0.277583 | 0.277398 | -0.067% | [-0.075, -0.060] |

Arm B passes on both sets (-0.090% and -0.079%, CI upper bounds below 0) and is kept at T24 (-0.058%, just above the -0.05% bar), so the verdict is GO. Arm A reproduces at -0.100% [-0.113, -0.087], next to Logic's -0.106% and -0.113% (a different evaluator). The gain is about 0.09% on top of the session inputs, a small effect next to the session inputs themselves (0.5% to 0.6%), but it is additive.

Format cost of switching from the reference to T24 (arm B, 732 set): the write-back model loses +0.117% [+0.105, +0.129] (0.275083 to 0.275404) and its control loses +0.086% [+0.079, +0.095] (0.277447 to 0.277687 on 723 users), so T24 eats about a quarter of the gain, as the design doubts section anticipated.

## Report-only results

- **Cards with 128 or more answers** (arm B, 732 set): +0.058% [-0.050, +0.174], decisive users -0.085% [-0.137, +0.019], T24 +0.068%; arm A +0.041%. No change can be claimed for long-history cards: every CI includes 0, and the point estimates are on the wrong side on the 732 set. The write-back gain therefore does not come from the longest card histories. The format cost on these cards is slightly positive and significant (+0.054%, +0.050%).
- **Gap bins** (answers of the user since the card's previous answer), arm B, 732 set: 1-15 -0.028%, 16-63 -0.056%, 64-511 -0.085%, 512-4095 -0.108%, 4096+ -0.154% [-0.187, -0.125]. The gain grows steadily with the gap, as Logic found (-0.19% at 4096+ on their side); arm A gives 4096+ -0.173% [-0.211, -0.139] and the decisive users -0.133%.
- **Within-user AUC:** arm B 732 set 0.84875 vs 0.84831 (+0.056%); decisive users 0.84912 vs 0.84881 (+0.038%); arm A 0.84605 vs 0.84560 (+0.056%).
- **Picard depth, K = 4 against K = 3** (arm B, 60 users of the 732 set): the largest per-user LogLoss difference is 4.5e-5. Logic found 1e-6 on their code; ours is larger but far below the 0.09% effect (0.09% of 0.275 is about 2.5e-4 on average), so K = 3 is sufficient for scoring. The fork's exact online rule would be within that residual.

## Training and cost

| model | trained on | reviews | training time | reviews/s | peak GPU memory |
|---|---|---|---|---|---|
| sm189-b-ctl (control, session inputs) | 5,500 user passes, 2,750 steps | 222.5 M | 44.5 min | 83,407 | 7.7 GB |
| sm189-b-wb (with write-back) | same | 222.5 M | 91.2 min | 40,697 | 10.0 GB |
| sm189-a-ctl (control, release) | same | 222.5 M | 46.8 min | 79,187 | 7.7 GB |
| sm189-a-wb (with write-back) | same | 222.5 M | 91.6 min | 40,505 | 10.0 GB |

Training with writers takes about 2.05 times as long as the control and about 30% more memory. Total GPU time was 525 minutes (8.75 h), under the 11 h estimate; arm A ran because arm B plus the smoke used under 420 minutes. The cost of the idea: +85,136 parameters (+46.0%, about +85 KB at int8), +0 bytes per card and per note, +83,968 multiply-adds per update row; the single-thread CPU cost still has to be measured in the fork.

## What went wrong on the way (decision D-1201-02 in `docs/decisions/DECISIONS-full.md` of the main repo)

Three fixes were needed before training: the scorer hook left the writers on the CPU (fixed in the run tree, commit 37b5561b), the smoke's zero-gate tolerance was set to one rounding unit (1.5e-6), and the launcher's `env` argument order was wrong (exit 127). The smoke's 163,840-review training ran out of memory, so every model trained on at most 81,920 reviews per user (written to `gpu/max-reviews`); Logic's recipe used 163,840 on a 24 GB card. The smoke figures in `check-gpu-sm189.json` are those of the last, passing run.

## Caveats and next steps

- Both arms use the matched-control recipe (AdamW, 5,000 users, no replay teacher), not our release cool-down recipe; and the 81,920-review cap differs from Logic's. A GO says the writers help under a matched continued training; folding them into the next family's cool-down is a separate step.
- The 732 set was scored on 720 users (target 723) and the decisive set on 757; the rule thresholds (720 and 743) are met, no non-finite rows.
- If the main session goes ahead: the fork's writer step (Rust, with the T24 rule) and its single-thread timing, and the SM190 candidate (a five-layer Tiny without deck:1, with write-back; `design.md`, "Follow-up"). Since T24 costs about a quarter of the gain, the rank rule `min(2 x answers, tier)` or training the writers through the T24 codec are the first refinements to try.

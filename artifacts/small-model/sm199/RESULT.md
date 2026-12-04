# Five-layer Tiny with a shared-bottleneck write-back (SM199): result

Read out Fri 2026-12-04 from `sm199-result.json` (written by `sm199_report.py report` at 07:03; nothing was rescored). The idea, the arms and the recipe were suggested by Logic (Anki RWKV Discord). This is Option B of `design.md`: a matched from-scratch, one-pass screen with two seeds, not a shipping decision.

## The question and the cost

Can the five-layer Tiny (w64-c1-d1p1u1, 166,100 parameters) plus a shared-bottleneck write-back (18,424 parameters, B = 24, writing into the card, deck and note states) beat today's six-layer Tiny (w64-c1-d2p1u1, 185,825 parameters) when both are trained from scratch with the same recipe? The five-layer model with the writer has 184,524 parameters, which is 1,301 fewer than the six-layer control, and it needs 0 extra bytes of state per card or note. It also saves one deck state layer per deck. So it belongs under the free-change bar. The runtime would still need a write step in the fork, which is not counted here.

Arms, all from scratch with Logic's 5k recipe in our pipeline (session inputs, show-time intervals on query rows, deleted cards "neighbour", hard labels, one user per update, first 81,920 reviews per user):

- a = five-layer Tiny + writer (a25, a26 for seeds 2025 and 2026);
- b = six-layer Tiny control (b25, b26);
- c = six-layer Tiny + the same writer, seed 2025, report only (c25).

## The rule

The statistic is the change in instant LogLoss, weighted by benchmark reviews, with a paired user bootstrap (2,000 draws, 95% interval). A read-out passes if the change is at most -0.05% and the upper bound of the interval is below 0. SCREEN PASS needs seed 2025 to pass on the 732 set at REF (w8+s8hx8), on the decisive users at REF and on the 732 set at T24 (w8+lr2.16.4q8x8, the shipped Tiny format), and seed 2026 to pass on both REF read-outs. PARTIAL means both seeds pass at REF but seed 2025 fails at T24. NO GO is everything else, and PENDING means fewer than 720 users on the 732 set or 743 decisive users (or a non-finite row). This is the free-change bar; the looser Tiny budgets (+1% vs Small, +1% vs Big at int8) were not used.

## Verdict

**The report says PENDING, and the cause is a technicality, not a scoring failure.** The writer arms were scored on 717 users of the 732 set (the control on 723) and on 754 decisive users (the control on 761). The missing users are the longest ones, which ran out of GPU memory in the writer scorer (`CUDA out of memory`, rows kept as `error`, retried in 3 passes at cap 0.8 / 0.92 without success). On the 732 set they are users 296, 481, 510, 2267, 3735 and 4852 (432k to 531k reviews each, the six longest of the 723). The control and the writer arms are compared on the same 717 users, so the comparison is paired and clean. There are no non-finite rows and no provenance problems. Rescoring them on this 16 GB GPU is not possible at the scorer's memory use; their absence cannot rescue the result, because the T24 read-out (below) is far from the bar.

**What the rule would say with the full user count:** SCREEN PASS fails because seed 2025 does not pass at T24 (-0.013%, interval [-0.049, +0.025]). Both seeds pass at both REF read-outs, so by the report's own code this is **PARTIAL** (the main session decides). In plain terms: the writer helps at REF but the gain disappears in the shipped Tiny format T24. Pass bars: -0.05% with the upper bound below 0.

## The five primary read-outs (five-layer Tiny + writer vs six-layer Tiny control)

| seed | read-out | users | control LogLoss | writer arm LogLoss | change | 95% interval | users better | cards with 128+ answers |
|---|---|---|---|---|---|---|---|---|
| 2025 (a25 vs b25) | 732 set, REF | 717 | 0.27967 | 0.27936 | -0.111% | [-0.146, -0.073] | 448 | +0.137% |
| 2025 | decisive, REF | 754 | 0.281524 | 0.281097 | -0.151% | [-0.197, -0.112] | 483 | -0.041% |
| 2025 | 732 set, T24 | 717 | 0.279788 | 0.279752 | -0.013% | [-0.049, +0.025] | 380 | +0.088% |
| 2026 (a26 vs b26) | 732 set, REF | 717 | 0.279819 | 0.279358 | -0.165% | [-0.206, -0.126] | 493 | -0.100% |
| 2026 | decisive, REF | 754 | 0.281565 | 0.281169 | -0.141% | [-0.170, -0.112] | 507 | -0.237% |

Seed spread of the effect (2025 vs 2026): 732 set -0.111% / -0.165% (difference +0.054%); decisive -0.151% / -0.141% (difference -0.011%). Seed spread of the models themselves: the control b26 vs b25 is +0.051% [+0.016, +0.090] on the 732 set and +0.026% on the decisive users; the writer arm a26 vs a25 is -0.001% and +0.025%. So the seed noise is about 0.03% to 0.05%, about as large as the T24 effect.

## Report-only arms

| comparison | read-out | users | control LogLoss | arm LogLoss | change | 95% interval | users better |
|---|---|---|---|---|---|---|---|
| six-layer + writer (c25) vs six-layer control (b25) | 732 set, REF | 717 | 0.27967 | 0.278952 | -0.257% | [-0.296, -0.219] | 531 |
| c25 vs b25 | decisive, REF | 752 | 0.28259 | 0.281783 | -0.286% | [-0.369, -0.230] | 547 |
| c25 vs b25 | 732 set, T24 | 717 | 0.279788 | 0.279338 | -0.161% | [-0.199, -0.125] | 463 |
| five-layer + writer (a25) vs c25: the price of removing the last deck layer deck:1 with the writer in | 732 set, REF | 717 | 0.278952 | 0.27936 | +0.146% | [+0.108, +0.183] | 231 |
| a25 vs c25 | decisive, REF | 752 | 0.281783 | 0.282159 | +0.133% | [+0.097, +0.181] | 262 |
| a25 vs c25 | 732 set, T24 | 717 | 0.279338 | 0.279752 | +0.148% | [+0.108, +0.189] | 257 |

- **The six-layer Tiny + writer (c25) is the strongest arm.** It beats the control on all three read-outs, including T24 (-0.161%, interval [-0.199, -0.125]), for +18,424 parameters (+10%) and 0 bytes per card. It would pass the free-change bar on effect size, but it is a costed change (parameters and the runtime write step) and was run for one seed only, so it is a candidate, not a result.
- **Removing deck:1 with the writer in costs +0.146% at REF** (five-layer + writer is worse than six-layer + writer, interval above 0, 231 of 717 users better). The 128+ answer cards lose even more (+0.390%).
- **This contradicts Logic's own matched finding** (six-layer + writer vs five-layer + writer: -0.044%, [-0.119, +0.042], not significant, "deck:1 adds nothing once the writer is in"). Protocol differences from `design.md` section 2 that could explain it: our matched control instead of a frozen release; our inputs (show-time intervals on query rows only, session inputs, deleted cards "neighbour") against his end-to-start intervals on every row and no session inputs; users cut at 81,920 reviews in whole-user updates (he used 163,840 reviews and about 32k-review chunks with carried state); gradient through the last 2 Picard passes (his EXP-013 used unroll 1 in constant-LR epochs); no answer-only non-final passes; scoring at K = 3 instead of K = 6 or 10; a different user set (717 users against his 732) and FSRS-6 benchmark rows. We did not test which of these matters.
- Logic's own matched numbers next to ours: five-layer + writer vs six-layer control -0.239% (seed 2025) and -0.154% (seed 2026) against our -0.111% and -0.165% at REF (similar for seed 2026, about half for seed 2025); six-layer + writer vs six-layer control -0.283% against our -0.257%. So our REF numbers reproduce his for the six-layer writer and seed 2026, and are somewhat smaller for seed 2025.

## Gap bins and within-user AUC (report only)

Five-layer + writer vs control, 732 set at REF, seed 2025: gap 1-15 -0.059%, 16-63 -0.080%, 64-511 -0.113%, 512-4095 -0.119%, 4096+ -0.167% (all intervals below 0). The gain grows with the gap, as in Logic's data. Within-user AUC: 0.84108 against 0.84058 (+0.052%). Seed 2026: -0.108% to -0.207% with the same trend. Six-layer + writer (c25): -0.191% (gap 1-15) to -0.368% (gap 4096+), AUC 0.84152 against 0.84058 (+0.116%).

Writer gates (mean in the last training window, card / deck / note): a25 0.073 / 0.027 / 0.026; a26 0.064 / 0.036 / 0.024; c25 0.057 / 0.028 / 0.027. The card stream carries most of the write.

## Why the gain disappears at T24 for the five-layer model (hypothesis)

T24 compresses only the card and note states (`scripts/state_vq.py`, `STATE_STREAMS = (0, 2)`); the deck state runs in float, at REF and at T24. Both writer arms lose about the same amount when moving from REF to T24: the six-layer + writer arm goes from -0.257% to -0.161% (0.096% lost) and the five-layer + writer arm from -0.111% to -0.013% (0.098% lost). The six-layer arm starts higher and so keeps a clear gain, while the five-layer arm ends at zero. A possible reason is that without deck:1, more of the information has to live in the coded card and note states, and the write-back writes into those same coded states. This is a hypothesis: the screen did not measure the information per state stream, and no T24 score exists for the five-layer model without the writer.

## Training speed, memory and GPU minutes

| model | reviews/s | minutes | peak memory (MiB) |
|---|---|---|---|
| a25 five-layer + writer | 35,868 | 94.1 | 9,634 |
| a26 five-layer + writer | 32,684 | 103.3 | 9,636 |
| b25 six-layer control | 77,745 | 43.4 | 7,744 |
| b26 six-layer control | 71,421 | 47.3 | 7,733 |
| c25 six-layer + writer | 33,762 | 100.0 | 10,813 |

Training with the writer is about 2.2 times slower than the control (Picard passes and the write rows), as `design.md` expected (2.4 to 2.5 times without answer-only passes). Total GPU minutes: **728** (smoke 6, trainings 388, scoring the rest). The report-only arm c25 fit in the budget after all.

## Caveats

- These are from-scratch, one-pass screens. The control's LogLoss (0.2797 on the 732 set) is well above a fully trained Tiny (about 0.2774), so the absolute levels are not release-comparable, and what happens at full convergence with the teacher (Option A of `design.md`) is not settled.
- The writer was trained and scored with K = 3 Picard passes, but a phone would run the write-back online, one row at a time. CPU proof C6 (before training, on the trained SM183 trunk): K = 8 equals online within 1.7e-6 to 7.6e-6, whereas K = 3 differs from online by 1.7e-3 to 2.3e-3 at the initial gates and 2.8e-2 to 7.5e-2 with every gate raised. The trained-model check below measures the same thing on the trained writers.
- The T24 read-out was scored on 717 users, with the six longest users missing for the memory reason above.

## Extra check: K = 3 against K = 8 on the trained writers (CPU only)

The writer is trained and scored with K = 3 Picard passes, but the app would write back online, one row at a time. I rescored 20 users of the 732 set (users 339, 937, 1427, 2091, 2098, 2413, 2470, 2650, 2841, 2873, 3789, 4054, 4131, 4186, 4221, 4389, 4826, 4853, 4935, 4981; 219,210 reviews, 3,000 to 25,000 reviews each) on the CPU with the scorer path `small_model_heldout.py --device cpu --emulate-gpu-path` at REF, run tree `wt/sm199-run` (`bef15a04`, read-only), with K = 3 and with K = 8 (`SM189_PICARD`). The scorer has no exact online recurrence, so K = 8 stands in for it; the pre-training proof C6 had K = 8 equal to online within 8e-6. The script is `k-check-ana.py`.

| model | users | mean absolute per-user LogLoss difference (K = 8 minus K = 3) | maximum absolute per-user difference | aggregate change at K = 8 |
|---|---|---|---|---|
| six-layer + writer (c25) | 20 | 0.000054 | 0.000418 | -0.006% |
| five-layer + writer (a25) | 20 | 0.000058 | 0.000537 | -0.005% |

The largest per-user relative change is 0.10% (c25) and 0.13% (a25). So the trained writers behave much better than the gate-raised proof C6: scoring at K = 3 instead of K = 8 changes the aggregate LogLoss by about 0.005%, far below the 0.05% minimum effect and the effects above. This check supports that K = 3 is not what limits the T24 result. Side note: the CPU rows at K = 3 differ from the GPU rows of the screen by -0.07% (c25) and -0.12% (a25) in aggregate (maximum per-user 0.0019 and 0.0013); this is the difference between the CPU `--emulate-gpu-path` emulation and the GPU kernels, the same for K = 3 and K = 8, and it is not a K effect. An exact online recurrence in the scorer would still be worth adding before any shipping.

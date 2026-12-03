# Top-down write-back on Small (SM195): result

Run Wed 2026-12-02 20:41 to Thu 2026-12-03 03:30. Idea and writer code: suggested by Logic (Anki RWKV Discord); SM189 ported it by hand and SM195 reuses that port unchanged.

## Verdict

**No go on the gain bar.** The formal verdict line of the report says PENDING for the two-head arm (the curve head label is empty), but that is a technicality: the rule needs at least 720 users on the 732 set at the reference format, and only 719 users had finite scores for both models there (the format-6 comparison has 720 and the decisive set has 757 of 743 needed). One user short does not move numbers that are this far from the bar. Nothing is broken: no user is non-finite, and the report's self-test reproduces SM185's rows exactly. The Instant-Only arm was not run (the GPU budget of 600 minutes could not hold it, 412 used plus 420 expected); it stays a follow-up.

## The question

Does the top-down write-back help Small, and does it help the curve head of a two-head model? The write-back adds small writer networks that read the upper layers' context after the user:2 layer step and write it back into the card and note states, once per answer row. On Tiny it gave -0.090% instant LogLoss (SM189, on the six-layer Tiny Instant-Only with session inputs (SM183)). SM189 tested Instant-Only models only, so the curve head was open.

## Recipe, and its cost

Both models start from Small two-head with session inputs (SM185). The two-head arm of SM195 uses SM189's matched continued-training recipe for both models: 5,000 gate users plus the usual users (5,500 users, 2,750 steps, 150,546,886 reviews), seed 2025, the stock two-head loss with hard labels and no teacher, and at most 40,960 reviews per user. The control (Small two-head, continued training without writers, "th-ctl") and the write-back model ("th-wb") differ only by the writers. Writers read after user:2.

The recipe itself does not weaken the base. On the 723 users scored for both, at the reference format, the control against its own starting model Small two-head with session inputs (SM185) is:

| head | SM185 start | control | change | 95% CI |
|---|---|---|---|---|
| instant | 0.277095 | 0.276632 | -0.167% | [-0.206, -0.133] |
| curve | 0.301879 | 0.301824 | -0.018% | [-0.060, +0.030] |

So continued training is slightly better than the starting checkpoint on the instant head and neutral on the curve head; it does not cost about 1%. The writers were tested on a sound base. (The control's 0.275375 and 0.300972 in the table below are on the 719 rule users, a slightly different user set from these 723, so the LogLosses differ a little.) Against the same starting model the write-back model is -0.183% instant [-0.225, -0.149] and -0.025% curve [-0.074, +0.036] (719 users).

## Rule

The change is costed (+85,136 parameters), so the bar is 0.05%. The instant head passes at -0.05% or better with the confidence interval upper bound below 0 on both reference sets (732 users and decisive users), and the gain has to hold at the format-6 format. The curve head gets one of three labels: "curve helps", "curve not worse" (CI upper bound at most +0.05%) or "curve worse". A go needs the curve head not worse.

## Results (write-back vs matched control; negative is better)

| set / format | users | head | control LogLoss | write-back LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 set, reference | 719 | instant | 0.275375 | 0.275323 | -0.019% | [-0.023, -0.015] |
| 732 set, reference | 719 | curve | 0.300972 | 0.300957 | -0.005% | [-0.017, +0.008] |
| decisive users, reference | 757 | instant | 0.276672 | 0.276635 | -0.013% | [-0.016, -0.011] |
| decisive users, reference | 757 | curve | 0.301375 | 0.301356 | -0.006% | [-0.013, +0.003] |
| 732 set, format 6 (F6) | 720 | instant | 0.274679 | 0.274646 | -0.012% | [-0.015, -0.009] |
| 732 set, format 6 (F6) | 720 | curve | 0.300019 | 0.300018 | -0.000% | [-0.010, +0.017] |

Instant: the change has a confidence interval entirely below 0, but it is 0.012% to 0.019%, far below the 0.05% bar, so it is a no go. Curve: labelled "curve not worse" on all three sets, which means it does not move.

Format costs (reference to F6, 732 set): the write-back model costs +0.064% instant [+0.058, +0.072] and +0.038% curve; the control costs +0.058% instant [+0.052, +0.064] and +0.034% curve. The writers add about 0.006% of format cost, which is not a concern.

Report-only numbers (732 set, instant): LogLoss change by gap since the card's previous answer is -0.008% (gap 1-15), -0.010% (16-63), -0.012% (64-511), -0.018% (512-4095) and -0.042% (4096+), against -0.154% in the 4096+ bin on Tiny (SM189). Cards with 128+ earlier answers: +0.030% instant, -0.098% curve (decisive users: -0.009% and -0.010%). Within-user AUC: instant 0.84944 vs 0.84940, curve 0.80173 vs 0.80172, no real difference. The curve head's gap bins are all within about 0.01% except 4096+, which is noise (CI -0.045 to +0.055).

## Speed, memory, cost

| | control | write-back |
|---|---|---|
| training speed | 36,894 reviews/s | 15,984 reviews/s (2.3 times slower) |
| training time | 68.1 min | 157.1 min |
| peak GPU memory (training) | 8,119 MiB | 9,091 MiB |

Parameters: write-back adds 85,136 (+25.6% of Small's 332,279), +0 B per card and per note, +83,968 multiply-adds per update row. Scoring minutes by ticket: control reference 732 set 12.6, write-back 30.8; decisive set 17.9 and 37.6; format 6 on the 732 set 16.3 and 63.0; smoke checks 8.7. GPU minutes in all: 412.

## Comparison with Tiny

On Tiny (SM189) the writers gave -0.090% instant on the 732 set (six-layer Tiny Instant-Only with session inputs (SM183)) and about -0.154% in the 4096+ gap bin. On Small (SM185 base) the same writers give -0.019% instant and -0.042% in that bin.

## Conclusion

The write-back gain shrinks from Tiny to Small: about a fifth on the instant head (-0.090% on Tiny, -0.019% on Small), consistent with a larger model already carrying more of the upper-layer context in its own states. The curve head does not move (-0.005% on the 732 set, "curve not worse"). Against the 0.05% bar and a +25.6% parameter cost and 2.3 times slower training, Small does not justify the write-back: no go. The matched control shows the continued-training recipe is not what limited the result. Open follow-up, only if wanted: the Instant-Only arm (`ARMS=io`, needs the main session's OK for the budget).

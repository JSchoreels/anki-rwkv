# Small recall-weighted seed check (SM220): result

Read out Sat 2026-12-12 after `SM220 DONE` at 10:39 (log `gpu/launch-sm220-gpu.log`). The "(0 decided, 2 pending)" text in
the last log line is a fixed legend written into `launch-sm220-gpu.sh` (line 175), not a result: the report exit code
was 0, which means decided.

## Verdict

**NO GO (seed b fails).** Seed a (SM217's Small arm sk0, seed 2025) is a GO on one seed. Seed b (SM220's sk0b, seed 2026)
gains on the 732 set at both formats but misses the pre-registered bar on the decisive set: -0.0176%, bar -0.02%. Its
guards (+0.0691% and +0.1775%) and its training speed (0.988x) are fine, so the only reason is "no gain".

What "no gain vs the shipped model" means numerically: on the decisive set the second seed lowers the instant LogLoss of
the next-family Small Instant-Only (SM205, `sm205sio`) by 0.0176% [CI -0.0235, -0.0121], which is 0.0024% short of the
required 0.02%, so the label is misleading: there is a gain, it is just below the free-change bar there.

**A near miss, not a real miss.** Seed b clears the bar on the 732 set at REF (-0.0257%) and at F6 (-0.0255%) with CI upper
bounds clearly below 0, and the decisive set is 0.0024% from the bar. The two seeds differ from each other by
only 0.0006% / -0.0007% / +0.0028% on the three sets, the same order as the gap to the bar.

**Was the SM217 Small gain seed noise? No.** Both seeds give a gain of about 0.025% on the 732 set and about 0.018% to 0.020%
on the decisive set, each with a CI that excludes 0, and the seed-to-seed difference (sk0b vs sk0) is 0.003% at most. The
gain is real but small, about 0.02% to 0.026% vs the shipped model, and it sits right on the pre-registered bar of 0.02%:
seed a passed the decisive set by 0.0004%, seed b missed it by 0.0024%. The rule needs both seeds to pass, so the pick
is not seed-checked. The two-seed mean (-0.0190% on the decisive set) would also be just under the bar.

## Numbers (instant LogLoss, change vs the next-family Small Instant-Only (SM205, `sm205sio`), paired user bootstrap 2,000 draws, 95% CI)

All recomputed independently from the row files (own script, `numpy.random.default_rng(0)`, benchmark LogLoss x
size; `sm205sio` rows from origin/sm205 tag `io-lo`, seed a from origin/sm217 tag `sk0`, seed b from `gpu/sm220-rows-*.jsonl`
tag `sk0b`, last row with a benchmark wins). They equal `sm220-result.json` to four decimals, for every number below.

| model | 732 REF (723 users) | 732 F6 (723 users, shipped format) | decisive REF (761 users) |
|---|---|---|---|
| seed a: sk0, seed 2025 (SM217) | -0.0264% [-0.0330, -0.0204] | -0.0248% [-0.0317, -0.0184] | -0.0204% [-0.0263, -0.0147] |
| seed b: sk0b, seed 2026 (SM220) | -0.0257% [-0.0325, -0.0194] | -0.0255% [-0.0322, -0.0191] | -0.0176% [-0.0235, -0.0121] |
| mean of the two seeds (report only) | -0.0261% | -0.0251% | -0.0190% |
| two-seed average model (report only) | -0.0261% [-0.0327, -0.0202] | -0.0252% [-0.0317, -0.0190] | -0.0190% [-0.0248, -0.0136] |
| rule | point <= -0.02%, CI upper < 0 | same | same |
| seed a passes / seed b passes | yes / yes | yes / yes | yes (by 0.0004%) / **no (short by 0.0024%)** |

Seed a vs SM216's matched control sc (reused): -0.0310% [-0.0357, -0.0267], -0.0306% [-0.0357, -0.0259], -0.0289% [-0.0334, -0.0246] (all pass).
Seed b vs sc (report only, seed 2026 arm vs seed 2025 control): -0.0304% [-0.0353, -0.0258], -0.0313% [-0.0367, -0.0264], -0.0261% [-0.0303, -0.0221].

Users better / worse for seed b vs `sm205sio`: 546 / 176, 533 / 186, 556 / 201. Coverage: 723, 723, 761 users (the reference
run's counts; pass 1 scored 722 / 722 / 760 and the 0.92 retry added one each).

## Seed to seed (report only): sk0b vs sk0

| set | change [95% CI] | 4-class CE | grade given pass |
|---|---|---|---|
| 732 REF | +0.0006% [-0.0026, +0.0036] | +0.0025% | +0.0043% |
| 732 F6 | -0.0007% [-0.0041, +0.0025] | +0.0016% | +0.0035% |
| decisive REF | +0.0028% [+0.0006, +0.0050] | +0.0057% | +0.0089% |

The two seeds are indistinguishable on the 732 set; on the decisive set seed b is 0.0028% worse, a small but just
detectable difference. Report-only thresholds for the export seed choice (worse by more than 0.005% at 732 F6, or
grade given pass above +0.3%) would not have triggered.

## Guards (732 REF, vs `sm205sio`, point; limits +0.5% and +1.0%)

| model | 4-class cross-entropy | grade given pass |
|---|---|---|
| seed a (sk0) | +0.0666% | +0.1732% |
| seed b (sk0b) | +0.0691% | +0.1775% |

Both hold with a wide margin (recomputed: label-weighted cross-entropy minus binary LogLoss).

## Training

| run | seed | K | reviews/s | minutes | peak MiB |
|---|---|---|---|---|---|
| sk0b (this run) | 2026 | 0 | 38,237 | 65.6 | 7,951 |
| sk0 (SM217) | 2025 | 0 | 38,550 | 65.1 | 7,942 |
| sc (SM216 control) | 2025 | 1 | 38,707 | 64.8 | 7,938 |

Speed: sk0b is 0.988x of sc (budget >= 0.8x) and 0.992x of sk0. Replay and the app: unchanged (same model shape, state
and runtime), 1.0x; the 8k 10-epoch ETA is unchanged. GPU minutes: 112.1 of the 240 cap (smoke 1.2, training 65.7, scoring
45.2). sha256 of `work/sm220-train/sm220-sk0b/master.pth` (not committed):
`0190b707be0f777cd141a9798fb5ef82f585fcce6bc2159ca1bbcd9df55b6bc5`.

## Stopping rule (D-1207-01)

Counts: none. There is no seed-checked GO, and the mean of the two seeds on 732 F6 is -0.0251%, far from -0.05%.

## Export prep

Not triggered (design.md: only on GO seed-checked). No export of the Small with the binary recall loss follows from this
run. The main session can decide whether a 0.02% to 0.026% gain that clears the bar on two of three sets for each seed is
worth a further decision (for example the two-seed average model, which has the same -0.019% on the decisive set), but by
the pre-registered rule the answer is NO GO.

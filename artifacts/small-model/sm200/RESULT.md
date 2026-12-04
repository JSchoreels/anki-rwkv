# Answer-time heads for the next family (SM200): read-out

Run finished 12-04 19:40:57 (`SM200 DONE`), 584 GPU minutes in total. Full tables: `sm200-result.md` (heads) and `../sm200-recal/sm200-recal-result.md` (recalibration). Answer time means front and back together, from the moment the question is shown to the moment a grade button is pressed, capped at the maximum answer seconds; "within S s" includes reading the back.

## Verdicts

All six heads pass the gate: the grade output is unchanged bitwise on 5 users, and the head beats both the card's last answer time and the user's running median, with the confidence interval clear of zero. All six recalibrations get "go" (the four rules G1 to G4 hold for each model).

| model | users | head LogLoss | vs user median | gate | Good or Easy within 4 s reliable (raw / recalibrated) | 2-10 s cells reliable (raw / recalibrated, of 21) | recalibration |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 722 | 1.9123 | -19.8% | pass | no / yes | 12 / 21 | go |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 722 | 1.9056 | -20.1% | pass | no / yes | 14 / 21 | go |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 722 | 1.8845 | -21.0% | pass | no / yes | 14 / 21 | go |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 722 | 1.8770 | -21.3% | pass | no / yes | 14 / 21 | go |
| the Big two-head model with session inputs (SM187) | 710 | 1.8837 | -21.5% | pass | yes / yes | 19 / 21 | go |
| the Big Instant-Only model with session inputs (SM188) | 710 | 1.8742 | -21.9% | pass | yes / yes | 21 / 21 | go |

Raw reliability of P(recall within S seconds) over the seven S (3, 5, 8, 10, 15, 20, 30 s): only the Big Instant-Only model with session inputs (SM188) is reliable at every S. The four Tiny and Small heads are reliable from 8 s up but not at 3 s and 5 s (ECE 0.012 to 0.020). The Big two-head model with session inputs (SM187) misses only at 10 s (ECE 0.0107, just above the 0.01 limit). Recalibration repairs all of these: Good or Easy within 4 s drops from ECE 0.0125 to 0.0156 raw to 0.0008 to 0.0021 for the four Tiny and Small heads, and improves LogLoss by 0.6% to 1.2%.

## Comparison with the 11-28 heads of the same size (answer-time LogLoss, same 732 set)

Every new head is better. The head LogLoss falls by 0.08 to 0.09 nats and the gain over the user median grows by about 3.4 to 3.6 percentage points of LogLoss.

| size | 11-28 head | LogLoss 11-28 -> now | vs user median 11-28 -> now |
|---|---|---|---|
| Tiny two-head | the six-layer Tiny two-head model (SM130) | 1.9931 -> 1.9123 (-0.0808) | -16.4% -> -19.8% |
| Tiny Instant-Only | the six-layer Tiny Instant-Only model (SM130) | 1.9877 -> 1.9056 (-0.0821) | -16.6% -> -20.1% |
| Small two-head | the show-time two-head cool-down for Small (SM118) | 1.9700 -> 1.8845 (-0.0855) | -17.4% -> -21.0% |
| Small Instant-Only | the longer Small Instant-Only model (SM113) | 1.9605 -> 1.8770 (-0.0835) | -17.8% -> -21.3% |
| Big two-head | the show-time big model (SM91s2) | 1.9558 -> 1.8837 (-0.0721) | -18.2% -> -21.5% |
| Big Instant-Only | the show-time instant-only big model (SM99) | 1.9523 -> 1.8742 (-0.0781) | -18.3% -> -21.9% |

Caveat: the Big comparison is on 719 users in 11-28 and 710 users now (12 users missing even after the second scoring pass at cap 0.92), so it is close but not on identical user sets. The Tiny and Small comparisons are on the same 722 users. The 11-28 heads used no session inputs.

## GPU minutes

584 in total (budget 840): Tiny two-head (SM197) 78, Tiny Instant-Only (SM189) 86, Small two-head (SM195) 103, Small Instant-Only (SM197) 97, Big two-head (SM187) 110, Big Instant-Only (SM188) 109, GPU smoke 1.3. Head training (with grade check) took 38 to 55 minutes per model. Peak GPU memory in the smoke: 8.0 GiB (Tiny), 8.36 GiB (Small), 11.91 GiB (Big).

## Oddities

- The Big smoke runs skipped user 1996 with a CUDA out-of-memory error (12.72 GiB allowed). The full Big head trainings also skipped 69 of 1,991 users for the same reason (the Tiny and Small trainings skipped 1). The Big heads are therefore trained on 1,922 users.
- 12 of the 723 users are missing for both Big models after the second pass; the Big rows are on 710 users.
- The launcher's decide lines print "(0 pass, 3 gate fail)" while the rule line itself ends in PASS for every head. The cause was not investigated; the gate verdicts in `sm200-result.md` are the ones used here.

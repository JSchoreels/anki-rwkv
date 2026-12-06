# Does Big read the review type (SM206): result

Status: DONE, report only, no go rule. 716 users of the 732 set (the 7 longest users never fit Big in GPU memory), scored at REF on the show-time inputs.

## The question

Input 22 is the review type of the revlog row (learning, review, relearning, filtered), set on the after-answer rows and blank on the query rows. Small and Tiny are trained with it zeroed. The Big models read it. Here it is set to 0 at evaluation only, and each model is compared with itself unchanged.

## Result

| model | head | users | unchanged LogLoss | zeroed LogLoss | change | 95% CI | users better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|
| Big with session inputs (SM187) | instant | 716 | 0.272040 | 0.280279 | +3.0285% | [+2.8558, +3.2106] | 5 / 711 | - |
| Big with session inputs (SM187) | curve | 716 | 0.297654 | 0.318203 | +6.9036% | [+6.2451, +7.6540] | 25 / 691 | - |
| Big Instant-Only with session inputs (SM188) | instant | 716 | 0.271268 | 0.280163 | +3.2791% | [+3.0949, +3.4723] | 4 / 712 | - |
| Big Instant-Only with session inputs (SM188) | curve (report only) | 716 | 0.304141 | 0.319073 | +4.9096% | [+4.4260, +5.4461] | 16 / 700 | - |

The curve head of Big Instant-Only with session inputs (SM188) is report only, because an Instant-Only cool-down does not train the curve head. The "128+ answers" column is not filled by the report.

## Reading

Zeroing input 22 at evaluation makes Big with session inputs (SM187) +3.03% worse on instant and +6.90% on curve, and Big Instant-Only with session inputs (SM188) +3.28% worse on instant, with almost every user worse (711 of 716, 691 of 716 and 712 of 716). Both Big models therefore rely heavily on the review type in their after-answer updates.

This overstates what a retrain without the input would cost, for two reasons.
- **The model never learned to do without it.** A model trained without input 22 can recover most of the information elsewhere.
- **Zero is not "no information".** In `rwkv/data_processing.py`, `scale_state(x)` is `x - 2` applied to the revlog `state` column. In the dataset that column is 0 on a card's first review (elapsed -1), 1 for learning steps, 2 for ordinary reviews and 3 for relearning steps (checked on user 1: median elapsed days -1, 0, 8 and 0), with filtered or other kinds above 3. So the scaled values are -2 first review, -1 learning, 0 review, +1 relearning, +2 and up filtered. The fork test that maps card_type 2 to 0.0 agrees: 0 is an ordinary review. So zeroing does not remove the information: it tells Big that every answer was an ordinary review, including learning and relearning steps and first answers, which is far outside what it was trained on. (Corrected by the main session: the first version of this file said 0 was relearning.)

Small and Tiny, trained without the input from the start, show that the information is mostly recoverable from the intervals and grades, but this check cannot measure the retrain cost.

Next step (the main session decides): a Big cool-down with input 22 zeroed during training, against a matched control, if the maintainer wants Big to ignore the review type like Small and Tiny.

## Proofs and cost

- **GPU smoke** (`gpu/check-gpu-sm206.json`, 3 users): with the switch unset, the run tree reproduces the committed rows of Big with session inputs (SM187) and Big Instant-Only with session inputs (SM188); the maximum absolute difference is 0.0 (tolerance 2e-05).
- **CPU proofs** (`check-cpu-sm206.json`, Z0 to Z3, ALL OK): with the switch unset the scorer is the old one bit for bit, and with it set only column 22 changes (0 on every row).
- **GPU minutes:** 37.2 (cap 120).

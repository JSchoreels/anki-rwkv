# ID-leak audit (SM192): result

Finished Wed 2026-12-02 12:49. Verdict: **NO MEMORISATION**. Redrawing every ID code changes the instant LogLoss of the training users by about +0.001%, far below the seed noise of 0.0075% measured by the seed-noise check (SM191). The model does not use card identity.

## The question

The user feared that the model learns "this card is difficult" from the identity of a specific card instead of learning the pattern of how memory works. That would be overfitting to the training users' cards, and it would not carry over to new users. The audit asks two things: does the model memorise cards, notes, decks or presets of its training users, as opposed to learning from each card's own review history (which is intended)? And are the published numbers protected from such memorisation?

## What the CPU audit found (details with file and line references in `design.md`)

- **How the IDs enter the model.** They enter in two ways. First, as routing keys: the reviews of a user are grouped by card, note, deck, preset and user, so that each of these gets its own recurrent state. This is the intended way of learning from a card's own history. Second, as random codes: every card, note, deck and preset gets a random vector of 40 numbers, the same on every review of that entity (68 random columns in total with the 28 day columns of a random per-user calendar shift). Raw ID values are never fed as numbers, and IDs restart at 0 for every user, so they mean nothing across users.
- **The codes stayed fixed during training.** The base lineage of the small models (25 epochs of the leak-free retrain (SM72s), then the passes of the six-layer Tiny Instant-Only with session inputs (SM183)) fed each training user's cards the same hashed codes in every pass, about 27 passes. So memorisation was possible in principle: a card's 40-number code could in theory act as a fingerprint for "this card is hard".
- **Scoring uses other codes.** Our scorer draws different codes than the training did, so even a training user scored by our scorer already gets codes the model never saw for it.
- **The evaluation users are disjoint.** The 8,000 training users, the 1,500 validation users and the 500 sealed test users do not overlap. The 732 set (723 users) contains no training user of any of our models. The two documented caveats stay: the 765 decisive users are training users of the fork and big models (valid for small-versus-small comparisons only), and the 2,225 set is invalid for small models trained on all 8,000 users. No exception was found in the standard read-outs.
- **Side finding (DQ07), not an identity leak.** The scorer builds 32-bit integer IDs. The placeholder note IDs of deleted cards overflow to one single value, so every deleted card of a user shares one note stream when scored, while training grouped them differently. This affects about 17% of reviews (measured on 40 training users). It is the same in all conditions of this audit, so it does not affect the verdict. It is recorded for a later check and was not changed.

## The measurement

Model: six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189). The checkpoint already existed, so there was no training, only scoring. Two sets of users: 765 training users (training users of the 8k split that saw only the base lineage's fixed codes) and the 723 users of the held-out 732 set.

Conditions: T = the exact training codes, as the base lineage fed them; I = the ID codes redrawn (another seed), day baselines as in T; A = ID codes and day baselines both redrawn (report only); N = the scorer's normal codes, as every published number uses them.

If the model had memorised cards through their codes, replacing the training codes (T) by other codes (I) would remove that knowledge, and the LogLoss of the training users would rise, while the held-out users (which have no memorised codes) would not show it. The signature is therefore the difference D = (change on training users) minus (change on held-out users).

## The rule (written before any GPU score)

The statistic is the instant LogLoss change in %, review-weighted, with a paired user bootstrap and a 95% confidence interval (2,000 draws). NO MEMORISATION if the upper bound of the 95% interval of D is at most +0.05% (the go bar for costed changes). MEMORISATION if the lower bound of D is above 0 and the point value is at least +0.05%. Otherwise INCONCLUSIVE.

## Verdict

**NO MEMORISATION.** D for ID codes redrawn (I versus T) is +0.002%, 95% CI [0.0, 0.0041]; the upper bound is more than ten times below the +0.05% rule bound. The report-only D for ID codes and day baselines both redrawn (A versus T) is also NO MEMORISATION: +0.002%, CI [-0.0001, 0.005].

## Tables

Instant LogLoss change in %, paired user bootstrap 95% CI (control = T).

| set | comparison | users | control LogLoss | arm LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| held-out 732 set | I vs T | 723 | 0.277448 | 0.277445 | -0.001% | [-0.0025, 0.0003] |
| held-out 732 set | A vs T | 723 | 0.277448 | 0.277446 | -0.001% | [-0.0026, 0.001] |
| held-out 732 set | N vs T | 723 | 0.277448 | 0.277447 | -0.000% | [-0.0025, 0.0017] |
| training users (765) | I vs T | 765 | 0.280691 | 0.280694 | +0.001% | [-0.0005, 0.0026] |
| training users (765) | A vs T | 765 | 0.280691 | 0.280695 | +0.002% | [-0.0002, 0.0035] |
| training users (765) | N vs T | 765 | 0.280691 | 0.280701 | +0.004% | [0.002, 0.0052] |

| D (training minus held-out) | point | 95% CI |
|---|---|---|
| I vs T (the pre-registered verdict) | +0.002% | [0.0, 0.0041] |
| A vs T | +0.002% | [-0.0001, 0.005] |
| N vs T | +0.004% | [0.0014, 0.0065] |

Report only, by the card's number of prior answers (I versus T; no rows exist for the empty buckets):

| prior answers | training answers | training change | held-out answers | held-out change | D | D 95% CI |
|---|---|---|---|---|---|---|
| 1-2 | 8,429,134 | -0.000% | 7,946,630 | -0.000% | +0.000% | [-0.0032, 0.0032] |
| 3-4 | 6,220,959 | +0.001% | 5,783,901 | +0.000% | +0.001% | [-0.0026, 0.0045] |
| 5-8 | 7,121,024 | +0.002% | 6,682,751 | -0.002% | +0.003% | [-0.0004, 0.0065] |
| 9-15 | 4,698,271 | +0.003% | 4,674,303 | -0.001% | +0.003% | [-0.0003, 0.0071] |
| 16-31 | 3,199,889 | -0.001% | 3,395,875 | -0.003% | +0.002% | [-0.0018, 0.0068] |
| 32-127 | 1,702,728 | +0.002% | 1,995,850 | -0.002% | +0.004% | [-0.0038, 0.0121] |

Generalisation gap (context only, different users): under T the training users score 0.280691 and the held-out users 0.277448 (+1.17%, CI [-6.1, 9.7]); under N the gap is the same (+1.17%). The training users are not better fitted than the held-out users, which is the opposite of what memorisation would produce, and the wide interval shows the gap is population difference, not overfitting.

GPU minutes: 90.1 in total (smoke 0.9, training users T 13.1, I 13.1, N 12.9, A 13.0; 732 set T 12.6, I 12.6, A 11.9). All seven passes finished in one go, nothing was dropped by the budget.

## What this means in plain terms

Redrawing every ID code of the training users moves their instant LogLoss by about 0.001%. The seed-noise check (SM191), which retrains the same model with another random seed, measured 0.0075%. The change from redrawing the codes is therefore far below the noise between two identical trainings: the model does not use the card's code at all, and hence does not know which specific card is "difficult". It learns from the card's own history through its state, as intended. The held-out users show the same tiny change (-0.001%), so the model does not depend on specific code values either. The published numbers are measured on held-out users with other codes, and they are not affected.

The one pre-registered comparison where the interval excludes 0 is N versus T (D +0.004%, CI [0.0014, 0.0065]). It is report only, and it is 12 times smaller than the +0.05% bar, so it counts as a measurable difference far below any decision threshold.

## Limits

- One model measured. A larger model (more capacity) could still memorise; the release Small models (SM113, SM118) were not scored here (about 75 more GPU minutes each), the same scripts can do it later.
- The model had one extra pass (the write-back screen's phase B) with other codes on 5,000 gate users; the training users measured here were outside it, but partial forgetting of a fingerprint cannot be excluded in principle. It would only make D smaller, and D is already negligible.
- The training-arm proposal of `design.md` (redrawing the codes every epoch, about 5 GPU hours) is not needed, since no memorisation was found.

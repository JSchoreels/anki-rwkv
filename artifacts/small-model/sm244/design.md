# Small with nearby cards (SM244)

Written 2026-12-24 before training. Question: does telling Small how the cards created next to this one just went improve
its predictions?

- **Input:** six small whole numbers from the last answer on the four closest-created cards already reviewed, two on each
  side (`SM179_INPUTS=nearby`, branch sm244-run). It uses only earlier answers. It changes with time only when a neighbour's
  answer passes one hour or one day of age, so due counts can move slightly while idle. That is measured below.
- **Arm (SM244-NEARBY):** the control's training with these six columns switched on in place of the six masked session columns.
  Same start (their input weights begin at 0), users, order, seed, schedule, grade weight and filtered inputs. Two passes,
  about 690 GPU minutes, cap 840.
- **Control:** SM242-MIX if it passes its own rules, else SM238-NONE, with the same grade weight as that control. The
  choice is written to control.json before launch.
- **Why:** a simple correction of saved predictions gains 0.034% on held-out users (streaks/nearby2.txt). That look was
  exploratory and used the same 723 users.
- **Scoring:** same 723 users and six-bit state, question time and previous answer, about 100 GPU minutes, cap 150.

**First-seed pass, all of these (pooled LogLoss, 95% paired user bootstrap), against the control:**
1. question time at least 0.05% lower, upper limit below 0 (the input costs code and a lookup, so the costed bar applies);
2. previous answer no higher, upper limit at most +0.02%;
3. four-grade loss below +0.5% and grade given pass below +1.0%;
4. bias and calibration error at most 0.0005 higher at both times;
5. at 82%, idle for 0 to 600 seconds, at most 10% more users with a changed due count.

If it passes: decisive set and a second seed, then the app cost. If it fails: close it. No export or release.

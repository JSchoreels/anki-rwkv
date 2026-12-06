# Does Big read the review type (SM206): design

Written Sun 2026-12-06 about 12:00, before any GPU ticket (only the CPU proofs ran). Branch `sm206` (from `origin/main` `86ce0311`), worktree `C:/Users/jonat/workspace/wt/sm206`. Track: small model. Report only: no go rule.

Run tree: the scorer tree `C:/Users/jonat/workspace/wt/sm206-run` (branch `sm206-run` = `05c20ad5` + one commit `b4522fe9`, the opt-in switch below). `05c20ad5` is the tree `wt/sm187-run` that scored Big with session inputs (SM187) and Big Instant-Only with session inputs (SM188).

## The question

Input 22 is the scaled review type of the revlog row: learning, review, relearning, or filtered and other. It is set on the update rows (after the answer) and always blank on the query rows.
- **Small and Tiny** zero it in training and evaluation (`expertium/variants.py`, the variant field `zero_features` (22,), named after the upstream switch `RWKV_ZERO_FEATURES`).
- **The Big models** have `zero_features: []` (fork next-family `architecture.json` of `sm187` and `sm188`), so input 22 feeds their state updates.

How much do Big with session inputs (SM187) and Big Instant-Only with session inputs (SM188) rely on input 22? Each model is scored on the 732 set at REF with input 22 set to 0 at evaluation only, against the same model unchanged.

This overstates the cost of a retrain without the input: a model trained without input 22 would learn to do without it, while a model that only loses it at evaluation meets inputs it never saw. So the result is a reliance measure only, reported with no go rule. A large reliance makes a retrain without input 22 worth a screen. A small one says Big hardly uses it.

## The switch (why a code change)

`RWKV_ZERO_FEATURES` is not an environment switch in our code. It is the variant field `zero_features` of the expertium models (`expertium/variants.py`, the comment names the upstream switch). The Big models are scored through the `fork::` path (`rwkv/model/srs_model.py`), which has no such field. So the scorer needs an opt-in switch.

`wt/sm206-run` `b4522fe9` changes only `scripts/small_model_heldout.py`:
- **The option:** `SM206_ZERO_INPUTS="22"` (a comma list of model input columns).
- **What it does:** right after the user's batch is moved to the device, it sets those columns of the prepared batch's `start` tensor to 0 on every row. `start` is the tensor the model's first Linear (`features2card[0]`) reads. The zeroing works on a copy, so the loader's batch is not changed.
- **The rows** get the field `"zero_inputs": [22]`.
- **Guards:** the switch refuses columns outside the input width, `--window` and `--start-of-day`.
- **Default path:** with the option unset or empty, there is no copy and no field, so the scorer is the old one.

## Proofs (CPU, `sm206_check.py cpu` -> `check-cpu-sm206.json`; ALL OK before launch)

- **Z0 trees.** `wt/sm206-run` differs from `05c20ad5` only in `scripts/small_model_heldout.py`. `wt/sm187-run` is at `05c20ad5` and clean. Both checkpoints have the sha256 of the committed rows' models, which are also the fork next-family exports `sm187` and `sm188`: SM187 is `88d28830...`, SM188 is `2f8d94ea...`.
- **Z1 unset = the old scorer, bit for bit.** For SM187 and SM188, users 2388 and 4676 of the 732 set were scored at REF on the CPU:
  - The rows of `wt/sm187-run` and of `wt/sm206-run` (switch unset) are equal in every field except timing and provenance.
  - The model inputs captured at the first Linear are equal bit for bit (98 columns: 24 card features, 6 session inputs, 68 id and day codes).
- **Z2 the switch touches column 22 only.** With `SM206_ZERO_INPUTS=22`:
  - The captured inputs differ from the unset run in column 22 only, and every other column is equal bit for bit.
  - Column 22 is 0 on every row.
  - In the unset run, column 22 takes the values -2, -1, 0 and 1 and is non-zero on 3,310 of 5,781 rows (user 2388) and 2,316 of 6,554 rows (user 4676). It is 0 on every query row (column 23 = is_query = 1).
  - The rows carry `zero_inputs: [22]` and the predictions change. For example, user 2388 under SM187 goes from instant 0.0709 to 0.0754 and curve 0.1293 to 0.1531.
- **Z3 report selftest.** `sm206_report.py selftest` reproduces the published numbers from the committed rows:
  - SM187 against the show-time big model (SM91s2): -0.610% [-0.739, -0.496] instant and -0.018% curve, on 716 users;
  - SM188 against the Big Instant-Only model (SM99): -0.785% [-0.951, -0.639] instant, on 716 users.

## GPU smoke (first ticket, `sm206_gpu_check.py` -> `gpu/check-gpu-sm206.json`)

- **S1 (gate):** `wt/sm206-run` with the switch unset reproduces the committed rows of SM187 (`origin/sm187` `gpu/sm187-rows-732.jsonl`, tag `sm187-big-ses`) and SM188 (`origin/sm188`, tag `sm188-big-ses`). The check covers users 2388, 4676 and 1712, both heads, at REF, within 2e-5.
- **S2 (report only):** the same 3 users with the switch set; the rows carry `zero_inputs`.

## Scoring

- **Setup:** SM187's and SM188's scoring, unchanged. The scorer is `wt/sm206-run/scripts/small_model_heldout.py`, model `fork::<checkpoint>`, label `w8+s8hx8` (REF).
- **Flags:** `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, with `SM179_INPUTS=session`, `PYTORCH_JIT=0`, and memory cap 0.8 (retry passes at 0.92, for memory only).
- **No dumps.** The dumps are not needed, and they do not change the numbers.
- **What is scored:** only the zeroed models (tags `sm187z22` and `sm188z22`) are scored. The unchanged models are their committed rows, which S1 shows the tree reproduces.
- **Users:** the 732 set (`wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json`, 723 fit users). The 7 longest users (296, 481, 510, 2073, 2267, 3735, 4852) do not fit in GPU memory with Big (SM187 RESULT.md), so the target is 716 users, as in SM187 and SM188.
- **Data separation:** the 732 set is outside the Big models' training users (as in SM187). Nothing is trained.

## Read-out (`sm206_report.py report` -> `sm206-result.json` / `.md`)

- **The statistic** is SM204's, unchanged. Per head, % = 100 x (sum over users of LogLoss x reviews with input 22 zeroed / the same unchanged - 1). It uses the benchmark rows, a paired user bootstrap (2,000 draws, numpy `default_rng(0)`) and a 95% percentile CI, on the users with finite rows and equal benchmark sizes in both.
- **SM187:** instant and curve.
- **SM188:** instant. Its curve is listed as report only, because an Instant-Only cool-down does not train the curve head.
- **Also listed:** cards with 128+ earlier answers (prior buckets), users better / worse, and GPU minutes.
- **No go rule.** PENDING (exit 2) means fewer than 716 users or a non-finite row.

## Queue, budget, ETA

`launch-sm206-gpu.sh` runs detached (WMI hidden) with owner `sm206` and cap 0.8.
- **It waits first.** It starts no ticket until the SM205 log has `SM205 DONE` or `SM205 STOP` and `sm206_wait.py idle` says IDLE. That check is `scripts/factory_idle_check.py`'s verdict with the waiting SM206 / SM207 launchers themselves left out: their command lines contain `launch-sm`, so the plain check would always say BUSY while they wait.
- **Before every ticket** it checks the STOP file, the quiet windows (`sm135_block.py`) and the budget.

| step | expected GPU minutes |
|---|---|
| GPU smoke (2 models x 3 users, unset and zeroed) | 10 |
| SM187 with input 22 zeroed, 732 set REF (SM187: 13.0 + 1.3 + 0.9) | about 15 |
| SM188 with input 22 zeroed, 732 set REF (SM188: 13.4 + 1.3 + 0.9) | about 16 |
| **total** | **about 40-45** (cap `BUDGET_TOTAL` 120) |

- **Shared cap.** SM206 and SM207 share the cap of about 2,100 GPU minutes: 120 for SM206 and 1,980 for SM207.
- **ETA.** SM205 is expected to end about 20:30-21:00 Sun 12-06, so `SM206 DONE` comes about 21:30-22:00 Sun.

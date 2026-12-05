---
name: anki-rwkv-compatible-experiments
description: Use when designing, training, scoring or reporting an RWKV spaced-repetition experiment that should be comparable with, or portable into, JSchoreels/anki-rwkv (the "factory") and its Anki fork JSchoreels/anki. It covers the evaluation users, labels, state formats, matched controls, go rules and report format. Every value is read from the repos at run time, never from memory.
---

# Experiments compatible with JSchoreels/anki-rwkv

The goal is that a result you produce can be dropped next to the factory's results, and that a model you train can be
scored by the factory's scorer and shipped by the fork, without anyone redoing the work.

**Rule zero:** do not hard-code numbers from this file, from earlier chats or from your memory: user counts, thresholds,
format names, model IDs, LogLoss values. Look each one up in the sources below at the start of every task. They change.

## 0. Keep this skill up to date

This file changes as the factory's protocol changes. The canonical copy is
https://raw.githubusercontent.com/JSchoreels/anki-rwkv/main/docs/skills/anki-rwkv-compatible-experiments/SKILL.md.
- **When to check:** at the start of every task, and at least once a day during long-running work.
- **How to check:** compare your copy with the latest commit touching it:
  `gh api "repos/JSchoreels/anki-rwkv/commits?path=docs/skills/anki-rwkv-compatible-experiments/SKILL.md&per_page=1"`
- **If it changed:** re-read the whole file before going on, and say in your next report which version (commit) you
  followed.
- **Running experiments:** if an update changes the protocol, finish the experiment under the old rules, but note it
  in the report.

## 1. Before every task: read the current state

1. **Factory page.** Read https://jschoreels.github.io/anki-rwkv/factory.html and its data,
   https://jschoreels.github.io/anki-rwkv/data/factory.json.
   - **The headline "Best" card:** the current best models and the reference row every % is measured against.
   - **The newest "done" result rows:** each gives the experiment ID (SMnnn), the verdict, and the branch that holds
     its code and RESULT.md ("Branch smNNN (RESULT.md, <commit>)").
   - **"running" and "planned" rows:** do not duplicate them.
2. **Latest commits.** Check both repos:
   - `gh api repos/JSchoreels/anki-rwkv/commits?per_page=20` plus `git ls-remote https://github.com/JSchoreels/anki-rwkv`
     to find the newest `smNNN` and `smNNN-run` branches.
   - `gh api repos/JSchoreels/anki/commits?per_page=20` for the fork (and its open release branch, if the factory
     page mentions one).
   - Note the commit hashes you base your work on, and cite them in your report.
3. **Decision log.** Read `docs/decisions/DECISIONS.md` on anki-rwkv main for the current go rules, the bars per change
   type, and any rule the maintainer changed recently. `DECISIONS-full.md` has the details and the "why".

## 2. Where each piece of truth lives (read, do not copy)

| What | Source in JSchoreels/anki-rwkv |
|---|---|
| Training, validation and sealed test users | `artifacts/accuracy/tiers.json` (main) |
| Evaluation pools (the standard set, larger sets, which are valid for which models) | `scripts/eval_pools.py` on the newest `smNNN-run` branch; its docstring says which pool is the standard and which models each pool is valid for |
| Decisive users of the latest small-model experiment | `artifacts/small-model/smNNN/users-decisive.json` on the newest `smNNN` branch |
| Held-out users for Big models | `users-decisive-big.json` in the newest Big experiment folder (see the factory rows for the Big track) |
| Scorer: users, inputs, labels, formats | `scripts/small_model_heldout.py` on the newest `smNNN-run` branch (its docstring and `--help`) |
| Labels | the FSRS-6 benchmark test reviews from the run's label DB, as the scorer loads them |
| Card and note state formats, which streams are coded | `scripts/state_vq.py` (`STATE_STREAMS`, the format grammar such as `w8+...`) |
| Shipped format per size | the factory headline and the newest release notes of the fork (`RELEASE.md`, release docs under `docs/`) |
| Architecture variants and stream layout | `expertium/variants.py`, `expertium/model/` in the run tree |
| Training recipes | the newest `smNNN-run` branch's `scripts/sm*_train.py` and the experiment's `design.md` |
| Statistics and report code | `artifacts/small-model/smNNN/smNNN_report.py` (paired user bootstrap, draws, seed) |
| Session inputs and show-time inputs | the factory rows for the session-input experiments, and the `SM179_INPUTS` handling in the run tree |
| Dataset and revision | `anki-revlogs-10k`, the ORIGINAL export, revision pinned in the run tree's `run.json` (not the `-id` variant unless an experiment says so) |
| Known data issues | `docs/DATA_QUALITY.md` (main) |

If two sources disagree, the newest commit wins. Say which one you used.

## 3. Protocol for a comparable result

- **Never train on, tune on, or early-stop on** the evaluation pools, the decisive users, the Big held-out users or the
  sealed test users. Check every user list against `tiers.json` before training.
- **Matched control.** Compare against a control trained the same way: same base checkpoint or from-scratch recipe,
  same users, order, seed, steps and learning rates, with only your change switched off. A comparison against a frozen
  released model is context, not evidence: report it separately if you show it.
- **Seeds.** If the effect is near the bar, run a second seed of both arms. The decision log gives the measured seed
  noise; compare your effect with it.
- **Inputs:** show-time inputs, as the current candidates use. Add session inputs when the base model has them.
- **Labels and users:** score on the scorer's labels and the standard pool, plus the decisive users. If your own
  pipeline scores something else (every query row, a different pool), ALSO score the factory way, or say clearly that
  you did not.
- **Formats:** score at full precision (the scorer's REF format) AND at the size's shipped state format. Many gains
  shrink or vanish at the shipped format, because the shipped format compresses card and note states.
- **Statistics:** use the paired user bootstrap from the latest report script. Report each % with its 95% CI and the
  number of users. A user missing on one side (e.g. out of memory) is dropped from both sides; say how many.
- **Go rule:** apply the bar from the decision log for your change type (free vs costed; the size budgets per model).
  State which bar applies and why.
- **App compatibility:** the Anki fork runs the model one review at a time, in Rust. If training uses an
  approximation (e.g. Picard passes), also check the exact sequential computation on a user subset, and report the
  difference.
- **Costs:** report parameters, bytes per card and per note at the shipped format, training reviews/s, and an
  estimate of the extra compute per review in the app.

## 4. Making a model portable into the factory and the fork

- Save checkpoints in the same state-dict layout as the newest run tree's checkpoints. Put new modules under new keys,
  so that old code ignores them and a "switched off" model loads unchanged.
- Make every new feature opt-in through a flag or an environment variable, with the default path bit-identical to
  the stock code. Give a test that proves it.
- Write the method down, not only the code: the formulas, which states are read or written and when (query vs answer
  rows), and what the state codec must see. The fork needs this to port it to Rust.
- Before proposing anything that changes the state, check the shipped format's codec rules (`state_vq.py`) and the
  fork's export and loader code (see the fork's `RELEASE.md` and its model loader under `rslib/src/rwkv/`).

### Speed: avoid changes that slow the app down

Accuracy is not the only cost. The fork rebuilds each user's state by replaying their whole history, and that speed
is what users feel after opening or syncing a collection. Design for it:
- **Keep each review's computation bottom-up** (card -> deck -> note -> preset -> user). One-way flow lets the
  engine compute a layer for thousands of reviews at once, on several threads. Anything that sends information back
  down (a write-back from upper layers into lower states) is a speed cost and must be justified as one.
- **If you write back down, only write into states whose next use is far away.** A card's next review is usually
  days later, so card writes keep most of the parallelism. Deck, preset and user states are used again on the very
  next review, so writing into them forces a one-review-at-a-time chain through every layer. Note is in between
  (sibling cards are often answered back to back). Measured example: the shared writer into card, deck and note
  (the five-layer Tiny with a shared write-back (SM199) and its Rust port) cut replay speed to about 0.5-0.7x on
  4 threads and training speed to about 0.45x, while its arithmetic was cheap: the chain, not the math, is the cost.
- **Prefer changes inside a layer over new links between layers:** wider or higher-rank adapters, new input
  features, a different rank. They keep all the parallelism and cost only their arithmetic.
- **Measure three speeds, not one:** show-time latency (scoring one card), full-history replay in reviews/s on
  1 and on 4 threads, and training reviews/s. A "0% slowdown" on show-time latency says nothing about the other
  two. The fork's Rust size benchmark (`model_size_bench.rs` under `rslib/src/rwkv/`) measures replay directly.
- **Measure speed and accuracy at the shipped state format.** Writes force the compressed card and note states to
  be re-encoded, which costs time, and full-precision gains can vanish at the shipped format.
- **Do not hide a sequential dependency behind a training approximation** (e.g. repeated Picard passes). The app
  computes the exact sequential version: report the training slowdown and the gap to the exact computation.
- **Speed budget:** read the current one in `docs/decisions/DECISIONS.md` (set 12-05: full-history replay at least
  0.9x and training at least 0.8x of the matched control). Say whether you meet it. Since 12-05, write-backs into
  the deck state are a no go: they slowed replay to about 0.5-0.7x for a small accuracy gain.

## 5. Report template (one block per experiment)

- **Question,** and the base model as "plain name (ID)", with the commit hashes used.
- **Arms and the matched control,** with the exact recipe (users, steps, seed).
- **Results:** for each arm, the % change with 95% CI and users, on the standard pool and the decisive users at
  REF, and on the standard pool at the shipped format. Both heads if the model has two.
- **Costs:** parameters, bytes per card and note, training reviews/s, replay reviews/s (1 and 4 threads) and
  show-time latency vs the matched control, GPU minutes.
- **Verdict against the bar from the decision log,** quoting the rule.
- **Anything you could not do the factory's way,** and why.

Use "%" of LogLoss (never "points"), and the name and ID form for every model. Then the result can go straight onto
the factory page.

## 6. Proposing a result to the factory (issue or pull request)

You may open an issue or a pull request on https://github.com/JSchoreels/anki-rwkv when an experiment:
- **meets the acceptance criteria:** it passes the go rule from `docs/decisions/DECISIONS.md` for its change type,
  measured as in section 3; or
- **comes close.** Close means one of:
  - the point estimate reaches the bar but the CI does not;
  - it passes at REF but not at the shipped format;
  - the gap to the bar is within the seed noise the decision log reports.
  Say plainly which of these applies.

Search existing issues, PRs and factory rows first. If the idea is already tested or running, comment there instead
of opening a duplicate.

Issues and PRs are watched hourly for ones waiting on the maintainer; read `CONTRIBUTING.md` (repo root) first.

**Issue (a proposal, no code needed).** Title: `Proposal: <short name> (<your own ID>)`. Body:
- the report template of section 5;
- the matched-control evidence;
- which criteria pass or fail;
- the commit hashes of both repos you based it on;
- a link to your code and logs;
- what you would need from the factory (e.g. a run on the decisive users, a port to the fork).

**Pull request (code the factory can run).**
- Base it on the newest `smNNN-run` branch, or on main for scripts and docs.
- Keep every change opt-in (flag or environment variable), with the default path bit-identical to the stock code,
  and include the test that proves it.
- Add your design and results under `artifacts/small-model/<your-id>/` (`design.md`, `RESULT.md`, aggregate result
  JSON only).
- Use your own ID prefix (not `SMnnn`); the maintainer assigns the factory ID.
- Do not edit `pages/`, `docs/decisions/` or other experiments' folders: the maintainer updates the factory page and
  the decision log.
- No dataset rows, no checkpoints (`.pth`), no per-user rows of non-public users.

**In both:**
- Credit the people whose ideas you build on.
- Mark clearly which numbers are yours and which come from the factory.

## 7. Do not

- Ship or commit raw `anki-revlogs-10k` rows. Test fixtures must be synthetic.
- Reuse numbers from this file or from memory instead of reading the sources in section 2.
- Present a result against a frozen baseline as a like-for-like gain.

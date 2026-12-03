# Five-layer Tiny with a shared-bottleneck write-back (SM199): handoff

Status: **NOT LAUNCHED, waiting for the user's choice.** Written Thu 2026-12-03 about 10:50. Nothing is queued, no run tree exists, no GPU ticket ran. The extra pass on Big (SM198) is running on the GPU (`wt/sm179-run`, ETA `SM198 DONE` about 19:00-20:00 Thu 12-03) and was not touched.

The faithful reproduction of Logic's newest Tiny result (suggested by Logic, Anki RWKV Discord; `Logiquo/anki-rwkv@08fc4c59`, `5bfa2b74`) needs about 69-87 GPU hours for its two arms, over the brief's 14-hour limit, so it was not implemented. `design.md` has the reading of Logic's code, the protocol differences, the arms, the pre-registered rule and the costs.

## The question for the user

1. **Option A, faithful reproduction:** five-layer + shared-bottleneck writer (card:0, deck:0, note:0) vs a matched six-layer control, both from scratch, 10 epochs (8 constant-LR + 2 cool-down) on the 8,000 final-tier users with the Big Instant-Only teacher (SM99) replay targets, session inputs, our input convention. About 69-87 GPU hours (+44-63 for the optional six-layer + writer arm), plus one to two days of porting the writer into the release trainer. Decides shipping.
2. **Option B, matched screen (recommended first):** the same arms from scratch on the 5,000 gate users, one pass, first 81,920 reviews per user, hard labels, Logic's 5k scratch optimizer; seed 2025 for the five-layer + writer, the six-layer control and the six-layer + writer, seed 2026 for the first two. About 13 GPU hours (hard stop 840 min) plus about half a day of implementation. A screen pass makes Option A worth asking for.

## If the user picks Option B (fresh agent, Opus, high effort: implementation and proofs)

1. `git -C C:/Users/jonat/workspace/wt/sm199 fetch` and merge `origin/sm199`; read `design.md` sections 1, 3, 4 and 5 (Option B).
2. Run tree: `git -C C:/Users/jonat/workspace/wt/sm195-run worktree add -b sm199-run C:/Users/jonat/workspace/wt/sm199-run 7b7a86c7` (the Small write-back run tree; `scripts/sm195_train.py` already has `--arch` and `--loss`). Never edit `wt/sm195-run`, `wt/sm179-run` or `wt/sm198`.
3. In the run tree, opt-in only (defaults must reproduce SM195's path bitwise): the shared-bottleneck writer as in `design.md` section 1 (formulas and init; ported by hand, never copied from Logic's files), a deck:0 written stream, `--writer shared24 --streams card,deck,note`, `--init scratch` (random init from the seed, session-input width), Logic's 5k scratch optimizer (Muon 2.5e-3 for 2-D weights, AdamW 7e-4, warm-up 20 updates, constant to 70%, `one_minus_sin` to 0), one user per update, a single phase over 5,000 users; the scorer's three-stream path (`SM189_WRITERS`), deck:0 included at REF and T24 (check first how the T24 label codes the deck state).
4. CPU proofs (`sm199_check.py cpu` -> `check-cpu-sm199.json`): defaults = SM195 path bitwise; parameter counts 184,524 / 185,825 / 204,249; zero gate = stock forward bitwise (logits and gradients); causality (later rows and the answer row's own query unchanged); the writer equals the formulas of `design.md` on random inputs; Picard K = 8 equals a one-row-at-a-time online write within float tolerance on two users; trainer smoke on one user for each arm.
5. Launcher `launch-sm199-gpu.sh` on SM197's / SM198's pattern (WMI hidden launch, `r01_queue.py` tickets, GPU cap 0.8, `gpu/gpu-minutes.jsonl`, budget 840 min): wait for `SM198 DONE` or `SM198 STOP` in `C:/Users/jonat/workspace/wt/sm198/artifacts/small-model/sm198/gpu/launch-sm198-gpu.log`, polling every 5 minutes; before every ticket check the quiet window (`quiet.json`) and `gpu/STOP`; first ticket the GPU smoke (memory at 81,920 for both writer arms on gate user 6810, else 40,960 for ALL arms); log `SM199 DONE` / `SM199 STOP`. Report `sm199_report.py` with the rule of `design.md` section 4.
6. Commit (identity Jonathan Schoreels, Co-Authored-By trailer), fetch + merge, push `sm199`; push the run tree's branch `sm199-run`; write the launch into this file and stop.

## If the user picks Option A

A design agent (Opus, high effort) first plans the port of the writer and the Picard passes into the release trainer (lanes, strided state carry, replay distillation from `artifacts/cache/kd-replay/sm99-big-inst-final8k-neighbour-e2s`, Muon), with bitwise proofs, and the answer-only passes (track WB01 in `docs/GPU_OPTIMIZATIONS.md`); then the same launcher pattern with snapshots every 400 users, run as a multi-day chain that respects the quiet windows.

## Commits

- `sm199` design + this handoff + the WB01 row in `docs/GPU_OPTIMIZATIONS.md`: see `git -C C:/Users/jonat/workspace/wt/sm199 log -1`.

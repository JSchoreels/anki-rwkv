# Speed checks 0094: F22 longer exactness check, result

F22 is the ordinary (non-deterministic) execution mode, `"nondeterministic": true`. The check ran on run tree `wt/speed-run` (`cd220759`, unchanged), from the launch of Wed 12-09 05:21 to `SPEED0094 DONE` at 07:03. It used 101 of the 180 GPU minutes allowed, and no run was aborted or restarted. One Windows Update reboot happened at 03:31, before this check started (05:21), so it did not affect it. The optional Tiny exact arm did run.

## Verdict (report only, no default changed, no adoption)

All three models PASS. F22 is bit-identical to the exact path on these stretches (Big 400 users, Tiny 1,200 users, Small 400 users). It is ready to be proposed as the default on the cool-down path. What is still unproven (design.md "Not covered"): there was no held-out scoring (identical weights make it unnecessary), only one run per arm on this GPU, driver and PyTorch (2.9.1+cu128, RTX 5080), so it does not prove every user or shape is exact, and full cool-downs and the scorer path in non-deterministic mode were not run.

## Per model

- **Big two-head with session inputs (SM187 recipe): PASS.** F22 only, 400 users, 1,958 updates. Every update (loss, gradient norm, labels, LR, user, offset, seed) is identical to SM208's deterministic G1 reproduction and to SM187 itself. At the 400-user snapshot, 504 master tensors and 1,467 optimizer tensors are identical, and the 7 intermediate snapshots (50 to 350 users) are identical too. Counters are identical.
- **six-layer Tiny two-head with session inputs (SM183 recipe): PASS.** 1,200 users, 3,199 updates, 83,607,615 reviews. F22 vs the recorded pass 2, the exact arm vs the recorded pass 2, and F22 vs the exact arm are all identical. At 1,200 users, 210 master tensors and 368 optimizer tensors are identical in each comparison; the 400 and 800-user snapshots are identical too.
- **Small two-head with session inputs (SM185 recipe): PASS.** 400 users, 954 updates, 24,230,201 reviews. F22 vs the recorded pass 2, the exact arm vs the recorded pass 2, and F22 vs the exact arm are all identical, with 420 master tensors and 736 optimizer tensors identical in each.
- **Small exact arm vs the recorded run:** identical (the exact arm reproduces the recorded pass 2 bit for bit). The same holds for the Tiny exact arm.

## Speed

| Model | F22 reviews/s | Reference reviews/s | Change | Reference is |
|---|---|---|---|---|
| Big two-head with session inputs (SM187 recipe) | 16,263 | 15,237 | +6.73% | SM208's G1 update log of 12-08, an earlier session, indicative only |
| six-layer Tiny two-head with session inputs (SM183 recipe) | 71,393 | 64,362 | +10.92% | exact arm of the same session |
| Small two-head with session inputs (SM185 recipe) | 30,718 | 28,175 | +9.03% | exact arm of the same session |

For Tiny, the recorded run's update log of 11-28 gives 64,484 reviews/s, so F22 would be +11.25% against it; the same-session exact arm is the reference used above.

Time at these speeds (Tiny and Small: one 8k-user pass of 581.9M reviews; Big: one epoch of 370.3M reviews):

- Big (SM187 recipe): one epoch 6.3 h with F22 vs 6.8 h; 10 epochs 63.2 h vs 67.5 h.
- Tiny (SM183 recipe): one pass 2.3 h vs 2.5 h; 10 epochs 22.6 h vs 25.1 h.
- Small (SM185 recipe): one pass 5.3 h vs 5.7 h; 10 epochs 52.6 h vs 57.4 h.

Raw numbers: `speed0094-result.json`, `speed0094-result.md`; log `gpu/launch-speed0094-gpu.log`.

# Full Tiny update timing (SM228)

**Investigate backpropagation first.** It occupied the largest interval on all 23 measured updates after two warm-ups. The [registered diagnostic](design.md) passed. This result identifies where to look for training costs. It measures no speed gain.

| Group | Updates | Backward and joins | Carry, forward and loss | Optimizer |
|---|---:|---:|---:|---:|
| Fresh full | 4 | 68.21% · 300.45 ms | 29.33% · 127.54 ms | 2.41% · 11.19 ms |
| Carried full | 14 | 68.03% · 308.88 ms | 29.50% · 132.95 ms | 2.41% · 10.98 ms |
| Partial | 5 | 64.04% · 129.59 ms | 30.93% · 60.12 ms | 4.94% · 10.95 ms |

Each entry gives share of total step time in that group and median duration. [Aggregate data](gpu/summary.json) include all seven intervals, warm-ups and source hashes. CUDA event intervals can include host submission stalls. These boundaries cannot identify individual kernels.

The timing run (002657-sm228) took 24.7 seconds in the queue, well within its five-minute limit. Training took 11.9122 seconds at 57,934 reviews/s including warm-ups. The mixed first-pass prefix comprised seven histories, 690,115 presentations and 642,510 labels per head. The Curve weight was zero. No evaluation. The isolated trainer (bf5c05cd) used seed 2026, BF16 with FP32 masters and the original session inputs on both revised exports. Hardware was a GeForce RTX 5080 with PyTorch 2.9.1 and CUDA 12.8.

All 25 updates matched the [filtered Tiny reference (SM226)](https://github.com/JSchoreels/anki-rwkv/blob/164ceed28849de5b962b81250e2d2fec668c91c0/artifacts/small-model/sm226/sm226-result.md) on step, user, offset, length, seed, learning rate, loss, gradient norm and both label counts. The largest absolute difference between summed intervals and the corresponding step was below 0.000026 ms. Total instrumented step time was 10.1866 seconds versus 10.3006 seconds in the historical prefix. That accuracy run lacks comparable prefix wall time and was outside the timing protocol. This is context only. No paired speed estimate, whole-pass projection or quality conclusion.

Fresh CPU comparison established identical prepared tensors and ordered masks across the two source trees. The historical prefix had no saved row-level mask hashes or final checkpoint for direct bitwise comparison. No weights from the timing run will be used.

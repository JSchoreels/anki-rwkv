# Tiny selector device comparison (W01-DEVICE)

## Result on December 19

**Keep the control.** The Tiny selector preserved the training results but did not demonstrate a speed gain. Ticket 002747-w01device ran from 19:39:43 to 19:51:04 Brussels time, using 681.8 seconds of the 720-second reservation including load checks. The queue released all three claims after exit 0.

| Metric | Control | Selector |
| --- | ---: | ---: |
| Training reviews per second, geometric mean | 58,110.84 | 58,437.43 |
| Whole process seconds, geometric mean | 21.472 | 20.956 |
| Peak allocated MiB | 3,434.618 | 3,434.429 |
| Peak reserved MiB | 5,226 | 5,218 |

The selector won four of six training pairs. The estimated gain of 0.56% fell below the 1.10% control variation. The paired 95% interval ranged from −1.53% to +2.70%. Whole-process throughput improved by 2.46% (95% interval +0.003% to +4.98%), including work outside the training interval. The registered decision uses training throughput.

Both memory pairs and all six clean pairs showed the same 193 KiB reduction in peak allocation. Every process matched all 25 archived updates, label counts, loss values, gradient norms and final parameter digest. No allocator retry or out-of-memory event occurred. The prefix provides no full-run or validation result. Keep the current implementation and close this comparison without a repeat.

## Registered plan

Jonathan authorized this speed comparison on December 19 under D-1219-01. The operator runs the local w01device.py launcher once through the timed GPU queue. The ticket ID goes in the operator's w01-device/queue.log. The same directory holds the protocol, pinned admission hashes, per-process loads, memory and timing receipts, status and passed.json or STOP. Detailed inputs, model files and outputs stay local.

The [Tiny timing reference](https://github.com/JSchoreels/anki-rwkv/tree/44ada2189ae8c67d015ccc373839ec2df885d2ec) supports the actual carried state path. The ordinary Expertium runner lacks it. Use the original trainer function from 5bacb654 without phase probes on both arms. The selector and control are the exact sources from reviewed coverage (W01-SEMANTIC, 002699). That check showed identical gradients, mask and carry state, 22 compact calls and three fallbacks. It supplies no speed data.

Use the same filtered Tiny mixed pass-one prefix from seven public training histories. Each fresh process must reproduce the archived initialization, all 25 updates, 690,115 presentations, 642,510 labels, per-step losses and gradient norms and the final parameter digest. No scoring, validation or model reuse. Stop on mismatch, allocation retry, out-of-memory error, nonfinite loss or budget exhaustion. Reserve 12 minutes under the 30-minute cap. Require the timing lane, exclusive GPU and heavy CPU, quiet windows and at most 10% CPU and GPU load at each process start.

Measure memory first in two pairs with opposite orders, synchronizing and resetting peaks at each step. Stop if both selector runs increase maximum allocated memory. Then run six clean pairs with control first in blocks 1, 4 and 5. Compare complete synchronized training rates with a paired log-ratio interval at 95% using five degrees of freedom. Report process wall time separately. Require a positive lower bound, a gain larger than the measured control noise and no repeatable increase in allocated memory. No interim speed decisions. This prefix alone cannot establish full-run speed or justify promotion.

# Long Tiny recurrence fixtures (W03-PARITY)

Completed on December 19 under 002752-w03fixture. All 30 lengths from 745 to 65,516 passed in 120 seconds. Full and resumed CPU runs matched on BF16 outputs and final FP32 state. The explicit skip check covered six gradients in the final window only. The aggregate SHA256 was `7a9d564b939aadf09d984e97870897b750c3fed308fbe97c05b2254e8886223a`. No rerun.

The [speed review](../decisions/DECISIONS-full.md#d-1219-03---keep-the-tiny-training-control-agent) selected CPU preparation for long sequences. Factory Log owns the one detached CPU-heavy ticket. The private w03-parity folder contains protocol.md, fixtures.py, queue.log with the full ticket ID, the individual length receipts and either passed.json or STOP. Check the queue history and actual release. No automatic retry.

Use the [Tiny reference](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/wkv_state.py) and synthetic inputs. Exercise the longest saved length for each of 30 tile remainders with one 16-channel head. The final window includes the last full tile before the tail, leaving an active position even if the last tile contains only one row. Check mixed-precision input digests, skipped updates, retained output, restored FP32 state, cold reset, and all six input gradients in that final window. Compare against an explicit skip branch.

One CPU thread, no GPU use, no model files, a ten-minute reservation and a 575-second child limit. Stop on pause, unexpected code, mismatched state or gradients, nonfinite values or a timeout. These checks cannot establish CUDA equivalence, speed or suitability for promotion.

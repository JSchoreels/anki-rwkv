# Long Tiny recurrence fixtures (W03-PARITY)

The [speed review](../decisions/DECISIONS-full.md#d-1219-03---keep-the-tiny-training-control-agent) selected CPU preparation for long sequences. Factory Log owns the one detached CPU-heavy ticket. The private w03-parity folder contains protocol.md, fixtures.py, queue.log with the full ticket ID, the individual length receipts and either passed.json or STOP. Check the queue history and actual release. No automatic retry.

Use the [Tiny reference](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/wkv_state.py) and synthetic inputs. Exercise the longest saved length for each of 30 tile remainders with one 16-channel head. The final window includes the last full tile before the tail, leaving an active position even if the last tile contains only one row. Check mixed-precision input digests, skipped updates, retained output, restored FP32 state, cold reset, and all six input gradients in that final window. Compare against an explicit skip branch.

One CPU thread, no GPU use, no model files, a ten-minute reservation and a 575-second child limit. Stop on pause, unexpected code, mismatched state or gradients, nonfinite values or a timeout. These checks cannot establish CUDA equivalence, speed or suitability for promotion.

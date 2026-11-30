# Session inputs in the fork's Rust feature builder (SM179): result

Written Mon 11-30, 22:30. Fork commits **e824ebf67** (implementation and tests) and **5ea1e2612** (report numbers) on branch `rwkv-session-inputs`, **merged into fork main** (fast-forward 3083f288f..5ea1e2612, pushed). No release build, tag, Hugging Face upload or release asset change. CPU only; synthetic data only. Fork report: `docs/rwkv-session-inputs-2026-11-30.MD`.

## The six inputs (exact definitions, from `rwkv/extra_inputs.py` at training tree commit cd220759)

Show time = revlog id minus revlog `time` (ms); answer time = show time plus duration. For review `k` in answer order, only reviews `j < k`:

| Index | Column | Raw value | Mean, std |
|---:|---|---|---|
| 24 | `sm179_gap` | `ln(1 + max(0, show(k) - answer(k-1)) / 1000)`; 0 on the first review | 0.5174, 1.6065 |
| 25 | `sm179_n10` | `ln(1 + #{j < k : max(answer(0..=j)) >= show(k) - 600000})` | 3.3827, 1.2234 |
| 26 | `sm179_n60` | the same with 3,600,000 ms | 4.1561, 1.3916 |
| 27 | `sm179_sess_min` | `ln(1 + max(0, show(k) - show(session start)) / 60000)` | 2.9301, 1.3054 |
| 28 | `sm179_sess_pos` | `ln(1 + k - session start)` | 4.2047, 1.5089 |
| 29 | `sm179_sess_again` | Again share of the last min(position, 10) reviews of the session; 0 at position 0 | 0.1575, 0.2165 |

A session starts at the first review and when the gap is at least 1,800,000 ms. Each value is `(raw - mean) / std` in f64, then f32. No clipping. Query and update rows of a review carry the same values. The columns are inserted at 24..29; codes and calendar move to 30..97 (98 inputs).

## How the fork decides

The input width of `features2card.0.weight` (92 or 98; anything else is refused), cross-checked against the model key (`ModelKind::session_inputs()`, false for all 19 released keys; an exhaustive match forces a decision for new keys). The runtime refuses a mismatch. A session model's `architecture.json` says `card_features` 98 and `extra_inputs` "session" (integration manual 6.9); a test checks every bundled package says 92 without `extra_inputs` and has 92-wide weights. A session model's runtime cache uses the magic `ARWKVPROCSTATE5`; models without session inputs write the same `ARWKVPROCSTATE4` bytes as before.

## Prediction-time mismatches (details in the fork report)

- Deleted cards' reviews are in the training data but not in the fork's replay (it joins the cards table): counts and session position can be lower, as for the existing review counters.
- Training estimates the show time as answer minus the capped duration; Anki asks at the true moment. Answers longer than the cap make training's show time later than the truth.
- Queue scoring, the Session Preview and stats score many cards at one moment; only the next card gets exactly its training inputs, the others are refreshed after each answer.
- Workload simulations have no clock times: neutral (zero) session inputs.
- Only a show more than 3 hours before an earlier answer (a clock jump) can make the 60-minute count inexact (the state keeps four hours of answers).
- **Not wired yet:** the Python scheduler does not send show times (`show_millis` is `None` from Python), so a session model would get neutral session inputs until the Python inputs, the packed formats (`ARWKVWU2`, `ARWKVPR2`) and `rsbridge` carry them; the Python tests run on the Mac.

## Parity

`make_session_vectors.py` builds 7 synthetic histories (4,620 reviews: first review; gaps of 29 min, 30 min - 1 ms, 30 min, 30 min + 1 ms, 31 min; 10- and 60-minute window edges to the millisecond; Again streaks across a session start; gaps of days to a year; shows before the previous answer; zero durations; 40 and 400 cards interleaved) and computes the inputs with the training code itself. Fork tests: counts and positions exact, raw values within 1e-9, inputs within **2.4e-7** (limit 1e-6), on query and update rows, through undone what-if answers and cache round trips; every other input equals the builder without session inputs bit for bit. A session-width copy of the release model with zero session weights predicted all 1,540 checked values **bit for bit** on both engines.

## Tests

`cargo test -p anki --lib` (Windows, Rust 1.99, 8 test threads): before (fork main 3083f288f) 1,743 passed, after 1,750 passed (the same 1,743 plus 7 new), default features and `--no-default-features` alike, 0 failed. Clippy (1.97.1) clean apart from the existing unknown-lint note; `cargo +nightly fmt --check` clean. `cargo check` of `rsbridge`, examples and binaries clean.

## Speed (`timing.sh`, `timing.log`)

Release test binaries, synthetic collection of 1,000,000 reviews over 20,000 cards, one thread, three alternating rounds of five samples, medians of the round medians. Not a quiet machine (GPU training beside it, CPU load 44% to 60%).

| Per review | Before | After, no session inputs | After, session inputs |
|---|---:|---:|---:|
| Feature builder (query + update + store), wall | 800 ns | 794 ns | 891 ns |
| Feature builder, CPU | 797 ns | 797 ns | 891 ns |
| Replay of the primary engine's model, 20,000 reviews, wall | 89.7 µs | 90.3 µs | 90.2 µs |

Session inputs cost about 90 ns of CPU per review (+11% of the builder, about 0.1% of a review's replay). Models without them are unchanged within noise. "Before" is fork main plus only the bench file (`baseline_bench.rs`, made by `make_baseline_bench.py`).

# Putting the new Small and Tiny Instant models in the Anki fork (SM245)

Written 2026-12-25 after Jonathan asked to push them to fork main (D-1225-03).

- **sm242io** replaces sm113 for Small, beside sm118. **sm243io** replaces sm130io for Tiny, beside sm130th, blended at 0.74 (0.69 today).
  Both are the first seeds, converted to 92 inputs by removing the masked session columns (all zero).
- **Answer-time heads:** the SM117/SM200 recipe on the frozen new models. Per model about 60 GPU minutes, cap 100: train, bitwise grade check
  on 5 users, scoring on the 723-user set.
- **Needed before a push:** export parity within 1e-5, unchanged grades bit for bit, head gate of sm117_head.py `decide`, answer-time LogLoss no
  worse than the head it replaces (sm113, sm130io) by more than 0.1%, Rust tests in both feature sets, and for Tiny also the two checks of
  sm243/design-gaps.md.
- Small can be pushed first. No release, tag or Hugging Face upload.

**2026-12-25, 20:15:** Tiny's head is +0.108% [-0.031, +0.214] against the head it replaces, so it misses the 0.1% limit above. Its own gate passes.
`sm243io` is therefore bundled as loadable by key, not as a default, until Jonathan decides. Fork main also gained a due-count stability check
(docs/rwkv-due-stability.MD) for candidate models: both must pass it before becoming a default.

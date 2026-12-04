# Contributing

Issues and pull requests are welcome. An hourly check lists every open issue and pull request that is waiting for a
reply from the maintainer, so you should get an answer within a day.

## Where the canonical code lives

- **Release packages.** The hand-written files of the published model packages live in
  [`release/package/`](release/package/): the NumPy reference (`reference/`), the test-vector checkers
  (`testvectors/check_testvectors.py`, `testvectors/check_time_vectors.py`), the provenance script
  `make_testvectors.py` and `WEIGHTS-NOTICE.md`. [`release/package/sources.py`](release/package/sources.py) says which
  files go into which package. Change these files here, not in an extracted package. The build scripts (for example
  `artifacts/small-model/sm166/build_release.py`) copy them into every package. Weights, `.npz` test vectors and
  `SHA256SUMS` are generated and are never committed.
- **Training and scoring code.** Each experiment runs from its own run tree, the `smNNN-run` branch (for example
  `sm199-run`). Base a pull request on the newest `smNNN-run` branch, or on `main` for scripts and docs.
- **The Anki app side** lives in the fork, JSchoreels/anki (Rust runtime under `rslib/src/rwkv/`).

## What must stay bit-identical, and how to show it

- **Model outputs.** A change to the reference scripts or to the inference path must not change any output. Show
  it with the package test vectors: run `python testvectors/check_testvectors.py` and
  `python testvectors/check_time_vectors.py` inside a package; both must print `RESULT: PASS`. Better still, show
  that the output arrays are equal (`np.array_equal`), as PR #1 did.
- **Package files.** `python release/package/sources.py check --profile <profile> <package dir>` compares a package
  with the canonical files and prints every file that differs.
- **Training and scoring.** New features must be opt-in (a flag or an environment variable). The default path must
  stay bit-identical to the stock code; add the test that proves it. Many scripts have a `--check` mode for this.
- **CI.** The workflow [`.github/workflows/package-check.yml`](.github/workflows/package-check.yml) runs on every pull
  request and on every push to `main`. It downloads the published packages of the latest family release, checks
  their SHA-256 sums, puts the in-repo package files in place and runs both checkers on CPU.

Never commit dataset rows, real user data, checkpoints (`.pth`), `.npz` files, `work/` or `data/`.

## AI agents

Point your agent at the skill
[`docs/skills/anki-rwkv-compatible-experiments/SKILL.md`](docs/skills/anki-rwkv-compatible-experiments/SKILL.md). It
explains where each source of truth lives, how to get a result the factory can compare, and how to propose it.

## A good example

[PR #1](https://github.com/JSchoreels/anki-rwkv/pull/1) is a good change PR. It fixes one clear problem (the
reference script decompressed its test vectors on every row), measures the effect (4.2 times faster), shows the
outputs are bit-identical, gives the commands to reproduce, and keeps the change small.

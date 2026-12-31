# Hugging Face datasets

Two datasets in the `open-spaced-repetition` organization (D-1230-04), filled by `scripts/push_datasets.py`:

| Dataset | Content | Who can read it | Updated |
|---|---|---|---|
| `anki-revlogs-private` | Every campaign donor, for training | Members of the organization | Every day |
| `anki-revlogs-public` | Uploads whose donors consented to publication | Everyone, MIT License | Sundays, if at least 50 more files have consent |

Donations from outside the campaign (research shares, Fushi) are in neither.

## Private: only what changed

- A donor keeps the same number for good. New donors get the next one.
- Only donors with new files are rebuilt, with the rules of the frozen December 26 set (tag `2026-12-26`). On December 30, 40 of 40 rebuilt donors were identical to it.
- Files are one donor when they carry the same donor ID or share at least 95% of their reviews (D-1231-01). A new donor who shares 10% or more with a held-out donor is `left_out`.
- `scripts/check_donor_counts.py` compares the donor counts of the campaign page, the upload names and both datasets. `donations_health.py` runs it every 10 minutes and reports a mismatch; no agent is needed.
- A donor whose files are withdrawn is removed. If two donors turn out to be one person, the number with the most files stays.
- `splits.json` holds the roles. The 1,000 held-out donors stay held out, also when they upload again. Donors who arrived after December 26 are `new`.
- The run stops without pushing if the dataset is not private, if over 2% of donors would disappear, or if over 30% changed.

## Public: a complete version each time

1. Copy only the files with public consent (`dx_export.py --stage-to`). The consent list must be less than 26 hours old, and is checked again right before the upload.
2. Leave out reviews that also stand, as an unbroken run of 20 or more, in the history of someone without public consent. The same reviews in two people's histories point to a deck exported with its reviews; the data does not always show whose they were, so they stay out. Times stored in whole seconds match other histories by accident, so there the card must be the same too. In `dx-a-20261231`, 69,559 reviews were left out: about 45,300 real copies (29 collections, 0.03%) and about 24,300 accidental matches, before the card rule existed.
3. Build, give every ID a new random value, remove all dates, and leave out histories that fewer than 5 donors share in size and length.
4. Scan with `dx_scan.py --for-publication`. Any violation stops the push.
5. Upload, compare the remote files with the manifest, then tag the version (`dx-a-YYYYMMDD`).

Published versions are permanent. A withdrawal takes effect in the next one.

## Running it

A Windows scheduled task, `anki-rwkv push datasets`, runs `push_datasets.py hourly` every hour at half past (every hour since December 31, to stay level with the campaign page). A run with nothing new uploads nothing. On Sundays, the first run from 04:00 also builds the public version. It needs the PC on and Jonathan's Windows session open.

- Log, totals only: `%LOCALAPPDATA%/anki-rwkv-donations/hf/push.log`. Look for `PRIVATE DONE`, `PUBLIC DONE` or `STOP`.
- Pause: create the file `STOP` next to the log.
- By hand: `push_datasets.py private` or `push_datasets.py public`, with `--dry-run` to push nothing.
- Checks: `scripts/check_push_datasets.py`, `scripts/check_dx_export.py`.
- The `hf` login belongs to Jonathan's account. If it expires, run `hf auth login`.

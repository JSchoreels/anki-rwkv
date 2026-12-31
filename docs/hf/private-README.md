---
license: other
license_name: osr-internal-training-only
license_link: LICENSE
pretty_name: Anki Revlogs (private, training only)
configs:
- config_name: revlogs
  data_files:
  - split: all
    path: revlogs/user_id=*/data.parquet
- config_name: cards
  data_files:
  - split: all
    path: cards/user_id=*/data.parquet
- config_name: decks
  data_files:
  - split: all
    path: decks/user_id=*/data.parquet
tags:
- spaced repetition
---

# Anki Revlogs, private training set

Review histories donated through the Anki data campaign. **Private to this organization: for training and evaluating models only.** Do not copy, share or publish them outside it (see `LICENSE`). Histories whose donors agreed to publication are in [anki-revlogs-public](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-public).

Updated {DATE}: {DONORS} donors, {REVIEWS} million reviews. New donations are added every hour, and donors keep their number.

The tag `2026-12-26` is the frozen copy that the first MIT family of RWKV models is trained on (10,281 donors, 9,526 of them used, with 819.6 million reviews). Load that tag to reproduce those models.

## Tables

The layout follows `anki-revlogs-10k`, one folder per donor. There are no names, card text, tags or deck names.

| Table | Columns |
|---|---|
| `revlogs` | `card_id`, `day_offset`, `rating`, `state`, `duration`, `elapsed_days`, `elapsed_seconds`, `review_time` |
| `cards` | `card_id`, `note_id`, `deck_id` |
| `decks` | `deck_id`, `parent_id`, `preset_id` |

- `review_time` is when the card was shown, in milliseconds. Days and intervals are counted from it. Add `duration` to get the answer time.
- Card, note, deck and preset IDs are small numbers in creation order, renumbered per donor. The public set has shuffled IDs and no dates.

## Splits

`splits.json` lists the donors by role:

| Role | Donors | Use |
|---|---|---|
| `train` | {TRAIN} | Training |
| `stopping` | {STOPPING} | Choosing when to stop |
| `test` | {TEST} | Final scores |
| `left_out` | {LEFT_OUT} | Not used: failed the quality checks, or overlap with evaluation users |
| `new` | {NEW} | Arrived after December 26, no role yet. A second test group will be drawn from these before anyone trains on them |

**Never train on `stopping` or `test` donors**, including their later uploads. Every MIT family score depends on it.

---
license: mit
pretty_name: Anki Revlogs (public)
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
- memory
- spaced repetition
- knowledge tracing
---

# Anki Revlogs, public set

Anki review histories from donors who agreed to publish them under the MIT License, through the [Anki data campaign](https://jschoreels.github.io/anki-rwkv/donations.html).

**Version `{TAG}` ({DATE}): {DONORS} donors, {REVIEWS} million reviews, {CARDS} million cards.**

A new version comes out about once a week when enough new donations have arrived. For work that others should reproduce, load a tag: the main branch changes with every version.

## Tables

The layout follows `anki-revlogs-10k`, one folder per donor.

| Table | Columns |
|---|---|
| `revlogs` | `card_id`, `day_offset`, `rating`, `state`, `duration`, `elapsed_days`, `elapsed_seconds` |
| `cards` | `card_id`, `note_id`, `deck_id` |
| `decks` | `deck_id`, `parent_id`, `preset_id` |

- `rating`: 1 Again, 2 Hard, 3 Good, 4 Easy. `duration` is the answer time in milliseconds.
- `day_offset` counts days from the donor's first day. `elapsed_days` and `elapsed_seconds` count from the card's previous review, -1 on its first.
- A card that was deleted before the donation has reviews but no row in `cards`.

## Privacy

- There are no names, card text, tags, deck names or media.
- There are no dates. Donor, card, note, deck and preset IDs are redrawn at random for every version, so they cannot be matched between versions.
- Histories of an unusual size or length are left out when fewer than 5 donors have a similar one ({RARE} in this version).
- Please do not try to identify donors.

Donors can withdraw. Their data is then left out of the next version; versions already published stay available.

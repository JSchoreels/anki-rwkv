# Revlog-only donation rules (`revlog-only-v1`)

This file is the single rule set for donated Anki collections. Three implementations must produce the same content:

1. the FSRS Helper add-on campaign export (`campaign/export.py` of open-spaced-repetition/fsrs4anki-helper);
2. the Anki-RWKV fork export (`rslib/src/import_export/campaign.rs`, `qt/aqt/donation_*.py`);
3. our conformer for files that arrive through other channels or were received before the rules existed (`scripts/conform_revlog_only.py`), checked by `scripts/check_revlog_only.py`.

**Why:** issue fsrs4anki-helper#667 points out that donors usually do not own the copyright of their card text (commercial decks such as AnKing, textbook and question-bank excerpts, shared decks under licences that forbid redistribution), so a donor cannot license it to the campaign. Review history is a record of behaviour, not authored text. The campaign therefore keeps only the review history and the structure that scheduling research needs, and removes every piece of user-written or third-party text.

**Version:** `revlog-only-v1` (2026-12-02). An export following these rules writes the config key `donationCampaignRules` = `"revlog-only-v1"`. Any change to a rule below gets a new version string, and the checker accepts only versions it knows.

## Principles

- **Keep:** every review row, every card's scheduling state, ids that give the structure (note grouping and siblings via note ids, note types via notetype ids, deck tree, preset assignment), preset scheduling options, and the collection settings needed to rebuild day boundaries.
- **Remove:** every string a user, a deck author or an add-on can write: note fields, sort field and checksum caches, tags, GUIDs, template text, CSS, LaTeX headers, field descriptions, deck descriptions, filtered-deck searches, optimizer searches, names of decks, presets, note types, fields and templates, add-on data (`other` blobs, unknown JSON keys, unknown protobuf fields, unknown tables), card custom data, media and the media map.
- **Whitelist, not blacklist:** a value survives only if it is listed below. A column, protobuf field, JSON key or table that is not listed is dropped. Numbers and booleans in listed places are kept as stored; strings survive only where this file says so, with the exact allowed form.
- **Fresh database:** exports are built into a new SQLite file (never a copy of the donor file), so deleted text cannot survive in free pages, indexes, `sqlite_stat*` samples or the WAL.

## Which rows are exported

The donor chooses decks (home deck = `odid` if non-zero, else `did`). There is no note-type, field or template choice any more: note types are exported as structure only.

| Table | Rows |
|---|---|
| `cards` | every card whose home deck is selected |
| `notes` | every note that has at least one exported card (notes without cards are dropped) |
| `revlog` | every row whose `cid` is an exported card; **plus**, when the donor shares all decks (whole collection), every row whose `cid` has no card any more ("deleted-card rows") |
| `decks` | the home decks and current decks (`did`, `odid`) of exported cards, all their ancestors, and deck id 1 |
| `deck_config` | the presets of exported normal decks, and preset id 1 |
| `notetypes`, `fields`, `templates` | the note types of exported notes, with all their fields and templates |
| `config` | only the keys listed under [Collection settings](#collection-settings) |
| `col` | one row |
| `tags`, `graves` | empty |
| media | none: the package's media map is empty and holds no files |
| any other table | dropped (except the partner tables listed at the end) |

Deleted-card rows are about a fifth of all reviews in the donations received so far and are needed for workload and history research. With a partial deck selection they are dropped, because a row without a card cannot be attributed to a deck the donor chose.

## Column by column

### `col`

| Column | Rule |
|---|---|
| `id`, `crt`, `mod`, `scm`, `ver`, `dty`, `usn`, `ls` | kept (`crt` = collection creation day, needed for day numbers) |
| `conf` | schema 11: JSON object holding only the [collection settings](#collection-settings); schema 18: empty string |
| `models`, `decks`, `dconf` | schema 11: JSON objects rewritten by the note type, deck and preset rules below; schema 18: empty string |
| `tags` | schema 11: `{}`; schema 18: empty string |

### `notes`

| Column | Rule |
|---|---|
| `id`, `mid`, `mod`, `usn` | kept |
| `guid` | replaced by the decimal note id (a CSV import can put any text in a GUID) |
| `flds` | every field blanked; the number of fields is kept, so `flds` is `n - 1` unit separators (`\x1f`) |
| `sfld` | empty string |
| `csum` | `3661210606` (Anki's checksum of an empty first field: first 4 bytes of `sha1("")`) |
| `tags` | empty string |
| `flags` | `0` |
| `data` | empty string |

### `cards`

| Column | Rule |
|---|---|
| `id`, `nid`, `did`, `ord`, `mod`, `usn`, `type`, `queue`, `due`, `ivl`, `factor`, `reps`, `lapses`, `left`, `odue`, `odid`, `flags` | kept as stored |
| `data` | JSON object with only these keys, each kept only when its value is a JSON number (integer where marked): `pos` (integer), `lrt` (integer), `s`, `d`, `dr`, `decay`, `s_int`, `s_fast`, `review_step_secs` (integer), `rwkv_reset_after` (integer). Everything else is dropped, in particular `cd` (custom scheduling data, user code can write any text). Invalid or non-object data becomes `{}`. Values are kept as stored (no re-rounding). |

### `revlog`

All columns kept as stored: `id`, `cid`, `usn`, `ease`, `ivl`, `lastIvl`, `factor`, `time`, `type`.

### `decks` (schema 18) and `col.decks` (schema 11)

| Item | Rule |
|---|---|
| `id`, `mtime_secs`/`mod`, `usn` | kept |
| `name` | every level becomes `Deck <id>` of the deck at that level; a level whose deck does not exist becomes `Deck <m>-<level>` (0-based level), where `m` is the smallest id of the exported decks below that level, so all decks under the same missing level share the same prefix and each deck's parent is still its name minus the last level. Levels are joined with `\x1f` (schema 18) or `::` (schema 11). Deck 1 becomes `Deck 1` even when Anki's fresh collection named it `Default`. |
| common (proto `Deck.Common`; schema 11 keys) | kept: `study_collapsed`/`collapsed`, `browser_collapsed`/`browserCollapsed`, `last_day_studied`, `new_studied`, `review_studied`, `learning_studied`, `milliseconds_studied` (schema 11: `newToday`, `revToday`, `lrnToday`, `timeToday`), `dyn`. `other` (255) keeps only `{"jschoreels.rwkv.respect_subdeck_minimums": true}` when that flag is true; anything else in `other` (schema 11: any unknown key) is dropped. |
| normal deck (proto `Deck.Normal`) | kept: `config_id`/`conf`, `extend_new`, `extend_review`, `markdown_description`/`md`, `review_limit`, `new_limit`, `review_limit_today`, `new_limit_today`, `desired_retention`. `description`/`desc` is emptied. |
| filtered deck (proto `Deck.Filtered`) | kept: `reschedule`/`resched`, each search term's `limit` and `order` (term count kept), `delays`, `preview_delay`, `preview_again_secs`, `preview_hard_secs`, `preview_good_secs` (schema 11 also `separate`). Every term's `search` is emptied. |

### `deck_config` (schema 18) and `col.dconf` (schema 11)

| Item | Rule |
|---|---|
| `id`, `mtime_secs`/`mod`, `usn` | kept |
| `name` | `Preset <id>` (preset 1 too) |
| config (proto `DeckConfig.Config`) | every field known to Anki and the fork's `deck_config.proto` is kept, except: `param_search` (45) emptied, `new_card_gather_field` (89, a field name) emptied, `ignore_revlogs_before_date` (46) kept only if it is a `YYYY-MM-DD` date, else emptied. Field 39 (`weight_search` in Anki 23.12 to 24.06) and any other unknown field number are dropped. |
| `other` (255) / schema 11 unknown keys | only these keys survive: `fsrs7IncludeSameDayOptimize`, `fsrs7IncludeSameDayEvaluate`, `fsrs7EnableSchedulingPenalties` (booleans) and `jschoreels.deckoptions` reduced to `intraday_learning_mix`, `intraday_learning_before_reviews` (number or boolean). |
| schema 11 keys | strings under kept keys become `""` (Anki's JSON reader needs the key's type), strings inside lists are dropped; kept only if Anki or the fork knows them (`RESERVED_DECKCONF_KEYS` and the `new`, `rev`, `lapse` sub-keys of `rslib/src/deckconfig/schema11.rs`); `weightSearch`, `paramSearch`, `rwkvReviewJapaneseKanjiField`, `rwkvReviewJapaneseReadingField` are emptied; `ignoreRevlogsBeforeDate` as above. |

### `notetypes`, `fields`, `templates` (schema 18) and `col.models` (schema 11)

Names are renamed, not kept. They are short, but they are user or deck-author text: commercial decks name their note types and fields after the third-party resources they copy (for example a field per question bank or review book), some decks put content in field names, and note type names identify the paid product. Scheduling research needs only the structure, which survives: note type id, cloze or normal kind, number and order of fields and templates, sort field index, card requirements, stock kind and original id.

| Item | Rule |
|---|---|
| note type `id`, `mtime_secs`/`mod`, `usn` | kept |
| note type `name` | `Notetype <id>` |
| note type config (proto `Notetype.Config`) | kept: `kind`/`type`, `sort_field_idx`/`sortf`, `target_deck_id_unused`/`did`, `latex_svg`/`latexsvg`, `reqs`/`req`, `original_stock_kind`/`originalStockKind`, `original_id`/`originalId`. Emptied: `css`, `latex_pre`/`latexPre`, `latex_post`/`latexPost`. Dropped: `other` (255) and any unknown key (schema 11: `tags`, `vers`, add-on keys). Schema 11 `req` keeps only `[card ord, "any"\|"all"\|"none", [field ords]]` entries. |
| field `ntid`, `ord` | kept |
| field `name` | `Field <ord + 1>` |
| field config (proto `Notetype.Field.Config`) | kept: `sticky`, `rtl`, `font_name`/`font`, `font_size`/`size`, `plain_text`/`plainText`, `collapsed`, `exclude_from_search`/`excludeFromSearch`, `id`, `tag`, `prevent_deletion`/`preventDeletion`. Emptied: `description`. Dropped: `other` and unknown keys (schema 11: `media`). |
| template `ntid`, `ord`, `mtime_secs`, `usn` | kept |
| template `name` | `Card <ord + 1>` |
| template config (proto `Notetype.Template.Config`) | replaced by an empty config (schema 18: zero-length blob; schema 11: `qfmt`, `afmt`, `bqfmt`, `bafmt` and `bfont` empty, `did` null, `bsize` 0, no `id`). |

### Collection settings

`config` (schema 18) or `col.conf` (schema 11) holds only these keys, copied from the donor's collection when present, each kept only with the listed JSON type:

| Key | Type | Why |
|---|---|---|
| `creationOffset`, `localOffset` | integer or null | time zone of the day boundaries (minutes west of UTC) |
| `rollover` | integer | hour at which the next day starts |
| `schedVer` | integer | v1 / v2 scheduler |
| `sched2021` | boolean | v3 scheduler |
| `collapseTime` | number | learn-ahead limit |
| `newSpread` | integer | new/review mix |
| `dayLearnFirst` | boolean | interday learning order |
| `lastUnburied` | integer | last day buried cards were restored |
| `applyAllParentLimits`, `newCardsIgnoreReviewLimit` | boolean | daily limits that shaped which cards were shown |
| `fsrs`, `fsrsShortTermWithStepsEnabled`, `fsrsLearningQueuesDisabled`, `fsrsLegacyEvaluate`, `loadBalancerEnabled` | boolean | which scheduler and options produced the intervals |
| `donationCampaignCollectionId` | string, a lowercase UUID4 | random donor collection id (lets repeated donations be merged) |
| `donationCampaignRules` | string, `revlog-only-v1` | this rule set |

Everything else is removed, including the defaults Anki writes into a fresh collection (`sortType`, `activeDecks`, `curModel`, ...) and keys that hold user text (`cardStateCustomizer` is user JavaScript, `defaultSearchText`, `_deck_<id>_customStudyIncludeTags`, `_nt_<id>_lastDeck`, ...). A missing `rollover` means Anki's default (4); exporters must copy the donor's value, because the fresh snapshot otherwise reports 4 for everyone.

### Partner extension tables

Kept only in files that arrive with them (the Fushi app exports), because they describe review provenance, not content:

| Table | Rule |
|---|---|
| `fushi_revlog_origin (id, origin)` | rows whose `id` is an exported revlog id; `origin` must be `anki` or `fushi` |
| `fushi_donation_meta (key, value)` | only the keys `format`, `version`, `donor_id` (anonymous hex id), `exported_at`, `app_version`, `scheduler`, `utc_offset_min`, `rollover_hour` |

## Package

- **Schema 18 collections:** a `.colpkg` as Anki writes it with `legacy=False`: `meta` = `PackageMetadata{version: 3}` (bytes `08 03`), `collection.anki21b` = zstd-compressed SQLite, `media` = zstd-compressed empty `MediaEntries`, no numbered media files. Anki's own stub `collection.anki2` (one note with Anki's "please update" message) may be present; it holds no donor data.
- **Schema 11 collections (conformer only):** a legacy package: `collection.anki21` (deflated SQLite, schema 11) and `media` = `{}`. Anki upgrades it to schema 18 when it opens it, with the same content.
- **Conformer file names:** the conformed copy keeps the input's file name and its creation and modification times (`x.apkg` stays `x.apkg` with a collection package inside; a bare `.anki2` / `.anki21` SQLite file stays a bare SQLite file; a `.zip` of packages stays a `.zip` of conformed packages; a `.revlog` research export is copied unchanged, it holds only ids and numbers). The inventory dates uploads by file creation time and identifies Fushi donors by file stem, so this keeps every downstream rule unchanged.
- The export never contains media files, a non-empty media map, or any other zip member.

## Where the three exporters stand (2026-12-02, afternoon)

The Mac-side PRs landed while this rule set was written: fork origin/main `7843521f7` ("Never include card text in campaign uploads") and add-on main `854cd4aeaf` (#665, "Upload review history only"). They took two different routes:

| | Add-on (#665) | Fork (`7843521f7`) | Conformer (`revlog-only-v1`) |
|---|---|---|---|
| File | Anki's research dataset (`anki.stats_pb2.Dataset`, a `.revlog` file), filtered to the selected cards | `.colpkg` collection | collection package, same schema as the input |
| Note fields, sort field, checksum, tags, GUID | not in the format | blanked / empty checksum / cleared / note id | same as fork |
| Templates, CSS, LaTeX | not in the format | cleared | cleared |
| Note type, field, template names | not in the format | **kept** | renamed (`Notetype <id>`, `Field <n>`, `Card <n>`) |
| Deck and preset names | not in the format | `Deck <id>` / `Preset <id>`; missing levels named after the deck itself | same, missing levels shared (see below) |
| Card scheduling state (type, queue, due, ivl, factor, reps, lapses, left, odue, FSRS memory state) | **not in the format** | kept | kept |
| Preset options | **not in the format** (preset id only) | kept, `other` whitelist | kept, same whitelist, plus `new_card_gather_field` emptied |
| Filtered decks | not in the format (home deck only) | kept, searches emptied | same |
| Note type structure | note type id and template number only from Anki 26.11 | kept | kept |
| Day boundaries | `next_day_at` only | `crt` + `creationOffset` (no `rollover`) | `crt` + whitelisted scheduling config incl. `rollover` |
| Deleted-card revlog rows | dropped | dropped | kept when the whole collection is shared |
| Rules marker | none | none | `donationCampaignRules` |

So the add-on's research dataset is revlog-only by construction (it is a strict subset of `revlog-only-v1`: no text, no names), and `scripts/check_revlog_only.py` accepts `.revlog` files as they are. The fork's collection export is close to `revlog-only-v1`; it fails the checker today on the kept note type / field / template names, the missing config whitelist and rules marker. Open decisions for the user, so all three apply the same rules:

1. **One format or two:** either the fork also uploads the research dataset (simplest, smallest, but loses card scheduling state, preset options, filtered decks and day settings other than `next_day_at`), or the add-on goes back to a collection export that follows `revlog-only-v1`, or both formats stay accepted (research dataset = minimal profile, collection = full profile).
2. **Names:** the fork keeps note type, field and template names on purpose; this rule set renames them (they are free text that can name or contain third-party material). If the user keeps them, `revlog-only-v2` drops the rename rules and the checker accepts any names there.

## Differences found on 2026-12-02 morning (checklist for a collection export)

Sources: add-on main `eada89b8df` (`campaign/export.py`, `campaign/sharing.py`), fork origin/main `2203e04bc` (`rslib/src/import_export/campaign.rs`).

### Add-on vs fork today

- [ ] **Card data:** the add-on keeps `pos`, `lrt`, `s`, `d`, `dr`, `decay` as stored; the fork re-serializes through `CardData`, which also keeps `s_int`, `s_fast`, `review_step_secs`, `rwkv_reset_after`, rounds `s`/`d`/`dr`/`decay`, and adds `rwkv_reset_after` computed by `populate_rwkv_history_reset`. Both drop `cd`.
- [ ] **Preset `other`:** the fork keeps the `fsrs7*` and `jschoreels.deckoptions` whitelist; the add-on clears it.
- [ ] **Preset searches:** the add-on clears `weight_search` and `param_search`; the fork clears `param_search` (field 39 is unknown to it and dropped on decode). Neither clears `new_card_gather_field` (fork field 89, a field name: user text survives in the fork export).
- [ ] **Deck `common.other`:** the fork keeps `jschoreels.rwkv.respect_subdeck_minimums`; the add-on clears everything.
- [ ] **Field and template `other`:** the fork keeps them for shared fields and templates, the add-on clears them (moot once nothing is shared).
- [ ] **Unknown protobuf fields:** both drop them, but each knows a different field list (installed Anki version vs fork proto).

### Both today vs `revlog-only-v1`

- [ ] Remove the note type, field and template choices; blank every field; reset every template config; empty CSS and LaTeX headers for every note type (both exporters still honour shared fields and templates).
- [ ] Rename note types (`Notetype <id>`), fields (`Field <n>`) and templates (`Card <n>`); both keep the real names today.
- [ ] Empty `new_card_gather_field` and check `ignore_revlogs_before_date` is a date (both keep them).
- [ ] Use one preset `other` whitelist (add-on: adopt the fork's; fork: unchanged) and one deck `other` whitelist (add-on: keep the respect-subdeck flag).
- [ ] Card data: keep the ten listed keys as stored. Add-on: add `s_int`, `s_fast`, `review_step_secs`, `rwkv_reset_after`. Fork: copy the stored values instead of re-serializing (no rounding, no computed `rwkv_reset_after`), or document the rounding as an accepted difference.
- [ ] Missing deck levels: both name them `Deck <own id>-<level>` after the deck being renamed, so two decks under the same missing level get different prefixes and the parent link (name minus last level) breaks; use the smallest id of the exported decks below that level instead. Seen in received collections whose deeper decks have no deck for their top levels.
- [ ] Rename deck 1 and preset 1 of the fresh snapshot (`Default` today, possibly translated) to `Deck 1` / `Preset 1`.
- [ ] Config: delete every key except the whitelist; copy `rollover`, `localOffset`, `schedVer`, `sched2021`, `collapseTime`, `newSpread`, `dayLearnFirst`, `lastUnburied` and the FSRS switches from the donor (both copy only `crt` and `creationOffset` today, so the next-day hour is lost); write `donationCampaignRules`.
- [ ] Deleted-card revlog rows: export them when all decks are shared (both drop them today: they join `revlog` to `cards`).
- [ ] Notes without cards: dropped (same today). Cards whose note is missing: exported with their reviews (both drop them today through the join on `notes`; rare, corrupt collections).
- [ ] Run `scripts/check_revlog_only.py` (anki-rwkv) on an export of a test collection in each PR's tests, or port its checks.

## Checker

`scripts/check_revlog_only.py PACKAGE...` fails a package that breaks any rule above: a non-empty field, sort field, tag, GUID other than the note id, a checksum other than the empty one, template text, CSS or LaTeX, a deck, preset, note type, field or template name not of the required form, a non-empty description or search, an `other` blob outside the whitelists, an unknown protobuf field or JSON key, card data keys outside the list, a config key outside the list, rows in `tags` or `graves`, an unknown table, media files or a non-empty media map, or a missing / unknown `donationCampaignRules`. It reads `.colpkg`, `.apkg`, `.anki2`, `.anki21`, `.anki21b` and both schemas.

## Our pipeline (anki-rwkv)

- `scripts/conform_revlog_only.py` writes the copies of the four donation folders to `D:/anki-rwkv-revlog-only/<folder name>/` (`publish_donations_page.CONFORMED_ROOT`; per-file state with names in `%LOCALAPPDATA%/anki-rwkv-donations/revlog-only-state`). The originals' bytes are never modified (since 12-02 they are moved into the Collection Archive, below).
- Since 2026-12-02 the inventory, the donations page and `scripts/donations_to_dataset.py` read only the copies (`publish_donations_page.DEFAULT_FOLDERS`). The donations watcher fingerprints the originals, runs the conformer with `--prune` before each refresh (a Fushi donor that the feed withdrew loses its copy too; a copy whose original was only deleted is kept, so the originals can be removed once conformed; a withdrawal handled by hand uses `--prune --prune-missing` after deleting the original), and `scripts/donations_health.py` conforms files that fell behind.
- Each state record holds `output_sha256`, the SHA-256 of the final conformed file at its final path (conformer version 4). `conform_revlog_only.output_matches_state` refuses a copy whose record lacks it or whose bytes differ (a copy replaced after its record was written must not inherit the upload's consent; the DX staging relies on this).
- **Collection Archive (user 12-02).** In `D:/Dropbox/Anki Data`, `D:/Dropbox/Jarrett User Collections` and `D:/Dropbox/Expertium Survey Collections` (`publish_donations_page.ARCHIVED_FOLDERS`) each original collection moves to `D:/Dropbox/Collection Archive/<folder name>/<file name>` (`ARCHIVE_ROOT`; same drive, so a rename that keeps the file times) and its verified revlog-only copy takes its place under the same name and times. `D:/Dropbox/Fushi Collections` is never touched (the Fushi sync writes there); `.revlog` uploads stay where they are. `scripts/archive_donations.py` does it (dry run by default, `--apply`, `--verify`): a file moves only when its state record is `ok` for the current rules, its size, mtime and SHA-256 are the record's input, and the conformed copy hashes to `output_sha256` and carries the `donationCampaignRules` marker; anything else stays in place and is counted by reason. It is resumable (an archived original without its copy gets it, a placed copy without its record is recorded, a failed second rename puts the original back) and writes a manifest (original, archive path, input and output SHA-256) to `%LOCALAPPDATA%/anki-rwkv-donations/collection-archive-manifest.jsonl`. The state record gets an `archive` block (archive path, placed size, mtime and SHA-256); `input`, `sha256`, `output` and `output_sha256` are unchanged, so the consent mapping of `scripts/dx_export.py` (keyed on the `output` path and the `input` file name) still holds.
- **Pipeline source:** `D:/anki-rwkv-revlog-only` stays the source of the inventory, the page, the training builders and the DX staging. The main folders hold byte-identical copies (same names, times and SHA-256), but the state records point at `D:/anki-rwkv-revlog-only`, and keeping one source means no reader changes and no risk of counting a file twice. The watcher runs conformer, then `archive_donations.py --apply`, then the refresh. The conformer recognises a placed copy (size and mtime as placed, or else its SHA-256 plus the marker) and reads the archived original instead, so a placed copy is never conformed as a new donation; an unknown file under an archived name is refused (`ArchivedNameReused`) and its record left untouched. `--prune --prune-missing` never deletes a copy whose original sits in the archive: a withdrawal by hand now deletes both the main-folder file and the archived original first. `scripts/check_archive_donations.py` tests all of this on synthetic folders.
- `scripts/verify_revlog_only.py` compares, for every copy (reading the archived original when it moved), the inventory's review data (counts, dates, review ids, row keys, dedup rows), the training builder's arrays (revlog rows, cards, decks used by cards, day config) and the file times with the original.
- Lost by design: the page's content categories (Medicine, Japanese, ...), which came from deck names, note type names and card text, were removed from the inventory output, `donations.json` and the page.

# Data export (DX track)

This track designs and builds a pipeline that turns donated Anki collections into a dataset that could later be published, for example on Hugging Face, with every privacy and legal check built in. Its tasks are called "plain name (DXnn)", for example the review-log export (DX01). The design premise is the data export design (DX00, 2026-12-01).

**Status on 2026-12-01: nothing is published, uploaded or installed, and nothing may be.** Today no donor has agreed to publication, so every real-data run is a local dry run whose outputs stay on this machine, outside the repository. The first publication (DX05) waits for the user.

## 1. Rules that hold before anything else

- **Consent first.** Donors agreed that their review history trains models we publish under the MIT licence, and that "the files themselves are never shared. Only the totals on this page are published" (`pages/donations.html`, donate section). An export may therefore only hold files whose own upload carried an explicit, separate publication consent, recorded per upload by the donation Worker (section 7, decision D-1202-02).
- **Research shares are never re-published.** The shares of LMSherlock and Expertium and the anki-revlogs-10k rows came under research terms. The exporter refuses them whatever the consents say. Fushi feed donors are excluded until the user decides on them (they are anonymous donor-id files from an app feed whose terms do not mention publication).
- **Real data never enters the repository.** Builds, donor maps, exports and reports live under `%LOCALAPPDATA%/anki-rwkv-dx/` (or the git-ignored `data/`). The exporter only reads donation files. Since D-1202-11 the archive step (`scripts/archive_donations.py`, RWKV Factory) moves each original collection of `Anki Data`, `Jarrett User Collections` and `Expertium Survey Collections` under `D:/Dropbox/` to `D:/Dropbox/Collection Archive/<folder>/` and puts its revlog-only copy in its place under the same name and times; it deletes nothing and never changes an original's bytes. `.revlog` uploads and `Fushi Collections` stay where they are. The live Anki profile (`%APPDATA%/Anki2`) is never read. Tests use synthetic collections only. Published pages and docs show aggregates only.
- **No installs without the user's direct OK.** The content stages run behind interfaces with no-install baselines; section 11 lists what would be installed.
- **Drop rather than redact when unsure.** A note or a donor that a check cannot clear is left out, never patched.

## 2. Tiers

| Tier | Content | Status |
|---|---|---|
| **A: review logs** | The anki-revlogs-10k layout: `revlogs` (card id, day offset, rating, state, duration, elapsed days and seconds), `cards` (card, note and deck ids), `decks` (deck, parent and preset ids). Ids re-keyed, no absolute dates, no text of any kind. | **First release path.** The review-log export (DX01) is built here as a working local skeleton. |
| **B: card content** | Per note, a reduced and quantized embedding of its text, only for notes that passed every content filter, only for donors who gave the separate content consent. | Later. Skeleton only: the content filters (DX03) and the content embeddings (DX04). |
| Media | Images, audio, video. | **Never.** Media references are stripped before any text stage. |

The user leans towards publishing review logs only (Tier A) as the first release; Tier B is a later, separate decision with its own consent.

## 3. Threat model

**Who might attack, and what they know.** A curious reader of the published dataset, a member of the Anki community who knows a donor (Discord posts, screenshots of Anki statistics, a shared deck the donor made), or a researcher who links the dataset to other datasets (anki-revlogs-10k, other donations, earlier versions of this export).

**Re-identification from review logs (Tier A).**

- **Absolute timestamps** reveal the donor's timezone, daily rhythm, holidays and the dates of exams; they also link a user to anything else dated, for example a Discord message "did 900 reviews today". Mitigation: `review_time` is dropped; days are counted from the user's first day (`day_offset`), intervals are relative. The optional `review_seconds` column (seconds since the user's first review) keeps session structure but no date; it is off by default and an open decision.
- **Raw Anki ids** are creation timestamps in milliseconds (cards, notes, decks, presets), so they leak dates and link a card to the shared deck it came from (shared decks keep their note ids and GUIDs across people). Mitigation: every id is re-keyed per export (section 5).
- **The shape of a history** (review counts per day, streaks, total reviews, collection age) is a fingerprint. Anyone who holds the donor's own statistics, for example a screenshot of their heatmap, can find them in Tier A. This cannot be removed without destroying the dataset. Mitigation: the consent text says so plainly; the k-anonymity rule suppresses users whose coarse size and age cell is rare (the very largest or oldest collections are the easiest to name from a Discord remark); exports are only built from donors who accepted this risk.
- **Rare decks and structures.** Deck names, preset names, tags and note text are not in Tier A at all; only the deck tree shape and the number of presets remain, as in anki-revlogs-10k.
- **Inherited history.** A shared deck exported with its author's scheduling carries the author's reviews into other collections. The converter's review-level dedup (rule 9 of `docs/DONATIONS_DATASET.md`) keeps such blocks with the author; a consenting recipient therefore does not re-publish a research-share author's history, except for short fragments below the block rule.
- **Linking versions.** Ids and user numbers are re-drawn per version, so a withdrawn donor cannot be found by id; the drop in totals between versions still says that someone left. Accepted risk, stated in the consent text.
- **Linking with anki-revlogs-10k.** A donor who is also in the 10k dataset could be matched by history shape; that only links two pseudonymous rows, both published with their consent.

**Card content (Tier B).**

- **Embeddings are not anonymous.** A full-size embedding from a public model must be treated as roughly equal to the text, for privacy and for copyright: inversion research (vec2text and successors) recovers short texts largely or exactly from such vectors, and Anki cards are short, which is the easy case. A retrieval attack needs no training at all: whoever holds the public model embeds a pool of candidate texts (shared decks, word lists, Wikipedia) and looks up the nearest one.
- **Mitigations, in order of strength.** (1) Filter first: PII, very private content, explicit content and shared or commercial content are dropped before anything is embedded. (2) Never export the raw model vector: export a reduced representation (16 to 64 dimensions, fitted on public text only) quantized to int8 or lower. (3) Never export raw text, tokens or hashes of text. (4) Run the inversion test gate (section 9) on the exact export transform before any publication. (5) A separate content consent, so a donor can share review logs without content.
- **Copyright.** Commercial decks (medical board-prep decks, textbook decks) and shared community decks are not the donor's to give. Their embeddings are close to their text, so they are dropped (shared-deck check, section 9).

## 4. Pipeline overview

```
conformed copies + conformer state (read-only: D:/anki-rwkv-revlog-only)
  -> scripts/dx_export.py --stage-to DIR              copy only the releasable files (per-file consent)    [release builds]
  -> scripts/donations_to_dataset.py --donor-map      one user per donor, dedup, 10k layout     [existing converter]
  -> scripts/dx_export.py                             consent -> re-key -> strip -> k-anon -> write   [Tier A, DX01]
  -> scripts/dx_scan.py                               gates G1-G9; any violation = exit 1               [Tier A, DX01]
  -> (later) scripts/dx_content.py                    clean -> filters -> embed -> reduce + quantize    [Tier B, DX03/DX04]
  -> (later, with the user's OK) publication          versioned, immutable                              [DX05]
```

The exporter reuses the converter's output instead of re-implementing it: the converter gained one option, `--donor-map FILE`, which writes (outside the repository) which files each user came from, as file SHA-256 hashes, folder labels, the campaign donor ID parsed from client upload names (`anki-<donor ID>-<UTC time>.colpkg`, or `.revlog` for a research export) and the upload time (`<UTC time>`, only when the whole name is exactly such a Worker name). No file names are written.

The converter merges all files of a donor into one user, and a user is exported only when every one of its files is releasable. A donor who uploaded once without consent (for example with FSRS Helper 26.11.30, whose text said the files stay private) and later with consent is therefore left out of a build of the whole folder. Release builds first stage the releasable files with `dx_export.py --stage-to`: it copies (never moves) into a new, empty folder outside the donation roots and the source folders only the files that are releasable and that the ledger does not withdraw, and prints aggregate counts only (files seen, staged, not releasable, withdrawn by file hash, no conform record, conformed hash mismatch). Without `--conform-state` the folders must hold the original uploads (the Collection Archive folders, or test folders), and each file is keyed by its own exact name, extension included. Never point it at `D:/Dropbox/Anki Data`, `Jarrett User Collections` or `Expertium Survey Collections`: since D-1202-11 they hold revlog-only copies under the original names, so the names still match their consents but a ledger withdrawal by the original's file hash would not match. Release builds always stage from `D:/anki-rwkv-revlog-only` with `--conform-state`. The converter then runs on the staging folder.

Published data comes from the revlog-only conformed copies (D-1202-05, `docs/REVLOG_ONLY_EXPORT.md`). With `--conform-state DIR` (the state dir of `scripts/conform_revlog_only.py`, default `%LOCALAPPDATA%/anki-rwkv-donations/revlog-only-state`), the `--folder` arguments are conformed folders, and each copy inherits consent only from its own source: the state record whose `output` is that copy, with `status` "ok", `rules` equal to the current `RULES_VERSION` of `scripts/revlog_only_rules.py`, and `output_sha256` (the SHA-256 of the final conformed file, 64 lowercase hex). Staging copies the conformed file first and hashes the staged copy: when it differs from `output_sha256` (a file replaced after its record was written), the copy is deleted and counted as `conformed_hash_mismatch`, so a replacement never inherits the source's consent. The conformer must write `output_sha256` (RWKV Factory, `scripts/conform_revlog_only.py`); until it does, conformed staging stages nothing. The consent key is the basename of the record's `input`, never the copy's own name (the archive step adds an `archive` block to the record and leaves `input`, `sha256`, `output` and `output_sha256` unchanged, so this mapping still holds after an original moves to the Collection Archive); a ledger file hash withdrawal matches the source's hash (the record's `sha256`) or the verified hash of the staged copy; a copy without such a record is not releasable (`no_conform_record`). Staged copies are written under the source's name, so every staged file carries its exact consented Worker name and the export's per-file check stays exact; two staged files with the same name stop the run. Two requests never share a destination: the Worker's unique index on `uploads.destination` (migration 0004) refuses a same-millisecond clash and the Worker retries 1 ms later, so each consents row names exactly one request's file. A file that Dropbox renamed on a collision (`... (1).colpkg`) no longer carries the Worker's exact name and is never releasable.

## 5. Tier A: review-log export (DX01)

**Commands** (all outputs local, outside the repository):

```
npx wrangler@4 d1 execute anki-rwkv-donations-log --remote --json --command "select collection_id, public_sharing, recorded_at, text_version, destination from consents" > %LOCALAPPDATA%/anki-rwkv-donations/consents.json
.venv/Scripts/python -X utf8 scripts/dx_export.py --stage-to %LOCALAPPDATA%/anki-rwkv-dx/stage-YYYYMMDD --folder "D:/anki-rwkv-revlog-only/Anki Data" --conform-state %LOCALAPPDATA%/anki-rwkv-donations/revlog-only-state
OMP_NUM_THREADS=3 .venv/Scripts/python -X utf8 scripts/donations_to_dataset.py --validate 0 --folder %LOCALAPPDATA%/anki-rwkv-dx/stage-YYYYMMDD --source-labels campaign \
    --out %LOCALAPPDATA%/anki-rwkv-dx/build-YYYYMMDD --donor-map %LOCALAPPDATA%/anki-rwkv-dx/build-YYYYMMDD-donor-map.json
.venv/Scripts/python -X utf8 scripts/dx_export.py --dataset <build> --donor-map <map> --out %LOCALAPPDATA%/anki-rwkv-dx/export-YYYYMMDD
.venv/Scripts/python -X utf8 scripts/dx_scan.py %LOCALAPPDATA%/anki-rwkv-dx/export-YYYYMMDD --source-dataset <build>
.venv/Scripts/python -X utf8 scripts/check_dx_export.py        # synthetic self-test
```

**Steps of `dx_export.py`:**

1. **Consent filter (per file, before the merge; D-1202-02, review fsrs4anki-helper#665, issue #9).** Consent is filtered per file before a donor's files are merged: `--stage-to` copies only the releasable files, and the converter builds the release from that folder, so a donor's uploads without consent never merge into its user and never keep its releasable uploads out. Every upload is a full snapshot of the review history (not an increment), so a donor whose early upload had no consent (for example FSRS Helper 26.11.30, before the checkbox) and whose later upload says yes is exported with the later snapshot, which holds the earlier reviews too; reviews that only an unconsented upload holds (cards deleted since, decks no longer selected) are never exported. The export step cannot split a merged user, so on a build that was not staged a user is exported only when every file it was merged from comes from an eligible folder (campaign) and is releasable; a user with some releasable files is counted as `excluded_partial_stage_first` (staging first exports those files). Consent binds one exact file: its canonical Worker name `anki-<donor ID>-<UTC time>.<ext>`, extension included (a yes for a `.revlog` never covers the `.colpkg` with the same ID and time). A file is releasable only when (a) a consents row whose `destination` basename is that name says `yes` with a consent text version in `RELEASABLE_TEXT_VERSIONS` (`dx-consent-v1`, `dx-consent-v2`, `dx-consent-v4`), (b) every row with that destination is such a yes (several rows for one destination only come from a same-millisecond collision; any other row makes the file not releasable), and (c) the local ledger withdraws neither its donor ID nor the hash of any file of that donor ID (a file hash withdrawal withdraws the donor ID as a whole: its other uploads are snapshots that hold the same reviews; `withdrawn_donors` in `scripts/dx_consent.py`). A `no`, or a request without the header, covers only the file of its own request and never withdraws other files: both clients send `no` whenever the box is unticked, as on a second device or after a wording change. Withdrawing earlier uploads is a separate, explicit request (a DM), recorded in the ledger. Example: yes A, no B, yes C releases A and C. `dx-consent-v3` is not releasable: its wording promised that unticking the box withdraws earlier uploads, which this rule no longer honours (it never shipped in a release). The file's donor-map `upload_name` and the row's `destination` are parsed by one function (`campaign_upload` in `scripts/dx_consent.py`, which also holds the consent rules that `dx_export.py` and the campaign page share), which returns the canonical name (donor ID lowercased); a row without a parsable destination covers no file. The consents come from `--consents`, the JSON of `wrangler d1 execute ... --json` (`donation-worker/README.md`); a missing file means no consents, so nothing is releasable. In the local report, a user with a withdrawn donor ID is `excluded_withdrawn`, and a user of an unstaged build with only part of its files releasable is `excluded_partial_stage_first`. The manifest's `consent` holds the scope, `ledger_entries_used` (the number of Worker yes rows behind the exported files; the key name is the one `dx_scan.py`'s allowlist accepts), the sorted text versions used and `pretend_all_consented`. `--pretend-all-consented` skips consent for local scanner tests only; the manifest then records it and can never be publishable.
2. **Re-keying.** With a fresh random secret per export, never stored: export user ids are 1..N in random order; within each user, card, note, deck and preset ids become a random permutation of 1..n (deck parent 0 still means "no parent"); the `cards` and `decks` rows are shuffled (their source order is creation order). The converter's user ids (1,000,001+) and raw Anki ids never reach the export, and ids are not stable across versions.
3. **Strip.** `review_time` is dropped. Only the allowlisted int64 columns are written, without the pandas index or any file metadata.
4. **k-anonymity.** Each user's coarse cell, (floor(log4 reviews), floor(log4(history days + 1))), must be shared by at least k exported users (default k = 5); users in smaller cells are suppressed, and an export with fewer than k users is written empty.
5. **Write.** `manifest.json` plus `revlogs|cards|decks/user_id=N/data.parquet`. The aggregate exclusion counts go to `<export>.local-report.json` next to the export directory, never inside it. The manifest says `dry_run: true` and `publishable: false` unless `--release-candidate` is given with real consents, and even then publication needs the user's OK (DX05).

**Output schema (Tier A).**

| Table | Columns (all int64) |
|---|---|
| `revlogs` | `card_id`, `day_offset`, `rating`, `state`, `duration`, `elapsed_days`, `elapsed_seconds` (optional `review_seconds`) |
| `cards` | `card_id`, `note_id`, `deck_id` |
| `decks` | `deck_id`, `parent_id`, `preset_id` |

Row order inside `revlogs` is the converter's (sorted by show time), so the training loader (`rwkv.data_processing.get_rwkv_data`) reads an export unchanged; reviews of deleted cards keep a card id that has no `cards` row, as in the 10k dataset.

## 6. Output scanners (`scripts/dx_scan.py`)

Every gate fails the export (exit 1); the scanner prints aggregate lines only, never a value from the data.

| Gate | What it checks |
|---|---|
| G1 layout | Only `manifest.json` and `<table>/user_id=N/data.parquet` with N = 1..users, every user in every table. |
| G2 schema | Exact column lists (an allowlist), all int64, no index column, no file or schema metadata. |
| G3 values | Rating 1-4, state 0-6, duration 0..2^32-1, day offset >= 0, elapsed values >= -1; no value that looks like an absolute millisecond timestamp (>= 1e11) in any column. |
| G4 dense ids | Per user, card, note, deck and preset ids are exactly 1..n; raw Anki ids (creation timestamps) cannot pass. |
| G5 source ids | With `--source-dataset`: no exported id above 1e6 equals an id of the source build, and no exported user id is a source user id. |
| G6 strings | Manifest keys and string values match an allowlist (fixed strings; version, date, hash and consent-version patterns); no other text anywhere. |
| G7 consistency | Manifest counts and per-file SHA-256 match the files. |
| G8 k-anonymity | Every user's coarse cell holds at least k users; a non-empty export has at least k users; the manifest's k is not lower than the scanner's. |
| G9 publication | With `--for-publication`: a release candidate (not a dry run), no pretend consent, licence decided, not empty. A pretend-consent export marked publishable always fails. |

Later gates for Tier B (DX03/DX04): any note whose text still matches a filter, any vector outside the declared dimension and type, any string field at all, and the inversion test result attached to the manifest.

## 7. Consent sources: Worker consents and the withdrawal ledger

- **Positive consent comes only from the donation Worker** (D-1202-02): its D1 `consents` table holds one append-only row per upload request that carried a collection ID and a public sharing answer, with the answer, the consent text version and the requested Dropbox path (`destination`). Export it with the `--json` command of `donation-worker/README.md` to a file outside the repository (default `%LOCALAPPDATA%/anki-rwkv-donations/consents.json`) and pass it as `--consents`. This consent covers Tier A (review logs) only; Tier B (card content) will need its own opt-in later.
- **Ledger, withdrawals only.** `%LOCALAPPDATA%/anki-rwkv-donations/consent-ledger.json`, outside the repository, never committed, never published. A missing file is an empty ledger. It does not exist today.
- **Schema** (`anki-rwkv-consent-ledger/2`): `entries`, each with `entry_id`, `withdrawn_utc` (required, a date), and what it withdraws: `donor_uuids` (campaign donor IDs) and/or `file_sha256`, plus an optional local `evidence` field saying where the request is kept (Discord message, e-mail); no name is needed. Any other key, or a missing field, stops the export. A `/1` ledger (positive consent entries with `scopes`) is refused with a message: positive consent no longer comes from the ledger.
- **Matching:** consent binds the exact file (its canonical Worker name, extension included; a conformed copy takes its source's name from its state record). A donor ID entry withdraws every file of that donor. A file hash entry withdraws every file of the donor ID of the file it names (for a conformed copy, by the source's hash or the copy's own hash; a copy is staged only when its bytes match the record's `output_sha256`): since every upload is a full snapshot, withdrawing one file alone would leave its reviews in the donor's other uploads (issue #9). When the ledger lists file hashes, `--stage-to` hashes every file of the donor IDs that have a candidate; otherwise it hashes only the candidate files. The withdrawal applies at staging (re-stage after a ledger change: a staged build no longer holds the files a hash names) and, for an unstaged build, at the export.
- **Collection channel:** the upload clients send the answer and the text version with every upload (`X-Campaign-Public-Sharing`, `X-Campaign-Consent-Text`): `dx-consent-v1` (the Anki-RWKV build's first opt-in checkbox), `dx-consent-v2` (FSRS Helper's MIT notice, accepted with the upload) and `dx-consent-v4` (the per-upload opt-in checkbox both clients show: the choice applies to that upload only, and earlier uploads are withdrawn by DM). `dx-consent-v3` (the 2026-12-02 checkbox wording, which promised "untick this box to withdraw") is superseded and not releasable; it never shipped in a release. A version without published wording never counts. A `no` covers only its own upload; a withdrawal of earlier uploads is a DM, recorded as a ledger entry.

## 8. Consent wording, withdrawal and versioning (PROPOSALS, open decision for the user)

**IMPLEMENTED under D-1202-02: the per-upload mechanism.** Each upload carries its own answer and text version; the Worker records them per file in `consents` (migration 0003), and `dx_export.py` releases a file only on its own yes with a releasable text version, bound to its exact name (section 5, step 1); since review fsrs4anki-helper#665 a `no` covers only its own upload, and earlier uploads are withdrawn by DM through the ledger. The proposals below are kept as history.

Nothing below is on the live page; `pages/donations.html` stays unchanged until the user decides.

**(a) Campaign page, for future uploads (proposal, wording `dx-consent-v1`).** Shown next to the existing text, with a separate opt-in box that is unticked by default:

> **Optional: also publish my review history as open data.** If you tick this box, a copy of your review log (which card you reviewed, when relative to your first day, the button you pressed and how long you took) may be published in an open research dataset. It contains no card text, no deck or tag names, no media and no dates: ids are replaced by random numbers and days are counted from your first review. It is still a fingerprint of your study habits: someone who has your own Anki statistics could recognise you in it. You can withdraw at any time by DMing @SoundJona with your donor ID; you are then removed from the next version of the dataset. Versions already published stay as they are and cannot be recalled. Without this box ticked, your files are used for training only, as described above, and never shared.

**DECIDED (D-1202-02, user 12-02): not pursued. Existing donations stay training-only; no message, no opt-out window. Only new uploads with the opt-in of (a) can be published.** Kept for the record: **(b) Message to existing donors (former proposal).** Sent only through the channel they used (Discord, or the upload client's next release); no reply = no:

> Thank you for donating your Anki history to the anki-rwkv campaign. So far we have only used it to train models, as promised, and we never share the files. We would like to publish an open dataset of review logs so that other researchers can build better schedulers. Would you allow your review log to be included? It would contain no card text, no deck names, no media and no dates (ids become random numbers, days count from your first review), but it is still a fingerprint of your study habits that someone with your own Anki statistics could recognise. If you agree, reply "yes, review logs" with your donor ID or nickname. You can withdraw later: you are removed from the next version, while versions already published stay as they are. If you do not reply, nothing changes: your data stays training-only.

**(c) Card content (Tier B), a separate later opt-in (proposal).** "Also publish compressed numeric summaries of my card text (no text itself) after automatic removal of personal, explicit and shared-deck content." Its wording must say that such summaries can sometimes be turned back into text, and it waits for the inversion test gate.

**Withdrawal and versioning (proposal).** Each publication is a numbered, immutable version (`dx-a-YYYYMMDD`), with its manifest, file hashes and the consent text versions it relied on. A withdrawal of earlier uploads is a DM, recorded as a ledger entry with `withdrawn_utc` (a later `no` from a client covers only its own upload); the donor is left out of every version built afterwards; published versions are not edited or deleted (they may already be mirrored), and the dataset card says so. A donor asking to be removed is never told their export user id (it is not known to anyone: the re-key secret is not kept).

## 9. Tier B: content filters (DX03) and content embeddings (DX04), skeleton

`scripts/dx_content.py` holds the stage interfaces and the no-install baselines; `scripts/check_dx_content.py` tests them on synthetic notes. Nothing runs on real notes yet.

**Stages.** clean -> filters -> embed -> reduce + quantize -> inversion test gate.

- **Clean:** HTML tags, media references (`[sound:...]`, `<img ...>`) and cloze syntax are removed; media never leaves.
- **Filters** (each returns reasons; any reason drops the note):
  - **PII:** emails, phone numbers (international, trunk-0, bracketed area code or US 3-3-4 shapes only), URLs whose host is not on a short reference allowlist (Wikipedia, NCBI, WHO, Jisho, ...), street addresses, ID numbers (SSN, IBAN, payment cards with a Luhn check, national numbers, labelled ID numbers), self-identifying names ("my name is", "Name:" lines, @handles) and a named patient or relative with a condition. Real name detection needs an NER model (install proposal).
  - **Very private content:** first-person sexual life, personal finances (salary, debts, account numbers), credentials (passwords, PINs, API keys, private keys, tokens).
  - **Personal health, not medical topics (design requirement from the user, 12-01).** Medical, nursing and pharmacy students are a large share of Anki users, and their cards are full of diseases, drugs, doses, symptoms, sexual-health and anatomy terms: that is study material, not private information. The filter therefore never keys on medical vocabulary alone. It looks for the personal framing: first-person statements tied to a health term ("I was diagnosed with ...", "I take sertraline 50 mg", "my therapist", "I relapsed"), a dose tied to "I / my", a named person (or "my mother Anna") with a condition, and journal-like notes (a date or "today" with first-person feelings, sessions, meds). Study-style questions with "I" ("What should I give a patient with ...?", "If I have a patient with ...") and Roman numerals ("Type I diabetes", "Phase I", "Class I antiarrhythmics") are not first-person framing. Eponyms (Crohn, Hashimoto, Graves, Parkinson) are not named persons.
  - **NSFW:** explicit and pornographic slang only. Clinical anatomy, reproductive and sexual-health words (penis, vulva, intercourse, ejaculation, STI names) and pathology are not NSFW.
  - **Copyright and shared decks** (a separate concern from privacy): a note whose GUID appears in two or more donors' collections (counted over all donors, consenting or not) came from a shared source and is dropped; so are notes whose note type, tags or deck name carry a known shared-deck marker (board-prep and commercial medical decks such as the widely shared med-school decks, language course decks, geography decks, ...). Shared medical decks are therefore removed by this check, not by the health filter. Openly licensed shared decks could be allowed later through an explicit licence allowlist.
- **Embed:** an `Embedder` interface. The only no-install implementation, `HashingEmbedder` (hashed character 3-grams), is a test stand-in: it is close to the text itself and is never publishable.
- **Reduce + quantize (`ExportTransform`):** a projection fitted on public text only (PCA via numpy SVD; a learned projection is an option), then per-dimension int8 or int4 quantization. The default export form is this reduced representation, never the raw model vector.
- **Inversion test gate (DX04 go gate):** before any publication, an inverter trained or run on public text against the exact export transform tries to reconstruct synthetic private notes; it reports exact-match %, token F1 and PII recovery % (the planted secrets found in the reconstruction). Publication only if recovery stays under a threshold that the user fixes. The skeleton has the metrics and a no-install retrieval attack (nearest public candidate); the learned inverter needs installs (section 11).

**Reduced representation options** (sizes per note; inversion resistance and usefulness are expectations to be measured by the inversion test and by RWKV experiments, not results):

| Form | Size per note | Inversion resistance | Usefulness for RWKV |
|---|---|---|---|
| Raw model vector, float32, 768 dims | 3,072 bytes | None: equal to the text (vec2text-style inversion, retrieval) | Highest; never exported |
| Raw vector, int8, 768 dims | 768 bytes | Still close to none: quantization noise is small | High; never exported |
| PCA to 64 dims, int8 | 64 bytes | Low to moderate: topic and key words likely recoverable for short cards | Good for "what is this card about", similarity between cards |
| PCA to 32 dims, int8 (proposed default to test) | 32 bytes | Moderate: near-duplicates still findable by retrieval | Probably enough for card difficulty and sibling structure |
| PCA to 16 dims, int4 | 8 bytes | Higher, but retrieval of shared texts stays possible | Coarse topic only |
| Cluster id only (e.g. 1 of 4,096 clusters fitted on public text) | 2 bytes | Highest of these: k-anonymous by construction if clusters are large | Topic only, no card-level detail |

The Discord suggestion to move the embedding into the export's pre-processing fits this design: RWKV will need an embedding model anyway to read text, so the same model and the same reduced transform can serve both training and the export.

**Go criteria of the content filters task (DX03).** (1) Medical study content false-positive rate at most 1% on a labelled sample of at least 500 real medical notes from consenting donors (pharmacology, pathology, anatomy, sexual health, psychiatry), and 0% on the synthetic medical set; (2) personal-health, PII and credential recall at least 95% on a labelled synthetic plus real sample; (3) every dropped-note reason reported as aggregate counts only; (4) the user approves the labelled sample protocol. Today's synthetic results are in section 12; the synthetic sets were written together with the rules, so they show that the rules work as intended, not their real-world rates.

**Go criteria of the content embeddings task (DX04).** (1) The user approves the model and runtime installs; (2) the inversion test gate passes under the user's threshold on the exact transform; (3) the separate content consent exists and is recorded; (4) RWKV shows a benefit from the reduced representation (otherwise Tier B is not worth its risk).

## 10. Incremental ingest (later option)

New donations arrive continuously. A later version could keep the builds content-addressed: per-donor build outputs keyed by the hashes of their files, so a new version rebuilds only changed donors (DVC, Apache-2.0, or a Hugging Face storage bucket, which is S3-compatible). The re-key step still runs fresh over the whole export for each version, so ids never become stable. None of this is needed for a first version; it is not installed.

## 11. Install proposal (nothing installed; each item needs the user's direct OK)

Already present in the venv: torch, scikit-learn, pyarrow, numpy, pandas. Sizes are approximate; licences are as published by their authors and are to be re-checked on the model card before approval.

| Item | For | Size (approx.) | Licence |
|---|---|---|---|
| `onnxruntime` (CPU) | Running an int8 embedding model without the transformers stack | about 15 MB wheel | MIT |
| `transformers` + `tokenizers` (alternative to onnxruntime) | Running the embedding model with torch | about 10 MB + 3 MB wheels | Apache-2.0 |
| granite-embedding-97m-multilingual-r2, int8 | Content embeddings (DX04), first candidate | about 100 MB | Apache-2.0 |
| EmbeddingGemma, text-only | Content embeddings, second candidate | about 200 MB (int8) | Gemma Terms of Use (use restrictions that pass on to users; not OSI) |
| `vec2text` | Inversion test gate: train an inverter for the chosen model and transform | small package; training uses the GPU for hours (queue) and a public corpus | MIT |
| A public text corpus for the inverter and the PCA fit (e.g. Wikipedia sentences, Tatoeba) | Inversion test, projection fit | a few hundred MB | CC BY-SA / CC BY (attribution) |
| `spacy` + a multilingual NER pipeline, or GLiNER with a PII model | Name and address detection beyond regex (DX03) | about 30 MB + 12 MB, or about 600 MB | MIT; GLiNER Apache-2.0 (model licence to verify) |
| `presidio-analyzer` (optional) | PII recognisers on top of the NER | small | MIT |
| A small multilingual NSFW / toxicity classifier | NSFW beyond the slang list | 100 MB to 1 GB | to verify per model |
| `huggingface_hub`, `dvc` | Publication (DX05) and incremental ingest, much later | small | Apache-2.0 |

## 12. Local runs

Filled from the runs of 2026-12-01 (aggregate numbers only; outputs kept under `%LOCALAPPDATA%/anki-rwkv-dx/`, never in the repository):

- **Synthetic self-tests.** `scripts/check_dx_export.py`: 15 tests pass (about 15 s; 8 tests on 2026-12-01; the 15th, issue #9, on 2026-12-12: an upload without the header, a later `no` and a later yes of one history: the unstaged build's user is left out, the staged build exports the yes snapshot whole, earlier reviews included; a withdrawal by donor ID or by the hash of any of the donor's files leaves nothing): the converter runs on 9 synthetic collections (8 campaign donors named as the Worker names uploads, 1 research share); no consents give an empty export that passes the scanner; per-file consents (yes with v1, v2 or v4) select exactly the right users, while an unknown or missing text version and a ledger withdrawal by donor ID or file hash exclude, a later `no` for another file does not, the research share is refused, and a `/1` ledger is refused; the per-file rule (consent binds the exact name with its extension: a yes for the `.revlog` never covers the `.colpkg` of the same ID and time; yes, no, yes releases both yes files; any non-yes row for the same destination wins; v3 not releasable, v4 is; Dropbox renames never parse; a user with a covered and an uncovered file is partial); staging with dummy files, original and conformed (copies staged under their source's name only from a valid state record, never by their own name; stale rules, a failed status, no record or no `output_sha256` are not staged, nor is a copy replaced after its record was written; file hash withdrawals by the source's or the copy's hash); the cross-client case of fsrs4anki-helper#666 (a Helper file without the header and a later fork yes: the full build is partial and excluded until staged, `--stage-to` copies only the yes file, its export holds exactly its reviews, a later Helper yes covers only its own file, a later `no` for another file leaves them, a ledger withdrawal leaves nothing); migration 0003 on the old schema (backfill, columns equal to `schema.sql`); migration 0004 (the unique uploads destination index fails and changes nothing on existing duplicates, otherwise refuses new ones and matches `schema.sql`); the review rows equal the converter's apart from the id permutation; k-anonymity suppression; the scanner catches all 8 kinds of tampering (raw ids, extra column, string column, extra file, timestamps, a manifest string, file metadata, a missing user). `scripts/check_dx_content.py`: 9 tests pass; medical-curriculum set 50 cards (pharmacology 12, pathology 10, anatomy 7, sexual health 8, psychiatry 8, clinical vignettes 5): 0 dropped, false-positive rate 0%; personal health notes 20 of 20 caught; 12 PII kinds, 7 very private notes and 6 explicit notes caught; 9 PII look-alikes and 6 NSFW look-alikes (clinical words, cockroach, cocktail) pass.
- **Full build: did not fit.** The converter on all four folders (2,657 collections today, against 359 on 11-29: the campaign folder now holds 2,415 files, mostly repeated client uploads) finished reading every file at 2.5 GB, then went above the 6 GB limit while grouping donors and was stopped by a watchdog at 6.1 GB; its scratch folder (19 GB of extracted arrays) was deleted. Rebuilding the whole donation set needs a lower-memory grouping step first (a converter follow-up, not part of this track).
- **Sample build used instead.** Every 12th campaign file (207 files, copied to a local temp folder and deleted afterwards) plus the Expertium and Fushi folders: 318 collections, 0 read errors, 307 users, 33.1 million reviews, 291 s, peak 2.6 GB; the converter's count check passes; 192 users carry a campaign donor ID.
- **Dry run with the empty ledger (today's state).** 0 users exported: 65 users refused as research shares (64 Expertium users plus 1 campaign user with an Expertium file merged into it), 41 Fushi users not eligible, 201 campaign users without consent. The empty export passes the scanner (exit 0).
- **Pretend run (`--pretend-all-consented`, local only).** All 201 eligible campaign users: 20 suppressed by the k-anonymity rule (k = 5), 181 exported with 20.3 million reviews, 6.1 million cards, 5.1 million notes and 45,040 decks in 11 s; the scanner passes on the real shapes (exit 0, with the source-id check against the build) and refuses publication mode (not a release candidate, pretend consent, licence undecided). The training loader (`get_rwkv_data`) builds the features of two exported users (4,651 and 60,923 reviews) with the same single non-finite column as the 10k dataset (`label_review_th` on each card's last row).
- **k-anonymity cells.** On the 201 sample users at k = 5, factor-2 cells (log2) suppressed 71 users (30% of the reviews), factor-4 cells (log4, now the default) 20 users (3% of the reviews), a reviews-only factor-2 cell 10 users (14% of the reviews, the largest collections). The default is a proposal; the user decides k and the cell.
- All real-data outputs (builds, donor maps, exports, reports, the copied sample) were deleted after the runs; nothing entered the repository.

## 13. DX task list

| Task | What | Go criterion | State |
|---|---|---|---|
| Data export design (DX00) | This document, the premise and the open decisions | The user reads it and decides the open points | Done 12-01 |
| Review-log export (DX01) | Tier A exporter + scanner + self-test; dry run on real data with an empty ledger | Self-test passes; empty-ledger dry run is empty and passes; pretend run passes the scanner on real shapes; the training loader reads an export | All four met on 12-01 (on a sample build); next: the user's review, and a full build once the converter's grouping fits in memory |
| Consent ledger and page wording (DX02) | Ledger format (done), consent wording, the opt-in channel, asking existing donors | The user approves the wording and the channel; the live page changes only then | Waits for the user |
| Content filters (DX03) | Tier B filters on real notes of consenting donors, NER install if approved | Medical study content false-positive rate at most 1% (labelled sample of 500+), 0% on the synthetic medical set; recall 95%+ on private content | Skeleton 12-01; later |
| Content embeddings (DX04) | Embedding model, reduced transform, inversion test gate | Install OK; inversion test under the user's threshold; separate content consent; RWKV benefit | Waits for the install OK |
| First publication (DX05) | Version 1 of the review-log dataset, dataset card, licence | The user's explicit OK on the consent set, the licence, the host and the date; `dx_scan.py --for-publication` passes | Waits for the user |

## 14. Open decisions for the user

1. **Consent wording and opt-in**: decided for review logs under D-1202-02: per-file opt-in in the clients (`dx-consent-v1`, `dx-consent-v2`, `dx-consent-v4`; `dx-consent-v3` superseded and not releasable), a `no` covers only its own upload, earlier uploads are withdrawn by DM through the ledger, and existing donations stay training-only (8b not pursued). Still open: the campaign page text (8a) and the separate Tier B opt-in.
2. **Withdrawal policy**: published versions immutable, a withdrawal removes the donor from the next version (8, proposal).
3. **Which tier first**: review logs only (Tier A) as the first release, as the user leans; Tier B later with its own consent.
4. **Installs**: any item of section 11.
5. **Where and when to publish**: host (Hugging Face dataset, other), licence (CC BY 4.0, CC0, ODC-BY, ...), date, minimum number of consenting donors (k = 5 or more), and the `review_seconds` column.
6. **Fushi feed donors**: eligible with an explicit consent, or excluded like the research shares.

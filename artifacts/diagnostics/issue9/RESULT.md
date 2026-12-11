# Issue #9: early donors and the public dataset opt-in (analysis, 2026-12-12)

Issue #9 (outside contributor mcgrizzz, opened 2026-12-11) makes two points. (1) Donors from the FSRS Helper wave of 30 November uploaded before the public-dataset checkbox existed, and some of them will never see it. (2) `docs/DATA_EXPORT.md` section 5 step 1 seems to drop a donor from the public dataset when ANY of its merged uploads lacks consent, although every upload is a full snapshot.

Nothing here is published, merged or posted. The consent rule is Jonathan's decision. All counts are aggregates, rounded like the campaign page: donors floored to a multiple of 5, reviews to 2 significant figures.

## 1. Verdict in short

- **Point 2 is already how the release pipeline works.** The documented release commands (section 5) first run `dx_export.py --stage-to`. That step copies only the releasable files, and the converter then builds from that folder, so consent is filtered per file before the merge. The campaign page's "MIT training dataset" block counts the same way (`releasable_cols` in `scripts/publish_donations_page.py`). The "every merged file must be releasable" check only applies to a build that was not staged, and step 1 of the doc does not say so clearly. The existing self-test already covers the issue's exact case (fsrs4anki-helper#666: a Helper upload with no header, then a later yes upload, staged and exported whole).
- **The consent wording supports filter-before-merge.** The `dx-consent-v4` text binds "the review history and scheduling structure of your uploads" and says "Your choice applies to each upload". A yes on a later full snapshot therefore covers every review that snapshot holds, including reviews an earlier, non-consented upload also held. Decision D-1202-02 anticipated this: earlier files stay training-only "unless they re-upload".
- **One real gap found, about withdrawals.** A ledger withdrawal by file hash removed only that one file at staging. A later yes snapshot of the same donor still carried the withdrawn file's reviews and was still staged. Only the unstaged path left the whole user out, which is what the doc promised. Branch `issue9-consent` makes a file-hash withdrawal withdraw the whole donor ID, in staging, in the export and in the page count. The ledger is empty today, so no current figure changes.
- **Point 1 is partly right.** FSRS Helper already shows the invitation again at the donor's next monthly due date and pauses automatic uploads until the donor has seen the new wording. Two groups never see the checkbox again: donors who clicked "Don't remind me" (in either client), and monthly automatic donors of the Anki-RWKV build, who only see it in Preferences > Syncing. About 2,900 donor IDs donated before the checkbox and have not uploaded since. They hold about 300 million reviews, three times the current public-dataset figure.

## 2. Consent wording analysis

Exact wordings (help text of the checkbox, or the notice):

- **dx-consent-v4** (current; FSRS Helper `854cd4a` and Anki-RWKV build `554d04a4f`, label "Also publish my review history in a public dataset"):
  > Optional. Without this box, your uploads are used only to train models and are never shared. If you tick it, the campaign may publish the review history and scheduling structure of your uploads in a public dataset that anyone can download and reuse, under the MIT License. The published copy follows the campaign's revlog-only rules: it keeps your reviews and each card's scheduling data, but no card or field text, tags, names of decks, presets, note types, fields or templates, and no media. A history of review times can still identify you to someone who has your own Anki statistics, such as a screenshot of your review heatmap. Published releases are permanent. Your choice applies to each upload: leaving the box unticked keeps that upload out of the public dataset and does not change your earlier uploads. To withdraw uploads you already allowed, DM @SoundJona on Discord with your campaign ID: they are then left out of future releases, but copies already downloaded can't be recalled. You must be 13 or older, or have a parent's permission. The campaign is run by @SoundJona; contact details are on the campaign page.
- **dx-consent-v1** (Anki-RWKV build, fork commit `2203e04bc`, label "Allow my shared data to be published as an open dataset"):
  > Optional. If checked, the campaign may publish your uploaded data (cards, review history and the fields you chose to share) as an open dataset that anyone can download and reuse, including researchers. Uploads never include tags, deck or preset names, add-on data or media. Be careful with the fields you share: private conversations or personal information they contain would be published too. You can withdraw at any time: we then leave your data out of future releases, but copies others have already downloaded are outside our control.
- **dx-consent-v2** (FSRS Helper PR #665, commit `700aa19`, a notice accepted with the upload):
  > By uploading, you agree that the campaign publishes your upload as an open dataset under the MIT License, like the models trained on it: anyone can download, reuse and redistribute it, including researchers. You can withdraw at any time: we then leave your data out of future releases, but copies others have already downloaded are outside our control.

**v1 and v2 do not matter for the real data.** All 3,871 rows of the consents export of 2026-12-10 carry `dx-consent-v4`. There are no v1 or v2 rows; the first row is from 2026-12-02 11:11 UTC.

**Does the consent bind "this file" or "my review history"?** The v4 text binds the upload, and an upload is a snapshot of the donor's review history. The object of the consent is "the review history and scheduling structure of your uploads", and the scope is "Your choice applies to each upload". Nothing in v4 says that reviews which also appeared in an earlier unticked or headerless upload stay private. The sentence "leaving the box unticked keeps that upload out" is about that upload (its file), and filter-before-merge keeps the file out. The client spec (`pages/donations-integration.html`, section 4) says "a later yes never covers files uploaded without the header or with no". That is also a statement about files, and it holds: the earlier file is never staged.

The only reviews that become public through a later yes are reviews the donor's own later, consented upload contains. Reviews that exist only in the earlier upload are never exported. Examples are cards deleted since, or decks no longer selected.

The old promise ("the files themselves are never shared"; FSRS Helper 26.11.30 said donated files stay private) still holds: the earlier file is never released.

**Weakest case:** a donor who explicitly unticked the v4 box on upload B and ticked it on a later upload C. C publishes B's reviews too. This follows from the per-upload wording and from the donor's latest explicit choice. If Jonathan wants a stricter reading ("a `no` keeps those reviews private until withdrawn"), he would need new wording; the code cannot split reviews by upload.

**Withdrawal semantics:**
- The per-file `no` is unaffected. A `no` still covers only its own file and never withdraws another: yes A, no B, yes C still releases A and C.
- Withdrawals by DM recorded as a donor ID (the normal case) are unaffected: every file of that donor is out.
- Withdrawals recorded as a file hash were affected. With snapshots, withdrawing one file alone does not remove its reviews, because they are also in the donor's later uploads. The branch now treats a file-hash entry as withdrawing its donor ID. Re-including a donor after a later fresh yes is a manual ledger edit, by Jonathan's decision.

## 3. Counts (aggregate, rounded)

Sources:
- the consents export `%LOCALAPPDATA%/anki-rwkv-donations/consents.json`, as of 2026-12-10 12:01 UTC;
- the page's inventory cache, read only (group caches and index writes redirected to a scratch folder);
- the conformed campaign folder, with each file's consent key taken from its state record.

Campaign files uploaded after the consents export are left out, so the snapshot is consistent. The withdrawal ledger does not exist, so it is empty. The script that produced these figures is `artifacts/diagnostics/issue9/issue9_counts.py`; it prints aggregates only. Peak memory was 5.3 GB.

| Rule | Donors | Reviews |
|---|---|---|
| Filter-before-merge (staged release build, campaign page) | 955 | 96,000,000 |
| Strict rule (an unstaged build: every merged file releasable) | 850 | 81,000,000 |
| Difference | 105 | 15,000,000 |

- The filter-before-merge figure equals the live page's figure (955 donors, 96 million reviews, consents as of 12-10). The page already counts this way, which confirms the method.
- In the full inventory's donor grouping, about 850 donors are fully releasable and about 60 partly releasable. The page method counts 955 donors because grouping only the releasable files can split a donor that the full inventory links through files without consent. The 105-donor difference includes that effect.
- Pre-checkbox donors, counted by donor ID (campaign collection ID): about 3,040 donor IDs uploaded before 2026-12-02 11:11 UTC with no consents row.
  - about 2,945 have not uploaded since. This is the re-prompt audience. Grouped as donors (the page's grouping): about 2,735 donors, about 300,000,000 reviews as of their last upload.
  - about 20 uploaded again later with a yes. These are already counted in the dataset.
  - about 60 uploaded again only with `no`. These are monthly or repeat uploads with the box unticked; in the Anki-RWKV build that is the default for monthly automatic donors.
  - about 10 uploaded again after the consents export (answer unknown).
- The file extension does not tell the client apart here. FSRS Helper 26.11.30 also uploaded `.colpkg` files; `.revlog` came only with #665. The client name is in the Worker's `uploads` log, which I did not query.

**Side finding:** the consents refresh has been failing since at least 2026-12-12 00:09 (`consents-refresh.json`: `npx canceled due to missing packages ... wrangler@4.172.1`). The local consents export is therefore from 12-10. HEAD `787607b4` ("consents refresh works from the watcher (pinned wrangler ...)") may already fix this; check the next run.

## 4. Point 1: client re-prompt

**Anki-RWKV build** (fork `origin/main`, read only):
- `qt/aqt/donation_campaign.py` keeps `donationCampaignPublicSharing` (the version ticked) and `CONSENT_TEXT_VERSION = "dx-consent-v4"`.
- The build has no "last seen wording" key.
- `check_campaign` runs at startup when `donationCampaignReminder` is due:
  - monthly automatic donors go straight to a background upload (`donation_transfer.prepare(..., scheduled=True)`) that sends `no` unless the stored tick equals v4;
  - other donors get the invitation (`_invite`), which has the checkbox.
- After a successful manual upload the reminder moves one month ahead unless it is `null` ("Don't remind me"). So one-time donors with reminders on see the v4 checkbox again a month later; "Don't remind me" donors never do.
- `qt/aqt/preferences.py` shows the checkbox in Preferences > Syncing only when `donationCampaignAutomaticUpload` is set.

**FSRS Helper** (outside add-on, `campaign/dialogs.py` and `campaign/transfer.py` at `854cd4a`): it keeps `donationCampaignConsentText` (the last wording seen). Scheduled uploads run only when that value equals the current version; otherwise the invitation is shown at the next due date. FSRS Helper 26.11.30 (`31cd5ca`) also moved the reminder one month ahead after an upload. As a result, the 30 November wave will see the v4 invitation from about 30 December, except donors who clicked "Don't remind me".

**Proposed spec change** to `pages/donations-integration.html` (sections 6 and 7; a proposal only, the page is not edited):
1. `donationCampaignConsentText` becomes required, not recommended. The Anki-RWKV build adds it under the same name.
2. **One-time consent notice.** When the profile has uploaded before (a donor ID exists, or `donationCampaignLastReview` is set) and `donationCampaignConsentText` is missing or differs from the client's current consent text version:
   - show the invitation once, at the next startup in the deck browser;
   - show it even when the reminder is not due, or is `null`;
   - for monthly automatic donors, show it before the next scheduled upload, which waits for it.
   The notice adds one line above the checkbox: "The campaign now asks separately whether your uploads may be published. Your earlier uploads stay training-only. To include your current review history, tick the box and upload."
3. Any answer, including Later or closing the window, sets `donationCampaignConsentText` to the current version, so the notice shows only once per wording version. "Don't remind me" keeps its meaning for later reminders.
4. Only a new upload carries a yes. There is no consent-only request that would cover earlier files: the per-upload wording and the Worker's per-file rule stay as they are, and nothing changes on the server.
5. The Anki-RWKV build applies the same pause to scheduled uploads as FSRS Helper: a monthly upload waits until the donor has seen the current wording.

**Decision needed:** D-1202-02 (12-02) says "no request to existing donors". That decision was about publishing their earlier files (the opt-out message 8b). A one-time notice that asks for a new upload with a fresh yes publishes nothing of the earlier files, but it is still a prompt to existing donors, and for the "Don't remind me" group it overrides their reminder choice. Jonathan should decide:
- (a) notice for everyone who donated before v4;
- (b) notice only for profiles whose reminder is not `null`, plus the Anki-RWKV build's monthly donors (respects "Don't remind me");
- (c) no client change; the next monthly invitation reaches most donors anyway.

## 5. Implementation (branch `issue9-consent`, NOT merged)

Commit `f0aa5b90` on `origin/main` `787607b4`:
- `scripts/dx_consent.py`:
  - module doc: the rule is filter-before-merge, and uploads are full snapshots;
  - new `donors_with_hashes` and `withdrawn_donors`: a file-hash withdrawal withdraws its donor ID;
  - `releasable_uploads(..., also_withdrawn=())`.
- `scripts/dx_export.py`:
  - `stage` filters per file before the merge (as before). When the ledger lists hashes, it also hashes every file of the donors that have a candidate, using a conformed copy's own and source hashes, and stages no file of a donor with a withdrawn hash;
  - `select_users` reports `excluded_withdrawn` (donor ID, or any file hash of the donor) and `excluded_partial_stage_first` (an unstaged build cannot be split). These replace `excluded_withdrawn_or_partial`. No flag.
- `scripts/publish_donations_page.py`: `releasable_cols` applies the same donor-level hash withdrawal, so the page and the export agree.
- `docs/DATA_EXPORT.md` section 5 step 1, section 7 "Matching" and section 12, and the `donation-worker/README.md` release policy now say filter-before-merge and donor-level hash withdrawals.
- Tests, on synthetic data only:
  - `scripts/check_dx_export.py`: 15 tests pass. The new snapshot test has three uploads of one history: no header, then `no`, then yes. The unstaged build leaves the user out ("stage first"); staging exports the yes snapshot whole, with the earlier reviews; the per-file `no` stays; a withdrawal by donor ID or by the hash of any of the donor's files, even the never-consented one, leaves nothing at either step. The stage tests now expect a file hash to drop all of the donor's files.
  - `scripts/check_donations_dataset_goals.py`: 8 tests pass. The new test shows that a hash of a donor's never-consented second upload removes the donor from the page's count.

## 6. Risks

- **Reading of a `no`.** A donor who unticked the box on upload B and ticked it on C gets B's reviews published through C (section 2). This is a defensible reading of v4, but it is the one place where a donor could feel surprised.
- **Hash withdrawals become donor-wide.** This is stricter than before. A donor who withdrew one upload by hash and later uploads again with a fresh yes stays out until Jonathan edits the ledger. Alternative: honour yes rows recorded after `withdrawn_utc`.
- **Staging cost.** With hash entries in the ledger, `--stage-to` hashes every file of the candidate donors, many gigabytes.
- **Stale staged builds.** The withdrawal applies at staging. A build staged before a ledger change still holds the donor; the export step cannot see an unstaged hash. Re-stage after every ledger change; the docs say so.
- **Re-prompt.** A notice to about 2,900 earlier donors is a request to existing donors (D-1202-02). The "Don't remind me" group explicitly opted out of reminders.

## 7. Recommendation

1. **Point 2.** Answer that the release pipeline and the page already filter before the merge, and fix the doc wording. Merge the withdrawal part of `issue9-consent` if Jonathan agrees that a file-hash withdrawal should withdraw the donor ID. This is the conservative choice, and it changes no current figure because the ledger is empty.
2. **Point 1.** The potential is large: about 2,900 donors and about 300 million reviews, against 955 and 96 million today. Option (b) is the lowest-risk choice: a one-time notice that respects "Don't remind me", plus the scheduled-upload pause in the Anki-RWKV build. It needs a fork change, and an FSRS Helper PR only if Jonathan also wants option (a). Both are decisions for Jonathan; nothing was changed in the fork or the add-on.
3. Check the consents refresh (side finding in section 3).

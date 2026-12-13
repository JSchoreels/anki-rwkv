# R01 GitHub Pages site

GitHub Pages serves the static site. Vite builds the two React pages in [factory-ui](../factory-ui/) and copies this directory into the output.

- `index.html` (+ `home.js`): hub with links to the other pages and three interactive RWKV explainers (the five streams, the delta-rule state matrix, the forgetting-curve mixture). Toy data only.
- `models.html` (+ `models.js`): Alex (default) vs the compact model from outside research (run 110 `s64hsm10`, rwkv-anki-autoresearch commit 1f2e6b0: d=64, 4 heads of 16, 3 learned power-law curves, no correction head; layer layout and the 333,178 parameter total are derived from this repository's w64 reconstruction plus 2 sibling-rating inputs, not figures from the outside research; this repository's older iter36 config is shown for reference) architecture: the 92 input features, the stream stacks, parameter waffles, per-layer split, recurrent state sizes and output heads. Counts are computed from configurations in `models.js` that mirror `rwkv/architecture.py`, the small-model code's variant (w64) and architecture (iter36) definitions; update them there if an architecture changes.
- `campaign.html` (+ `app.js`): the R01 GPU training-speed campaign. Charts use Chart.js and chartjs-plugin-annotation, loaded from jsDelivr at pinned versions.
- `train.html` (+ `train.js`): 8k/2k training-run progress.
- `factory.html` shows the current models, queue, recent results, roadmap, active plan and open work. `factory-archive.html` holds the searchable results, older comparisons and inactive work. Both read `data/factory.json`. `small-model.html` redirects to the overview.

The workflow also copies `docs/data-quality/` (review-relations results written by `scripts/publish_review_relations.py`) into the site at `/docs/data-quality/`, its original URL.

`style.css` holds the shared theme tokens; `explain.css` and `common.js` are shared by the hub and the models page.

## Factory navigation and archive

The [overview](../factory-ui/src/OverviewPanels.tsx) and [archive](../factory-ui/src/ArchivePanels.tsx) define their panels with a stable ID, menu label and React component. [Page.tsx](../factory-ui/src/Page.tsx) renders the section menu and content from that same list. Keep the two HTML entry points and redirects for old bookmarks. Regenerate the shared site menu with `python scripts/build_pages_nav.py pages` from the repository root when adding a page. Keep published fields and [TypeScript types](../factory-ui/src/types.ts) in sync.

The overview shows results for 48 elapsed hours from `ended_at` with its UTC offset. Automatic rows use `first_seen` until curated. Include the completion timestamp on new curated rows. Older records with only a calendar date stay in the archive. The browser moves results at the cutoff even when the page stays open. Archive search defaults to older results. Choose All dates to search every record. Keep the underlying history intact. Page through long lists and keep the evidence with each result.

The tests render both pages against the publisher's snapshot. For UI changes, also verify every menu target, old bookmarks, Back and Forward, all three size filters, both metrics, the results window, filtering, pagination and narrow screens on both pages.

## Current leaders

Keep the current family and its scores first, followed by the recent leaderboard, live work, results from the last 48 hours and the plan. Keep the main panels open. Scoring details, individual jobs and detailed evidence expand on demand. The cards show the latest integrated pair per size. Keep the actual default selection and paired comparisons in the scoring details.

The recent leaderboard ranks selected individual models by review-weighted LogLoss. Show five initially. Offer both heads and all sizes, excluding Instant-Only models from Curve. Use reference 8-bit weights and state, show-time inputs, neighbour handling for deleted cards and the same user set and review counts as the cards. Keep blends, app corrections, alternate formats and ongoing work out of this list. Keep the matched historical table separate from earlier measurements that used deleted-card information unavailable at prediction time.

For each metric, Big two-head with session inputs (SM187) sets the reference at 100%. A gap in percentage points is `100 × (loss − comparison loss) / Big two-head loss`. The two comparison losses are the best in the same size class and Big two-head itself. Calculate both on the whole shortlist before filtering or showing the top five. A negative gap means lower loss. Keep the baseline in the shortlist when updating it.

When a comparable checkpoint is selected, add its revision, row label, selection date, size, trained heads and short name to `REVISIONS` and `RECENT` in the comparison script. Rebuild the aggregate snapshot as below. Check both rankings and the size filters. A ranking alone does not change model selection.

At a family or default change, check the actual size mapping and blend weights on the remote fork's main revision. Update the pinned sources, labels, roles and weights in `scripts/factory_leaders.py` and the page's selection wording together. Run `.venv/Scripts/python.exe -B scripts/factory_leaders.py` once locally. Copy only its aggregate output to `leaders` in `data/factory-curated.json`. Check the published JSON, role labels and family switch before announcing activation. Never export user rows, per-review predictions or input archives. A queue refresh reuses this snapshot without reading the archives.

The comparison uses show-time benchmark rows, the same intersection of users, a matching review count per user and per-size formats. Big uses the corrected app curve at reference int8 precision, Small uses F6 and Tiny uses the native T24 pairing. Verify both Tiny input streams reproduce the recorded scores and match on review order and labels. Compare each optional pair with its own default by relative review-weighted LogLoss. The intervals use 2,000 paired user bootstrap samples. This is a descriptive comparison of existing evidence. Promotion decisions still use the full pre-registered evaluation.

## Factory roadmap

The public [roadmap](https://jschoreels.github.io/anki-rwkv/factory.html#sec-roadmap) compares completed GPU time with flexible goals. The four-week view includes today and the previous 27 calendar days in Brussels. Weekly views start Monday. Time counts from start to finish, clipped at both boundaries. This includes failed attempts and excludes waiting, unfinished and CPU-only jobs. Assign the primary purpose of an experiment, including its checks and scoring, to exactly one list in `roadmap.goals[].owners` in `data/factory-curated.json`. Use a distinct queue owner per experiment. Unassigned time remains in the denominator and is flagged for review. Only aggregated time goes into the allocation chart.

At each ranking review the current mix, recent results and viable work for underrepresented objectives. On the first wake of a new ISO week, review the previous week and the rolling window, refresh weekly priorities and reconcile plan and backlog statuses. At each calendar month change also compare cumulative results with matched baselines, revisit unproductive directions and update monthly milestones. Set `roadmap.reviewed` to the Brussels date after completing all due reviews. The existing completion events and hourly fallback handle missed boundaries. No new timers or GPU jobs are required.

Keep the goal percentages and each milestone current. A time share never overrides evidence, approvals, quiet windows or budgets. Keep original results and dates in the archive. Verified exceptional stops may have an exact ticket key in `ticket_outcomes` with a short explanation. The raw exit code stays visible.

## Factory overview data and its publisher

- `data/factory-curated.json` is edited by hand: headline cards (`k`, `v`, then either `s` as one line of text or `compare`: a list of rows {`variant`, `curve`, `instant`, `curve_pct`, `instant_pct`, `eval`, `ref`} drawn as an aligned table, where the `ref: true` row is the fork and a missing % is computed against it; optional `link` {`href`, `text`}), `now_notes` (text for a running ticket, found by a `match` substring of its queue purpose; `manual: true` entries are CPU jobs outside the queue); a running ticket without a `now_notes` match takes its What / Decides / ID from the plan row whose `match` it hits, and finished / waiting tickets show that plan row's ID, `plan` rows (optional `match`: a substring, or a list of substrings, of the queue ticket purpose; the generator then emits the state plus actual `started_at` / `ended_at` (done) or `started_at` / `ends_at` (running); `minutes` = the expected duration; a row without `match` and `minutes` keeps a fixed `when`). The overview schedules running and pending work at page load. The archive holds completed, deferred and dropped plans. `gpu_break` {start, end, until, label} is the GPU break: a pending job that would end after the break starts begins when it ends, and the break is shown as its own row; it is ignored after `until` (delete the key to remove it). Times are not in the material hash, so the loop commits only on state changes, `backlog`, `results` (takeaways live here) and `known_labels` (scoring labels deliberately not shown as results). Give each new row its own track and a descriptive name.
- `data/factory.json` is generated, never edited: `.venv/Scripts/python.exe scripts/publish_factory_page.py [--check] [--force]`. It reads the curated file, `scripts/r01_queue.py status` and the queue ledger (`artifacts/coordination/queue/history.jsonl`), the newest `runbook-*.log` of the `small-model` worktree (progress, reviews/s, ETA) and its `heldout.jsonl`: every `*/w8+s8` label with 464 users that is not in the curated results or `known_labels` becomes a result row with review-weighted absolute LogLoss for both heads, the gap to `fork/w8+s8`, the evaluation size and the takeaway "pending". The result reviewer replaces "pending" by writing the takeaway into the curated row (add `"label"` to the row so it is not added twice). `--check` prints what would change; the file is rewritten only when a ticket started, finished or was queued, a plan state or result label changed, or the roadmap window, allocation or curated file changed, or with `--force`. Exit code 3 = nothing material.
- The publisher in `scripts/publish_factory_loop.sh` responds to queue changes and checks every five minutes. It pushes only a material change to `pages/data/factory.json`. It skips cycles with a locked index, staged edits, an unexpected branch, a modified generated file or unrelated local commits. Check `artifacts/factory-page/loop.log` and the script header for recovery. Verify the actual Windows processes before starting a replacement.

## Regenerate the data

From the repository root (CPU only, stdlib only, read-only on the repo apart from the output file):

```
.venv/Scripts/python.exe scripts/build_r01_pages_data.py
```

This rewrites `pages/data/r01.json` from `docs/GPU_OPTIMIZATIONS_LOG.md`, the per-iteration
`comparison.json` / `result.json` files and the ledger in `docs/GPU_OPTIMIZATIONS.md`. Rerun it whenever
new iterations land, then commit `pages/data/r01.json`. New milestones are curated in the `MILESTONES`
list inside the script.

## Preview locally

Use Node.js 22.12 or newer. From the repository root run the following commands.

```sh
cd factory-ui
npm ci --ignore-scripts
npm run dev
```

Open [the overview](http://localhost:5173/anki-rwkv/factory.html) or [the archive](http://localhost:5173/anki-rwkv/factory-archive.html) at the port Vite prints. The dev server reads the snapshot in `pages/data/`. It requires no factory services.

Run `npm test` and `npm run build` in `factory-ui/` to run the component and calculation tests, strict TypeScript checks and production build. Then run `npm run test:browser` with Chrome installed. Set `CHROME_BIN` if Chrome is outside its usual location. This checks both built pages at desktop and phone widths with a temporary profile. It tests recovery from invalid data, menu links, collapsed panels and a search with no matching results. Use `npm run preview` to check `/anki-rwkv/factory.html` on the preview port. Keep `dist/` and `node_modules/` out of commits.

## Publish

The [Pages workflow](../.github/workflows/pages.yml) runs for changes to `pages/`, `factory-ui/`, the shared menu builder and data-quality documentation. It installs the locked frontend dependencies, tests and builds the site, adds data-quality pages and rebuilds navigation. It checks the assembled site in Chrome before uploading it. The browser requests the JSON snapshots separately. The existing Python publisher still writes only its data files.

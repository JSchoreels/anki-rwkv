# Blog package: "Why FSRS has a lower workload than SM-2"

Drafts, charts and sources for the FSRS-vs-SM-2 workload post, built from study WL01. Nothing here is published yet.

## Files

| File | What it is |
|---|---|
| `long.html` | Long draft, one self-contained page (charts inlined as SVG, light and dark theme). Built by `build_drafts.py`. |
| `short.html` | Short draft (one screen), same build. |
| `reddit-short.md` | Short version as Reddit Markdown (Reddit text posts cannot show inline images; the bins chart is a placeholder line). |
| `substack-long.md` | Long version as plain Markdown for Substack: images from `png/`, one-line caption under each, Markdown tables, "For the curious" as a normal final section. Built by `make_substack.py`. |
| `src/long.body.html` | Source of the long draft (HTML body with `{{chart}}` placeholders). Edit this one. |
| `src/short.body.html` | Source of the short draft. |
| `src/long.main.html` | The main text of `long.body.html` (everything before `<details>`), kept so `merge_long.py` gives back the same file. |
| `src/merge_long.py` | One-off helper from an earlier edit: rebuilds `long.body.html` from `long.main.html` plus the `<details>` part of `long.body.html`. Not needed for a normal rebuild. |
| `build_drafts.py` | Inlines `svg/*.svg` into the two sources and writes `long.html` and `short.html`. Relative paths only. |
| `export_png.py` | Renders every chart to `png/<name>.png` (1600 px wide, light theme, white background) with headless Edge or Chrome; `--browser PATH` to choose one. |
| `make_substack.py` | Converts `src/long.body.html` into `substack-long.md`. |
| `svg/` | The five charts: `france.svg` and `burkina.svg` (the two capital cards), `ratio_hist.svg` (workload change per user), `retention_hist.svg` (users by real SM-2 retention, less/more work), `bins.svg` (reviews per card per year by difficulty). Colours come from CSS variables (`--c-sm2`, `--c-fsrs`, `--c-alt`, `--grid`, `--muted`, `--text`, `--bg`), so they only look right inside a page that defines them (the drafts or the PNG wrapper). |
| `png/` | The same five charts as PNG, for Substack, Reddit image posts or social media. |

## Rebuild

Python 3.9 or later; the draft build and the Markdown conversion use only the standard library.

1. Edit `src/long.body.html` or `src/short.body.html`.
2. `python build_drafts.py` writes `long.html` and `short.html`.
3. `python make_substack.py` writes `substack-long.md`. The one-line image captions are in `CAPTIONS` at the top of the script.
4. If a chart changed: rerun its script (below), copy the new SVG from `artifacts/workload/wl01/work/blog_svg/` into `svg/`, then `python export_png.py` (Pillow optional, only for cropping the white margin; on a Mac it finds Google Chrome or Microsoft Edge in `/Applications`).
5. `reddit-short.md` is edited by hand; keep it in step with `src/short.body.html`.

## Where the numbers come from

The chart scripts and result files live in `artifacts/workload/wl01/` on this same branch (see `RESULT.md` there for the full study):

| Script | Writes | Feeds |
|---|---|---|
| `wl01.py` | per-user simulation results (`per_user.jsonl.gz`, all 3,433 users; `floor_users_rows.jsonl.gz`, the 727 users rerun with targets down to 0.40) | everything below |
| `aggregate.py` | `summary.json`, `tables.md` (per-user matching `per_user`/`match`, bootstrap CIs) | the 9% / 16% savings, 84% / 90% of users, desired retention 0.84 to 0.90, the "Main result" table |
| `retention_match.py` | the "same retention" table in `RESULT.md` | "Same retention: 1% to 2% more work, 1% to 5% more memorized" |
| `blog_cards.py` | `blog_cards.json`, `work/blog_svg/france.svg`, `burkina.svg`, `bins.svg` | the two capitals, the easy/medium/hard table and chart |
| `blog_hist.py` | `blog_hist.json`, `work/blog_svg/ratio_hist.svg` | the workload-change histogram |
| `blog_retention.py` | `blog_retention.json`, `work/blog_svg/retention_hist.svg` | the chart of users by real SM-2 retention (with and without Anki's 70% minimum) |
| `floor_result.py` | `floor_result.md`, `floor_result.json` | the orange-zone note and the "0.70 floor" caveat (357 to 199 users, 16% to 20%, calibration 74.4% vs 74.1%) |
| `blog_policy.py` | `blog_numbers_policy.json` | SM-2's hidden desired retention, FSRS imitating SM-2 |
| `blog_numbers.py` | `blog_numbers.json` | the merged set of numbers quoted in the text |

## Data

No raw collections, review logs or private data are included here or in the files above: only aggregate numbers, simulated example cards and per-user summary rows of the public research dataset (anki-revlogs-10k), which are already in the repository under `artifacts/workload/wl01/`.

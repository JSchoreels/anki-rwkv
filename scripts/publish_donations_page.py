"""Publish the data-campaign page data (pages/data/donations.json and donations-history.json) from the donation folders.

usage: publish_donations_page.py [--folder DIR ...] [--force] [--rebuild-history] [--check]

The folders are the revlog-only copies (CONFORMED_ROOT, written by scripts/conform_revlog_only.py from
ORIGINAL_FOLDERS). Each run reads only the donation files that are new or changed (scripts/donations_incremental.py: per-file results
cached under %LOCALAPPDATA%/anki-rwkv-donations/inventory-cache, outside the repository; extracted collections go to a
temp folder and are deleted at once), then the cross-file steps run from that cache with the full inventory's rules
(scripts/donor_inventory.py: donor grouping, shared-deck copies, review-level dedup).

History by upload time (donations-history.json, points {t, donors, reviews, collections}): every file has an arrival
time (campaign: the local creation time; Fushi: the upload time of the feed state; the one-off LMSherlock and
Expertium shares: the first day). A review counts from the earliest-arriving file holding it, a donor from its first
file with reviews.

Privacy: the json keeps only whitelisted aggregate fields (counts, date range, donor sizes as histogram bins of 5+
donors with a rounded median) plus the goals block, and no file name of the folders. History points sit on a 15-minute grid and each adds at least 5 donors
(bins merged forward until 5 new donors arrived), so no single donor's reviews can be read from a step; the totals of
donations.json are those of the last point (the files that arrived before it) and only change when a new point is
added. Points already published are kept as they are (a late file counts in the next point); --rebuild-history
recomputes all of them from the first day.

MIT training dataset milestones (dataset_goals, user 12-10): the same inventory steps on the releasable campaign files
only (scripts/dx_consent.py, the consent rules of scripts/dx_export.py), from the Worker's consents export
(--consents, default %LOCALAPPDATA%/anki-rwkv-donations/consents.json; how to make it: donation-worker/README.md) and
the withdrawal ledger. Published coarsely: donors floored to a multiple of 5, reviews to 2 significant figures (none
below 5 donors), both changing only when the floored donor count changes. A missing, unreadable or stale consents file
(older than --consents-max-age-days, 14) keeps the last published figures with their date, or "not updated yet";
the totals and the history publish as before. A new consents export or ledger updates the block at the last point
without waiting for a new history point. The same subset over time (dataset_history in donations.json, the second
series of the page's progress chart): points {t, donors, reviews} by upload time, coarsened as the block (a point
only where the floored donor count moves by a step of 5), frozen once published like the history.

--force    recompute donations.json at the last point even when no new point is due (after a rules change).
--check    writes nothing; exits 1 when the json is missing or the json or the history fail the privacy check.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "pages" / "data" / "donations.json"
HISTORY = REPO / "pages" / "data" / "donations-history.json"  # aggregate totals over time (no names)
HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "anki-rwkv-donations"
STATE = HOME / "refresh-state.json"  # last refresh: time, folders fingerprint, files waiting (counts only)
POINT_KEYS = {"t", "donors", "reviews", "collections"}
POINT_TIME = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:(00|15|30|45)Z$")  # the 15-minute grid, UTC
MIN_DONORS_PER_POINT = 5


def load_history(path=HISTORY):
    try:
        h = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    return h if isinstance(h, list) else []


def history_is_current(hist):
    """Points in today's format (grid times, 5+ donors per step); an older history is rebuilt from the first day."""
    return bool(hist) and not history_problems(hist)


def history_problems(hist, doc=None):
    """Privacy rules of the history: the fixed point schema, times on the 15-minute grid only (never the arrival time
    of one file), increasing times, and every point after the first adding at least 5 donors (so no step is one
    donor's reviews). With doc: the last point equals the published totals."""
    probs = []
    if not isinstance(hist, list):
        return ["the history is not a list"]
    prev = None
    for k, p in enumerate(hist):
        if not isinstance(p, dict) or set(p) != POINT_KEYS:
            probs.append(f"history point {k}: unexpected keys")
            continue
        if not isinstance(p["t"], str) or not POINT_TIME.match(p["t"]):
            probs.append(f"history point {k}: time not on the 15-minute grid")
        if not all(isinstance(p[x], int) and p[x] >= 0 for x in ("donors", "reviews", "collections")):
            probs.append(f"history point {k}: counts must be non-negative integers")
            continue
        if prev is None:
            if p["donors"] < MIN_DONORS_PER_POINT:
                probs.append(f"history point {k}: fewer than {MIN_DONORS_PER_POINT} donors")
        else:
            if str(p["t"]) <= str(prev["t"]):
                probs.append(f"history point {k}: time not after the previous point")
            if p["donors"] - prev["donors"] < MIN_DONORS_PER_POINT:
                probs.append(f"history point {k}: adds fewer than {MIN_DONORS_PER_POINT} donors")
        prev = p
    if doc and hist and isinstance(hist[-1], dict):
        d, last = doc.get("donations", {}), hist[-1]
        if (last.get("donors"), last.get("reviews"), last.get("collections"), last.get("t")) != (
                d.get("donors_with_reviews"), d.get("reviews_unique"), d.get("collections"), doc.get("inventory_run")):
            probs.append("the history's last point differs from the published totals")
    return probs


def write_state(**kw):
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(kw, time=datetime.now().isoformat(timespec="seconds"), unix=time.time())),
                   encoding="utf-8")
    os.replace(tmp, STATE)


def read_state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


# donation folders as received: the campaign's Dropbox file request first, then collections shared with us by
# partners. Nothing reads them except scripts/conform_revlog_only.py, scripts/archive_donations.py (and the Fushi feed
# sync, which downloads there).
ORIGINAL_FOLDERS = ("D:/Dropbox/Anki Data", "D:/Dropbox/Jarrett User Collections",
                    "D:/Dropbox/Expertium Survey Collections", "D:/Dropbox/Fushi Collections")
# user 12-02: in these three folders each original collection moves to ARCHIVE_ROOT/<folder name>/<file name> and its
# verified revlog-only copy takes its place under the same name (scripts/archive_donations.py). The Fushi folder is
# left alone (the Fushi sync writes there); .revlog uploads are revlog-only already and stay where they are.
ARCHIVED_FOLDERS = ORIGINAL_FOLDERS[:3]
ARCHIVE_ROOT = Path("D:/Dropbox/Collection Archive")
# revlog-only copies (docs/REVLOG_ONLY_EXPORT.md): same folder and file names, same file times, no card text. The
# inventory, the page and the training data builders read these (still the pipeline's source after the 12-02 archive
# move: the main Dropbox folders hold the same bytes, but the state records and the DX staging point here).
CONFORMED_ROOT = Path("D:/anki-rwkv-revlog-only")
DEFAULT_FOLDERS = tuple((CONFORMED_ROOT / Path(f).name).as_posix() for f in ORIGINAL_FOLDERS)
DEFAULT_FOLDER = DEFAULT_FOLDERS  # old name, kept for importers

# anki-revlogs-10k, from the parquet footers of data/anki-revlogs-10k/revlogs (row counts per user)
DATASET = {
    "name": "anki-revlogs-10k",
    "users": 10_000,
    "reviews": 727_738_650,
    "reviews_per_user_median": 30_990,
    "reviews_per_user_mean": 72_774,
    "reviews_per_user_p10": 7_535,
    "reviews_per_user_p90": 180_672,
}
EVAL_SET = {"users": 732, "reviews": 30_500_000}  # our standard 732-user evaluation set, about 30.5M reviews

# aggregate fields of donor_inventory.py that may be published (no names, no ids, donor sizes as histogram bins of
# 5+ donors only; donors_by_reviews_hist is built by donor_size_hist from the aggregate's donors_by_reviews_log)
AGG_KEYS = (
    "files", "collections", "errors", "exact_duplicates", "mostly_contained", "donors_estimated",
    "reviews_raw_sum", "reviews_unique", "donors_with_reviews", "collections_without_review_history",
    "donors_10k_plus_reviews", "first_review", "last_review", "donors_by_reviews_hist",
    "reviews_by_source", "donors_by_source",
    "reviews_after_review_dedup",  # reviews_unique minus review-level duplicates (scripts/review_dedup.py, DQ06)
)
SOURCES = ("campaign", "LMSherlock", "Expertium", "Fushi")  # public label per DEFAULT_FOLDERS entry (credited)
# content categories (Medicine, Japanese, ...) were dropped on 12-02: they came from card text and deck names, which
# the revlog-only copies no longer hold
GENERIC = {"anki", "collection", "collections", "export", "backup", "colpkg", "apkg", "anki2", "anki21", "revlog",
           "review", "reviews", "history", "deck", "decks", "data", "dataset",
           "current"}  # "current": common in file names, and part of a fixed milestone name
# donor-size histogram (user 12-02): half-decade bins on a log axis (edges round(10 ** (k / 2)): 1, 3, 10, 32, ...,
# 10,000, 31,623, 100,000, ...); every published bin holds 5+ donors (sparse tail bins merged into their neighbour,
# the first bin always starts at 1 review and the last one is open-ended, so no exact minimum or maximum shows); the
# median is rounded to 2 significant figures
HIST_KEYS = {"bins_per_decade", "bins", "median_reviews"}
HIST_BIN_KEYS = {"lo", "hi", "donors"}
MIN_DONORS_PER_BIN = 5


def round_sig(x, sig=2):
    return int(round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))) if x else 0


def donor_size_hist(counts, median, per_decade=2):
    """Published histogram from the aggregate's per-bin counts: [{lo, hi, donors}] with hi exclusive (None = open)."""
    edge = lambda k: round(10 ** (k / per_decade))  # noqa: E731  (donations_incremental.log_edge, without numpy)
    bins = [{"lo": edge(k), "hi": edge(k + 1), "donors": int(n)} for k, n in enumerate(counts)]

    def merge(i, j):  # bins i < j adjacent: j absorbs i
        lo, hi = min(i, j), max(i, j)
        bins[lo:hi + 1] = [{"lo": bins[lo]["lo"], "hi": bins[hi]["hi"], "donors": bins[lo]["donors"] + bins[hi]["donors"]}]

    while len(bins) > 1 and bins[0]["donors"] < MIN_DONORS_PER_BIN:  # low tail
        merge(0, 1)
    while len(bins) > 1 and bins[-1]["donors"] < MIN_DONORS_PER_BIN:  # high tail
        merge(len(bins) - 2, len(bins) - 1)
    while True:  # a sparse bin inside: merge it into its smaller neighbour
        sparse = [i for i, b in enumerate(bins) if b["donors"] < MIN_DONORS_PER_BIN]
        if not sparse or len(bins) == 1:
            break
        i = sparse[0]
        merge(i, i - 1 if bins[i - 1]["donors"] <= bins[i + 1]["donors"] else i + 1)
    if bins:
        bins[0]["lo"], bins[-1]["hi"] = 1, None
    return {"bins_per_decade": per_decade, "bins": bins,
            "median_reviews": round_sig(median) if median else None}


def hist_problems(h, donors):
    """Privacy rules of the donor-size histogram: fixed keys, 5+ donors per bin, contiguous bins on the half-decade
    grid from 1 review to an open end, bins summing to donors_with_reviews, a median of 2 significant figures."""
    if not isinstance(h, dict) or set(h) != HIST_KEYS:
        return ["donor histogram: unexpected keys"]
    probs = []
    per, bins = h["bins_per_decade"], h["bins"]
    if per != 2 or not isinstance(bins, list) or not bins:
        return ["donor histogram: unexpected bin grid"]
    grid = {round(10 ** (k / per)) for k in range(0, 40)}
    for i, b in enumerate(bins):
        if not isinstance(b, dict) or set(b) != HIST_BIN_KEYS:
            probs.append(f"donor histogram bin {i}: unexpected keys")
            continue
        if not isinstance(b["donors"], int) or b["donors"] < MIN_DONORS_PER_BIN:
            probs.append(f"donor histogram bin {i}: fewer than {MIN_DONORS_PER_BIN} donors")
        if b["lo"] not in grid or (b["hi"] is not None and (b["hi"] not in grid or b["hi"] <= b["lo"])):
            probs.append(f"donor histogram bin {i}: edges off the grid")
        if i and isinstance(bins[i - 1], dict) and bins[i - 1].get("hi") != b["lo"]:
            probs.append(f"donor histogram bin {i}: not contiguous")
    if probs:
        return probs
    if bins[0]["lo"] != 1 or bins[-1]["hi"] is not None:
        probs.append("donor histogram: the first bin must start at 1 and the last one must be open")
    if any(b["hi"] is None for b in bins[:-1]):
        probs.append("donor histogram: an open bin before the last one")
    if sum(b["donors"] for b in bins) != donors:
        probs.append("donor histogram: bins do not sum to donors_with_reviews")
    m = h["median_reviews"]
    if m is not None and (not isinstance(m, int) or m <= 0 or round_sig(m) != m):
        probs.append("donor histogram: median not rounded to 2 significant figures")
    return probs


def _folders(folders):
    return [Path(folders)] if isinstance(folders, (str, Path)) else [Path(f) for f in folders]


DONATION_SUFFIXES = (".apkg", ".colpkg", ".anki2", ".anki21", ".zip", ".revlog")


def folder_files(folders):
    """Donation files only: state files (the Fushi sync's _fushi_batches.json), partial downloads (.part, dotfiles)
    and anything else that is not a collection never change the fingerprint."""
    return [e for f in _folders(folders) for e in sorted((e for e in f.iterdir() if e.is_file()
            and not e.name.startswith(".") and e.suffix.lower() in DONATION_SUFFIXES), key=lambda e: e.name)]


def fingerprint(folders):
    items = [(e.parent.name, e.name, (st := e.stat()).st_size, st.st_mtime_ns) for e in folder_files(folders)]
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()


def milestone_reviews(agg):
    """The review total the milestones count: the review-level deduplicated figure when it is lower."""
    unique = int(agg["reviews_unique"])
    dedup = agg.get("reviews_after_review_dedup")
    return min(unique, int(dedup)) if dedup is not None else unique


def goals_block(agg):
    unique = milestone_reviews(agg)
    donors = int(agg["donors_with_reviews"])
    avg = unique / donors if donors else 0
    mean10k = DATASET["reviews_per_user_mean"]
    # Named goals (user 11-26). Reviews = users x the 10k dataset's mean per user. Accuracy estimates come from the
    # data-scaling test (SM174: six-layer Tiny from scratch without a teacher on 10k-dataset users, worse head, vs the
    # same-budget model trained with today's teacher recipe; log2 interpolation: 1.5k +0.82%, 5k +0.39%, 8k +0.27%).
    # Milestones 4-6 (user 12-30: 20k, 50k, 100k users to train on) have no estimate: the 10k dataset has too few users to measure one.
    specs = (
        ("m1", "Milestone 1 (Minimum Viable)", 1_500, 500,
         "First MIT-licensed model trained only on donations", False, 99.2),
        ("m2", "Milestone 2 (srs-benchmark same training dataset)", 5_000, 2_000,
         "As many training users as the srs-benchmark models (5,000)", False, 99.6),
        ("m3", "Milestone 3 (Current Anki Fork user trained)", 8_000, 2_000,
         "As many users as the models in today's Anki fork", False, 99.7),
        ("m4", "Milestone 4 (20,000 training users)", 20_000, 2_000,
         "2.5 times as many training users as today's Anki models (8,000)", False, None),
        ("m5", "Milestone 5 (50,000 training users)", 50_000, 2_000,
         "6.25 times as many training users as today's Anki models (8,000)", False, None),
        ("m6", "Milestone 6 (100,000 training users)", 100_000, 2_000,
         "12.5 times as many training users as today's Anki models (8,000)", False, None),
    )
    out = []
    for gid, name, train, test, unlocks, provisional, accuracy in specs:
        users = train + test
        target = EVAL_SET["reviews"] if gid == "test-bench" else users * mean10k
        need = max(0, target - unique)
        users_pct = 100 * min(donors, users) / users
        reviews_pct = 100 * min(unique, target) / target
        out.append({
            "id": gid, "name": name, "label": name, "unlocks": unlocks, "provisional": provisional,
            "users_target": users, "train_users": train, "test_users": test, "reviews_target": target,
            "users_pct": round(users_pct, 3), "reviews_pct": round(reviews_pct, 3),
            # the bar uses the lower of the two: a model needs many different people, not only many reviews
            "progress_pct": round(min(users_pct, reviews_pct), 3),
            "reviews_needed": need, "users_needed": max(0, users - donors),
            "donors_needed_at_current_average": math.ceil(need / avg) if avg else None,
            "donors_needed_at_dataset_mean": math.ceil(need / mean10k),
            "accuracy_estimate_pct": accuracy,
        })
    return {
        "current_average_reviews_per_donor": round(avg),
        "dataset_mean_reviews_per_user": mean10k,
        "pct_of_dataset_reviews": round(100 * unique / DATASET["reviews"], 3),
        "pct_of_dataset_users": round(100 * donors / DATASET["users"], 3),
        "goals": out,
    }


def build(agg, fp, inventory_run, dataset_goals=None, dataset_history=None):
    pub = {k: agg[k] for k in AGG_KEYS if k in agg}
    if "donors_by_reviews_log" in agg:
        pub["donors_by_reviews_hist"] = donor_size_hist(agg["donors_by_reviews_log"], agg.get("reviews_per_donor_median"))
    return {
        "generated": datetime.now().isoformat(timespec="minutes"),
        "inventory_run": inventory_run,
        "source_fingerprint": fp,
        "donations": pub,
        "dataset": DATASET,
        "goals": goals_block(pub),
        "dataset_goals": dataset_goals or dataset_goals_pending(None),
        "dataset_history": dataset_history or [],
    }


# ------------------------------------------------------------------------------------- MIT training dataset milestones
# Counts only what a public dataset may hold (user 12-10): the campaign files that are releasable under the consent
# rules of scripts/dx_consent.py (the same functions as scripts/dx_export.py's staging and user selection). The
# releasable collections go through the same inventory steps as the page's totals (donor grouping, unions,
# cross-donor copies, review-level dedup), on their own, as a release build stages only releasable files: a donor
# with some releasable files counts with the reviews of those files only.
# Privacy: the public-sharing donors are few and their count moves often, so the page gets donors floored to a
# multiple of DATASET_DONOR_STEP, reviews rounded to DATASET_REVIEW_SIG significant figures and shown only from
# DATASET_DONOR_STEP donors, and both figures change only when the floored donor count changes (a step of 5 donors,
# as the history chart): no page change can be traced to one donor's consent.
DATASET_DONOR_STEP = 5
DATASET_REVIEW_SIG = 2
# consents.json older than this keeps the last published figures (with their date); env var for the watcher's runs
CONSENTS_MAX_AGE_DAYS = float(os.environ.get("ANKI_RWKV_CONSENTS_MAX_AGE_DAYS") or 14)
DATASET_SCOPE = "-dataset"  # the dataset subset's own range edges and caches in the inventory cache
# Targets (users; reviews = users x the 10k dataset's mean per user, as the model milestones):
DATASET_GOAL_SPECS = (
    ("d1", "Milestone 1 (First public release)", 1_000,
     "A first public dataset of donated review logs, larger than our 732-user evaluation set"),
    ("d2", "Milestone 2 (srs-benchmark size)", 5_000,
     "As many users as the srs-benchmark training set (5,000)"),
    ("d3", "Milestone 3 (anki-revlogs-10k size)", 10_000,
     "As many users as the anki-revlogs-10k dataset (10,000)"),
)
DATASET_BLOCK_KEYS = {"status", "consents_as_of", "donors", "reviews", "donor_step", "review_sig_figs", "goals"}
DATASET_GOAL_KEYS = {"id", "name", "unlocks", "users_target", "reviews_target", "users_pct", "reviews_pct",
                     "progress_pct"}
DATASET_STATUS = ("ok", "not_updated")


def dataset_goal_rows(donors, reviews):
    """Goal rows for published (already rounded) figures; None figures give empty bars (pct None)."""
    out = []
    for gid, name, users, unlocks in DATASET_GOAL_SPECS:
        target = users * DATASET["reviews_per_user_mean"]
        row = {"id": gid, "name": name, "unlocks": unlocks, "users_target": users, "reviews_target": target,
               "users_pct": None, "reviews_pct": None, "progress_pct": None}
        if donors is not None:
            u = 100 * min(donors, users) / users
            r = 100 * min(reviews or 0, target) / target
            row.update(users_pct=round(u, 3), reviews_pct=round(r, 3), progress_pct=round(min(u, r), 3))
        out.append(row)
    return out


def dataset_goals_pending(old):
    """No new figures (consents.json missing, stale or unreadable): the last published figures with their date, or
    the "not updated yet" block when none were ever published."""
    if isinstance(old, dict) and old.get("status") == "ok" and not dataset_problems(old):
        return old
    return {"status": "not_updated", "consents_as_of": None, "donors": None, "reviews": None,
            "donor_step": DATASET_DONOR_STEP, "review_sig_figs": DATASET_REVIEW_SIG, "goals": dataset_goal_rows(None, None)}


def dataset_goals_block(donors_raw, reviews_raw, as_of, old=None):
    """The published block from exact figures: donors floored to a multiple of 5, reviews rounded to 2 significant
    figures and null below 5 donors; while the floored donor count equals the last published one, the last
    published review figure is kept (figures move only in steps of 5 donors)."""
    step = DATASET_DONOR_STEP
    donors = int(donors_raw) // step * step
    reviews = round_sig(int(reviews_raw), DATASET_REVIEW_SIG) if donors >= step else None
    if isinstance(old, dict) and old.get("status") == "ok" and old.get("donors") == donors \
            and not dataset_problems(old):
        reviews = old.get("reviews")
    return {"status": "ok", "consents_as_of": as_of, "donors": donors, "reviews": reviews, "donor_step": step,
            "review_sig_figs": DATASET_REVIEW_SIG, "goals": dataset_goal_rows(donors, reviews)}


def dataset_problems(block):
    """Privacy rules of the dataset block: fixed keys, a donor count on the 5-donor grid, a review total of 2
    significant figures and none below 5 donors, a date (day only), goal rows that follow from those figures."""
    if not isinstance(block, dict) or set(block) != DATASET_BLOCK_KEYS:
        return ["dataset milestones: unexpected keys"]
    probs = []
    d, r, step = block["donors"], block["reviews"], DATASET_DONOR_STEP
    if block["status"] not in DATASET_STATUS:
        probs.append("dataset milestones: unknown status")
    if block["donor_step"] != step or block["review_sig_figs"] != DATASET_REVIEW_SIG:
        probs.append("dataset milestones: unexpected rounding")
    if block["status"] == "not_updated":
        if d is not None or r is not None or block["consents_as_of"] is not None:
            probs.append("dataset milestones: figures without consents")
    else:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0 or d % step:
            probs.append("dataset milestones: donors not a multiple of 5")
        elif d < step and r is not None:
            probs.append("dataset milestones: reviews published below 5 donors")
        if r is not None and (not isinstance(r, int) or r < 0 or round_sig(r, DATASET_REVIEW_SIG) != r):
            probs.append("dataset milestones: reviews not rounded to 2 significant figures")
        if not isinstance(block["consents_as_of"], str) or not re.fullmatch(r"\d{4}-\d\d-\d\d", block["consents_as_of"]):
            probs.append("dataset milestones: consents date missing or not a day")
    goals = block["goals"]
    if not isinstance(goals, list) or any(not isinstance(g, dict) or set(g) != DATASET_GOAL_KEYS for g in goals):
        probs.append("dataset milestones: unexpected goal keys")
    elif not probs and goals != dataset_goal_rows(d, r):
        probs.append("dataset milestones: goal rows do not follow from the published figures")
    return probs


# The dataset's progress over time (dataset_history in donations.json, user 12-12): the same releasable collections
# by upload time (a review counts from the earliest releasable file holding it, so a donor's releasable reviews count
# from the upload that carries the consent), coarsened exactly as the block: a point {t, donors, reviews} only at a
# 15-minute grid end where the donor count floored to a multiple of 5 differs from the last published point, with
# reviews rounded to 2 significant figures and no point below 5 donors. Published points stay frozen (a file or a
# consent that arrives late counts in the next point); --rebuild-history recomputes them from the first day.
DATASET_POINT_KEYS = {"t", "donors", "reviews"}


def dataset_points(reviews_at, donors_at, ends, frozen):
    """New dataset points at the grid ends after the last frozen one (callables give exact counts before t)."""
    step = DATASET_DONOR_STEP
    last_t = frozen[-1]["t"] if frozen else ""
    last_d = frozen[-1]["donors"] if frozen else 0
    out = []
    for t in ends:
        stamp = datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        if stamp <= last_t:
            continue
        d = int(donors_at(t)) // step * step
        if d >= step and d != last_d:
            out.append({"t": stamp, "donors": d, "reviews": round_sig(int(reviews_at(t)), DATASET_REVIEW_SIG)})
            last_d = d
    return out


def dataset_history_problems(points):
    """Privacy rules of the dataset series: fixed keys, grid times in increasing order, donors on the 5-donor grid
    (5 or more) that change at every point, reviews of 2 significant figures."""
    if not isinstance(points, list):
        return ["dataset history: not a list"]
    probs, prev = [], None
    for k, p in enumerate(points):
        if not isinstance(p, dict) or set(p) != DATASET_POINT_KEYS:
            probs.append(f"dataset history point {k}: unexpected keys")
            continue
        d, r = p["donors"], p["reviews"]
        if not isinstance(p["t"], str) or not POINT_TIME.match(p["t"]):
            probs.append(f"dataset history point {k}: time not on the 15-minute grid")
        elif prev is not None and p["t"] <= prev["t"]:
            probs.append(f"dataset history point {k}: time not after the previous point")
        if not isinstance(d, int) or isinstance(d, bool) or d < DATASET_DONOR_STEP or d % DATASET_DONOR_STEP:
            probs.append(f"dataset history point {k}: donors not a multiple of 5 (5 or more)")
        elif prev is not None and d == prev["donors"]:
            probs.append(f"dataset history point {k}: the floored donor count did not move")
        if not isinstance(r, int) or isinstance(r, bool) or r < 0 or round_sig(r, DATASET_REVIEW_SIG) != r:
            probs.append(f"dataset history point {k}: reviews not rounded to 2 significant figures")
        prev = p
    return probs


def consents_status(path, max_age_days=CONSENTS_MAX_AGE_DAYS, now=None):
    """("missing" | "stale" | "fresh", the file's UTC day or None) of the consents export."""
    try:
        mtime = Path(path).stat().st_mtime
    except (OSError, TypeError):
        return "missing", None
    now = time.time() if now is None else now
    day = datetime.fromtimestamp(mtime, timezone.utc).strftime("%Y-%m-%d")
    return ("stale" if now - mtime > max_age_days * 86400 else "fresh"), day


def consents_fingerprint(consents, ledger, max_age_days=CONSENTS_MAX_AGE_DAYS, now=None):
    """What the dataset figures depend on besides the files: the consents export, the ledger and the freshness. Kept
    in the local refresh state only (never published)."""
    h = hashlib.sha256(consents_status(consents, max_age_days, now)[0].encode())
    for p in (consents, ledger):
        try:
            h.update(Path(p).read_bytes())
        except (OSError, TypeError):
            h.update(b"-")
    return h.hexdigest()


def releasable_cols(cols, folders, releasable, withdrawn_hashes, index):
    """The inventory collections a release build would stage and export (scripts/dx_export.py stage + select_users,
    through dx_consent's functions): a file of an eligible source whose consent key is releasable, a conformed copy
    with the bytes its conform record names (the inventory's file hash), no withdrawn hash, and the converter's
    upload name of the staged file (a whole file, never a collection inside a zip) covered by a yes."""
    import dx_consent as dc
    by_name = {Path(f).name: Path(f) for f in _folders(folders)}
    out = []
    for c in cols:
        if c["source"] not in dc.ELIGIBLE_SOURCES or c["folder"] not in by_name:
            continue
        source_name, rec = dc.consent_source(by_name[c["folder"]] / c["name"], index)
        if source_name is None or not dc.staged_file_releasable(source_name, rec, c["sha"], releasable,
                                                                withdrawn_hashes):
            continue
        # staged under the source's name: the converter labels it so ("<name>::<inner>" for a zip's collections)
        staged_label = source_name + c["label"][len(c["name"]):] if c["label"].startswith(c["name"]) else None
        entry = {"upload_name": dc.campaign_upload(staged_label) if staged_label else None, "sha256": c["sha"]}
        if dc.file_consent(entry, releasable, withdrawn_hashes):
            out.append(c)
    return out


def dataset_figures(inc, cache, cols, folders, pairs, consents, ledger, conform_state):
    """(donors with reviews, reviews) of the releasable collections, counted as the page counts its totals."""
    res = dataset_compute(inc, cache, cols, folders, pairs, consents, ledger, conform_state, history=False)
    return (0, 0) if res is None else (int(res["agg"]["donors_with_reviews"]), milestone_reviews(res["agg"]))


def dataset_compute(inc, cache, cols, folders, pairs, consents, ledger, conform_state, history=True):
    """compute() on the releasable collections (with their arrival data when history), None when there are none."""
    import dx_consent as dc
    led = dc.load_ledger(ledger)
    releasable = dc.releasable_uploads(dc.load_consents(consents), led)
    _, withdrawn_hashes = dc.ledger_withdrawn(led)
    index = dc.conform_index(conform_state) if conform_state else None
    rel = releasable_cols(cols, folders, releasable, withdrawn_hashes, index) if releasable else []
    if not any(c["n"] for c in rel):
        return None
    return inc.compute(cache, rel, history=history, pairs=pairs, scope=DATASET_SCOPE, gc=False)


def refresh_dataset_goals(old_block, inc, cache, cols, folders, pairs, opts):
    """The dataset block for these collections; never raises (the page's totals must publish regardless)."""
    return refresh_dataset(old_block, None, inc, cache, cols, folders, pairs, opts)[0]


def refresh_dataset(old_block, old_points, inc, cache, cols, folders, pairs, opts, t_first=None, until=None):
    """(the dataset block, the dataset series) for these collections; never raises. The series gets new points up
    to `until` (grid ends from t_first) after old_points, which are kept as published; the series is None (not
    updated: the caller keeps the published one) without t_first/until, or when the consents are missing, stale or
    unreadable."""
    status, day = consents_status(opts.consents, opts.consents_max_age_days)
    if status != "fresh":
        return dataset_goals_pending(old_block), None
    series = t_first is not None and until is not None
    try:
        res = dataset_compute(inc, cache, cols, folders, pairs, opts.consents, opts.ledger, opts.conform_state,
                              history=series)
    except SystemExit as exc:  # malformed consents or ledger (dx_consent fails closed): keep the last figures
        print(f"dataset milestones not updated: {str(exc)[:200]}", file=sys.stderr)
        return dataset_goals_pending(old_block), None
    except Exception as exc:  # noqa: BLE001
        print(f"dataset milestones not updated: {type(exc).__name__}", file=sys.stderr)
        return dataset_goals_pending(old_block), None
    donors, reviews = (0, 0) if res is None else (int(res["agg"]["donors_with_reviews"]), milestone_reviews(res["agg"]))
    block = dataset_goals_block(donors, reviews, day, old_block)
    if not series:
        return block, None
    frozen = list(old_points or [])
    if res is None:
        return block, frozen
    rev_at, don_at, _ = inc.series(res)
    return block, frozen + dataset_points(rev_at, don_at, inc.bin_ends(t_first, until), frozen)


def privacy_problems(doc, folder):
    probs = []
    if set(doc) - {"generated", "inventory_run", "source_fingerprint", "donations", "dataset", "goals",
                   "dataset_goals", "dataset_history"}:
        probs.append("unexpected top-level keys")
    if "dataset_goals" in doc:
        probs += dataset_problems(doc["dataset_goals"])
    if "dataset_history" in doc:
        probs += dataset_history_problems(doc["dataset_history"])
        dh, inv_run = doc["dataset_history"], doc.get("inventory_run")
        if isinstance(dh, list) and dh and isinstance(dh[-1], dict) and isinstance(inv_run, str) \
                and str(dh[-1].get("t")) > inv_run:
            probs.append("dataset history: a point after the published totals")
    if set(doc.get("donations", {})) - set(AGG_KEYS):
        probs.append("unexpected aggregate keys")
    for key in ("reviews_by_source", "donors_by_source"):
        if set(doc.get("donations", {}).get(key, {})) - set(SOURCES):
            probs.append(f"unexpected {key} labels")
    if "donors_by_reviews_hist" in doc.get("donations", {}):
        probs += hist_problems(doc["donations"]["donors_by_reviews_hist"], doc["donations"].get("donors_with_reviews"))
    # string values only (keys are fixed field names); generic words that any file name may contain are skipped
    strings = []

    def walk(v):
        if isinstance(v, str):
            strings.append(v.lower())
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(doc)
    text = "\n".join(strings)
    if folder and all(f.is_dir() for f in _folders(folder)):
        for e in folder_files(folder):
            for token in {e.name, e.stem, *re.split(r"[\s_\-.()\[\]]+", e.stem)}:
                token = token.strip().lower()
                # date-time fragments of backup names ("01T23") are not names; they match the run's own time
                if (len(token) >= 5 and not re.fullmatch(r"[0-9t]+", token) and token not in GENERIC
                        and token in text):
                    probs.append(f"a file-name token appears in the output (length {len(token)})")
    return probs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folder", action="append", help="donation folder (repeatable; default: DEFAULT_FOLDERS)")
    ap.add_argument("--force", action="store_true", help="recompute donations.json at the last point")
    ap.add_argument("--rebuild-history", action="store_true", help="recompute every history point from the first day")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 if the json or history are unsafe")
    ap.add_argument("--settle", type=int, default=None, help="seconds a file must be unchanged before it is read")
    ap.add_argument("--cache", help="inventory cache directory (default: %%LOCALAPPDATA%%/anki-rwkv-donations/...)")
    ap.add_argument("--workers", type=int, default=4, help="processes reading new files when there are many")
    ap.add_argument("--out-dir", help="write donations.json / donations-history.json here (tests); default pages/data")
    import dx_consent as dc
    ap.add_argument("--consents", default=str(dc.DEFAULT_CONSENTS),
                    help="the Worker's consents table, wrangler d1 execute --json output (donation-worker/README.md); "
                         "missing = the dataset milestones keep their last figures")
    ap.add_argument("--ledger", default=str(dc.DEFAULT_LEDGER), help="withdrawal ledger (missing = empty)")
    ap.add_argument("--conform-state", default=str(dc.DEFAULT_CONFORM_STATE),
                    help="scripts/conform_revlog_only.py's state dir (the folders are revlog-only copies); 'none' "
                         "when the folders hold original uploads (tests)")
    ap.add_argument("--consents-max-age-days", type=float, default=CONSENTS_MAX_AGE_DAYS,
                    help="an older consents file keeps the last published dataset figures "
                         "(env ANKI_RWKV_CONSENTS_MAX_AGE_DAYS)")
    args = ap.parse_args()
    if str(args.conform_state).lower() == "none":
        args.conform_state = None
    out, history = OUT, HISTORY
    if args.out_dir:
        out, history = Path(args.out_dir) / OUT.name, Path(args.out_dir) / HISTORY.name
    folder = [Path(f) for f in (args.folder or DEFAULT_FOLDERS)]
    missing = [str(f) for f in folder if not f.is_dir()]
    if missing:
        sys.exit(f"folder not found: {missing}")
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    hist = load_history(history)

    if args.check:
        probs = [] if old else ["pages/data/donations.json is missing"]
        if old:
            probs += privacy_problems(old, folder) + history_problems(hist, old)
        print("\n".join(probs) if probs else "donations.json is up to date")
        return 1 if probs else 0

    import donations_incremental as inc  # heavy (numpy); the watcher and health check import this module too
    t0 = time.time()
    fp_scan = fingerprint(folder)
    cache = inc.Cache(args.cache or inc.DEFAULT_CACHE)
    cols, pending, t_first, _ = inc.refresh(folder, cache, labels=SOURCES, workers=args.workers,
                                            settle=inc.SETTLE_S if args.settle is None else args.settle)
    frozen = [] if args.rebuild_history or not history_is_current(hist) else hist
    times, horizon, pairs = inc.plan(cache, cols, pending, t_first, frozen)
    consents_fp = consents_fingerprint(args.consents, args.ledger, args.consents_max_age_days)
    state = {"folders_fp": fp_scan, "processed_collections": len(cols), "files_waiting": len(pending),
             "horizon": inc.iso(horizon), "last_point": frozen[-1]["t"] if frozen else None,
             "consents_fp": read_state().get("consents_fp")}
    old_dataset = (old or {}).get("dataset_goals")
    # the dataset series stays frozen like the history; rebuilt with it (or when the published one is unsafe)
    published_dpoints = (old or {}).get("dataset_history") or []
    if dataset_history_problems(published_dpoints):
        published_dpoints = []
    old_dpoints = published_dpoints if frozen else []
    if times:
        cutoff = times[-1]
    elif frozen and (args.force or not old):
        cutoff = inc.parse_iso(frozen[-1]["t"])
    else:
        # no new point: the dataset milestones still follow a new consents export or ledger (at the last point)
        if old and frozen and (old_dataset is None or state["consents_fp"] != consents_fp
                               or "dataset_history" not in old):
            last = inc.parse_iso(frozen[-1]["t"])
            subset = [c for c in cols if c["arrival"] < last]
            block, dpoints = refresh_dataset(old_dataset, old_dpoints, inc, cache, subset, folder, pairs, args,
                                             t_first, last)
            dpoints = published_dpoints if dpoints is None else dpoints
            state["consents_fp"] = consents_fp
            if block != old_dataset or dpoints != old.get("dataset_history"):
                doc = dict(old, generated=datetime.now().isoformat(timespec="minutes"), dataset_goals=block,
                           dataset_history=dpoints)
                probs = privacy_problems(doc, folder) + history_problems(hist, doc)
                if probs:
                    write_state(**state, result="refused", seconds=round(time.time() - t0, 1))
                    sys.exit("refusing to write: " + "; ".join(probs))
                out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                write_state(**state, result="dataset milestones written", seconds=round(time.time() - t0, 1))
                print(f"wrote {out.name}: dataset milestones {block['status']} ({block['donors']} donors, step "
                      f"{DATASET_DONOR_STEP}) at {old.get('inventory_run')}; {time.time() - t0:.0f} s")
                return 0
        write_state(**state, result="waiting", seconds=round(time.time() - t0, 1))
        print(f"no new point yet: fewer than {MIN_DONORS_PER_POINT} new donors since {state['last_point']} "
              f"({len(pending)} files waiting to settle); {time.time() - t0:.0f} s")
        return 0
    subset = [c for c in cols if c["arrival"] < cutoff]
    res = inc.compute(cache, subset, history=True, pairs=pairs)
    points = inc.history_points(res, t_first, frozen, cutoff)
    if times and (not points or points[-1]["t"] != inc.iso(cutoff)):
        write_state(**state, result="regrouped", seconds=round(time.time() - t0, 1))
        print(f"no new point yet: the files before {inc.iso(cutoff)} group into fewer than {MIN_DONORS_PER_POINT} "
              f"new donors; {time.time() - t0:.0f} s")
        return 0
    new_hist = frozen + points
    dataset_goals, dpoints = refresh_dataset(old_dataset, old_dpoints, inc, cache, subset, folder, pairs, args,
                                             t_first, cutoff)
    dpoints = published_dpoints if dpoints is None else dpoints
    state["consents_fp"] = consents_fp
    doc = build(res["agg"], inc.subset_fingerprint(subset), inc.iso(cutoff), dataset_goals, dpoints)
    probs = privacy_problems(doc, folder) + history_problems(new_hist, doc)
    if probs:
        write_state(**state, result="refused", seconds=round(time.time() - t0, 1))
        sys.exit("refusing to write: " + "; ".join(probs))
    state["last_point"] = new_hist[-1]["t"]
    write_state(**state, result="written", seconds=round(time.time() - t0, 1))
    strip = lambda d: {k: v for k, v in (d or {}).items() if k != "generated"}  # noqa: E731
    if old and strip(old) == strip(doc) and new_hist == hist:
        print("donations.json unchanged")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    history.write_text(json.dumps(new_hist, indent=1) + "\n", encoding="utf-8")
    d, g = doc["donations"], doc["goals"]
    print(f"wrote {out.name}: {d['donors_with_reviews']} donors with reviews, {d['reviews_unique']:,} unique reviews "
          f"({g['pct_of_dataset_reviews']}% of the 10k dataset) at {doc['inventory_run']}, "
          f"{len(points)} new history points; {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

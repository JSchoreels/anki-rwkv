"""Flag sustained, rapid repetitions for human review (DQ09). CPU only, public training rows only."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import training_exclusion as dq  # noqa: E402

SPLIT = ROOT / "artifacts/full-run/run-8k-20261013/run.json"
SPLIT_SHA256 = "f206cf340bee2dbcaf6f4f610ca3df148730ce9eec1a25e13878d403d0f39404"
WINDOWS = (100_000, 50_000, 10_000)
GRADES = ("Again", "Hard", "Good", "Easy")


def merge(ranges):
    """Union of sorted or unsorted half-open windows, counting each review once."""
    out = []
    for start, stop in sorted(ranges):
        if out and start <= out[-1][1]:
            start, stop = out[-1][0], max(stop, out[-1][1])
            out.pop()
        out.append((int(start), int(stop)))
    return out


def scan(rating, duration, windows=WINDOWS):
    """One history in review order. Missing and zero durations stay in the denominator."""
    rating = np.asarray(rating)
    duration = np.asarray(duration, dtype=float)
    if rating.ndim != 1 or rating.shape != duration.shape or not np.isin(rating, [1, 2, 3, 4]).all():
        raise ValueError("Expected one duration per rating, with ratings from 1 to 4")
    if any(w < 5 or w % 5 for w in windows):
        raise ValueError("Window sizes must be positive multiples of five")
    n = len(rating)
    if n < min(windows):
        return {}
    fast = (duration > 0) & (duration <= 1000)
    prefix = [np.cumsum(np.r_[False, mask], dtype=np.int64)
              for mask in [rating == g for g in range(1, 5)] + [fast]]
    result = {}
    for w in windows:
        if n < w:
            continue
        # Always include the last full window, even when it falls between strides.
        starts = np.r_[np.arange(0, n - w, w // 5), n - w]
        counts = [c[starts + w] - c[starts] for c in prefix]
        uniform = (1000 * np.maximum.reduce(counts[:4]) >= 999 * w) & (10000 * counts[0] <= w)
        hits = starts[uniform & (2 * counts[4] > w)]
        result[w] = {"rating_only": bool(uniform.any()),
                     "fast_90": bool((uniform & (10 * counts[4] >= 9 * w)).any()),
                     "intervals": merge(zip(hits, hits + w))}
    return result


def describe(rating, duration, days, start, stop):
    """Report one-based inclusive positions. These are inspection bounds, never a deletion rule."""
    if stop <= start:
        return None
    r, d, day = (col[start:stop] for col in (rating, duration, days))
    valid = d[np.isfinite(d) & (d > 0)]
    return {"first": start + 1, "last": stop, "reviews": stop - start,
            "ratings": dict(zip(GRADES, np.bincount(r, minlength=5)[1:].tolist())),
            "active_days": int(np.unique(day).size), "span_days": int(day[-1] - day[0]) + 1,
            "valid_durations": len(valid), "within_second": int((valid <= 1000).sum()),
            "median_ms": float(np.median(valid)) if len(valid) else None}


def evidence(rating, duration, days, results):
    ranges = [(a, b, w) for w, entry in results.items() for a, b in entry["intervals"]]
    output = []
    for start, stop in merge((a, b) for a, b, _ in ranges):
        def part(a, b):
            return describe(rating, duration, days, max(a, 0), min(b, len(rating)))

        output.append({"windows": sorted({w for a, b, w in ranges if a < stop and b > start}, reverse=True),
                       "before": part(start - 10000, start), "flag": part(start, stop),
                       "after": part(stop, stop + 10000)})
    return output


def gap_stats(original, timed, start, stop):
    """Compare the same events across exports even when neighbouring rows swap order."""
    def values(table, name):
        return table[name].slice(start, stop - start).to_numpy()

    def identities(table):
        ids = values(table, "__index_level_0__")
        order = np.argsort(ids, kind="stable")
        return ids[order], values(table, "rating")[order], values(table, "duration")[order]

    left, right = identities(original), identities(timed)
    if (len(left[0]) != stop - start or np.unique(left[0]).size != len(left[0])
            or any(not np.array_equal(a, b) for a, b in zip(left, right))):
        return None
    duration = values(timed, "duration")
    gaps = np.diff(values(timed, "review_time") + duration)
    return {"gap_ms_p25_p50_p75": np.percentile(gaps, [25, 50, 75]).tolist(),
            "nonpositive_gaps": int((gaps <= 0).sum()),
            "whole_second_durations": int(((duration > 0) & (duration % 1000 == 0)).sum())}


def add_timing(view, queue):
    """Load timestamps only for the public training histories already flagged by this run."""
    revision = "93a7e8242690022d75943f67943901f81c556b0e"
    other = view.parent / revision
    dq.verify_view(other, revision + "+" + dq.RULE)
    for item in queue:
        rel = f"revlogs/user_id={item['user']}/data.parquet"
        keys = ["__index_level_0__", "rating", "duration"]
        original = pq.ParquetFile(view / rel).read(columns=keys, use_threads=False)
        timed = pq.ParquetFile(other / rel).read(columns=keys + ["review_time"], use_threads=False)
        for segment in item["segments"]:
            f = segment["flag"]
            f["timing"] = gap_stats(original, timed, f["first"] - 1, f["last"])
    return revision + "+" + dq.RULE


def public_inputs():
    # A changed split needs review before opening any histories.
    if dq.sha256(SPLIT) != SPLIT_SHA256:
        raise ValueError("Unexpected public split")
    cfg = dq.read_json(SPLIT)
    users = cfg["train_users"]
    heldout = set(cfg["validation_users"] + cfg["final_test_users"])
    if len(set(users)) != len(users) or len(users) != 8000 or heldout.intersection(users) or dq.USER not in users:
        raise ValueError("Expected 8,000 disjoint public training histories")
    view = ROOT / "artifacts/training-data" / dq.RULE / cfg["dataset_revision"]
    revision = cfg["dataset_revision"] + "+" + dq.RULE
    receipt = dq.verify_view(view, revision)
    counts = {u: receipt["retained"] if u == dq.USER else cfg["review_counts"][str(u)] for u in users}
    return view, revision, counts


def review():
    view, revision, counts = public_inputs()
    totals = {w: dict(eligible=0, rating_only=0, flagged=0, fast_90=0, reviews=0, other_reviews=0)
              for w in WINDOWS}
    queue = []
    for user, size in counts.items():
        if size < min(WINDOWS):
            continue
        source = pq.ParquetFile(view / f"revlogs/user_id={user}/data.parquet")
        if source.metadata.num_rows != size:
            raise ValueError("Public training count mismatch")
        table = source.read(columns=["rating", "duration"], use_threads=False)
        rating, duration = (table[k].to_numpy() for k in ("rating", "duration"))
        results = scan(rating, duration)
        for w, entry in results.items():
            row = totals[w]
            row["eligible"] += 1
            row["rating_only"] += entry["rating_only"]
            row["fast_90"] += entry["fast_90"]
            row["flagged"] += bool(entry["intervals"])
            covered = sum(b - a for a, b in entry["intervals"])
            row["reviews"] += covered
            if user != dq.USER:
                row["other_reviews"] += covered
        if any(entry["intervals"] for entry in results.values()):
            days = source.read(columns=["day_offset"], use_threads=False)["day_offset"].to_numpy()
            if np.any(days[1:] < days[:-1]):
                raise ValueError("Public history out of order")
            segments = evidence(rating, duration, days, results)
            queue.append({"user": user, "size": size, "segments": segments,
                          "reviews": sum(s["flag"]["reviews"] for s in segments), "screens": results})
    queue.sort(key=lambda item: -item["reviews"])
    summary = {"split_sha256": SPLIT_SHA256, "dataset_revision": revision,
               "training_histories": len(counts), "training_reviews": sum(counts.values()),
               "windows": totals, "unique_histories": len(queue),
               "unique_reviews": sum(item["reviews"] for item in queue)}
    return summary, queue


def report(summary, queue):
    lines = ["# Public training histories for human review (DQ09)", "",
             f"Of {summary['training_histories']:,} training histories, {len(queue)} have at least one flag. "
             f"The merged windows cover {summary['unique_reviews']:,} reviews. No reviews were removed by this screen.",
             "", "A flag means at least 99.9% of one rating, at most 0.01% Again and more than half of all "
             "durations between 1 and 1,000 ms. Windows overlap by 80%. The last full window is always included. "
             "The ranges below merge all window sizes. They give a reviewer context and do not establish automation.",
             "", "Positions are one-based and inclusive within each filtered history. The surrounding columns show "
             "the most frequent rating and its share in up to 10,000 reviews on either side. See review.json for "
             "each window size, timing coverage and the full rating breakdown.", "",
             "Median duration uses positive times. Gap shows the 25th, 50th and 75th percentiles of the time between "
             "successive answers in milliseconds when both exports match on source indices, ratings and durations. "
             "A dash means no verified timestamps. Whole seconds shows the share of positive, whole-second durations "
             "among all reviews in the interval. Coarse clocks can make fast runs look unusually regular.", "",
             "| Public history | Review range | Largest window | Active days | Before | In range | Again | Median duration | Within 1 s | Gap (ms) | Whole seconds | After |",
             "|---:|---:|---:|---:|---|---|---:|---:|---:|---|---:|---|"]

    def dominant(stats):
        if not stats:
            return "—"
        grade = max(stats["ratings"], key=stats["ratings"].get)
        return f"{grade} {stats['ratings'][grade] / stats['reviews']:.3%}"

    for item in queue:
        for segment in item["segments"]:
            f = segment["flag"]
            timing = f.get("timing")
            gaps = " / ".join(f"{p:g}" for p in timing["gap_ms_p25_p50_p75"]) if timing else "—"
            rounded = f"{timing['whole_second_durations'] / f['reviews']:.1%}" if timing else "—"
            lines.append(f"| {item['user']} | {f['first']:,}–{f['last']:,} | {max(segment['windows']):,} | "
                         f"{f['active_days']:,} | {dominant(segment['before'])} | {dominant(f)} | "
                         f"{f['ratings']['Again']:,} | {f['median_ms']:g} ms | "
                         f"{f['within_second'] / f['reviews']:.1%} | {gaps} | {rounded} | {dominant(segment['after'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="dq09", help="New local folder name under artifacts/data")
    parser.add_argument("--timing", action="store_true", help="Cross-check flagged intervals on the timestamped export")
    args = parser.parse_args()
    name = args.out
    if not name or Path(name).name != name or name in (".", ".."):
        parser.error("Use a single folder name")
    folder = ROOT / "artifacts/data" / name
    if folder.exists():
        parser.error("Use a fresh output folder")
    summary, queue = review()
    if args.timing:
        summary["timing_revision"] = add_timing(public_inputs()[0], queue)
    markdown = report(summary, queue)
    folder.mkdir(parents=True)
    (folder / "review.json").write_text(json.dumps({"summary": summary, "histories": queue}, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    (folder / "review.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(summary, indent=2))

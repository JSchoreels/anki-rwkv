"""DQ10. Read-only session and repeated-rating screen. Never emit per-donor records."""
from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import review_anomalies as rapid, training_exclusion as dq  # noqa: E402

MINUTE = 60_000
HOUR = 60 * MINUTE
BREAKS = (30, 10, 5)
MIN_GROUP = 5
# Lower inclusive boundaries. The last bin is always open.
BINS = {
    "longest": [0, .5, 1, 2, 4, 6, 8, 12, 24],
    "frequency": [0, 1, 2, 5, 10, 25, 50, 100],
    "speed": [0, 1, 5, 10, 25, 50, 75, 90],
    "dominance": [0, 50, 60, 70, 80, 90, 95, 99, 99.9],
}


def session_spans(answer, duration, pause):
    """Elapsed time from first show to final answer, split at a gap >= pause minutes."""
    # Long-running timers must not create hours of artificial study or bridge separate sessions.
    valid = (duration > 0) & (duration < pause * MINUTE)
    show = answer - np.where(valid, duration, 0)
    starts = np.r_[0, np.flatnonzero(show[1:] - answer[:-1] >= pause * MINUTE) + 1]
    return answer[np.r_[starts[1:] - 1, len(answer) - 1]] - show[starts]


def measure(answer, duration, rating, flags):
    if not len(answer) or not (len(answer) == len(duration) == len(rating)):
        raise ValueError("Missing or unequal review columns")
    if np.any(answer[1:] < answer[:-1]):
        # Show-time exports can have neighbouring answers out of order.
        order = np.argsort(answer, kind="stable")
        answer, duration = answer[order], duration[order]
    n = len(answer)
    result = dict(reviews=n, rapid=bool(flags), windows=flags,
                  speed=100 * np.count_nonzero((duration > 0) & (duration <= 1000)) / n,
                  dominance=100 * np.bincount(rating, minlength=5)[1:].max() / n)
    for pause in BREAKS:
        spans = session_spans(answer, duration, pause)
        result[pause] = dict(longest=float(spans.max() / HOUR), sessions=len(spans),
                             frequency=int((spans >= 4 * HOUR).sum()))
    return result


def public_rows(report, flags):
    _, revision, counts = rapid.public_inputs()
    if report["summary"]["dataset_revision"] != revision or report["summary"]["split_sha256"] != rapid.SPLIT_SHA256:
        raise ValueError("DQ09 report does not match the filtered public split")
    source = report["summary"]["timing_revision"]
    view = ROOT / "artifacts/training-data" / dq.RULE / source.split("+")[0]
    dq.verify_view(view, source)
    windows = {item["user"]: {int(w) for w, entry in item["screens"].items() if entry["intervals"]}
               for item in report["histories"]}
    if not windows.keys() <= counts.keys() or len(windows) != report["summary"]["unique_histories"]:
        raise ValueError("Unexpected public review flags")
    for user, size in counts.items():
        file = pq.ParquetFile(view / f"revlogs/user_id={user}/data.parquet")
        table = file.read(columns=["review_time", "duration", "rating"], use_threads=False)
        if len(table) != size or any(c.null_count for c in table.columns):
            raise ValueError("Timestamped export is incomplete")
        time, duration, grade = (col.to_numpy() for col in table.columns)
        row = measure(time + duration, duration, grade, windows.get(user, set()))
        if row["rapid"] or row[30]["frequency"]:
            flags.append(dict(user=user, rapid=row["rapid"], long=bool(row[30]["frequency"])))
        yield row


def campaign_inputs(cache, cutoff):
    """Reuse the inventory's current conformed file metadata and pair links, without running a refresh."""
    from scripts import donations_incremental as inc, publish_donations_page as pub

    snapshot = dq.read_json(cache / "index.json")
    if snapshot["version"] != inc.CACHE_VERSION:
        raise ValueError("Unrecognised inventory schema")
    cols = []
    for item in inc.scan([pub.DEFAULT_FOLDERS[0]]):
        if item["arrival"] >= cutoff:
            continue
        meta = snapshot["files"].get(item["fkey"])
        if not meta or meta["source"] != "campaign" or meta["arrival"] != item["arrival"]:
            raise ValueError("Wait for a complete campaign inventory")
        for k, sub in enumerate(meta["subs"]):
            if "error" in sub["row"]:
                raise ValueError("Unreadable campaign input")
            cols.append(dict(sub, ckey=f"{item['fkey']}:{k}", source="campaign"))
    with np.load(cache / "pairs.npz", allow_pickle=False) as pairs:
        keys = pairs["universe"].tolist()
        if not {c["ckey"] for c in cols}.issubset(keys):
            raise ValueError("Incomplete campaign group links")
        links = {(keys[i], keys[j]): (int(shared), bool(win))
                 for i, j, shared, win in zip(pairs["ia"], pairs["ib"], pairs["sh"], pairs["win"], strict=True)}
    groups = inc.group_cols(cols, links)[0]
    return cols, [g for g in groups if any(cols[i]["n"] for i in g)]


def campaign_events(cache, cols, members):
    from scripts import donations_incremental as inc, review_dedup as rd

    priority = sorted(members, key=lambda i: (-cols[i]["n"], i))
    key = inc._group_key("d", cols, priority)
    path = cache / "groups" / f"{key}.cross.npy"
    if path.exists():
        meta = dq.read_json(path.with_suffix("").with_suffix(".json"))
        if meta["ckeys"] != [cols[i]["ckey"] for i in priority]:
            raise ValueError("Stale group membership")
        events = np.load(path, allow_pickle=False)
        if events.dtype != rd.CROSS_DT or len(events) != meta["dedup"]["kept"]:
            raise ValueError("Invalid cached event array")
        return events
    # Some all-source groups also contain partner files. Rebuild only their campaign side in memory.
    parts = []
    for i in priority:
        if cols[i]["n"]:
            fkey, k = cols[i]["ckey"].split(":")
            part = np.load(cache / "files" / fkey / f"{k}.ev.npy", allow_pickle=False)
            if len(part) != cols[i]["n"] or part.dtype != rd.EVENT_DT:
                raise ValueError("Invalid campaign event array")
            parts.append(part)
    events, _ = rd.donor_union(parts)
    copies, near = rd.within_donor(events)
    return rd.cross_rows(events[~(copies | near)])


def campaign_rows(cache, cutoff):
    cols, groups = campaign_inputs(cache, cutoff)
    for members in groups:
        events = campaign_events(cache, cols, members)
        if np.any(events["id"][1:] <= events["id"][:-1]):
            raise ValueError("Expected distinct chronological answers")
        results = rapid.scan(events["ease"], events["time"])
        flags = {w for w, entry in results.items() if entry["intervals"]}
        yield measure(events["id"], events["time"], events["ease"], flags)
    after = dq.read_json(cache / "index.json")["files"]
    if any(c["ckey"].split(":")[0] not in after for c in cols):
        raise ValueError("Campaign inventory changed during the screen")


def private_counts(values, edges):
    """Combine sparse neighbouring bins on both charts so scales remain comparable."""
    hist = [np.histogram(v, bins=[*edges, np.inf])[0].tolist() for v in values]
    edges = list(edges)
    while len(edges) > 1:
        sparse = next((i for i in reversed(range(len(edges))) if min(h[i] for h in hist) < MIN_GROUP), None)
        if sparse is None:
            break
        i = max(1, sparse)
        edges.pop(i)
        for h in hist:
            h[i - 1] += h.pop(i)
    return {"lower": edges, "public": hist[0], "campaign": hist[1]}


def safe(n, total):
    return int(n) if min(n, total - n) >= MIN_GROUP else None


def totals(rows, campaign):
    n = len(rows)
    if n < MIN_GROUP:
        raise ValueError("Too few histories")
    flag = sum(r["rapid"] for r in rows)
    eligible = sum(r["reviews"] >= min(rapid.WINDOWS) for r in rows)
    out = {"histories": n, "reviews": sum(r["reviews"] for r in rows),
           "eligible": eligible, "rapid": safe(flag, eligible) if campaign else flag}
    out["windows"] = []
    for w in rapid.WINDOWS:
        eligible = sum(r["reviews"] >= w for r in rows)
        flagged = sum(w in r["windows"] for r in rows)
        out["windows"].append([w, eligible, safe(flagged, eligible) if campaign else flagged])
    out["breaks"] = {}
    for p in BREAKS:
        long = sum(r[p]["frequency"] > 0 for r in rows)
        out["breaks"][str(p)] = dict(long=safe(long, n), sessions=sum(r[p]["sessions"] for r in rows),
                                      longSessions=sum(r[p]["frequency"] for r in rows))
    return out


def summarize(public, campaign, cutoff):
    result = {"cutoff": cutoff, "public": totals(public, False), "campaign": totals(campaign, True), "bins": {}}
    result["public"]["trainingRule"] = dq.RULE
    for metric, edges in BINS.items():
        pauses = BREAKS if metric in ("longest", "frequency") else (None,)
        for pause in pauses:
            values = [[(r[pause] if pause else r)[metric] for r in group
                       if pause or r["reviews"] >= min(rapid.WINDOWS)] for group in (public, campaign)]
            result["bins"][metric + (str(pause) if pause else "")] = private_counts(values, edges)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / "AppData/Local/anki-rwkv-donations/inventory-cache")
    parser.add_argument("--report", type=Path, default=ROOT / f"artifacts/data/dq09-timing-{dq.RULE}/review.json")
    parser.add_argument("--out", default=f"dq10-{dq.RULE}")
    args = parser.parse_args()
    dest = ROOT / "artifacts/data" / args.out
    if not args.out or dest.resolve().parent != (ROOT / "artifacts/data").resolve() or dest.exists():
        parser.error("Choose a fresh local folder name")
    cutoff = dq.read_json(ROOT / "pages/data/donations.json")["inventory_run"]
    ts = int(datetime.fromisoformat(cutoff).timestamp() * 1000)
    flags = []
    screened = dq.read_json(args.report)
    public = list(public_rows(screened, flags))
    print(f"Checked {len(public)} public training histories", flush=True)
    campaign = list(campaign_rows(args.cache, ts))
    report = summarize(public, campaign, cutoff)
    report["public"]["intervals"] = sum(len(h["segments"]) for h in screened["histories"])
    report["public"]["covered"] = screened["summary"]["unique_reviews"]
    dest.mkdir(parents=True)
    (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (dest / "public-flags.json").write_text(json.dumps({"publicFlags": flags}) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("public", "campaign")}))


if __name__ == "__main__":
    main()

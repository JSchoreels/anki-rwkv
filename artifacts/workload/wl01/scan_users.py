"""WL01 step 1: per-user inventory of the SM-2 era (review_time before 2022-09-01 UTC).

Writes one aggregate-per-user CSV (no raw rows): counts, span, study-day share, state mix.
Usage: python scan_users.py --data <anki-revlogs-10k> --out scan.csv --workers 8
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF_MS = 1661990400000  # 2022-09-01 00:00 UTC


def scan(args):
    root, user = args
    path = Path(root) / "revlogs" / f"user_id={user}" / "data.parquet"
    try:
        d = pd.read_parquet(path, columns=["card_id", "day_offset", "state", "review_time"])
    except Exception as exc:  # noqa: BLE001
        return {"user": user, "error": str(exc)[:80]}
    pre = d[d.review_time < CUTOFF_MS]
    row = {"user": user, "rows_total": len(d), "rows_pre": len(pre),
           "first_ms": int(d.review_time.min()) if len(d) else -1,
           "last_ms": int(d.review_time.max()) if len(d) else -1}
    if len(pre):
        days = pre.day_offset.to_numpy()
        row.update(span_days=int(days.max() - days.min() + 1), study_days=int(np.unique(days).size),
                   cards_intro=int((pre.state == 0).sum()), review_rows=int((pre.state == 2).sum()),
                   state4=int((pre.state == 4).sum()), state5p=int((pre.state >= 5).sum()),
                   cards_post=int(np.isin(pre.card_id.unique(), d.card_id[d.review_time >= CUTOFF_MS].unique()).sum()))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    users = sorted(int(p.name.split("=")[1]) for p in (Path(a.data) / "revlogs").iterdir())
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(scan, [(a.data, u) for u in users], chunksize=20))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("DONE", len(rows))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()

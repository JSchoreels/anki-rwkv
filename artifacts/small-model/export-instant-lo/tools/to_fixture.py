"""npz test vectors of a next-family package -> the fork's fixture `<key>-vectors.json.gz`.

The schema of the fork's `qt/tools/rwkv_sm40_vectors.py --intervals` (as `sm130io-vectors.json.gz`: a list of users
{name, sweep, rows}; per row features, ids, skip, elapsed, fp32, int8, interval) plus, per row, the raw values the
runtime needs to rebuild the six session inputs (SM179) itself: show_millis, duration_millis, ease.
Synthetic users only (no dataset row): refuses an npz without the synthetic `source` marker or a user below 900000.

usage: python to_fixture.py <package dir> <output .json.gz> [--limit 500]
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()
    users = []
    for path in sorted((args.package / "testvectors").glob("user_*.npz")):
        data = dict(np.load(path, allow_pickle=False))
        assert int(data["user"]) >= 900_000 and "synthetic" in str(data["source"]), path
        n = len(data["features"])
        count = n if args.limit == 0 else min(args.limit, n)
        rows = []
        for i in range(count):
            rows.append({
                "features": data["features"][i].tolist(),
                "ids": [int(data[f"id_{s}"][i]) for s in ("card_id", "deck_id", "note_id", "preset_id", "user_id")],
                "skip": bool(data["skip"][i]),
                "elapsed": float(data["label_elapsed_seconds"][i]),
                "fp32": [float(data["fp32_p_imm"][i]), *data["fp32_p_rating"][i].tolist(),
                         float(data["fp32_p_curve"][i]), *data["fp32_p_curve_sweep"][i].tolist()],
                "int8": [float(data["int8_p_imm"][i]), *data["int8_p_rating"][i].tolist(),
                         float(data["int8_p_curve"][i]), *data["int8_p_curve_sweep"][i].tolist()],
                "interval": [float(data["raw_elapsed_seconds"][i]), float(data["raw_elapsed_days"][i])],
                "show_millis": int(data["show_millis"][i]),
                "duration_millis": int(data["duration_millis"][i]),
                "ease": int(data["ease"][i]),
            })
        users.append({"name": path.name, "sweep": data["sweep_seconds"].tolist(), "rows": rows})
        print(f"{path.name}: {n} rows, kept {count}")
    blob = json.dumps(users, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(blob, mtime=0))
    print(f"wrote {args.output}: {sum(len(u['rows']) for u in users)} rows, {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

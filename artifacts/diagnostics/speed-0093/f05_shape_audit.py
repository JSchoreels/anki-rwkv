"""F05 on the production path (speed-0093): CPU-only exact-shape audit of the Tiny two-head session cool-down batches.

Prepares, on the CPU and with the production preparation code of the run tree, the first N users of SM183's
pass-2 cool-down order (wt/sm179-run/artifacts/small-model/sm183-th-ses-p2, options from its decay.json) and records
the exact hierarchical shape key that F05's DynamicGraphs caches on (scripts/gpu_r01_graphs.shape_keys). Counts
distinct keys and second-use hits (DynamicGraphs admission rule), unbounded and with the default one-graph limit.

  cd C:/Users/jonat/workspace/wt/speed-run
  SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour python -X utf8 <this file> --users 150 --out <json>
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

CODE = Path(os.environ.get("SPEED_RUN", "C:/Users/jonat/workspace/wt/speed-run")).resolve()
SRC = Path("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-th-ses-p2")


def main():
    ap = ArgumentParser()
    ap.add_argument("--users", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    decay = json.loads((SRC / "decay.json").read_text())
    protocol = json.loads((SRC / "protocol.json").read_text())
    os.environ["GPU_BATCH1_DATA_PATH"] = protocol["dataset_path"]
    import torch
    torch.set_num_threads(1)
    from rwkv import extra_inputs
    assert extra_inputs.MODE == "session", extra_inputs.MODE
    from scripts import gpu_batch1
    gpu_batch1.DATA = Path(protocol["dataset_path"])
    from scripts.gpu_r01_staging import training_batches
    from scripts.gpu_r01_graphs import shape_keys, second_use_hits
    options = dict(decay["options"])
    span = options.get("batch_chunks", 1) * options.get("chunk_reviews", 128)
    rows = protocol["rows"][:a.users]
    seed = options.get("training_seed", 2025)
    records, started = [], time.perf_counter()
    with ThreadPoolExecutor(2) as pool:
        for row, item in training_batches(rows, span, seed, pool, options, depth=2):
            batch = item.batch
            h, full = shape_keys(batch)
            records.append({"user_id": row["user_id"], "offset": int(item.offset), "reviews": int(item.reviews),
                            "hierarchy_key": repr(h), "full_key": repr(full),
                            "splits": [len(g) for g in batch.sub_gather_lens]})
    summary = {"users": len(rows), "updates": len(records), "span": span, "options_source": str(SRC / "decay.json"),
               "code_tree": str(CODE), "elapsed_seconds": round(time.perf_counter() - started, 1)}
    for label in ("hierarchy_key", "full_key"):
        keys = [r[label] for r in records]
        c = Counter(keys)
        summary[label] = {"distinct": len(c), "updates_with_repeated_key": sum(1 for k in keys if c[k] > 1),
                          "second_use_hits_unbounded": second_use_hits(keys)[0],
                          "second_use_hits_limit1": second_use_hits(keys, 1)[0]}
    full = [r for r in records if r["reviews"] == span]
    summary["full_window_updates"] = len(full)
    summary["full_window_distinct_hierarchy_keys"] = len({r["hierarchy_key"] for r in full})
    for r in records:
        r.pop("full_key")
        r["hierarchy_key"] = r["hierarchy_key"][:200]
    Path(a.out).write_text(json.dumps({"summary": summary, "records": records}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

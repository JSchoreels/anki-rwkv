"""SM193 scale constants: python sm193_stats.py  ->  stats-sm193.json (run BEFORE the constants go into the run tree).

(mean, std) of each transformed SM193 value (ln(1 + seconds) clock gaps after the 5-minute hiding, ln(1 + seconds)
successful intervals, ln(1 + distinct days)) over the rows where it exists, on the first 200 users of the trainer's
seed-2025 shuffle of the gate training pool (training users only), each user's first 81,920 loader rows (the
trainer's cap), after the deleted-card transform ("neighbour"), as the trainer loads them.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.update({"SM179_INPUTS": "session", "SM193_INPUTS": "clock", "RWKV_NO_JIT": "1"})
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm193_common as C  # noqa: E402

N_USERS = 200
COLS = ["sm193_note_gap", "sm193_deck_gap", "sm193_preset_gap", "sm193_last_ok", "sm193_max_ok", "sm193_days"]


def one(user):
    C.setup(C.R)
    import numpy as np
    from scripts import compress_common as cc
    from scripts import sm31_inputs, sm71_leak
    from rwkv import extra_inputs as xi
    data = cc.data_path()
    frame = sm31_inputs.load_frame(data, user, "e2s-query")
    frame, _ = sm71_leak.neutralise(frame, "neighbour", data, user)
    frame = frame.iloc[:C.MAX_REVIEWS]
    show = frame[xi.SM193_SHOW].to_numpy().astype(np.int64)
    dur = frame["duration"].to_numpy().astype(np.int64)
    v = xi.clock_values(show, dur, {n: frame[c].to_numpy() for n, c in xi.SM193_ENTITIES})
    v.update(xi.hist_values(show, dur, frame["card_id"].to_numpy(), frame["rating"].to_numpy(),
                            frame["day_offset"].to_numpy()))
    out = {"rows": len(frame)}
    for c in COLS:
        x = v[c][~np.isnan(v[c])]
        out[c] = [int(len(x)), float(x.sum()), float((x * x).sum())]
    for c in ("sm193_note_new", "sm193_deck_new", "sm193_preset_new", "sm193_ok_none"):
        out[c] = int(v[c].sum())
    return user, out


def main():
    users = C.gate_users()[:N_USERS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = dict(ex.map(one, users))
    import math
    rows = sum(r["rows"] for r in res.values())
    out = {"users": users, "rows": rows, "scale": {}, "flag_share": {}}
    for c in COLS:
        n = sum(r[c][0] for r in res.values())
        s = sum(r[c][1] for r in res.values())
        q = sum(r[c][2] for r in res.values())
        mean = s / n
        out["scale"][c] = [round(mean, 4), round(math.sqrt(q / n - mean * mean), 4)]
        out["flag_share"][c + " exists"] = round(n / rows, 4)
    for c in ("sm193_note_new", "sm193_deck_new", "sm193_preset_new", "sm193_ok_none"):
        out["flag_share"][c] = round(sum(r[c] for r in res.values()) / rows, 4)
    out["seconds"] = round(time.time() - t0)
    (C.HERE / "stats-sm193.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("rows", "scale", "flag_share", "seconds")}, indent=1))


if __name__ == "__main__":
    main()

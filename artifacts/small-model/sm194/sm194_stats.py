"""SM194 scale constants: python sm194_stats.py  ->  stats-sm194.json (run BEFORE the constants go into the run tree).

(mean, std) of each transformed SM194 value (ln(1 + seconds) creation delay, ln(1 + ms) note gap, ln(count),
ln(1 + rank)) over the rows where it exists, on the first 200 users of the trainer's seed-2025 shuffle of the gate
training pool (training users only), each user's first 81,920 loader rows (the trainer's cap), after the deleted-card
transform ("neighbour"), as the trainer loads them. Also the flag shares and the shares on deleted versus existing cards.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.update({"SM179_INPUTS": "session", "SM194_INPUTS": "create", "RWKV_NO_JIT": "1"})
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm194_common as C  # noqa: E402

N_USERS = 200
SCALED = ["sm194_first_delay", "sm194_batch_gap", "sm194_sib_n", "sm194_sib_rank"]
FLAGS = ["sm194_card_bad", "sm194_batch", "sm194_sib_trust"]


def one(user):
    C.setup(C.R)
    import numpy as np
    from rwkv import extra_inputs as xi
    frame = C.frame_of(user).iloc[:C.MAX_REVIEWS]
    meta = xi._SM194_META[int(user)]
    args = (frame[xi.SM193_SHOW].to_numpy(), frame[xi.SM194_CARD].to_numpy(), frame[xi.SM194_NOTE].to_numpy(),
            frame["card_id"].to_numpy(), meta)
    v = xi.sm194_values(*args, mode="create")
    v.update(xi.sm194_values(*args, mode="sib"))
    deleted = np.isnan(frame[xi.SM194_NOTE].to_numpy())
    out = {"rows": len(frame), "deleted_rows": int(deleted.sum())}
    sn = np.asarray(v["sm194_sib_n"], float)
    out["multi_card_rows_existing"] = int(((sn > 0) & ~deleted).sum())
    for c in SCALED:
        x = np.asarray(v[c], float)
        x = x[~np.isnan(x)]
        out[c] = [int(len(x)), float(x.sum()), float((x * x).sum())]
    for c in FLAGS:
        f = np.asarray(v[c])
        out[c] = [int(f[~deleted].sum()), int(f[deleted].sum())]
    first = frame.groupby("card_id").cumcount().to_numpy() == 0
    fd = np.asarray(v["sm194_first_delay"], float)
    out["first_reviews"] = int(first.sum())
    out["first_reviews_created_lt_1h"] = int((first & (fd < math.log1p(3600))).sum())
    return user, out


def main():
    users = C.gate_users()[:N_USERS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = dict(ex.map(one, users))
    rows = sum(r["rows"] for r in res.values())
    dele = sum(r["deleted_rows"] for r in res.values())
    out = {"users": users, "rows": rows, "deleted_rows": dele, "scale": {}, "share_present": {}, "flag_share": {}}
    for c in SCALED:
        n = sum(r[c][0] for r in res.values())
        s = sum(r[c][1] for r in res.values())
        q = sum(r[c][2] for r in res.values())
        mean = s / n
        out["scale"][c] = [round(mean, 4), round(math.sqrt(q / n - mean * mean), 4)]
        out["share_present"][c] = round(n / rows, 4)
    for c in FLAGS:
        e = sum(r[c][0] for r in res.values())
        d = sum(r[c][1] for r in res.values())
        out["flag_share"][c] = {"all": round((e + d) / rows, 4), "existing": round(e / (rows - dele), 4),
                                "deleted": round(d / dele, 4) if dele else None}
    out["multi_card_share_existing"] = round(sum(r["multi_card_rows_existing"] for r in res.values()) / (rows - dele), 4)
    fr = sum(r["first_reviews"] for r in res.values())
    out["first_reviews"] = fr
    out["first_reviews_created_lt_1h_share"] = round(sum(r["first_reviews_created_lt_1h"] for r in res.values()) / fr, 4)
    out["seconds"] = round(time.time() - t0)
    (C.HERE / "stats-sm194.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in out if k != "users"}, indent=1))


if __name__ == "__main__":
    main()

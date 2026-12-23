"""CPU checks of the nearby-cards input (SM244). Usage: check_inputs.py <tree> [dump file]; run with SM179_INPUTS set or unset."""
import hashlib, os, sys, time
from pathlib import Path
TREE = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(TREE)); os.chdir(TREE)
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); os.environ["SM179_TIME_DATA"] = str(ROOT / "data/anki-revlogs-10k"); os.environ["RWKV_DELETED_CARDS"] = "neighbour"
import numpy as np, pandas as pd
from rwkv import data_processing as dp, extra_inputs as ex
data = ROOT / "data/anki-revlogs-10k-original-20261011"; USERS = (3922, 1178, 1783, 2098)
sha = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
base = [c for c in dp.CARD_FEATURE_COLUMNS if c not in ex.COLUMNS]; print("mode", ex.MODE or "unset", "columns", len(dp.CARD_FEATURE_COLUMNS))
for u in USERS:
    f = dp.get_rwkv_data(data, u); g = dp.add_queries(f, [])if False else f
    line = f"user {u} rows {len(f)} base columns {sha(f[base].to_numpy(float))}"
    if ex.MODE == "nearby":
        show, dur = ex._time_frame(data, u); c, r = f.card_id.to_numpy(), f.rating.to_numpy(); end = show + dur
        t = time.perf_counter(); v = ex.nearby_values(c, show, dur, r); ms = 1000 * (time.perf_counter() - t)
        assert all(np.array_equal(f[k].to_numpy(), v[k]) for k in ex.NEARBY)
        rng = np.random.default_rng(u); some = np.unique(np.r_[0, 1, 2, len(f) - 1, rng.integers(0, len(f), 400)])
        for k in some:                                             # slow independent version
            past = {}
            for j in range(k): past[c[j]] = j
            past.pop(c[k], None); lo = sorted((x for x in past if x < c[k]), reverse=True)[:2]; hi = sorted(x for x in past if x > c[k])[:2]
            want = dict.fromkeys(ex.NEARBY, 0)
            for side in (lo, hi):
                for rank, card in enumerate(side):
                    j = past[card]; h = max(show[k] - end[j], 0) / 3600000; s = 1 if r[j] > 1 else -1
                    name = "near1h" if rank == 0 and h < 1 else "near1d" if rank == 0 and h < 24 else "next1h" if rank == 1 and h < 1 else None
                    if name: want[f"sm244_{name}"] += s; want[f"sm244_{name}_n"] += 1
            assert all(v[q][k] == want[q] for q in ex.NEARBY), (u, k)
        cut = len(f) // 2; w = ex.nearby_values(c[:cut], show[:cut], dur[:cut], r[:cut]); assert all(np.array_equal(w[q], v[q][:cut]) for q in ex.NEARBY)
        line += f" | {len(some)} rows match the slow version, no later row used, {ms:.0f} ms | mean {[round(float(v[q].mean()), 3) for q in ex.NEARBY]}"
    print(line, flush=True)

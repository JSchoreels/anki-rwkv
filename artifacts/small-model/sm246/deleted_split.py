"""SM246, exploratory (not in design.md): the public users' result split by whether the reviewed card still exists. Aggregates only."""
import sys; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
EV = Path("C:/Users/jonat/workspace/wt/sm246-run/work/eval"); D = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011"); SEEDS = [s for s in ("2025", "2026") if (Path(__file__).parent / f"gpu/eval-s{s}.done").exists()]
def ll(p, y): p = np.clip(p.astype(float), 1e-5, 1 - 1e-5); return -np.where(y > 0, np.log(p), np.log1p(-p))
def one(u):
    r = pd.read_parquet(D / f"revlogs/user_id={u}/data.parquet", columns=["card_id", "rating"]); c = D / f"cards/user_id={u}/data.parquet"; kind = np.full(len(r), 2) if not c.exists() else np.where(np.isin(r["card_id"], pd.read_parquet(c, columns=["card_id"])["card_id"]), 0, 1); out = np.zeros((3, 3))
    for s in SEEDS:
        with np.load(EV / f"s{s}/public/{u}.npz") as z:
            k = kind[z["th"] - 1]; assert ((r["rating"].to_numpy()[z["th"] - 1] > 1) == (z["y"] > 0)).all(); a, b = ll(z["donated" + s], z["y"]), ll(z["public" + s], z["y"])
        for i, m in enumerate((k == 0, k == 1, k == 2)): out[i] += m.sum(), a[m].sum(), b[m].sum()
    return out
if __name__ == "__main__":
    us = [int(f.stem) for f in (EV / "s2025/public").glob("*.npz")]
    with ProcessPoolExecutor(6) as ex: A = np.array(list(ex.map(one, us, chunksize=8)))
    for i, n in enumerate(("cards that still exist", "cards deleted since", "users without a card list")):
        x = A[:, i][A[:, i, 0] > 0]; j = np.random.default_rng(0).integers(0, len(x), (5000, len(x))); d = 100 * (x[j, 1].sum(1) / x[j, 2].sum(1) - 1)
        print(f"{n}: {len(x)} users, share of reviews {x[:, 0].sum() / A[:, :, 0].sum():.3f}, donated vs public {100 * (x[:, 1].sum() / x[:, 2].sum() - 1):+.3f}% [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")

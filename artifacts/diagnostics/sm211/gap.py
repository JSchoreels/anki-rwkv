"""Full curve (base + ahead residual, what we score) vs base-only curve (what the fork ships) for the Big models.
Uses the model-internal per-user sums in the scorer rows (curve_log_loss, curve_raw_log_loss, curve_labels), and the
benchmark ahead LogLoss (the published curve number) for reference. Paired user bootstrap, 2,000 draws, seed 0."""
import json, sys
import numpy as np

def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" not in r or "curve_raw_log_loss" not in r:
            continue
        rows.setdefault(r["label"], {})[r["user_id"]] = r
    return rows

def report(name, rows_by_user, users=None):
    users = sorted(users or rows_by_user)
    n = np.array([rows_by_user[u]["curve_labels"] for u in users], float)
    full = np.array([rows_by_user[u]["curve_log_loss"] for u in users]) * n
    raw = np.array([rows_by_user[u]["curve_raw_log_loss"] for u in users]) * n
    bsize = np.array([rows_by_user[u]["benchmark"]["ahead"]["size"] for u in users], float)
    bll = np.array([rows_by_user[u]["benchmark"]["ahead"]["LogLoss"] for u in users]) * bsize
    rng = np.random.default_rng(0)
    rel = []
    for _ in range(2000):
        idx = rng.integers(0, len(users), len(users))
        rel.append(raw[idx].sum() / full[idx].sum() - 1)
    rel = np.array(rel) * 100
    point = (raw.sum() / full.sum() - 1) * 100
    worse = int(((raw / n) > (full / n)).sum())
    print(f"{name}: {len(users)} users, {int(n.sum()):,} internal curve labels, benchmark rows {int(bsize.sum()):,}")
    print(f"   internal full {full.sum()/n.sum():.6f}  base-only {raw.sum()/n.sum():.6f}  "
          f"base-only vs full {point:+.3f}% [{np.percentile(rel,2.5):+.3f}, {np.percentile(rel,97.5):+.3f}]  "
          f"users where base-only is worse {worse}/{len(users)}")
    print(f"   benchmark (published) curve LogLoss {bll.sum()/bsize.sum():.6f}")
    return dict(users=len(users), full=full.sum()/n.sum(), raw=raw.sum()/n.sum(), rel=point,
                lo=float(np.percentile(rel, 2.5)), hi=float(np.percentile(rel, 97.5)),
                bench=bll.sum()/bsize.sum())

out = {}
for path in sys.argv[1:]:
    print("==", path.split("/")[-1].split("\\")[-1])
    rows = load(path)
    common = set.intersection(*(set(v) for v in rows.values()))
    for label, by_user in rows.items():
        out[path.split("/")[-1] + ":" + label] = report(label, by_user, common)
json.dump(out, open(sys.argv[1].rsplit("/", 1)[0] + "/gap.json", "w"), indent=1)

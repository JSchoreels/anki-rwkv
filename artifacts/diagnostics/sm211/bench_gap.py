"""Benchmark-row (published curve metric) gap: the fork's base-only curve (CPU rows, residual zeroed) vs the scored
curve with residual (GPU rows of the SM187 screen, label sm91s2-big-release), same users, same REF label, show-time."""
import json, sys
import numpy as np

def rows(paths, prefix):
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "benchmark" in r and r["label"].startswith(prefix):
                out[r["user_id"]] = r
    return out

raw = rows(sys.argv[2:], "rel/")
full = rows([sys.argv[1]], "sm91s2-big-release/")
users = sorted(set(raw) & set(full))
size = np.array([full[u]["benchmark"]["ahead"]["size"] for u in users], float)
assert all(raw[u]["benchmark"]["ahead"]["size"] == full[u]["benchmark"]["ahead"]["size"] for u in users)
f = np.array([full[u]["benchmark"]["ahead"]["LogLoss"] for u in users]) * size
r = np.array([raw[u]["benchmark"]["ahead"]["LogLoss"] for u in users]) * size
n = np.array([full[u]["curve_labels"] for u in users], float)
fa = np.array([full[u]["curve_log_loss"] for u in users]) * n
ra = np.array([full[u]["curve_raw_log_loss"] for u in users]) * n
ri = np.array([raw[u]["benchmark"]["instant"]["LogLoss"] for u in users]); fi = np.array([full[u]["benchmark"]["instant"]["LogLoss"] for u in users])
chk = max(abs(raw[u]["curve_log_loss"] - full[u]["curve_raw_log_loss"]) for u in users)
rng = np.random.default_rng(0)
def boot(a, b):
    v = []
    for _ in range(2000):
        ix = rng.integers(0, len(users), len(users))
        v.append((a[ix].sum() / b[ix].sum() - 1) * 100)
    return (a.sum() / b.sum() - 1) * 100, np.percentile(v, 2.5), np.percentile(v, 97.5)
print(f"{len(users)} users, {int(size.sum()):,} benchmark reviews, users' reviews max "
      f"{max(full[u]['reviews'] for u in users):,}")
print("benchmark: with residual %.6f, app (base only) %.6f, app vs scored %+.3f%% [%+.3f, %+.3f]" %
      ((f.sum() / size.sum(), r.sum() / size.sum()) + boot(r, f)))
print("same users, all curve labels: app vs scored %+.3f%% [%+.3f, %+.3f]" % boot(ra, fa))
print(f"checks: CPU all-label raw curve vs GPU curve_raw max abs {chk:.2e}; instant LogLoss max abs diff {np.abs(ri - fi).max():.2e}")

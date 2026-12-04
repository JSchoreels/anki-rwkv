"""Grade order in training (SM201): how often the four answer buttons' intervals break order, computed as the fork does.

Used by scripts/small_model_heldout.py when SM201_GRADE_PROBES=<N> (probes per user) and SM201_GRADE_OUT=<folder> are
set (unset = the scorer is unchanged): every scored user gets N what-if probe rows (scripts/sm201_probes.py, SM33's
draw), the model's head outputs are captured (expertium models: head_and_out_variant), and for each probed review the
four grade curves R_g(t) = sum_i w_i (1 + t / S_i)^(-d_i) (the GRU curve head; no ahead residual, as the fork) give:

  * the fork's intervals at desired retention 0.90 and max interval 36,500 days (the app defaults), WITHOUT the grade
    order pooling (enforce_grade_order = false: each grade's own crossing) and WITH it (the default: PAVA on the four
    margins R_g(t) - target at every point of the search grid), unrounded and displayed (ceil, clamp 1..max);
    rslib/src/rwkv/engine.rs unrounded_intervals_for_answer_curves / crossings_on_grid / pava_non_decreasing /
    interval_search_days / clamped_interval_days (vectorised port of SM33's scripts/sm33_grade_order.py; the CPU proof
    compares it with a scalar float32 port of the Rust code);
  * the same at 0.80 and 0.95 (report);
  * the curve order at every point of the fork's search grid (61 times from 1 s to 36,500 days): per adjacent pair,
    R_g(t) > R_{g+1}(t) (report: "many horizons", most of them not training horizons).

Per user the scorer writes <out>/<label>/<user>.npz with the probed reviews' curve parameters only (the GPU ticket does
not wait for the interval math); `compute` (CPU, can run beside later GPU tickets) adds <user>.iv.npz with the
per-review intervals, and `report` computes what is missing.
  python scripts/sm201_measure.py compute --out <folder> --label <label>
  python scripts/sm201_measure.py report --out <folder> --label <label> [--users-file f]  -> JSON on stdout
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

SECONDS_PER_DAY = 86400.0
MAX_DAYS = 36500
TARGETS = (0.80, 0.90, 0.95)
MAIN_TARGET = 0.90
FORK_SUB_DAY = np.array([1.0 / 86400, 1.0 / 1440, 5.0 / 1440, 10.0 / 1440, 20.0 / 1440, 30.0 / 1440, 1.0 / 24,
                         2.0 / 24, 3.0 / 24, 4.0 / 24, 6.0 / 24, 8.0 / 24, 12.0 / 24, 16.0 / 24, 20.0 / 24])


def interval_search_days(max_days=MAX_DAYS):
    if max_days <= 30:
        return list(range(1, max_days + 1))
    days = list(range(1, 31))
    day = 45
    while day < max_days:
        days.append(day)
        day = int(np.float32(day) * np.float32(1.5))
    days.append(max_days)
    return days


def fork_grid(max_days=MAX_DAYS):
    return np.concatenate([FORK_SUB_DAY, np.array(interval_search_days(max_days), dtype=np.float64)])


# ---------------------------------------------------------------- curve math (float64)
def curve(w, s_raw, d_raw, days):
    """R(t) for params [..., N] at days [...] (broadcast): variant_model.gru_forgetting_curve."""
    s = np.exp(np.clip(s_raw, -25, 25))
    d = np.exp(np.clip(d_raw, -25, 25))
    t = np.maximum(1.0, np.asarray(days) * SECONDS_PER_DAY)[..., None]
    r = np.sum(w * np.exp(-d * np.log1p(t / (1e-7 + s))), axis=-1)
    return 1e-5 + (1 - 2e-5) * r


def pava4(v):
    """Isotonic (non-decreasing) regression along the last axis (length 4, equal weights): max-min formula = PAVA."""
    c = np.concatenate([np.zeros(v.shape[:-1] + (1,)), np.cumsum(v, axis=-1)], axis=-1)
    out = np.empty_like(v)
    for i in range(4):
        best = None
        for j in range(i + 1):
            low = None
            for k in range(i, 4):
                m = (c[..., k + 1] - c[..., j]) / (k + 1 - j)
                low = m if low is None else np.minimum(low, m)
            best = low if best is None else np.maximum(best, low)
        out[..., i] = best
    return out


def fork_intervals(params, target, pool, iters=50, max_days=MAX_DAYS):
    """The fork's unrounded intervals [n, 4] for the four grade curves, params = (w, s, d) each [n, 4, N]; pool = the
    grade-order correction (PAVA of the margins at each time point). Without pooling each grade is its own curve."""
    w, s, d = params
    grid = fork_grid(max_days)
    n = w.shape[0]

    def margins(days):  # days [n, 4] (grade i's time) -> margins [n, 4] (grade i's margin at days[:, i])
        if not pool:
            return curve(w, s, d, days) - target
        r = curve(w[:, None, :, :], s[:, None, :, :], d[:, None, :, :], days[:, :, None])  # [n, i, g]
        m = pava4(r - target)
        return m[:, np.arange(4), np.arange(4)]

    rg = curve(w[:, None, :, :], s[:, None, :, :], d[:, None, :, :], grid[None, :, None])  # [n, G, 4]
    mg = pava4(rg - target) if pool else rg - target
    hit = mg <= 0
    any_hit = hit.any(axis=1)
    first = hit.argmax(axis=1)  # [n, 4]
    hi = grid[first]
    lo = np.where(first > 0, grid[np.maximum(first - 1, 0)], 0.0)
    exact = margins(lo) <= 0      # the fork returns the grid point itself when the low end is not above the target
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = margins(mid) > 0
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    out = np.where(exact, grid[first], hi)
    out = np.where(any_hit, np.minimum(out, max_days), float(max_days))
    assert out.shape == (n, 4)
    return out


def displayed(days, max_days=MAX_DAYS):
    return np.clip(np.ceil(np.asarray(days, dtype=np.float64)), 1, max_days)


def broken(x):
    """[n] True where x [n, 4] is not non-decreasing along the grades."""
    return np.any(np.diff(x, axis=1) < 0, axis=1)


def per_review(pw, ps, pd_):
    """Per-review arrays for params [n, 4, N] (float64)."""
    params = (pw, ps, pd_)
    out = {}
    for target in TARGETS:
        key = f"{int(round(target * 100))}"
        raw = fork_intervals(params, target, pool=False)
        pooled = fork_intervals(params, target, pool=True)
        out[f"raw_{key}"] = raw.astype(np.float32)
        out[f"pooled_{key}"] = pooled.astype(np.float32)
    grid = fork_grid()
    r = curve(pw[:, None, :, :], ps[:, None, :, :], pd_[:, None, :, :], grid[None, :, None])   # [n, G, 4]
    out["curve_inverted"] = (np.diff(r, axis=2) < 0).transpose(0, 2, 1)                          # [n, 3 pairs, G]
    return out


# ---------------------------------------------------------------- scorer hooks
STASH = {}


def install_capture(model):
    """Keep the last head outputs (w, s_raw, d_raw) of `model` (instance-level wrap; the model must run eagerly)."""
    if not getattr(model, "gru_on", False):
        raise SystemExit("SM201 measure: expertium models with the GRU curve head only")
    original = model.head_and_out_variant

    def head_and_out_variant(x):
        out = original(x)
        STASH[id(model)] = (out[1].detach(), out[4].detach(), out[5].detach())
        return out
    model.head_and_out_variant = head_and_out_variant


def record(model, user, label, labels, reviews, folder):
    """Write <folder>/<label>/<user>.npz from the captured outputs of the last evaluation and the batch labels."""
    from scripts.sm201_probes import probe_rows
    w, s, d = STASH.pop(id(model))
    rows, real = probe_rows(labels)
    n_curves = w.shape[-1]
    take = lambda x: x.reshape(-1, n_curves).float().cpu().numpy()[rows]   # [n, 4, N] (the heads' float32)
    params = np.concatenate([take(w), take(s), take(d)], -1)
    out = Path(folder) / safe(label)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{user}.tmp.npz"
    np.savez(tmp, reviews=np.int64(reviews), probes=np.int64(len(rows)), params=params)
    os.replace(tmp, out / f"{user}.npz")
    (out / f"{user}.iv.npz").unlink(missing_ok=True)
    return len(rows)


def intervals(path):
    """The per-review arrays of one user's params file (cached in <user>.iv.npz)."""
    path = Path(path)
    cache = path.with_name(path.stem + ".iv.npz")
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}
    head = {"reviews": int(z["reviews"]), "probes": int(z["probes"])}
    if cache.exists():
        try:
            with np.load(cache) as f:
                return {**head, **{k: f[k] for k in f.files}}
        except (OSError, ValueError):   # being replaced by a concurrent `compute`: recompute here
            pass
    params = z["params"].astype(np.float64)
    n = params.shape[-1] // 3
    arrays = per_review(params[..., :n], params[..., n:2 * n], params[..., 2 * n:]) if len(params) else {}
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, cache)
    except OSError:   # Windows: the cache is open in another process; the arrays are returned uncached
        Path(tmp).unlink(missing_ok=True)
    return {**head, **arrays}


def safe(label):
    return label.replace("/", "_").replace("@", "_").replace("+", "_")


# ---------------------------------------------------------------- report
def rates(z):
    """Per-user shares for one npz (dict of arrays)."""
    res = {}
    for target in TARGETS:
        key = f"{int(round(target * 100))}"
        raw, pooled = z[f"raw_{key}"].astype(np.float64), z[f"pooled_{key}"].astype(np.float64)
        rd, pdisp = displayed(raw), displayed(pooled)
        res[f"display_broken_{key}"] = float(broken(rd).mean())               # without the app's pooling
        res[f"shown_broken_{key}"] = float(broken(pdisp).mean())              # with it (0 by construction)
        res[f"pool_changed_any_{key}"] = float(np.any(rd != pdisp, axis=1).mean())
        res[f"pool_changed_good_{key}"] = float((rd[:, 2] != pdisp[:, 2]).mean())
        res[f"raw_broken_{key}"] = float(broken(raw).mean())                  # unrounded
    inv = z["curve_inverted"]
    res["curve_inverted_any"] = float(inv.any(axis=(1, 2)).mean())
    res["curve_inverted_by_time"] = inv.any(axis=1).mean(axis=0).tolist()    # [G]
    return res


def summarize(folder, label, users=None):
    d = Path(folder) / safe(label)
    files = sorted((f for f in d.glob("*.npz") if f.stem.isdigit()), key=lambda p: int(p.stem))
    per = {}
    for f in files:
        u = int(f.stem)
        if users is not None and u not in users:
            continue
        z = intervals(f)
        if z["probes"] == 0:
            continue
        per[u] = {"reviews": z["reviews"], "probes": z["probes"], **rates(z)}
    return per


def weighted(per, key):
    w = np.array([v["reviews"] for v in per.values()], dtype=np.float64)
    x = np.array([v[key] for v in per.values()], dtype=np.float64)
    return float(np.sum(w * x) / np.sum(w)) if len(w) else None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--users-file", default="")
    c = sub.add_parser("compute")
    c.add_argument("--out", required=True)
    c.add_argument("--label", required=True)
    args = ap.parse_args()
    if args.cmd == "compute":
        d = Path(args.out) / safe(args.label)
        files = [f for f in d.glob("*.npz") if f.stem.isdigit()]
        for f in files:
            intervals(f)
        print(json.dumps({"label": args.label, "users": len(files)}))
        return 0
    users = set(json.loads(Path(args.users_file).read_text())["users"]) if args.users_file else None
    per = summarize(args.out, args.label, users)
    keys = [k for k in next(iter(per.values())) if k not in ("reviews", "probes", "curve_inverted_by_time")] if per else []
    print(json.dumps({"users": len(per), "probes": sum(v["probes"] for v in per.values()),
                      **{k: weighted(per, k) for k in keys}}, indent=1))


if __name__ == "__main__":
    sys.exit(main())

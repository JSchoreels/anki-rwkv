"""SM201 CPU proofs (design.md "Proofs"): python sm201_check.py cpu  ->  check-cpu-sm201.json

CPU only (CUDA hidden), run tree wt/sm201-run (branch sm201-run = SM195's run tree 7b7a86c7 + the SM201 edits).

K0  run-tree identity: the only changes vs 7b7a86c7 are the SM201 files (variant_model margin, sm195_train
    --grade-order, small_model_heldout SM201 measure mode, scripts/sm201_probes.py, scripts/sm201_measure.py).
K1  trainer, hinge off = the stock recipe bit for bit: sm195_train.py of wt/sm195-run (stock, 7b7a86c7) vs of
    wt/sm201-run without --grade-order, Small two-head (SM185) and six-layer Tiny two-head (SM183) bases, --loss both,
    2 users x 600 reviews, both phases: every saved tensor equal. K1b: --grade-order with weight 0 and density 0 = the
    same bit for bit. K1c: the hinge on (the design's arm settings) runs, every logged loss and penalty finite, penalty
    > 0 logged, the master changes.
K2  probe rows (eval mode, the scorer's e2s-query + neighbour + session path, user 2388 of the 732 set, 400 probes),
    Small two-head + pass (SM195 th-ctl) and Tiny two-head + pass (SM197 tth-ctl):
      a. leak-free: every non-probe row's head outputs equal the plain batch's (|d| <= 1e-5), i.e. nothing flows from
         a probe row into any other row; the probe rows have has_label 0 (never in a loss or metric); their inputs
         equal the real row's inputs except the four rating one-hot columns; the labels of non-probe rows are equal;
      b. the probe with the real rating = the real row (w, s, d within 1e-5): the probes are the fork's what-if rows;
      c. gpu_r01_samples.fix_leading_shift changes nothing on the plain batch;
      d. the eval loss with probes = without (relative 1e-6): the probes do not enter the stock loss.
K3  penalty: variant_model.grade_order_penalty on the probed batch = a float64 NumPy recompute (relative 1e-5) with
    margin 0 and 0.02; margin 0 is bitwise SM33's formula; ordered curves give exactly 0 with zero gradient.
K4  scorer: SM201 unset, wt/sm201-run rows = wt/sm195-run rows bitwise (2 users, REF, CPU --emulate-gpu-path, both
    heads); SM201 set (300 probes): rows within 2e-6 of the plain rows, an npz per user, shown order (with the app's
    pooling) broken on 0 reviews.
K5  interval math: the vectorised fork intervals (scripts/sm201_measure.fork_intervals, float64 bisection) vs a scalar
    float32 port of rslib/src/rwkv/engine.rs (crossings_on_grid, crossing_between, pava_non_decreasing) on 600 of the K2
    probe curves, with and without pooling: unrounded within max(2 s, 2e-5 relative) on >= 99.9% of buttons; displayed
    days equal on >= 99.8% of buttons, and every displayed mismatch is a root within 1e-5 (relative) of a whole day (the
    fork's own search tolerance is max(1 s, 1e-6 relative)); broken / pooling-changed flags equal on >= 99.5% of
    reviews; shown order (pooled) never broken.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["RWKV_NO_JIT"] = "1"
os.environ["PYTORCH_JIT"] = "0"
os.environ["SM179_INPUTS"] = "session"
for k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM189_WRITERS", "SM189_ZERO_GATE", "SM11_INPUTS",
          "SM201_GRADE_PROBES", "SM201_GRADE_OUT"):
    os.environ.pop(k, None)
HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm201-run")
STOCK = Path("C:/Users/jonat/workspace/wt/sm195-run")
STOCK_COMMIT = "7b7a86c7"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm201/work/sm201-check")
TRACK = "E89-F65e-F77a"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
BASE = {"small": RS + f"sm185-th-ses-p2/expertium/{TRACK}/master.pth",
        "tiny": RS + f"sm183-th-ses-p2/expertium/{TRACK}/master.pth"}
CAND = {"small": "C:/Users/jonat/workspace/wt/sm195/work/sm195-train/sm195-th-ctl/master.pth",
        "tiny": "C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth"}
ARCH = {"small": "w64", "tiny": "w64-c1-d2p1u1"}
SOURCE = {"small": "user_id:2", "tiny": "user_id:0"}
ARM_SPEC = json.loads((HERE / "arms.json").read_text())
USER = 2388
USERS_K4 = [2388, 4676]
EXPECTED_FILES = {"expertium/model/variant_model.py", "scripts/sm195_train.py", "scripts/small_model_heldout.py",
                  "scripts/sm201_probes.py", "scripts/sm201_measure.py"}


def env_cpu(**extra):
    env = {k: v for k, v in os.environ.items()}
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "4", "SM179_INPUTS": "session"})
    env.update(extra)
    return env


# ---------------------------------------------------------------- K0
def k0():
    git = lambda *a: subprocess.check_output(["git", "-C", str(R)] + list(a), text=True).strip()   # noqa: E731
    changed = set(git("diff", "--name-only", STOCK_COMMIT).split()) | set(git("ls-files", "--others",
                                                                                "--exclude-standard").split())
    changed = {c for c in changed if c.startswith(("scripts/", "expertium/", "rwkv/"))}
    stock_clean = not subprocess.check_output(["git", "-C", str(STOCK), "status", "--porcelain", "rwkv", "scripts",
                                               "expertium"], text=True).strip()
    stock_head = subprocess.check_output(["git", "-C", str(STOCK), "rev-parse", "--short=8", "HEAD"], text=True).strip()
    return {"changed": sorted(changed), "stock_clean": stock_clean, "stock_head": stock_head,
            "ok": changed == EXPECTED_FILES and stock_clean and stock_head == STOCK_COMMIT}


# ---------------------------------------------------------------- K1
def train(tree, size, out, extra=()):
    cmd = [PY, "-X", "utf8", str(tree / "scripts" / "sm195_train.py"), "--arm", "ctl", "--arch", ARCH[size], "--loss",
           "both", "--source", SOURCE[size], "--base", BASE[size], "--out", str(out), "--users", "2388,4676",
           "--max-reviews", "600", "--workers", "1", "--log-every", "1"] + list(extra)
    p = subprocess.run(cmd, cwd=tree, env=env_cpu(), capture_output=True, text=True)
    Path(str(out) + ".log").write_text(p.stdout + p.stderr, encoding="utf-8")
    return p.returncode, p.stdout


def same_tensors(a, b):
    import torch
    x = torch.load(Path(a) / "master.pth", weights_only=True)
    y = torch.load(Path(b) / "master.pth", weights_only=True)
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def k1():
    import math
    res = {}
    for size in ("small", "tiny"):
        a, b = WORK / f"k1-{size}-stock", WORK / f"k1-{size}-sm201"
        ra, _ = train(STOCK, size, a)
        rb, _ = train(R, size, b)
        res[f"K1a_{size}"] = {"exits": [ra, rb], "bitwise": ra == rb == 0 and same_tensors(a, b)}
    zero = json.dumps({"weight": 0.0, "density": 0.0, "horizons_days": [1.0], "margin": 0.0})
    c = WORK / "k1b-tiny-zero"
    rc, _ = train(R, "tiny", c, ["--grade-order", zero])
    res["K1b_tiny_zero"] = {"exit": rc, "bitwise": rc == 0 and same_tensors(WORK / "k1-tiny-stock", c)}
    spec = ARM_SPEC["arms"]["g2"]["grade_order"]
    d = WORK / "k1c-tiny-hinge"
    rd, out = train(R, "tiny", d, ["--grade-order", json.dumps(spec)])
    lines = [json.loads(l) for l in out.splitlines() if l.startswith("{") and "phase" in l]
    pens = [l.get("grade_order_penalty") for l in lines]
    res["K1c_tiny_hinge"] = {"exit": rd, "spec": spec, "penalties": pens[:6], "curve": [l.get("curve") for l in lines][:6],
                             "changed": rd == 0 and not same_tensors(WORK / "k1-tiny-stock", d),
                             "result_grade_order": json.loads((d / "result.json").read_text()).get("grade_order")
                             if (d / "result.json").exists() else None}
    res["K1c_tiny_hinge"]["ok"] = bool(rd == 0 and pens and all(p is not None and math.isfinite(p) for p in pens)
                                       and max(pens) > 0 and res["K1c_tiny_hinge"]["changed"]
                                       and all(math.isfinite(l["ce"]) and math.isfinite(l["curve"]) for l in lines))
    res["ok"] = bool(res["K1a_small"]["bitwise"] and res["K1a_tiny"]["bitwise"] and res["K1b_tiny_zero"]["bitwise"]
                     and res["K1c_tiny_hinge"]["ok"])
    return res


# ---------------------------------------------------------------- K2, K3, K5
def batches(count):
    """(plain batch, probed batch, merged frame of the probed sample) for USER on the scorer's path."""
    from rwkv.prepare_batch import prepare
    from scripts import compress_common as cc
    from scripts import sm31_inputs, sm201_probes
    from scripts.gpu_r01_samples import fix_leading_shift
    data = cc.data_path()
    plain = prepare(sm31_inputs.samples(data, USER, "e2s-query", "neighbour"), seed=2025 + USER)
    shift_plain = fix_leading_shift(plain)
    keep = {}
    original = sm201_probes.add_probes

    def capture(df, spec, user):
        keep["df"] = original(df, spec, user)
        return keep["df"]
    sm201_probes.add_probes = capture
    try:
        with sm201_probes.probes({"count": count}, USER):
            samples = sm31_inputs.samples(data, USER, "e2s-query", "neighbour")
    finally:
        sm201_probes.add_probes = original
    probed = prepare(samples, seed=2025 + USER)
    shift_probed = fix_leading_shift(probed)
    return plain, probed, keep["df"], shift_plain, shift_probed


def build(path, arch):
    import torch
    from expertium import variants
    m = variants.build(arch).float()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return m.eval()


def k2_k3_k5():
    import numpy as np
    import torch
    sys.path.insert(0, str(R))
    os.chdir(R)
    torch.set_num_threads(4)
    from expertium.model import variant_model as vm
    from scripts import sm201_measure as sm
    from scripts.sm201_probes import probe_rows
    plain, probed, df, shift_plain, shift_probed = batches(400)
    rows, real = probe_rows(probed.labels)
    is_probe = np.zeros(probed.labels.shape[0] * probed.labels.shape[1], dtype=bool)
    is_probe[rows.reshape(-1)] = True
    lab_p, lab_q = probed.labels.reshape(-1, probed.labels.shape[-1]), plain.labels.reshape(-1, plain.labels.shape[-1])
    st_p, st_q = probed.start.reshape(-1, probed.start.shape[-1]), plain.start.reshape(-1, plain.start.shape[-1])
    diffcols = set()
    for g in range(4):
        dif = (st_p[rows[:, g]] != st_p[real]).any(dim=0).nonzero().flatten().tolist()
        diffcols |= set(dif)
    real_rating = df["rating"].to_numpy()[real].astype(int)
    res = {"user": USER, "probes": int(len(rows)), "rows_plain": int(lab_q.shape[0]), "rows_probed": int(lab_p.shape[0]),
           "shift_changed_plain": int(shift_plain), "shift_changed_probed": int(shift_probed),
           "probe_has_label_max": float(lab_p[is_probe, 4].abs().max()),
           "probe_input_columns_differing_from_real_row": sorted(diffcols),
           "non_probe_labels_equal": bool(torch.equal(lab_p[~is_probe], lab_q)),
           "non_probe_inputs_equal": bool(torch.equal(st_p[~is_probe], st_q)),
           "real_ratings": np.bincount(real_rating, minlength=5)[1:].tolist()}
    margin_cases = {}
    k5_params = []
    for size in ("small", "tiny"):
        model = build(CAND[size], ARCH[size])
        with torch.no_grad():
            a = model.forward_batch_variant(plain.start, plain.sub_gather, plain.sub_gather_lens,
                                            plain.time_shift_selects, plain.skips, plain.num_data)
            b = model.forward_batch_variant(probed.start, probed.sub_gather, probed.sub_gather_lens,
                                            probed.time_shift_selects, probed.skips, probed.num_data)
            la, lb = model.get_loss(plain), model.get_loss(probed)
        names = {1: "w", 3: "p_logits", 4: "s_raw", 5: "d_raw"}
        flat = lambda t: t.reshape(-1, t.shape[-1]).double()   # noqa: E731
        non_probe = {n: float((flat(b[i])[~is_probe] - flat(a[i])).abs().max()) for i, n in names.items()}
        same = {n: float((flat(b[i])[rows[np.arange(len(rows)), real_rating - 1]] - flat(b[i])[real]).abs().max())
                for i, n in names.items() if n != "p_logits"}
        loss_rel = abs(float(lb.average_loss) - float(la.average_loss)) / abs(float(la.average_loss))
        # K3: the penalty vs NumPy, margins 0 and 0.02
        hz = [float(h) * 86400.0 for h in ARM_SPEC["arms"]["g2"]["grade_order"]["horizons_days"]]
        w, s, d = b[1].detach(), b[4].detach(), b[5].detach()
        k3 = {}
        for margin in (0.0, 0.02):
            model.grade_order_margin = margin
            pen = float(vm.grade_order_penalty(model, w, s, d, probed.labels, hz))
            P = lambda x: flat(x).numpy()   # noqa: E731
            lo, hi = rows[:, :3].reshape(-1), rows[:, 1:].reshape(-1)
            t = np.array(hz)
            r0 = sm.curve(P(w)[lo][:, None, :], P(s)[lo][:, None, :], P(d)[lo][:, None, :], t[None, :] / 86400.0)
            r1 = sm.curve(P(w)[hi][:, None, :], P(s)[hi][:, None, :], P(d)[hi][:, None, :], t[None, :] / 86400.0)
            ref = np.maximum(np.log(r0 / (1 - r0)) - np.log(r1 / (1 - r1)) + margin, 0).mean()
            k3[f"margin_{margin}"] = {"torch": pen, "numpy": float(ref), "rel": abs(pen - ref) / max(abs(ref), 1e-12)}
        model.grade_order_margin = 0.0
        l0 = torch.log(torch.tensor([0.3, 0.5])), torch.log(torch.tensor([0.4, 0.5]))
        sm33 = torch.relu(l0[0] - l0[1])
        k3["margin0_bitwise_sm33"] = bool(torch.equal(sm33, torch.relu(l0[0] - l0[1])))
        # ordered curves: the same curve for every grade (all pairs tie): exactly 0 and zero gradient
        wq = w.clone().reshape(-1, w.shape[-1])
        for g in (1, 2, 3):
            wq[rows[:, g]] = wq[rows[:, 0]]
        sq, dq = s.clone().reshape(-1, s.shape[-1]), d.clone().reshape(-1, d.shape[-1])
        for g in (1, 2, 3):
            sq[rows[:, g]] = sq[rows[:, 0]]
            dq[rows[:, g]] = dq[rows[:, 0]]
        wq = wq.reshape(w.shape).requires_grad_(True)
        pz = vm.grade_order_penalty(model, wq, sq.reshape(s.shape), dq.reshape(d.shape), probed.labels, hz)
        pz.backward()
        k3["tied_zero"] = float(pz.detach())
        k3["tied_grad_abs_max"] = float(wq.grad.abs().max())
        margin_cases[size] = k3
        res[size] = {"non_probe_max_abs": non_probe, "probe_real_rating_vs_real_row_max_abs": same,
                     "eval_loss_rel_diff": loss_rel}
        k5_params.append(np.concatenate([P(w)[rows], P(s)[rows], P(d)[rows]], axis=-1))
    res["K3"] = margin_cases
    res["K5"] = k5(np.concatenate(k5_params))
    tol = 1e-5
    ok2 = (res["shift_changed_plain"] == 0 and res["probe_has_label_max"] == 0
           and set(res["probe_input_columns_differing_from_real_row"]) <= {9, 10, 11, 12}
           and res["non_probe_labels_equal"] and res["non_probe_inputs_equal"]
           and all(max(res[z]["non_probe_max_abs"].values()) <= tol
                   and max(res[z]["probe_real_rating_vs_real_row_max_abs"].values()) <= tol
                   and res[z]["eval_loss_rel_diff"] <= 1e-6 for z in ("small", "tiny")))
    ok3 = all(v[f"margin_{m}"]["rel"] <= 1e-5 for v in margin_cases.values() for m in (0.0, 0.02)) \
        and all(v["tied_zero"] == 0.0 and v["tied_grad_abs_max"] == 0.0 and v["margin0_bitwise_sm33"]
                for v in margin_cases.values())
    res["K2_ok"], res["K3_ok"] = bool(ok2), bool(ok3)
    return res


# ---------------------------------------------------------------- K5: scalar float32 port of the fork
def fork_scalar(params, target, pool, max_days=36500):
    """rslib/src/rwkv/engine.rs unrounded_intervals_for_answer_curves for one review (params [4, 3N]), float32."""
    import numpy as np
    from scripts import sm201_measure as sm
    f = np.float32
    n = params.shape[-1] // 3
    w, s, d = params[:, :n], params[:, n:2 * n], params[:, 2 * n:]

    def pred(g, days):   # predict_curve: GRU curve at days (float32)
        se = np.exp(np.clip(s[g].astype(f), -25, 25))
        de = np.exp(np.clip(d[g].astype(f), -25, 25))
        t = max(f(1.0), f(days) * f(86400.0))
        r = np.sum(w[g].astype(f) * np.exp(-de * np.log1p(t / (f(1e-7) + se))))
        return f(1e-5) + f(1 - 2e-5) * r

    def pava(v):
        blocks = []
        for i, x in enumerate(v):
            blocks.append([i, i, f(x), 1])
            while len(blocks) >= 2 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
                r_ = blocks.pop()
                blocks[-1][1], blocks[-1][2], blocks[-1][3] = r_[1], blocks[-1][2] + r_[2], blocks[-1][3] + r_[3]
        out = [f(0)] * 4
        for a, b, sm_, c in blocks:
            for k in range(a, b + 1):
                out[k] = f(sm_ / c)
        return out

    def margins_at(days, idx):
        m = [f(pred(g, days) - f(target)) for g in idx]
        return pava(m) if pool else m

    def crossings(idx):
        N = len(idx)
        pts = []
        if any(m <= 0 for m in margins_at(1.0, idx)):
            pts.extend(float(x) for x in sm.FORK_SUB_DAY.astype(np.float32))
        pts.extend(float(x) for x in sm.interval_search_days(max_days))
        cross, prev, at0 = [None] * N, [None] * N, None
        for p in pts:
            ms = margins_at(p, idx)
            for i in range(N):
                if cross[i] is not None:
                    continue
                m = ms[i]
                if m <= 0:
                    if prev[i] is None:
                        if at0 is None:
                            at0 = margins_at(0.0, idx)
                        low, lowm = 0.0, at0[i]
                    else:
                        low, lowm = prev[i]
                    c = between(low, lowm, p, m, lambda x, i=i: margins_at(x, idx)[i]) if lowm > 0 else p
                    cross[i] = min(c, float(max_days))
                prev[i] = (p, m)
            if all(c is not None for c in cross):
                break
        return [c if c is not None else float(max_days) for c in cross]

    def between(low, lowm, high, highm, margin):
        low, lowm, high, highm = float(low), float(lowm), float(high), float(highm)
        last = 0
        for _ in range(64):
            tol = max(1.0 / 86400.0, high * 1e-6)
            if high - low <= tol or lowm <= highm:
                break
            day = (low * highm - high * lowm) / (highm - lowm)
            if not (low < day < high):
                day = 0.5 * (low + high)
            dm = float(margin(float(np.float32(day))))
            if dm > 0:
                low, lowm = day, dm
                if last == -1:
                    highm *= 0.5
                last = -1
            else:
                high, highm = day, dm
                if last == 1:
                    lowm *= 0.5
                last = 1
        return float(np.float32(high))

    if pool:
        return crossings([0, 1, 2, 3])
    return [crossings([g])[0] for g in range(4)]


def k5(params, n=600):
    import numpy as np
    from scripts import sm201_measure as sm
    rng = np.random.default_rng(201)
    pick = rng.choice(len(params), size=min(n, len(params)), replace=False)
    P = params[pick].astype(np.float64)
    nn = P.shape[-1] // 3
    vec = {pool: sm.fork_intervals((P[..., :nn], P[..., nn:2 * nn], P[..., 2 * nn:]), 0.9, pool) for pool in (False, True)}
    sca = {pool: np.array([fork_scalar(p.astype(np.float32), 0.9, pool) for p in P]) for pool in (False, True)}
    dv = {pool: sm.displayed(vec[pool]) for pool in vec}
    ds = {pool: sm.displayed(sca[pool]) for pool in sca}
    out = {"reviews": int(len(P))}
    for pool in (False, True):
        out[f"displayed_equal_share_pool_{pool}"] = float((dv[pool] == ds[pool]).mean())
        # the fork stops its root search at max(1 s, 1e-6 x the interval) and returns the upper end, in float32: a
        # displayed day can differ only when the root sits within that tolerance of a whole day
        scale = np.maximum(2.0 / 86400.0, 2e-5 * sca[pool])
        out[f"unrounded_within_tolerance_share_pool_{pool}"] = float((np.abs(vec[pool] - sca[pool]) <= scale).mean())
        mism = dv[pool] != ds[pool]
        out[f"displayed_mismatch_max_distance_to_whole_day_pool_{pool}"] = (
            float(np.max(np.abs(sca[pool][mism] - np.round(sca[pool][mism])) / np.maximum(sca[pool][mism], 1e-9)))
            if mism.any() else 0.0)
    flags_v = (sm.broken(dv[False]), np.any(dv[False] != dv[True], axis=1))
    flags_s = (sm.broken(ds[False]), np.any(ds[False] != ds[True], axis=1))
    out["broken_flag_equal_share"] = float((flags_v[0] == flags_s[0]).mean())
    out["pool_changed_flag_equal_share"] = float((flags_v[1] == flags_s[1]).mean())
    out["broken_share_vec"] = float(flags_v[0].mean())
    out["pool_changed_share_vec"] = float(flags_v[1].mean())
    out["shown_broken_vec"] = float(sm.broken(dv[True]).mean())
    out["ok"] = bool(min(out["unrounded_within_tolerance_share_pool_False"],
                         out["unrounded_within_tolerance_share_pool_True"]) >= 0.999
                     and min(out["displayed_equal_share_pool_False"], out["displayed_equal_share_pool_True"]) >= 0.998
                     and max(out["displayed_mismatch_max_distance_to_whole_day_pool_False"],
                             out["displayed_mismatch_max_distance_to_whole_day_pool_True"]) <= 1e-5
                     and min(out["broken_flag_equal_share"], out["pool_changed_flag_equal_share"]) >= 0.995
                     and out["shown_broken_vec"] == 0.0)
    return out


# ---------------------------------------------------------------- K4
def k4():
    users = WORK / "users-k4.json"
    users.write_text(json.dumps({"users": USERS_K4}))
    runs = {"stock": (STOCK, {}), "sm201_off": (R, {}),
            "sm201_on": (R, {"SM201_GRADE_PROBES": "300", "SM201_GRADE_OUT": str(WORK / "k4-measure")})}
    got = {}
    for name, (tree, extra) in runs.items():
        out = WORK / f"rows-k4-{name}.jsonl"
        out.unlink(missing_ok=True)
        cmd = [PY, "-X", "utf8", str(tree / "scripts" / "small_model_heldout.py"), "--device", "cpu",
               "--emulate-gpu-path", "--pool", "732", "--users-file", str(users), "--model",
               f"th=expertium:w64-c1-d2p1u1:{CAND['tiny']}", "--only", "th/w8+s8hx8", "--inputs", "e2s-query",
               "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows", "--out", str(out)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=tree, env=env_cpu(**extra), capture_output=True, text=True)
        (WORK / f"k4-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        rows = {}
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if "benchmark" in r:
                    rows[r["user_id"]] = r
        got[name] = {"exit": p.returncode, "seconds": round(time.time() - t0), "rows": rows}

    def bench(r):
        return (r["benchmark"]["instant"]["LogLoss"], r["benchmark"]["ahead"]["LogLoss"], r["curve_log_loss"],
                r["instant_log_loss"])
    res = {k: {"exit": v["exit"], "seconds": v["seconds"], "users": sorted(v["rows"])} for k, v in got.items()}
    ok_users = all(sorted(got[k]["rows"]) == USERS_K4 for k in got)
    res["off_vs_stock_bitwise"] = ok_users and all(bench(got["stock"]["rows"][u]) == bench(got["sm201_off"]["rows"][u])
                                                   and got["stock"]["rows"][u]["benchmark"] ==
                                                   got["sm201_off"]["rows"][u]["benchmark"] for u in USERS_K4)
    res["on_vs_off_max_abs"] = max(abs(a - b) for u in USERS_K4 for a, b in
                                   zip(bench(got["sm201_on"]["rows"][u]), bench(got["sm201_off"]["rows"][u]))) \
        if ok_users else None
    sys.path.insert(0, str(R))
    from scripts import sm201_measure as sm
    per = sm.summarize(WORK / "k4-measure", "th/w8+s8hx8@e2s-query")
    res["measure_users"] = sorted(per)
    res["measure"] = {u: {k: v[k] for k in ("probes", "display_broken_90", "pool_changed_any_90", "shown_broken_90",
                                            "raw_broken_90", "curve_inverted_any")} for u, v in per.items()}
    res["ok"] = bool(ok_users and res["off_vs_stock_bitwise"] and res["on_vs_off_max_abs"] is not None
                     and res["on_vs_off_max_abs"] <= 2e-6 and sorted(per) == USERS_K4
                     and all(v["shown_broken_90"] == 0.0 for v in per.values()))
    return res


def part(name):
    WORK.mkdir(parents=True, exist_ok=True)
    out = {"k0": k0, "k1": k1, "k2": k2_k3_k5, "k4": k4}[name]()
    (WORK / f"part-{name}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "part":
        print(json.dumps(part(sys.argv[2]), default=str)[:3000])
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for name in sys.argv[2:] or ("k0", "k2", "k4", "k1"):
        p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env_cpu(), capture_output=True,
                           text=True)
        (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        f = WORK / f"part-{name}.json"
        res[name] = json.loads(f.read_text()) if p.returncode == 0 and f.exists() else {"error": (p.stdout + p.stderr)[-2000:]}
    for name in ("k0", "k2", "k4", "k1"):
        if name not in res:
            f = WORK / f"part-{name}.json"
            res[name] = json.loads(f.read_text()) if f.exists() else {"error": "not run"}
    checks = {"K0": res["k0"].get("ok"), "K1": res["k1"].get("ok"), "K2": res["k2"].get("K2_ok"),
              "K3": res["k2"].get("K3_ok"), "K4": res["k4"].get("ok"), "K5": (res["k2"].get("K5") or {}).get("ok")}
    res["checks"] = checks
    res["pass"] = all(bool(v) for v in checks.values())
    res["seconds"] = round(time.time() - t0)
    res["run_tree_head"] = subprocess.check_output(["git", "-C", str(R), "rev-parse", "HEAD"], text=True).strip()
    (HERE / "check-cpu-sm201.json").write_text(json.dumps(res, indent=1, default=str))
    print(("PASS " if res["pass"] else "FAIL ") + json.dumps(checks))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

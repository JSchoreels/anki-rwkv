"""SM194 CPU proofs (design.md "Proofs"): python sm194_check.py cpu  ->  check-cpu-sm194.json

CPU only (CUDA hidden). Run tree wt/sm194-run = SM193's 4ff6dd6e + the SM194 commit (rwkv/extra_inputs.py,
rwkv/data_processing.py, scripts/sm189_train.py). SM194_INPUTS / SM194_IDS64 are read at import, so every mode runs in
its own process (`worker` sub-commands); SM189's run tree wt/sm189-run is the bit-for-bit reference (read only).

  C0  run trees: sm189-run at 37b5561b without edits; sm194-run = one commit on 4ff6dd6e touching only the three files,
      clean; SM189's b-ctl training complete at 37b5561b, SM189's recipe (seed 2025), session base, checkpoint as recorded
  C1  flags off = SM189: loader batches (trainer's load_user) of 3 users (2 phase-A users at 3,000 rows, the longest
      gate user at 81,920 rows with the phase-B seed) from sm194-run with SM194_INPUTS and SM194_IDS64 unset are
      bitwise identical to sm189-run's (every tensor); the trainer's phase lists (main(), loader stubbed) are identical
      in both trees and for both arms, so the arms train on b-ctl's users in b-ctl's order (222,527,100 reviews, 5,500
      users)
  C1b flags on: removing the arm's n inserted columns (input indices 30 .. 30 + n - 1) from `start` gives the flags-off
      batch bit for bit; labels, gathers, selects identical (the arms differ only in their input columns)
  C1c DQ07 modes (scorer samples, 2 users of the 732 set with deleted cards): with SM194_IDS64=codes the stream
      structure (gathers, selects, labels) is identical to the flags-off batch and the deleted cards' placeholder notes
      get distinct ids (one per float64 note group); with notes every deleted card has its own note stream; inputs
      finite
  C2  leak-free: for 3 users and 150 random reviews k each, the arm's values of review k computed from the reviews
      0 .. k only, with review k's own rating and duration replaced by random ones, equal the full-history values
      (nothing from review k's answer or any later review enters); and they equal the values computed with the
      snapshot tables cut to creation times <= show(k) (no card or note created after the show enters); the query row
      and the update row of every review carry the same values
  C3  ranges: every scaled column finite, min / max / mean / std and flag shares on 5 users; a worked card example
  C4  model: the widened base has zero weights on the new columns and equals the base elsewhere; parameter count delta
      = n x features_fc_dim; eval logits of the widened base on an arm batch equal SM189's control-tree logits of the
      base on the flags-off batch (step 0 = base model)
  C5  trainer smoke per arm (CPU, 1 user, 600 rows, phases A and B): finishes, records SM194_INPUTS, the new-column
      weights move from 0 in phase B (trunk group)
  C6  control reuse: SM189's b-ctl rows (732 REF / T24, decisive REF) verified by sm194_report.py verify
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm194_common as C  # noqa: E402

CHK = C.WORK / "sm194-check"
LONG_USER = 6810
SESSION_N = 6
DQ07_USERS = "4,5"   # 732-set users with deleted cards (362 and 1,776 deleted cards)


def run_worker(tree, mode, task, *args, ids64=""):
    env = C.env_for(mode, ids64=ids64)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["OMP_NUM_THREADS"] = "4"
    p = subprocess.run([C.PY, "-X", "utf8", str(Path(__file__).resolve()), "worker", str(tree), task, *map(str, args)],
                       env=env, capture_output=True, text=True)
    log = CHK / f"worker-{Path(tree).name}-{mode or 'off'}{ids64}-{task}.log"
    log.write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"worker {tree} {mode} {task} failed: {(p.stdout + p.stderr)[-1500:]}")
    return p.stdout


# ------------------------------------------------------------------ workers (one process per tree / mode)
def batch_fields(b):
    flat = lambda xs: [x for sub in xs for x in sub]   # noqa: E731
    return {"num_data": b.num_data, "labels": b.labels, "label_review_th": b.label_review_th,
            "sub_gather": flat(b.sub_gather), "sub_gather_lens": b.sub_gather_lens,
            "time_shift_selects": flat(b.time_shift_selects), "skips": flat(b.skips), "start": b.start}


def w_batches(tree, out, spec):
    import torch
    T = C.setup(Path(tree))
    res = {}
    for item in spec.split(";"):
        u, cap, seed = map(int, item.split(","))
        user, batch, n = T.load_user((u, cap, seed))
        res[item] = {"n": n, **batch_fields(batch)}
    torch.save(res, out)


def w_jobs(tree, out):
    T = C.setup(Path(tree))
    jobs = []

    class _Pool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_prefetch(pool, items, depth):
        jobs.append([list(j) for j in items])
        return iter(())

    T.prefetch, T.ProcessPoolExecutor = fake_prefetch, _Pool
    sys.argv = ["sm189_train.py", "--arm", "ctl", "--base", C.BASE, "--out", str(CHK / "jobs-out"),
                "--max-reviews", str(C.MAX_REVIEWS), "--workers", "6", "--memory-fraction", "0.8", "--log-every",
                "100", "--seed", "2025"]
    T.main()
    Path(out).write_text(json.dumps(jobs))


frame_of = C.frame_of


def w_samples(tree, out, users):
    """DQ07: the scorer's full-history samples (sm31_inputs.samples, e2s-query, neighbour) and their prepared batch."""
    import torch
    C.setup(Path(tree))
    from scripts import compress_common as cc
    from scripts import sm31_inputs
    from rwkv.prepare_batch import prepare
    res = {}
    for u in map(int, users.split(",")):
        samples = sm31_inputs.samples(cc.data_path(), u, "e2s-query", "neighbour")
        s = samples[0]
        b = prepare(samples, seed=2025 + u)
        res[u] = {"ids": {k: v.clone() for k, v in s.ids.items()},
                  "note_groups": int(s.modules["note_id"].split_B.sum()), **batch_fields(b)}
    torch.save(res, out)


def meta_cut(meta, show_k, own_card, own_note):
    """The snapshot tables with only the cards and notes created <= show(k) (the card itself and its note kept)."""
    import numpy as np
    keep = (meta["card_ms"] <= show_k) | (meta["card_ms"] == own_card)
    notes = meta["notes"]
    return {"card_ms": meta["card_ms"][keep], "note_ms": meta["note_ms"][keep],
            "notes": np.unique(np.concatenate([notes[notes <= show_k], [own_note]]))}


def w_leak(tree, out, users):
    import numpy as np
    C.setup(Path(tree))
    from rwkv import extra_inputs as xi
    rng = np.random.default_rng(194)
    res = {"mode": xi.SM194_MODE, "columns": xi.SM194_COLUMNS, "users": {}}
    ok = True
    for u in map(int, users.split(",")):
        frame = frame_of(u)
        meta = xi._SM194_META[u]
        full = xi.sm194_frame_values(frame, meta)
        ks = np.sort(rng.choice(len(frame), size=min(150, len(frame)), replace=False))
        bad, bad_cut = [], []
        show = frame[xi.SM193_SHOW].to_numpy()
        cards = frame[xi.SM194_CARD].to_numpy()
        notes = frame[xi.SM194_NOTE].to_numpy()
        for k in ks:
            f = frame.iloc[:k + 1].copy()
            f.iloc[-1, f.columns.get_loc("rating")] = int(rng.integers(1, 5))
            f.iloc[-1, f.columns.get_loc("duration")] = int(rng.integers(0, 120_000))
            part = xi.sm194_frame_values(f, meta)
            own_note = cards[k] if np.isnan(notes[k]) else int(notes[k])
            cut = xi.sm194_frame_values(f, meta_cut(meta, int(show[k]), int(cards[k]), int(own_note)))
            for c in xi.SM194_COLUMNS:
                a, b, d = full[c][k], part[c][-1], cut[c][-1]
                if not ((np.isnan(a) and np.isnan(b)) or a == b):
                    bad.append([int(k), c, float(a), float(b)])
                if not ((np.isnan(a) and np.isnan(d)) or a == d):
                    bad_cut.append([int(k), c, float(a), float(d)])
        # query and update rows of the same review carry the same values (add_queries on the finished frame)
        from rwkv import data_processing as dp
        from scripts import sm31_inputs
        fin = sm31_inputs.apply_frame(frame.iloc[:3000].copy(), "e2s-query")
        with sm31_inputs.query_patch("e2s-query"):
            q = dp.add_queries(dp.add_segment_features(fin.copy()).reset_index(drop=True), [])
        qq = q[q["is_query"] == 1].set_index("review_th")[xi.SM194_COLUMNS]
        uu = q[q["is_query"] == 0].set_index("review_th")[xi.SM194_COLUMNS].reindex(qq.index)
        same_rows = bool(np.array_equal(qq.to_numpy(), uu.to_numpy()))
        res["users"][str(u)] = {"rows": len(frame), "deleted_rows": int(np.isnan(notes).sum()),
                                "checked_reviews": len(ks), "checked_deleted": int(np.isnan(notes[ks]).sum()),
                                "mismatches": bad[:5], "n_mismatch": len(bad), "cut_mismatches": bad_cut[:5],
                                "n_cut_mismatch": len(bad_cut), "query_rows": int(len(qq)),
                                "query_equals_update": same_rows}
        ok = ok and not bad and not bad_cut and same_rows and len(qq) > 0
    res["ok"] = ok
    Path(out).write_text(json.dumps(res, indent=1))


def w_ranges(tree, out, users):
    import numpy as np
    C.setup(Path(tree))
    from rwkv import extra_inputs as xi
    from scripts import sm31_inputs
    res = {"mode": xi.SM194_MODE, "users": {}}
    ok = True
    for u in map(int, users.split(",")):
        frame = frame_of(u)
        raw = xi.sm194_frame_values(frame)
        deleted = np.isnan(frame[xi.SM194_NOTE].to_numpy())
        fin = sm31_inputs.apply_frame(frame, "e2s-query")
        entry = {"rows": len(fin), "deleted_share": round(float(deleted.mean()), 4)}
        for c in xi.SM194_COLUMNS:
            v = fin[c].to_numpy().astype(float)
            finite = bool(np.isfinite(v).all())
            ok = ok and finite
            entry[c] = {"finite": finite, "min": round(float(v.min()), 3), "max": round(float(v.max()), 3),
                        "mean": round(float(v.mean()), 3), "std": round(float(v.std()), 3),
                        "mean_existing": round(float(v[~deleted].mean()), 3) if (~deleted).any() else None,
                        "mean_deleted": round(float(v[deleted].mean()), 3) if deleted.any() else None}
            if c in xi.SM194_SCALE:
                r = np.asarray(raw[c], float)
                entry[c]["share_present"] = round(float((~np.isnan(r)).mean()), 4)
            ok = ok and entry[c]["max"] < 20 and entry[c]["min"] > -20
        res["users"][str(u)] = entry
    # a worked example: the first review of the user's 8 most-reviewed cards (raw values, not z-scored)
    u0 = int(users.split(",")[0])
    frame = frame_of(u0)
    raw = xi.sm194_frame_values(frame)
    top = frame["card_id"].value_counts().index[:8]
    idx = [int(np.flatnonzero(frame["card_id"].to_numpy() == c)[0]) for c in top]
    res["example"] = {"user": u0, "rows": [
        {"review_th": int(frame["review_th"].iloc[i]), "rating": int(frame["rating"].iloc[i]),
         "deleted_card": bool(np.isnan(frame[xi.SM194_NOTE].iloc[i])),
         **{c: (None if np.isnan(float(raw[c][i])) else round(float(raw[c][i]), 3)) for c in xi.SM194_COLUMNS}}
        for i in idx]}
    res["ok"] = ok
    Path(out).write_text(json.dumps(res, indent=1))


def w_forward(tree, out, user, cap):
    import torch
    T = C.setup(Path(tree))
    from rwkv import extra_inputs as xi
    batch = T.load_user((int(user), int(cap), 2025))[1]
    master, model, _ = T.build(C.BASE, "ctl", torch.device("cpu"))
    master.eval()
    with torch.no_grad():
        logits = T.logits_of(master, None, batch, 3, 1)[0].float()
    w = master.state_dict()["features2card.0.weight"]
    base = torch.load(C.BASE, map_location="cpu", weights_only=True)["features2card.0.weight"]
    n = len(getattr(xi, "SM194_COLUMNS", []))
    at = 24 + SESSION_N
    info = {"width": int(w.shape[1]), "fc_dim": int(w.shape[0]), "params": sum(p.numel() for p in master.parameters())}
    if n:
        info["new_columns_zero"] = bool((w[:, at:at + n] == 0).all())
        info["other_columns_equal_base"] = bool(torch.equal(torch.cat([w[:, :at], w[:, at + n:]], 1), base))
    torch.save({"logits": logits, "info": info}, out)


# ------------------------------------------------------------------ checks
def git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True).stdout.strip()


def c0():
    head189, dirty189 = git(C.R189, "rev-parse", "HEAD"), git(C.R189, "status", "--porcelain", "rwkv", "scripts",
                                                               "expertium")
    head, parent = git(C.R, "rev-parse", "HEAD"), git(C.R, "rev-parse", "HEAD~1")
    dirty = git(C.R, "status", "--porcelain", "rwkv", "scripts", "expertium")
    changed = sorted(git(C.R, "diff", "--name-only", C.RUN193, "HEAD").splitlines())
    r = json.loads((C.BCTL / "result.json").read_text())
    res = {"sm189_run_head": head189, "sm189_run_dirty": bool(dirty189), "sm194_run_head": head,
           "sm194_run_parent": parent, "sm194_run_dirty": bool(dirty), "sm194_run_changed_files": changed,
           "bctl_status": r["status"], "bctl_commit": r["commit"], "bctl_dirty": r["dirty"],
           "bctl_args_match": all(r["args"].get(k) == v for k, v in C.RECIPE.items()),
           "bctl_base_sha_ok": r["base_sha256"] == C.BASE_SHA, "bctl_inputs": r["sm179_inputs"],
           "bctl_master_sha_ok": C.sha256(C.BCTL / "master.pth") == r["master_sha256"],
           "bctl_reviews": r["reviews"], "bctl_users": r["users"], "base_sha_ok": C.sha256(C.BASE) == C.BASE_SHA}
    res["ok"] = (head189 == C.RUN189 and not dirty189 and parent == C.RUN193 and not dirty
                 and changed == ["rwkv/data_processing.py", "rwkv/extra_inputs.py", "scripts/sm189_train.py"]
                 and r["status"] == "complete" and r["commit"] == C.RUN189 and not r["dirty"]
                 and res["bctl_args_match"] and res["bctl_base_sha_ok"] and r["sm179_inputs"] == "session"
                 and res["bctl_master_sha_ok"] and res["base_sha_ok"])
    return res


def same(x, y):
    import torch
    if isinstance(x, torch.Tensor):
        return x.shape == y.shape and x.dtype == y.dtype and bool(torch.equal(x, y))
    if isinstance(x, list):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def c1(spec, users_a):
    import torch
    run_worker(C.R189, "", "batches", CHK / "b-189.pt", spec)
    run_worker(C.R, "", "batches", CHK / "b-off.pt", spec)
    ref, off = torch.load(CHK / "b-189.pt", weights_only=False), torch.load(CHK / "b-off.pt", weights_only=False)
    res = {"spec": spec, "per_item": {}}
    ok = True
    for k in ref:
        eq = {f: same(ref[k][f], off[k][f]) for f in ref[k]}
        res["per_item"][k] = {"rows": int(ref[k]["start"].shape[0]), "width": int(ref[k]["start"].shape[-1]),
                              "all_identical": all(eq.values())}
        ok = ok and all(eq.values())
    jobs = {}
    for tree, mode, name in ((C.R189, "", "189"), (C.R, "", "off"), (C.R, "create", "create"), (C.R, "sib", "sib")):
        run_worker(tree, mode, "jobs", CHK / f"jobs-{name}.json")
        jobs[name] = json.loads((CHK / f"jobs-{name}.json").read_text())
    res["phase_lists_identical"] = all(jobs[n] == jobs["189"] for n in jobs)
    res["phase_a_users"], res["phase_b_users"] = len(jobs["189"][0]), len(jobs["189"][1])
    res["ok"] = ok and res["phase_lists_identical"] and res["phase_a_users"] == 500 and res["phase_b_users"] == 5000
    return res, ref


def c1b(spec, ref):
    import torch
    res = {}
    ok = True
    for mode, n in C.NEW.items():
        run_worker(C.R, mode, "batches", CHK / f"b-{mode}.pt", spec)
        on = torch.load(CHK / f"b-{mode}.pt", weights_only=False)
        at = 24 + SESSION_N
        entry = {}
        for k in ref:
            s = on[k]["start"]
            stripped = torch.cat([s[..., :at], s[..., at + n:]], -1)
            struct = all(same(ref[k][f], on[k][f]) for f in ref[k] if f != "start")
            entry[k] = {"width": int(s.shape[-1]), "stripped_equals_off": same(stripped, ref[k]["start"]),
                        "structure_labels_identical": struct,
                        "new_columns_finite": bool(torch.isfinite(s[..., at:at + n]).all()),
                        "new_columns_nonconstant": int((s[..., at:at + n].std(0) > 0).sum())}
            ok = ok and entry[k]["stripped_equals_off"] and struct and entry[k]["new_columns_finite"] \
                and entry[k]["width"] == ref[k]["start"].shape[-1] + n
        res[mode] = entry
    res["ok"] = ok
    return res


def c1c(users):
    """DQ07 modes on the scorer's samples."""
    import torch
    run_worker(C.R, "", "samples", CHK / "s-off.pt", users)
    off = torch.load(CHK / "s-off.pt", weights_only=False)
    res = {"users": users}
    ok = True
    for ids64 in ("codes", "notes"):
        run_worker(C.R, "", "samples", CHK / f"s-{ids64}.pt", users, ids64=ids64)
        got = torch.load(CHK / f"s-{ids64}.pt", weights_only=False)
        entry = {}
        for u in off:
            a, b = off[u], got[u]
            struct = all(same(a[f], b[f]) for f in ("labels", "label_review_th", "sub_gather", "sub_gather_lens",
                                                    "time_shift_selects", "skips", "num_data"))
            nid_a, nid_b = a["ids"]["note_id"], b["ids"]["note_id"]
            e = {"dtype": str(nid_b.dtype), "note_groups_off": a["note_groups"], "note_groups": b["note_groups"],
                 "unique_note_ids_off": len(set(nid_a.tolist())), "unique_note_ids": len(set(nid_b.tolist())),
                 "structure_identical_to_off": struct, "finite": bool(torch.isfinite(b["start"]).all()),
                 "card_ids_equal": bool(torch.equal(a["ids"]["card_id"].long(), b["ids"]["card_id"].long()))}
            if ids64 == "codes":
                # the float64 note groups keep their streams; each group now has its own id (code)
                e["ok"] = (struct and e["finite"] and e["dtype"] == "torch.int64" and e["card_ids_equal"]
                           and e["note_groups"] == e["note_groups_off"] and e["unique_note_ids"] == e["note_groups"])
            else:
                e["ok"] = (e["finite"] and e["dtype"] == "torch.int64" and e["card_ids_equal"]
                           and e["note_groups"] > e["note_groups_off"] and e["unique_note_ids"] == e["note_groups"])
            entry[str(u)] = e
            ok = ok and e["ok"]
        res[ids64] = entry
    res["ok"] = ok
    return res


def c2(users):
    res = {}
    for mode in C.NEW:
        run_worker(C.R, mode, "leak", CHK / f"leak-{mode}.json", users)
        res[mode] = json.loads((CHK / f"leak-{mode}.json").read_text())
    res["ok"] = all(res[m]["ok"] for m in C.NEW)
    return res


def c3(users):
    res = {}
    for mode in C.NEW:
        run_worker(C.R, mode, "ranges", CHK / f"ranges-{mode}.json", users)
        res[mode] = json.loads((CHK / f"ranges-{mode}.json").read_text())
    res["ok"] = all(res[m]["ok"] for m in C.NEW)
    return res


def c4(user, cap=1500):
    import torch
    run_worker(C.R189, "", "forward", CHK / "fwd-189.pt", user, cap)
    ref = torch.load(CHK / "fwd-189.pt", weights_only=False)
    res = {"user": user, "cap": cap, "base": ref["info"]}
    ok = True
    for mode, n in C.NEW.items():
        run_worker(C.R, mode, "forward", CHK / f"fwd-{mode}.pt", user, cap)
        got = torch.load(CHK / f"fwd-{mode}.pt", weights_only=False)
        d = float((got["logits"] - ref["logits"]).abs().max())
        e = {**got["info"], "param_delta": got["info"]["params"] - ref["info"]["params"],
             "expected_delta": n * ref["info"]["fc_dim"], "logits_max_abs_vs_base": d}
        e["ok"] = (e["new_columns_zero"] and e["other_columns_equal_base"] and e["param_delta"] == e["expected_delta"]
                   and d <= 1e-5)
        res[mode] = e
        ok = ok and e["ok"]
    res["ok"] = ok
    return res


def c5(user):
    import torch
    res = {"user": user}
    ok = True
    for mode, n in C.NEW.items():
        d = CHK / f"trainer-smoke-{mode}"
        env = C.env_for(mode)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        p = subprocess.run([C.PY, "-X", "utf8", str(C.R / "scripts" / "sm189_train.py"), "--arm", "ctl", "--base",
                            C.BASE, "--out", str(d), "--users", str(user), "--max-reviews", "600", "--workers", "1",
                            "--log-every", "1"], cwd=C.R, env=env, capture_output=True, text=True)
        (CHK / f"trainer-smoke-{mode}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        r = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
        e = {"exit": p.returncode, "status": r.get("status"), "sm194_inputs": r.get("sm194_inputs"),
             "steps": r.get("steps")}
        if (d / "master.pth").exists():
            w = torch.load(d / "master.pth", map_location="cpu", weights_only=True)["features2card.0.weight"]
            e["width"] = int(w.shape[1])
            e["new_columns_max_abs"] = float(w[:, 30:30 + n].abs().max())
        e["ok"] = (p.returncode == 0 and e["status"] == "smoke" and e["sm194_inputs"] == mode
                   and e.get("new_columns_max_abs", 0) > 0)
        res[mode] = e
        ok = ok and e["ok"]
    res["ok"] = ok
    return res


def c6():
    p = subprocess.run([C.PY, "-X", "utf8", str(C.HERE / "sm194_report.py"), "verify"], capture_output=True, text=True,
                       cwd=C.HERE)
    try:
        v = json.loads(p.stdout)
    except ValueError:
        v = {"ok": False, "problems": [(p.stdout + p.stderr)[-800:]]}
    return {"ok": p.returncode == 0 and v.get("ok"), "problems": v.get("problems"),
            "facts": {k: x for k, x in v.get("facts", {}).items() if k.startswith("rows_")}}


def main():
    if sys.argv[1:2] == ["worker"]:
        tree, task, *args = sys.argv[2:]
        {"batches": w_batches, "jobs": w_jobs, "leak": w_leak, "ranges": w_ranges, "forward": w_forward,
         "samples": w_samples}[task](
            tree, *args)
        return
    if sys.argv[1:2] != ["cpu"]:
        raise SystemExit(__doc__)
    CHK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    phase_a = C.gate_users()[:500]
    users_a = phase_a[:2]
    spec = ";".join([f"{u},3000,2025" for u in users_a] + [f"{LONG_USER},{C.MAX_REVIEWS},12025"])
    users5 = ",".join(map(str, phase_a[:5]))
    users3 = ",".join(map(str, phase_a[:2] + [LONG_USER]))
    res = {"run_tree": str(C.R), "spec": spec}
    res["C0"] = c0()
    res["C1"], ref = c1(spec, users_a)
    res["C1b"] = c1b(spec, ref)
    res["C1c"] = c1c(DQ07_USERS)
    res["C2"] = c2(users3)
    res["C3"] = c3(users5)
    res["C4"] = c4(users_a[0])
    res["C5"] = c5(users_a[0])
    res["C6"] = c6()
    keys = ("C0", "C1", "C1b", "C1c", "C2", "C3", "C4", "C5", "C6")
    res["all_ok"] = all(res[c]["ok"] for c in keys)
    res["seconds"] = round(time.time() - t0)
    (C.HERE / "check-cpu-sm194.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({c: res[c]["ok"] for c in keys} | {"all_ok": res["all_ok"], "seconds": res["seconds"]}))
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()

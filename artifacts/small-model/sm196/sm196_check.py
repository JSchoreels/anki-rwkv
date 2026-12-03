"""SM196 CPU proofs (design.md "Proofs"): python sm196_check.py cpu  ->  check-cpu-sm196.json (aggregates only)

C0  the trees: run tree wt/sm196-run at RUN196 without edits, its diff to SM194's 1ad7cd22 is scripts/sm189_train.py
    only; SM189's run tree untouched.
C1  arm A = SM189's recipe: with SM196_PLAN unset, the trainer's batches (load_user) of 3 gate users equal SM189's
    run tree's bit for bit (2 phase-A users at 3,000 reviews, one 81,920-review user in phase B), and the phase lists
    for --phase-a-users 250 --phase-b-users 2500 are identical in both trees.
C2  arm D columns: the trainer's batches and frames of 24 arm-D slots (spread over sizes) against the same 24 slots of
    arm A: same batch fields, widths and dtypes, all values finite, every input column of D inside A's range widened
    by A's span; aggregate frame statistics (ratings, states, durations, intervals, deleted cards, session columns).
C3  leak exclusion: (a) synthetic overlap selftest; (b) no planned donor overlaps an evaluation user (LOCAL
    overlap.json); (c) the BUILT training rows of every planned donor checked again against all evaluation users'
    reviews on (answer ms, rating, duration): 0 matches.
C4  totals: arm D's reviews = arm A's (all slots and the phase-A slots), every planned donor has at least its slot's
    reviews in both layouts (so the trainer takes exactly the slot's count), and the C2 sample loads exactly that.
C5  the CPU trainer runs end to end with the plan (one small slot, phases A and B) and writes the per-user loss log.
C6  arm D's phase lists are arm A's slot for slot, with each slot's donor and review count from the plan.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm196_common as C  # noqa: E402

CHK = C.WORK / "sm196-check"
LONG_USER = 6810


def run_worker(tree, plan, task, *args):
    env = C.env_for(plan)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["OMP_NUM_THREADS"] = "4"
    p = subprocess.run([C.PY, "-X", "utf8", str(Path(__file__).resolve()), "worker", str(tree), task, *map(str, args)],
                       env=env, capture_output=True, text=True)
    (CHK / f"worker-{Path(tree).name}-{'plan' if plan else 'off'}-{task}.log").write_text(p.stdout + p.stderr,
                                                                                          encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"worker {tree} {task} failed: {(p.stdout + p.stderr)[-1500:]}")
    return p.stdout


# ------------------------------------------------------------------ workers
def batch_fields(b):
    flat = lambda xs: [x for sub in xs for x in sub]   # noqa: E731
    return {"num_data": b.num_data, "labels": b.labels, "label_review_th": b.label_review_th,
            "sub_gather": flat(b.sub_gather), "sub_gather_lens": b.sub_gather_lens,
            "time_shift_selects": flat(b.time_shift_selects), "skips": flat(b.skips), "start": b.start}


def w_batches(tree, out, jobs_file):
    import torch
    T = C.setup(Path(tree))
    res = {}
    for job in json.loads(Path(jobs_file).read_text()):
        user, batch, n = T.load_user(tuple(job))
        res[str(job[0])] = {"n": n, **batch_fields(batch)}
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
                "--max-reviews", str(C.MAX_REVIEWS), "--phase-a-users", str(C.PHASE_A), "--phase-b-users",
                str(C.N_SLOTS), "--workers", "6", "--memory-fraction", "0.8", "--log-every", "100", "--seed", "2025"]
    T.main()
    Path(out).write_text(json.dumps(jobs))


def frame_stats(frame, fin, cap):
    """Aggregate-ready samples of the trainer's frame (first cap rows, as the batch)."""
    from rwkv import extra_inputs as xi
    f = frame.iloc[:cap]
    g = fin.iloc[:cap]
    st = {"rows": len(f), "rating": np.bincount(f["rating"].to_numpy(), minlength=5)[1:].tolist(),
          "state": np.bincount(np.clip(f["state"].to_numpy(), 0, 6), minlength=7).tolist(),
          "deleted": int(f["note_id_is_nan"].sum()), "deck_nan": int(f["deck_id_is_nan"].sum()),
          "preset_nan": int(f["preset_id_is_nan"].sum())}
    rng = np.random.default_rng(0)
    take = rng.choice(len(f), min(len(f), 5000), replace=False)
    st["sample"] = {"duration": f["duration"].to_numpy()[take].tolist(),
                    "elapsed_days": f["elapsed_days"].to_numpy()[take].tolist(),
                    "elapsed_seconds": f["elapsed_seconds"].to_numpy()[take].tolist(),
                    "day_offset_span": int(f["day_offset"].max() - f["day_offset"].min()),
                    **{c: g[c].to_numpy(dtype=float)[take].tolist() for c in xi.COLUMNS}}
    return st


def w_stats(tree, out, jobs_file):
    """C2: batch shapes / per-column ranges of `start`, and frame statistics, per job (arm A or D)."""
    import torch
    T = C.setup(Path(tree))
    from scripts import compress_common as cc
    from scripts import sm31_inputs, sm71_leak
    import os
    res = {}
    for job in json.loads(Path(jobs_file).read_text()):
        user, batch, n = T.load_user(tuple(job))
        s = batch.start.float().reshape(-1, batch.start.shape[-1])
        e = {"n": n, "width": int(batch.start.shape[-1]), "dtype": str(batch.start.dtype),
             "fields": sorted(batch_fields(batch)), "finite": bool(torch.isfinite(s).all()),
             "labels_finite_share": float(torch.isfinite(batch.labels).float().mean()),
             "col_min": s.min(0).values.tolist(), "col_max": s.max(0).values.tolist(),
             "col_mean": s.mean(0).tolist()}
        data = cc.data_path()
        if len(job) > 3:
            data = Path(job[4])
            os.environ["SM179_TIME_DATA"] = job[5]
        frame = sm31_inputs.load_frame(data, user, "e2s-query")
        frame, _ = sm71_leak.neutralise(frame, "neighbour", data, user)
        fin = sm31_inputs.apply_frame(frame, "e2s-query")
        e["frame"] = frame_stats(frame, fin, job[1])
        res[str(job[0])] = e
    Path(out).write_text(json.dumps(res))


# ------------------------------------------------------------------ checks
def git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True).stdout.strip()


def same(x, y):
    import torch
    if isinstance(x, torch.Tensor):
        return x.shape == y.shape and x.dtype == y.dtype and bool(torch.equal(x, y))
    if isinstance(x, list):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def c0():
    res = {"run_head": git(C.R, "rev-parse", "HEAD"), "run_dirty": git(C.R, "status", "--porcelain", "rwkv", "scripts",
                                                                       "expertium"),
           "diff_vs_sm194": git(C.R, "diff", "--name-only", C.RUN194, "HEAD", "--", "rwkv", "scripts", "expertium"),
           "sm189_head": git(C.R189, "rev-parse", "HEAD"),
           "sm189_dirty": git(C.R189, "status", "--porcelain", "rwkv", "scripts", "expertium"),
           "base_sha_ok": C.sha256(C.BASE) == C.BASE_SHA}
    res["ok"] = (res["run_head"] == C.RUN196 and not res["run_dirty"] and res["diff_vs_sm194"] == "scripts/sm189_train.py"
                 and res["sm189_head"] == C.RUN189 and not res["sm189_dirty"] and res["base_sha_ok"])
    return res


def c1():
    import torch
    users = C.gate_users()
    jobs = [[users[0], 3000, 2025], [users[1], 3000, 2025], [LONG_USER, C.MAX_REVIEWS, 12025]]
    jf = CHK / "c1-jobs.json"
    jf.write_text(json.dumps(jobs))
    run_worker(C.R189, False, "batches", CHK / "b-189.pt", jf)
    run_worker(C.R, False, "batches", CHK / "b-196.pt", jf)
    ref, new = torch.load(CHK / "b-189.pt", weights_only=False), torch.load(CHK / "b-196.pt", weights_only=False)
    per = {k: {"rows": int(ref[k]["start"].shape[0]), "width": int(ref[k]["start"].shape[-1]),
               "all_identical": all(same(ref[k][f], new[k][f]) for f in ref[k])} for k in ref}
    lists = {}
    for tree, name in ((C.R189, "189"), (C.R, "196")):
        run_worker(tree, False, "jobs", CHK / f"jobs-{name}.json")
        lists[name] = json.loads((CHK / f"jobs-{name}.json").read_text())
    res = {"per_item": per, "phase_lists_identical": lists["189"] == lists["196"],
           "phase_a_users": len(lists["196"][0]), "phase_b_users": len(lists["196"][1]),
           "long_user_in_slots": LONG_USER in users[:C.N_SLOTS]}
    res["ok"] = (all(v["all_identical"] for v in per.values()) and res["phase_lists_identical"]
                 and res["phase_a_users"] == C.PHASE_A and res["phase_b_users"] == C.N_SLOTS)
    return res, lists["196"]


def c6(lists_a):
    run_worker(C.R, True, "jobs", CHK / "jobs-plan.json")
    lists_d = json.loads((CHK / "jobs-plan.json").read_text())
    p = C.plan()
    ok = len(lists_d) == 2
    for la, ld in zip(lists_a, lists_d):
        ok = ok and len(la) == len(ld)
        for a, d in zip(la, ld):
            want = [a[0], p["slots"][str(a[0])][1], a[2], p["slots"][str(a[0])][0], p["data"], p["time_data"]]
            ok = ok and d == want
    return {"ok": ok, "phase_a": len(lists_d[0]), "phase_b": len(lists_d[1])}, lists_d


def summarize(stats):
    """Aggregate over users of one arm."""
    fr = [v["frame"] for v in stats.values()]
    rows = sum(f["rows"] for f in fr)
    cat = lambda k: np.concatenate([np.asarray(f["sample"][k], float) for f in fr])   # noqa: E731
    q = lambda a: [round(float(x), 3) for x in np.quantile(a, [0.01, 0.1, 0.5, 0.9, 0.99])]   # noqa: E731
    out = {"users": len(fr), "rows": rows,
           "rating_share": (np.sum([f["rating"] for f in fr], 0) / rows).round(4).tolist(),
           "state_share": (np.sum([f["state"] for f in fr], 0) / rows).round(4).tolist(),
           "deleted_card_share": round(sum(f["deleted"] for f in fr) / rows, 4),
           "day_offset_span_median": float(np.median([f["sample"]["day_offset_span"] for f in fr]))}
    d = cat("duration")
    out["duration_ms_q01_10_50_90_99"] = q(d)
    out["duration_zero_share"] = round(float((d == 0).mean()), 4)
    out["duration_60s_plus_share"] = round(float((d >= 60000).mean()), 4)
    ed = cat("elapsed_days")
    out["elapsed_days_q"] = q(ed[ed >= 0])
    out["first_review_share"] = round(float((ed == -1).mean()), 4)
    es = cat("elapsed_seconds")
    out["elapsed_seconds_q"] = q(es[es >= 0])
    from_keys = [k for k in fr[0]["sample"] if k.startswith("sm179_")]
    out["session_columns_q"] = {k: q(cat(k)) for k in from_keys}
    return out


def c2(lists_d):
    p = C.plan()
    slots = sorted(p["slots"], key=lambda s: p["slots"][s][1])
    pick = [int(slots[int(i)]) for i in np.linspace(0, len(slots) - 1, 24)]
    seed_of = {j[0]: j[2] for j in lists_d[1]}
    ja = [[u, p["slots"][str(u)][1], seed_of[u]] for u in pick]
    jd = [[u, p["slots"][str(u)][1], seed_of[u], *p["slots"][str(u)][:1], p["data"], p["time_data"]] for u in pick]
    (CHK / "c2-a.json").write_text(json.dumps(ja))
    (CHK / "c2-d.json").write_text(json.dumps(jd))
    run_worker(C.R, False, "stats", CHK / "c2-a-out.json", CHK / "c2-a.json")
    run_worker(C.R, True, "stats", CHK / "c2-d-out.json", CHK / "c2-d.json")
    A = json.loads((CHK / "c2-a-out.json").read_text())
    D = json.loads((CHK / "c2-d-out.json").read_text())
    widths = {v["width"] for v in A.values()} | {v["width"] for v in D.values()}
    dtypes = {v["dtype"] for v in A.values()} | {v["dtype"] for v in D.values()}
    fields = {tuple(v["fields"]) for v in A.values()} | {tuple(v["fields"]) for v in D.values()}
    amin = np.min([v["col_min"] for v in A.values()], 0)
    amax = np.max([v["col_max"] for v in A.values()], 0)
    dmin = np.min([v["col_min"] for v in D.values()], 0)
    dmax = np.max([v["col_max"] for v in D.values()], 0)
    span = np.maximum(amax - amin, 1e-6)
    outside = [int(c) for c in np.flatnonzero((dmin < amin - span) | (dmax > amax + span))]
    res = {"slots": len(pick), "widths": sorted(widths), "dtypes": sorted(dtypes), "same_fields": len(fields) == 1,
           "finite": all(v["finite"] for v in list(A.values()) + list(D.values())),
           "n_equals_slot_reviews": all(D[str(u)]["n"] == p["slots"][str(u)][1] == A[str(u)]["n"] for u in pick),
           "columns_outside_widened_range": outside,
           "columns_differing_range": {int(c): {"a": [round(float(amin[c]), 3), round(float(amax[c]), 3)],
                                                "d": [round(float(dmin[c]), 3), round(float(dmax[c]), 3)]}
                                       for c in np.flatnonzero((dmin < amin - 1e-6) | (dmax > amax + 1e-6))},
           "arm_a": summarize(A), "arm_d": summarize(D)}
    res["ok"] = (len(widths) == 1 and len(dtypes) == 1 and res["same_fields"] and res["finite"]
                 and res["n_equals_slot_reviews"] and not outside)
    return res


def c3():
    import pandas as pd
    import sm196_donors as SD
    st = SD.cmd_selftest(None)
    p = C.plan()
    gids = json.loads((C.LOCAL / "plan-gids.json").read_text())
    ov = {r["gid"]: r for r in json.loads((C.LOCAL / "overlap.json").read_text())}
    planned_overlap = sum(ov[g]["n_triple"] > 0 for g in gids.values())
    users, _, _ = SD.eval_users()
    E = SD.eval_index(users)
    n_triple = n_ctl = n_id = 0
    for slot, (donor, _) in p["slots"].items():
        f = pd.read_parquet(Path(p["time_data"]) / "revlogs" / f"user_id={donor}",
                            columns=["rating", "duration", "review_time"])
        ev = np.zeros(len(f), SD.rd.EVENT_DT)
        ev["id"] = f["review_time"].to_numpy() + f["duration"].to_numpy()
        ev["ease"], ev["time"] = f["rating"].to_numpy(), f["duration"].to_numpy()
        r = SD.donor_overlap(ev, E)
        n_triple += r["n_triple"]
        n_ctl += r["n_control"]
        n_id += r["n_id"]
    excl = json.loads((C.HERE / "overlap.json").read_text())
    res = {"selftest": st, "planned_donors_flagged_before_build": int(planned_overlap),
           "built_rows_triple_matches": n_triple, "built_rows_shifted_control_matches": n_ctl,
           "built_rows_answer_id_only_matches": n_id, "donors_excluded": excl["donors_excluded"],
           "evaluation_users": excl["evaluation_users"]}
    res["ok"] = st["ok"] and planned_overlap == 0 and n_triple == 0
    return res


def c4():
    import pyarrow.parquet as pq
    p = C.plan()
    users = C.gate_users()[:C.N_SLOTS]
    data_a = Path("C:/Users/jonat/workspace/anki-rwkv/data/anki-revlogs-10k-original-20261011")

    def rows(root, u):
        return sum(pq.ParquetFile(f).metadata.num_rows for f in (Path(root) / "revlogs" / f"user_id={u}").glob("*.parquet"))
    caps_a = {u: min(rows(data_a, u), C.MAX_REVIEWS) for u in users}
    bad = 0
    for u in users:
        donor, cap = p["slots"][str(u)]
        if cap != caps_a[u] or rows(p["data"], donor) < cap or rows(p["time_data"], donor) != rows(p["data"], donor):
            bad += 1
    a_all, d_all = sum(caps_a.values()), sum(p["slots"][str(u)][1] for u in users)
    a_pa = sum(caps_a[u] for u in users[:C.PHASE_A])
    d_pa = sum(p["slots"][str(u)][1] for u in users[:C.PHASE_A])
    donors = [v[0] for v in p["slots"].values()]
    res = {"slots": len(p["slots"]), "reviews_a": a_all, "reviews_d": d_all, "phase_a_reviews_a": a_pa,
           "phase_a_reviews_d": d_pa, "trainer_reviews_expected": a_all + a_pa, "slots_bad": bad,
           "donors_distinct": len(set(donors)) == len(donors)}
    res["ok"] = (len(p["slots"]) == C.N_SLOTS and a_all == d_all and a_pa == d_pa and bad == 0
                 and res["donors_distinct"])
    return res


def c5(lists_d):
    p = C.plan()
    small = min((j for j in lists_d[0]), key=lambda j: j[1])   # a phase-A slot (trained in both phases)
    d = CHK / "trainer-smoke-plan"
    ulog = CHK / "trainer-smoke-plan-users.jsonl"
    ulog.unlink(missing_ok=True)
    env = C.env_for(True, user_log=ulog)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    pr = subprocess.run([C.PY, "-X", "utf8", str(C.R / "scripts" / "sm189_train.py"), "--arm", "ctl", "--base", C.BASE,
                         "--out", str(d), "--users", str(small[0]), "--max-reviews", str(C.MAX_REVIEWS), "--workers",
                         "1", "--log-every", "1"], cwd=C.R, env=env, capture_output=True, text=True)
    (CHK / "trainer-smoke-plan.log").write_text(pr.stdout + pr.stderr, encoding="utf-8")
    r = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    logged = [json.loads(x) for x in ulog.read_text().splitlines()] if ulog.exists() else []
    res = {"exit": pr.returncode, "status": r.get("status"), "steps": r.get("steps"), "reviews": r.get("reviews"),
           "slot_reviews": small[1], "plan_sha_ok": r.get("sm196_plan_sha256") == C.plan_sha(p),
           "user_log_rows": len(logged)}
    res["ok"] = (pr.returncode == 0 and res["status"] == "smoke" and res["reviews"] == 2 * small[1]
                 and res["plan_sha_ok"] and len(logged) == 2)
    return res


def main():
    if sys.argv[1:2] == ["worker"]:
        tree, task, *args = sys.argv[2:]
        {"batches": w_batches, "jobs": w_jobs, "stats": w_stats}[task](tree, *args)
        return
    if sys.argv[1:2] != ["cpu"]:
        raise SystemExit(__doc__)
    CHK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"run_tree": str(C.R), "plan_sha256": C.plan_sha()}
    res["C0"] = c0()
    res["C1"], lists_a = c1()
    res["C6"], lists_d = c6(lists_a)
    res["C4"] = c4()
    res["C2"] = c2(lists_d)
    res["C3"] = c3()
    res["C5"] = c5(lists_d)
    keys = ("C0", "C1", "C2", "C3", "C4", "C5", "C6")
    res["all_ok"] = all(res[c]["ok"] for c in keys)
    res["seconds"] = round(time.time() - t0)
    (C.HERE / "check-cpu-sm196.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({c: res[c]["ok"] for c in keys} | {"all_ok": res["all_ok"], "seconds": res["seconds"]}))
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()

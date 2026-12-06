#!/usr/bin/env python
"""A teacher with session inputs (SM207): the CPU proofs (design.md "Proofs") -> check-cpu-sm207.json

  python -X utf8 sm207_check.py cpu              CPU, 4 threads, a few minutes
  python -X utf8 sm207_check.py targets t187     after the SM187 export (CPU, launcher; all 8,000 users vs the old targets)
  python -X utf8 sm207_check.py targets t188     after the SM188 export

P0 trees and files: wt/sm179-run (cool-down run tree, cd220759), wt/sm195-run (Tiny scorer, 7b7a86c7) and
   wt/sm187-run (replay export tree, 05c20ad5: the tree that scored Big with session inputs (SM187) and Big Instant-Only
   with session inputs (SM188)) are at their commits and clean; scripts/sm11_replay_export.py of wt/sm187-run is the
   same blob as at b081a802 (the commit that built the SM91s2 targets: SM118); SM183's four cool-down passes were not
   resumed; the teachers' sha256 equal the fork next-family exports; the staging folders pass `sm207_prepare.py pair`
   (only the teacher checkpoint and the replay folder differ from SM183's folders).
E1 the replay tool of wt/sm187-run with SM179_INPUTS unset reproduces the old targets exactly as the tool that built
   them: `verify` (CPU float32 recompute) of users 543 and 3610 of the show-time big model (SM91s2) targets (a mirror of
   their manifest and files) gives the same curve and rating gaps, bit for bit, as the stored verify.json of that cache.
E2 with SM179_INPUTS=session the replay tool's batch (load_frame + prepare_pass) equals the batch the scorer built when it
   scored SM187 and SM188 (sm31_inputs.samples + prepare, RWKV_DELETED_CARDS unset, --deleted-cards neighbour), every
   tensor bit for bit, on 15 training users (the 2 proof users + 13 more, 1.2k-4.3k reviews); the session columns sit
   at inputs 24-29 and are non-zero. So the teacher sees the show-time and session inputs exactly as at scoring.
E3 the replay tool exports SM187 and SM188 targets on the CPU for the proof users 4745 and 2308 (session inputs): the
   manifest equals the old targets' manifest except the teacher path and sha256; the NaN pattern equals the old targets'
   on every row; every target is finite; the values differ from the old targets; `verify` passes.
E4 without session inputs the replay tool cannot load SM187 or SM188 (first Linear 98 inputs): a target folder whose
   manifest names their sha256 can only come from a session-input export.
U1 arm T on the real trainer path (wt/sm179-run, 3 updates each of users 4745 and 2308, staging folder reading E3's SM187
   targets): the teacher is SM187 (sha256) with alpha 0.5 on every update; the same batches and the same plain loss as
   SM183's own two-head options (staging th-ctl, the old targets); the teacher targets differ from the old ones on
   every update, and so does the loss; the trainer's loss equals the teacher mix written out (both) bit for bit; alpha 0
   gives the plain loss.
U2 arm I2 the same for the Instant-Only chain (teacher SM188 vs SM183's SM99 targets), and the loss equals the instant
   term (curve_loss_weight 0.0).
P4 user lists vs artifacts/accuracy/tiers.json: both chains' cool-down users are the 8,000 final-tier training users (= the
   8,000 users of the replay run list); no overlap with the 732 set, the decisive users or the sealed final-test users.
P5 the report's statistic (sm207_report.py selftest): SM197's and SM204's committed rows give their published numbers.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = Path("C:/Users/jonat/workspace/anki-rwkv")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
R1, R1_COMMIT = W / "sm179-run", "cd220759"
R2, R2_COMMIT = W / "sm195-run", "7b7a86c7"
RX, RX_COMMIT = W / "sm187-run", "05c20ad5"
OLD_TOOL_COMMIT = "b081a802"
RUN8K = W / "sm55/artifacts/small-model/sm55-final8k-run.json"
CACHE = REPO / "artifacts/cache/kd-replay"
OLD = {"t187": CACHE / "sm91s2-big-showtime-final8k-neighbour-e2s", "t188": CACHE / "sm99-big-inst-final8k-neighbour-e2s"}
SM91S2 = "C:/Users/jonat/workspace/wt/sm91s2/artifacts/small-model/sm91s2-big-showtime/expertium/big-showtime/master.pth"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
TEACH = {"t187": (RS + "sm187-big-ses/expertium/big-showtime/master.pth",
                  "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e", "sm187"),
         "t188": (RS + "sm188-big-ses-e2/expertium/big-inst/master.pth",
                  "2f8d94eac043a87c38dd3cfe4535a8f654f1401c47c658d841ad2e58bb82ccc4", "sm188")}
WORK = W / "sm207/work/sm207-check"
STAGE = W / "sm207/work/sm207-staging/artifacts/small-model"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
PROOF_USERS = [4745, 2308]
E2_USERS = PROOF_USERS + [9037, 4799, 8632, 2651, 2188, 257, 8400, 837, 6088, 418, 5321, 5932, 9392]
SMOKE_USERS = {2388, 4676, 1712}


def git(tree, *a):
    return subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True).stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def env(**over):
    e = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                          "SM11_INPUTS", "RWKV_NO_JIT", "CUDA_VISIBLE_DEVICES")}
    e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
             RWKV_DELETED_CARDS="neighbour", CUDA_VISIBLE_DEVICES="")
    e.update({k: v for k, v in over.items() if v is not None})
    for k, v in over.items():
        if v is None:
            e.pop(k, None)
    return e


def run(cmd, log, cwd, **over):
    r = subprocess.run(cmd, cwd=str(cwd), env=env(**over), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / log).write_text(r.stdout + r.stderr, encoding="utf-8")
    return r


def p0():
    trees = {}
    for tree, want in ((R1, R1_COMMIT), (R2, R2_COMMIT), (RX, RX_COMMIT)):
        trees[tree.name] = {"head": git(tree, "rev-parse", "--short=8", "HEAD"),
                            "dirty": git(tree, "status", "--porcelain", "rwkv", "scripts", "expertium"), "want": want}
    tool_now = git(RX, "rev-parse", "HEAD:scripts/sm11_replay_export.py")
    tool_old = git(REPO, "rev-parse", f"{OLD_TOOL_COMMIT}:scripts/sm11_replay_export.py")
    resumed = {f"sm183-{c}-ses-p{p}": (R1 / "artifacts/small-model" / f"sm183-{c}-ses-p{p}" / "attempts").exists()
               or (R1 / "artifacts/small-model" / f"sm183-{c}-ses-p{p}" / "protocol.prepared.json").exists()
               for c in ("io", "th") for p in (1, 2)}
    fork = {n: json.dumps(json.loads((W / f"fork-next-family/qt/aqt/rwkv_inference/{n}/manifest.json").read_text())).count(s) > 0
            for _, s, n in TEACH.values()}
    teachers = {n: sha256(p) == s for p, s, n in TEACH.values()}
    pair = json.loads(subprocess.run([PY, "-X", "utf8", str(HERE / "sm207_prepare.py"), "pair", "--root", str(STAGE)],
                                     capture_output=True, text=True).stdout.strip().splitlines()[-1])
    real = json.loads(subprocess.run([PY, "-X", "utf8", str(HERE / "sm207_prepare.py"), "pair"],
                                     capture_output=True, text=True).stdout.strip().splitlines()[-1])
    res = {"trees": trees, "replay_tool_blob": {"sm187-run": tool_now, OLD_TOOL_COMMIT: tool_old},
           "sm183_passes_resumed": resumed, "teacher_sha256_ok": teachers, "fork_next_family_sha256": fork,
           "staging_pair": {k: pair[k] for k in ("ok", "problems", "warnings")}, "staging_folders": sorted(pair["folders"]),
           "run_tree_pair": {k: real[k] for k in ("ok", "problems")}, "run_tree_folders": sorted(real["folders"])}
    res["ok"] = (all(t["head"] == t["want"] and not t["dirty"] for t in trees.values()) and tool_now == tool_old != ""
                 and not any(resumed.values()) and all(teachers.values()) and all(fork.values()) and pair["ok"]
                 and {"sm207-th-t187-p1", "sm207-io-t188-p1", "sm207-th-ctl-p1", "sm207-io-ctl-p1"} <= set(pair["folders"])
                 and real["ok"])
    return res["ok"], res


def e1():
    mirror = WORK / "e1-old-mirror"
    shutil.rmtree(mirror, ignore_errors=True)
    (mirror / "users").mkdir(parents=True)
    old = OLD["t187"]
    shutil.copyfile(old / "manifest.json", mirror / "manifest.json")
    stored = json.loads((old / "verify.json").read_text())
    users = [543, 3610]
    for u in users:
        shutil.copyfile(old / "users" / f"{u}.npz", mirror / "users" / f"{u}.npz")
    r = run([PY, "-X", "utf8", "scripts/sm11_replay_export.py", "verify", "--out", str(mirror), "--run", str(RUN8K),
             "--teacher", SM91S2, "--inputs", "e2s-query", "--users", ",".join(map(str, users))], "e1-verify.log", RX,
            SM179_INPUTS=None)
    got = json.loads((mirror / "verify.json").read_text()) if (mirror / "verify.json").exists() else {"rows": []}
    want = {x["user_id"]: x for x in stored["rows"]}
    rows = [{"user_id": x["user_id"], "curve_max_abs": [x["curve_max_abs"], want[x["user_id"]]["curve_max_abs"]],
             "rating_max_abs": [x["rating_max_abs"], want[x["user_id"]]["rating_max_abs"]],
             "same_nan_pattern": x["same_nan_pattern"],
             "bitwise_equal_to_stored": x["curve_max_abs"] == want[x["user_id"]]["curve_max_abs"]
             and x["rating_max_abs"] == want[x["user_id"]]["rating_max_abs"]} for x in got["rows"]]
    res = {"exit": r.returncode, "users": users, "rows": rows, "stored_verify": str(old / "verify.json")}
    res["ok"] = r.returncode == 0 and len(rows) == 2 and all(x["bitwise_equal_to_stored"] and x["same_nan_pattern"] for x in rows)
    return res["ok"], res


def e2():
    out = WORK / "e2-batches.json"
    r = run([PY, "-X", "utf8", str(HERE / "sm207_replay_check.py"), "batches", "--tree", str(RX), "--users",
             ",".join(map(str, E2_USERS)), "--out", str(out)], "e2-batches.log", RX, SM179_INPUTS="session",
            SM11_INPUTS="e2s-query")
    res = json.loads(out.read_text()) if out.exists() else {"ok": False}
    res["exit"] = r.returncode
    res["ok"] = bool(res.get("ok")) and r.returncode == 0 and len(res.get("rows", [])) == len(E2_USERS)
    return res["ok"], res


def e3():
    import numpy as np
    res, ok = {}, True
    for change, (pth, sha, n) in TEACH.items():
        out = WORK / f"e3-{n}-cpu"
        shutil.rmtree(out, ignore_errors=True)
        r = run([PY, "-X", "utf8", "scripts/sm11_replay_export.py", "export", "--out", str(out), "--run", str(RUN8K),
                 "--teacher", pth, "--inputs", "e2s-query", "--device", "cpu", "--users", ",".join(map(str, PROOF_USERS))],
                f"e3-export-{n}.log", RX, SM179_INPUTS="session")
        v = run([PY, "-X", "utf8", "scripts/sm11_replay_export.py", "verify", "--out", str(out), "--run", str(RUN8K),
                 "--teacher", pth, "--inputs", "e2s-query", "--users", ",".join(map(str, PROOF_USERS))],
                f"e3-verify-{n}.log", RX, SM179_INPUTS="session")
        new_m = json.loads((out / "manifest.json").read_text())
        old_m = json.loads((OLD[change] / "manifest.json").read_text())
        diff_keys = sorted(k for k in set(new_m) | set(old_m) if new_m.get(k) != old_m.get(k))
        users = {}
        for u in PROOF_USERS:
            with np.load(out / "users" / f"{u}.npz") as a, np.load(OLD[change] / "users" / f"{u}.npz") as b:
                ta, tb = a["targets"].astype(np.float32), b["targets"].astype(np.float32)
                meta = json.loads(a["meta"].tobytes().decode())
            same_nan = bool(np.array_equal(np.isnan(ta), np.isnan(tb)))
            valid = ~np.isnan(ta)
            users[u] = {"rows": int(ta.shape[0]), "same_nan_pattern_as_old": same_nan,
                        "finite": bool(np.isfinite(ta[valid]).all()), "mean_abs_diff_vs_old": float(np.abs(ta - tb)[valid].mean()),
                        "teacher_sha256_in_file": meta["teacher_sha256"] == sha, "provenance_commit": meta["provenance_commit"][:8]}
        good = (r.returncode == 0 and v.returncode == 0 and diff_keys == ["teacher", "teacher_sha256"]
                and new_m["teacher_sha256"] == sha and all(x["same_nan_pattern_as_old"] and x["finite"]
                                                           and x["mean_abs_diff_vs_old"] > 0 and x["teacher_sha256_in_file"]
                                                           for x in users.values()))
        res[n] = {"export_exit": r.returncode, "verify_exit": v.returncode, "manifest_keys_differing_from_old": diff_keys,
                  "old_targets": str(OLD[change]), "users": users,
                  "verify": json.loads((out / "verify.json").read_text()) if (out / "verify.json").exists() else None, "ok": good}
        ok &= good
    return ok, res


def e4():
    res, ok = {}, True
    for _, (pth, _, n) in TEACH.items():
        out = WORK / f"e4-noload-{n}.json"
        r = run([PY, "-X", "utf8", str(HERE / "sm207_replay_check.py"), "noload", "--tree", str(RX), "--teacher", pth,
                 "--out", str(out)], f"e4-noload-{n}.log", RX, SM179_INPUTS=None)
        res[n] = json.loads(out.read_text()) if out.exists() else {"ok": False, "exit": r.returncode}
        ok &= bool(res[n]["ok"])
    return ok, res


_runs = {}


def updates(folder):
    if folder in _runs:
        return _runs[folder]
    out = WORK / f"updates-{folder}.json"
    r = run([PY, "-X", "utf8", str(HERE / "sm207_updates.py"), "--tree", str(R1), "--folder", str(STAGE / folder),
             "--users", ",".join(map(str, PROOF_USERS)), "--out", str(out)], f"updates-{folder}.log", HERE,
            SM179_INPUTS="session")
    if r.returncode:
        raise RuntimeError(f"{folder}: exit {r.returncode}: {r.stderr[-2000:]}")
    _runs[folder] = json.loads(out.read_text())
    return _runs[folder]


def u(arm, ctl, sha):
    a, c = updates(arm), updates(ctl)
    sa, sc = a["steps"], c["steps"]
    res = {"teacher": a["teacher"], "control_teacher": c["teacher"], "updates": [len(sa), len(sc)],
           "teacher_sha256_ok": (a["teacher"] or {}).get("teacher_sha256") == sha,
           "alpha_every_update": sorted({s["kd_alpha"] for s in sa}),
           "same_batches": len(sa) == len(sc) and all((x["user"], x["offset"], x["reviews"], x["seed"], x["start_sha256"]) ==
                                                      (y["user"], y["offset"], y["reviews"], y["seed"], y["start_sha256"])
                                                      for x, y in zip(sa, sc)),
           "first_update_plain_equal_bitwise": bool(sa and sc and sa[0]["plain"]["average_loss"].hex() == sc[0]["plain"]["average_loss"].hex()),
           "targets_differ_every_update": all(x["targets"]["curve_sha256"] != y["targets"]["curve_sha256"]
                                              and x["targets"]["rating_sha256"] != y["targets"]["rating_sha256"] for x, y in zip(sa, sc)),
           "first_update_loss_minus_control": round(sa[0]["loss"] - sc[0]["loss"], 6) if sa and sc else None,
           "first_update_terms": {"arm": sa[0]["terms"], "control (SM183's teacher)": sc[0]["terms"], "hard labels": sa[0]["plain"]} if sa else None,
           "trainer_equals_both_bitwise": all(s["loss_hex"] == s["both"]["average_loss"].hex() for s in sa),
           "alpha0_vs_plain_rel_max": max(abs(s["alpha0"]["average_loss"] / s["plain"]["average_loss"] - 1) for s in sa),
           "finite": all(s["weights_finite"] for s in sa)}
    res["ok"] = (len(sa) == len(sc) >= 6 and res["teacher_sha256_ok"] and res["alpha_every_update"] == [0.5]
                 and res["same_batches"] and res["first_update_plain_equal_bitwise"] and res["targets_differ_every_update"]
                 and res["trainer_equals_both_bitwise"] and res["alpha0_vs_plain_rel_max"] <= 1e-6 and res["finite"]
                 and abs(res["first_update_loss_minus_control"]) > 0)
    return res


def u1():
    res = u("sm207-th-t187-p1", "sm207-th-ctl-p1", TEACH["t187"][1])
    return res["ok"], res


def u2():
    res = u("sm207-io-t188-p1", "sm207-io-ctl-p1", TEACH["t188"][1])
    gap = [abs(s["terms"]["average_loss"] - s["terms"]["imm_avg"]) for s in updates("sm207-io-t188-p1")["steps"]]
    res["curve_loss_weight"] = json.loads((STAGE / "sm207-io-t188-p1" / "decay.json").read_text())["options"].get("curve_loss_weight")
    res["max_abs_loss_minus_instant_term"] = max(gap)
    res["ok"] = res["ok"] and res["curve_loss_weight"] == 0.0 and max(gap) <= 1e-6
    return res["ok"], res


def p4():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    final_train = set(tiers["final"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    run8k = set(json.loads(RUN8K.read_text())["train_users"])
    res = {"set_732": len(s732), "decisive": len(sdec), "sealed": len(sealed),
           "decisive_sha256": hashlib.sha256(USERSDEC.read_bytes()).hexdigest(),
           "replay_run_users_equal_final_train": run8k == final_train,
           "732_and_sealed": len(s732 & sealed), "decisive_and_sealed": len(sdec & sealed),
           "proof_smoke_users_and_sealed": len((set(E2_USERS) | SMOKE_USERS) & sealed),
           "proof_users_in_final_train": set(E2_USERS) <= final_train}
    for folder in ("sm207-th-t187-p1", "sm207-io-t188-p1"):
        cool = {r["user_id"] for r in json.loads((STAGE / folder / "protocol.json").read_text())["rows"]}
        res[folder] = {"users": len(cool), "equals_final_train": cool == final_train, "and_732": len(cool & s732),
                       "and_decisive": len(cool & sdec), "and_sealed": len(cool & sealed)}
    res["ok"] = (res["replay_run_users_equal_final_train"] and res["732_and_sealed"] == res["decisive_and_sealed"] == 0
                 and res["proof_smoke_users_and_sealed"] == 0 and res["proof_users_in_final_train"]
                 and all(res[f]["equals_final_train"] and res[f]["and_732"] == res[f]["and_decisive"] == res[f]["and_sealed"] == 0
                         for f in ("sm207-th-t187-p1", "sm207-io-t188-p1")))
    return res["ok"], res


def p5():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm207_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    out = json.loads(p.stdout.strip().splitlines()[-1])
    return p.returncode == 0 and out["ok"], out


def cpu(out_path):
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report, oks = {"checks": {}}, {}
    for name, fn in (("P0", p0), ("E1", e1), ("E2", e2), ("E3", e3), ("E4", e4), ("U1", u1), ("U2", u2), ("P4", p4),
                     ("P5", p5)):
        t1 = time.time()
        try:
            oks[name], info = fn()
        except Exception as error:  # a crashed proof is a failed proof
            oks[name], info = False, {"error": repr(error)[:2000]}
        report["checks"][name] = dict(info, ok=oks[name], seconds=round(time.time() - t1))
        print(json.dumps({name: oks[name], "seconds": round(time.time() - t1)}), flush=True)
    report["all_ok"] = all(oks.values())
    report["seconds"] = round(time.time() - t0)
    Path(out_path).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({**oks, "all_ok": report["all_ok"], "seconds": report["seconds"]}))
    return 0 if report["all_ok"] else 1


NEW = {"t187": CACHE / "sm187-big-ses-showtime-final8k-neighbour-e2s", "t188": CACHE / "sm188-big-inst-ses-final8k-neighbour-e2s"}


def targets(change):
    """After an export (CPU, launcher): every one of the 8,000 users' new targets against the old targets of the same
    user: the file holds this teacher's sha256 and user id, the same shape and NaN pattern as the old file, every target
    finite; the manifest equals the old one except the teacher path and sha256; status complete, verify ok. Writes the
    sidecar sm207-export.json into the target folder (the session-input export settings, which the manifest format has
    no key for) and gpu/check-targets-<teacher>-sm207.json."""
    import numpy as np
    pth, sha, n = TEACH[change]
    new, old = NEW[change], OLD[change]
    users = json.loads(RUN8K.read_text())["train_users"]
    st = json.loads((new / "status.json").read_text())
    ver = json.loads((new / "verify.json").read_text())
    nm, om = json.loads((new / "manifest.json").read_text()), json.loads((old / "manifest.json").read_text())
    diff_keys = sorted(k for k in set(nm) | set(om) if nm.get(k) != om.get(k))
    bad, sums = [], {"curve_abs": 0.0, "curve_n": 0, "rating_abs": 0.0, "rating_n": 0}
    for u in users:
        try:
            with np.load(new / "users" / f"{u}.npz") as a, np.load(old / "users" / f"{u}.npz") as b:
                ta, tb = a["targets"], b["targets"]
                meta = json.loads(a["meta"].tobytes().decode())
            if meta["teacher_sha256"] != sha or meta["user_id"] != u:
                bad.append((u, "meta"))
                continue
            if ta.shape != tb.shape or not np.array_equal(np.isnan(ta), np.isnan(tb)):
                bad.append((u, "shape or NaN pattern"))
                continue
            v = ~np.isnan(ta)
            if not np.isfinite(ta[v]).all():
                bad.append((u, "non-finite"))
                continue
            fa, fb = ta.astype(np.float32), tb.astype(np.float32)
            cv = v[:, 0]
            pa, pb = 1 / (1 + np.exp(-fa[cv, 0])), 1 / (1 + np.exp(-fb[cv, 0]))
            sums["curve_abs"] += float(np.abs(pa - pb).sum()); sums["curve_n"] += int(cv.sum())
            rv = v[:, 1]
            sums["rating_abs"] += float(np.abs(fa[rv, 1:] - fb[rv, 1:]).sum()); sums["rating_n"] += int(rv.sum()) * 4
        except Exception as error:  # noqa: BLE001
            bad.append((u, repr(error)[:200]))
    res = {"targets": str(new), "old_targets": str(old), "teacher": pth, "teacher_sha256": sha, "users": len(users),
           "bad_users": len(bad), "bad_sample": bad[:20], "status_complete": st.get("complete"), "reviews": st.get("reviews_done"),
           "bytes": st.get("bytes"), "verify_ok": ver.get("ok"), "verify_users": ver.get("users"),
           "manifest_keys_differing_from_old": diff_keys,
           "mean_abs_diff_vs_old": {"curve_probability": sums["curve_abs"] / max(sums["curve_n"], 1),
                                    "rating_probability": sums["rating_abs"] / max(sums["rating_n"], 1)}}
    res["ok"] = (not bad and st.get("complete") is True and ver.get("ok") is True and ver.get("users", 0) >= 6
                 and diff_keys == ["teacher", "teacher_sha256"])
    side = {"what": "SM207 replay targets: scripts/sm11_replay_export.py of wt/sm187-run (05c20ad5) with SM179_INPUTS=session, "
                    "RWKV_DELETED_CARDS=neighbour, --inputs e2s-query, the 8,000 users of " + str(RUN8K) + "; the manifest "
                    "format has no key for the session inputs (a session teacher cannot be loaded without them: SM207 E4)",
            "SM179_INPUTS": "session", "tree": str(RX), "tree_commit": RX_COMMIT, "teacher": pth, "teacher_sha256": sha,
            "check": {k: res[k] for k in ("ok", "bad_users", "status_complete", "verify_ok", "mean_abs_diff_vs_old")}}
    (new / "sm207-export.json").write_text(json.dumps(side, indent=1) + chr(10), encoding="utf-8")
    (HERE / "gpu").mkdir(exist_ok=True)
    (HERE / "gpu" / f"check-targets-{n}-sm207.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("ok", "bad_users", "status_complete", "verify_ok", "mean_abs_diff_vs_old")}))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["cpu"]:
        sys.exit(cpu(HERE / "check-cpu-sm207.json"))
    if sys.argv[1:2] == ["targets"] and sys.argv[2:3] in (["t187"], ["t188"]):
        sys.exit(targets(sys.argv[2]))
    raise SystemExit(__doc__)

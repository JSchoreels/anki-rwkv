"""SM190 CPU proofs (design.md "Proofs"): python sm190_check.py cpu  ->  check-cpu-sm190.json

CPU only (CUDA hidden), run tree wt/sm190-run (= SM189's run tree 37b5561b + the trainer's --arch / --drop options).
Five-layer Tiny = w64-c1-d1p1u1 = the six-layer Tiny (w64-c1-d2p1u1) without its last layer step deck:1
(rwkv_modules.1.blocks.1.*; its channel mixer is already stripped, so the step is one time-mixer residual branch).

  C0  run tree: the only file changed since 37b5561b (SM189's scorer and writer code) is scripts/sm189_train.py
  C1  cut, both bases: the removed tensors are exactly rwkv_modules.1.blocks.1.*, the rest bitwise the base's, the
      five-layer model loads strictly; parameter counts; layer steps = the six-layer's minus deck:1, same order; with
      the default arguments the trainer's loader returns the base unchanged (SM189's path)
  C2  forward (fp32, eval): five-layer == six-layer with deck:1's residual branch zeroed (time mixer W_o = 0), bitwise:
      the stock forward, the trainer's control path, the write-back path (K = 3, the same writers); every kept
      parameter's gradient of the instant loss (control and write-back paths) within 1e-6
  C3  writers wiring on the five-layer: h_sup source (user:0) is the last layer step; zero gate == stock bitwise;
      the writes change the logits; causality (future rows, answer row -> its own query: 0.0)
  C4  scorer (small_model_heldout.py --emulate-gpu-path, 2 users, session inputs): five-layer cut == six-layer with
      deck:1 zeroed, REF without and with writers (0.0); T24 needs the GPU path (low-rank labels refuse
      --emulate-gpu-path), so T24 is checked in the GPU smoke (G3)
  C5  trainer smoke (CPU, 1 user, 1,200 reviews, both phases, write-back arm, five-layer cut of the session base)
"""
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["RWKV_NO_JIT"] = "1"
os.environ["PYTORCH_JIT"] = "0"
HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm190-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm190/work/sm190-check")
TRACK = "E89-F65e-F77a"
BASES = {"io": "C:/Users/jonat/workspace/wt/sm130/artifacts/small-model/sm130-io-dec2ep32k-p2/expertium/" + TRACK
         + "/master.pth",
         "ses": "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/" + TRACK
         + "/master.pth"}
SIX, FIVE = "w64-c1-d2p1u1", "w64-c1-d1p1u1"
DROP = "rwkv_modules.1.blocks.1."
SM189_RUN = "37b5561bce242e1eecec0bb0b1b01263a087b2db"
USERS_732 = [2388, 4676]
CAP = 1200


def setup():
    sys.path.insert(0, str(R))
    os.chdir(R)
    import importlib
    return importlib.import_module("scripts.sm189_train")


def models(base_key):
    import torch
    train = setup()
    from expertium import variants
    sd = torch.load(BASES[base_key], map_location="cpu", weights_only=True)
    six = variants.build(SIX).float()
    six.load_state_dict(sd, strict=True)
    zsd = dict(sd)
    zsd[DROP + "time_mixer.W_o.weight"] = torch.zeros_like(sd[DROP + "time_mixer.W_o.weight"])
    six_z = variants.build(SIX).float()
    six_z.load_state_dict(zsd, strict=True)
    cut, removed = train.cut_state_dict(sd, FIVE, (DROP,))
    five = variants.build(FIVE).float()
    five.load_state_dict(cut, strict=True)
    for m in (six, six_z, five):
        m.eval()
    return train, sd, zsd, cut, removed, six, six_z, five


def cut_proofs(base_key):
    import torch
    train, sd, _, cut, removed, six, _, five = models(base_key)
    same, _ = train.cut_state_dict(sd, SIX, ())
    six_steps = [list(s) for s in six.layer_steps]
    five_steps = [list(s) for s in five.layer_steps]
    blk = six.rwkv_modules[1].blocks[1]
    out = {"removed_tensors": len(removed), "removed_values": sum(sd[k].numel() for k in removed),
           "removed_all_under_prefix": all(k.startswith(DROP) for k in removed),
           "kept_bitwise": all(torch.equal(cut[k], sd[k]) for k in cut),
           "parameters_six": sum(p.numel() for p in six.parameters()),
           "parameters_five": sum(p.numel() for p in five.parameters()),
           "layer_steps_six": six_steps, "layer_steps_five": five_steps,
           "deck1_channel_mixer_stripped": bool(blk.cmix_stripped),
           "deck1_W_o_bias": blk.time_mixer.W_o.bias is not None,
           "default_args_return_base": set(same) == set(sd) and all(same[k] is sd[k] for k in sd)}
    out["ok"] = (out["removed_all_under_prefix"] and out["kept_bitwise"] and out["removed_tensors"] > 0
                 and out["parameters_six"] - out["parameters_five"] == out["removed_values"] == 19725
                 and five_steps == [s for s in six_steps if s != [1, 1]] and six_steps[-1] == [1, 1]
                 and out["deck1_channel_mixer_stripped"] and not out["deck1_W_o_bias"]
                 and out["default_args_return_base"])
    return out


def model_proofs(base_key):
    import torch
    train, _, _, _, _, six, six_z, five = models(base_key)
    from expertium.model import sm189_writeback as wb
    torch.manual_seed(190)
    writers = wb.Writers().eval()
    user, batch, n = train.load_user((USERS_732[0], CAP, 2025))
    out = {"user": user, "reviews": n}

    def stock(m):
        return m.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects,
                                       batch.skips, batch.num_data)[3]
    with torch.no_grad():
        s5, s6z, s6 = stock(five), stock(six_z), stock(six)
        c5, _ = train.logits_of(five, None, batch, 3, 1)
        c6z, _ = train.logits_of(six_z, None, batch, 3, 1)
        w5, st5 = train.logits_of(five, writers, batch, 3, 1)
        w6z, _ = train.logits_of(six_z, writers, batch, 3, 1)
        z5, _ = train.logits_of(five, writers, batch, 3, 1, zero_gate=True)
    out["C2_stock_five_equals_six_zeroed_bitwise"] = bool(torch.equal(s5, s6z))
    out["C2_ctl_path_five_equals_six_zeroed_bitwise"] = bool(torch.equal(c5, c6z))
    out["C2_writeback_five_equals_six_zeroed_bitwise"] = bool(torch.equal(w5, w6z))
    out["C2_writeback_five_vs_six_zeroed_max_abs"] = float((w5 - w6z).abs().max())
    out["zero_shot_cut_vs_six_max_abs_logit"] = float((s5 - s6).abs().max())
    # gradients of the instant loss for every kept parameter (fp32, eval: no dropout RNG)
    grads = {}
    for name, use_writers in (("ctl", None), ("wb", writers)):
        g = {}
        for tag, m in (("five", five), ("six_z", six_z)):
            m.zero_grad(set_to_none=True)
            logits, _ = train.logits_of(m, use_writers, batch, 3, 2)
            ce, _, _ = wb.instant_losses(logits, batch.labels)
            ce.backward()
            g[tag] = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
        kept = [k for k in g["five"]]
        missing = [k for k in kept if k not in g["six_z"]]
        grads[name] = {"params": len(kept), "missing": missing,
                       "max_abs": max(float((g["five"][k] - g["six_z"][k]).abs().max()) for k in kept if k in g["six_z"])}
    out["C2_gradients"] = grads
    # C3 writers wiring on the five-layer model
    src = wb.parse_source(five, wb.H_SOURCE_DEFAULT)
    out["C3_source_step"], out["C3_last_step"] = list(src), list(five.layer_steps[-1])
    out["C3_zero_gate_equals_stock_bitwise"] = bool(torch.equal(z5, s5))
    out["C3_writes_change_logits_max_abs"] = float((w5 - s5).abs().max())
    out["answer_rows"] = st5["answer_rows"]
    N = batch.start.shape[0]
    flat = w5.reshape(N, 4)
    labels = batch.labels.float().reshape(-1, batch.labels.shape[-1])
    is_query = labels[:, 6] > 0.5
    cut_at = N // 2
    pert = batch.start.clone()
    pert[cut_at:] += 5.0
    with torch.no_grad():
        p_cut, _ = train.logits_of(five, writers, dataclasses.replace(batch, start=pert), 3, 1)
    out["C3_future_perturbation_max_abs"] = float((p_cut.reshape(N, 4)[:cut_at] - flat[:cut_at]).abs().max())
    worst = 0.0
    q_rows = torch.nonzero(is_query[:-1] & ~is_query[1:]).flatten()
    for rq in q_rows[torch.linspace(0, len(q_rows) - 1, 5).long()].tolist():
        pert = batch.start.clone()
        pert[rq + 1] += 10.0
        with torch.no_grad():
            p_ans, _ = train.logits_of(five, writers, dataclasses.replace(batch, start=pert), 3, 1)
        worst = max(worst, float((p_ans.reshape(N, 4)[:rq + 1] - flat[:rq + 1]).abs().max()))
    out["C3_answer_to_own_query_max_abs"] = worst
    out["ok"] = bool(out["C2_stock_five_equals_six_zeroed_bitwise"] and out["C2_ctl_path_five_equals_six_zeroed_bitwise"]
                     and out["C2_writeback_five_equals_six_zeroed_bitwise"]
                     and all(not g["missing"] and g["max_abs"] <= 1e-6 for g in grads.values())
                     and out["C3_source_step"] == out["C3_last_step"] == [4, 0]
                     and out["C3_zero_gate_equals_stock_bitwise"] and out["C3_writes_change_logits_max_abs"] > 0
                     and out["C3_future_perturbation_max_abs"] == 0.0 and out["C3_answer_to_own_query_max_abs"] == 0.0)
    return out


def scorer_runs():
    """C4: the run tree's scorer, CPU, GPU scoring path emulated, session inputs, 2 users of the 732 set."""
    import torch
    train, sd, zsd, cut, _, _, _, _ = models("ses")
    from expertium.model.sm189_writeback import Writers
    WORK.mkdir(parents=True, exist_ok=True)
    users = WORK / "users-c4.json"
    users.write_text(json.dumps({"users": USERS_732}))
    torch.save(zsd, WORK / "six-zeroed.pth")
    torch.save(cut, WORK / "five-cut.pth")
    torch.manual_seed(190)
    wpath = WORK / "writers-init.pth"
    torch.save(Writers().state_dict(), wpath)
    runs = {}
    for name, arch, pth, label, extra in (
            ("ref_six_z", SIX, "six-zeroed.pth", "w8+s8hx8", {}),
            ("ref_five", FIVE, "five-cut.pth", "w8+s8hx8", {}),
            ("ref_wb_six_z", SIX, "six-zeroed.pth", "w8+s8hx8", {"SM189_WRITERS": str(wpath)}),
            ("ref_wb_five", FIVE, "five-cut.pth", "w8+s8hx8", {"SM189_WRITERS": str(wpath)})):
        # T24 (low-rank labels) cannot run with --emulate-gpu-path on the CPU: it is checked on the GPU (G3)
        out = WORK / f"rows-c4-{name}.jsonl"
        out.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                                  "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                                  "SM11_INPUTS")}
        env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "4", "SM179_INPUTS": "session",
                    **extra})
        cmd = [PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--device", "cpu",
               "--emulate-gpu-path", "--pool", "732", "--users-file", str(users), "--model",
               f"m=expertium:{arch}:{WORK / pth}", "--only", f"m/{label}", "--inputs", "e2s-query",
               "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows", "--out", str(out)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=R, env=env, capture_output=True, text=True)
        (WORK / f"c4-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        got = {}
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if "benchmark" in r:
                    got[r["user_id"]] = (r["benchmark"]["instant"]["LogLoss"], r.get("instant_log_loss"),
                                         r.get("parameters"))
        runs[name] = {"exit": p.returncode, "seconds": round(time.time() - t0), "users": got}

    def diff(a, b):
        ua, ub = runs[a]["users"], runs[b]["users"]
        if len(ua) != 2 or set(ua) != set(ub):
            return None
        return max(max(abs(ua[u][0] - ub[u][0]), abs((ua[u][1] or 0) - (ub[u][1] or 0))) for u in ua)
    res = {"runs": runs, "ref": diff("ref_five", "ref_six_z"), "ref_writers": diff("ref_wb_five", "ref_wb_six_z"),
           "writers_live": diff("ref_wb_five", "ref_five")}
    params = {v[2] for v in runs["ref_five"]["users"].values()}
    res["five_parameters_in_rows"] = sorted(params)
    res["ok"] = (res["ref"] == 0.0 and res["ref_writers"] == 0.0 and (res["writers_live"] or 0) > 0
                 and res["five_parameters_in_rows"] == [185825 - 19725])
    return res


def trainer_smoke():
    out = WORK / "train-smoke"
    env = dict(os.environ, SM179_INPUTS="session", CUDA_VISIBLE_DEVICES="-1")
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm189_train.py"), "--arm", "wb", "--base", BASES["ses"],
                        "--arch", FIVE, "--drop", DROP, "--out", str(out), "--users", str(USERS_732[0]),
                        "--max-reviews", str(CAP), "--workers", "1", "--log-every", "1"], cwd=R, env=env,
                       capture_output=True, text=True)
    (WORK / "train-smoke.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0)}
    try:
        r = json.loads((out / "result.json").read_text())
        res.update({k: r.get(k) for k in ("status", "users", "steps", "trunk_parameters", "writer_parameters", "arch",
                                          "dropped_tensors", "dropped_prefixes")})
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-1200:]
    res["ok"] = p.returncode == 0 and res.get("arch") == FIVE and res.get("writer_parameters") == 85136 \
        and res.get("trunk_parameters") == 185825 - 19725
    return res


def part(name):
    env = dict(os.environ)
    env.pop("SM179_INPUTS", None)
    if name in ("model_ses", "cut_ses", "scorer"):
        env["SM179_INPUTS"] = "session"
    p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env, capture_output=True, text=True)
    (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "exit": p.returncode, "tail": (p.stdout + p.stderr)[-1500:]}


PARTS = {"cut_io": lambda: cut_proofs("io"), "cut_ses": lambda: cut_proofs("ses"),
         "model_io": lambda: model_proofs("io"), "model_ses": lambda: model_proofs("ses"),
         "scorer": scorer_runs, "trainer": trainer_smoke}


def main():
    if sys.argv[1:2] == ["part"]:
        print(json.dumps(PARTS[sys.argv[2]]()))
        return
    if sys.argv[1:2] != ["cpu"]:
        raise SystemExit(__doc__)
    only = sys.argv[2:] or list(PARTS)
    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    head = subprocess.check_output(["git", "-C", str(R), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(R), "diff", "--name-only", SM189_RUN, head], text=True).split()
    tree = {"run_tree_head": head,
            "run_tree_dirty": bool(subprocess.check_output(["git", "-C", str(R), "status", "--porcelain", "rwkv",
                                                            "scripts", "expertium"], text=True).strip()),
            "changed_since_sm189_run": changed}
    tree["ok"] = changed == ["scripts/sm189_train.py"] and not tree["run_tree_dirty"]
    res = {"C0_tree": tree}
    for name in only:
        res[name] = part(name)
    res["all_ok"] = all(res[k]["ok"] for k in ["C0_tree"] + list(PARTS)) if not sys.argv[2:] else False
    res["seconds"] = round(time.time() - started)
    target = HERE / ("check-cpu-sm190.json" if not sys.argv[2:] else "check-cpu-sm190-partial.json")
    target.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["ok"] if isinstance(v, dict) and "ok" in v else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()

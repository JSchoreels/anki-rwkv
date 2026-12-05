"""SM202 CPU proofs (design.md "Proofs"): python sm202_check.py cpu  ->  check-cpu-sm202.json

CPU only (CUDA hidden). Run tree wt/sm202-run (the opt-in rank flag); reference trees wt/sm189-run (the tree that trained
the control's model, six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189 b-ctl)) and
wt/sm201-run (the run tree sm202-run branches from).

K0 run tree identity: the only changes vs sm201-run a5d12524 are the three SM202 files.
K1 default path bit for bit: (a) the trainer without --lora-rank, sm189-run vs sm202-run, 2 users x 600 reviews, both
   phases: every saved tensor equal; (b) the scorer, sm201-run vs sm202-run, stock arch, REF + T24, 2 users: rows equal;
   (c) the stock preset builds the same tensors (seeded) in both trees.
K2 step 0 = base, bit for bit: the trainer's rank-16 build (split adapters) vs the stock build: FP32 master logits, BF16
   compute-copy logits, train-mode logits with the same seed (dropout), every stock parameter's gradient, and the CPU
   random state after the build; the merged layout (what the scorer reads) at step 0 within float rounding.
K3 rank 16 trains: the trainer with --lora-rank 16, same 2 users, both phases: exit 0, finite losses, the new ranks
   moved (output side no longer zero), the saved merged checkpoint loads strictly as w64-c1-d2p1u1-r16cn and NOT as the
   stock arch, forward finite.
K4 layouts: merged(split(m)) == m and split(merged(s)) == s bit for bit.
K5 scorer: the step-0 merged checkpoint within 2e-6 (REF) and 2e-5 (T24) of the base rows; the trained rank-16
   checkpoint scores (exit 0, finite rows) at REF and T24.
K6 data: training users (tiers.json gate train) disjoint from the 732 set, the decisive users and the sealed test users;
   the evaluation sets disjoint from the sealed users.
Counts: parameters, int8 model-file bytes (the scorer's weight_bytes), per-row weight multiply-adds.
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # an empty value is dropped on Windows
os.environ["RWKV_NO_JIT"] = "1"
os.environ["PYTORCH_JIT"] = "0"
os.environ["SM179_INPUTS"] = "session"
HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm202-run")
TRAIN_REF = Path("C:/Users/jonat/workspace/wt/sm189-run")
SCORE_REF = Path("C:/Users/jonat/workspace/wt/sm201-run")
RUN_BASE_COMMIT = "a5d12524"
SM202_FILES = {"expertium/variants.py", "expertium/model/sm202_lora.py", "scripts/sm189_train.py"}
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
REPO = Path("C:/Users/jonat/workspace/anki-rwkv")
WORK = Path("C:/Users/jonat/workspace/wt/sm202/work/sm202-check")
BASE = ("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/E89-F65e-F77a/"
        "master.pth")
ARCH, ARCH16 = "w64-c1-d2p1u1", "w64-c1-d2p1u1-r16cn"
USERS = [2388, 4676]          # the two smallest users of the 732 set (3,685 and 3,716 reviews)
CAP = 600                     # reviews per user for the trainer runs (CPU reference WKV)
REF, T24 = "w8+s8hx8", "w8+lr2.16.4q8x8"
USERS732 = Path("C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json")
USERSDEC = HERE / "users-decisive.json"
# step-0 merged checkpoint vs base rows, per state format: the merged rank-16 matmuls round differently (logits within
# 3e-6), and the T24 low-rank codec (eigen basis + int8 factors) can turn such float differences into code flips; one
# tenth of the GPU smoke tolerances (2e-5 REF, 2e-4 T24; SM201 "Smoke tolerance amended 12-04")
STEP0_TOL = {"w8+s8hx8": 2e-6, "w8+lr2.16.4q8x8": 2e-5}


def env_of(**extra):
    env = {k: v for k, v in os.environ.items() if k not in (
        "SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE", "SM189_SOURCE", "RWKV_DELETED_CARDS",
        "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM201_GRADE_PROBES", "SM201_GRADE_OUT")}
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "RWKV_NO_JIT": "1", "OMP_NUM_THREADS": "4",
                "SM179_INPUTS": "session"}, **extra)
    return env


def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args], text=True).strip()


def k0():
    changed = set(git(R, "diff", "--name-only", RUN_BASE_COMMIT, "HEAD").split())
    dirty = git(R, "status", "--porcelain", "rwkv", "scripts", "expertium")
    return {"changed_vs_" + RUN_BASE_COMMIT: sorted(changed), "dirty": bool(dirty),
            "ok": changed == SM202_FILES and not dirty}


def run_trainer(tree, name, *extra):
    out = WORK / name
    if out.exists():
        for f in out.iterdir():
            f.unlink()
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(tree / "scripts" / "sm189_train.py"), "--arm", "ctl", "--base", BASE,
                        "--out", str(out), "--users", ",".join(map(str, USERS)), "--max-reviews", str(CAP),
                        "--workers", "1", "--log-every", "1", *extra], cwd=tree, env=env_of(), capture_output=True,
                       text=True)
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    lines = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{") and '"phase"' in l]
    return out, p.returncode, lines, round(time.time() - t0)


def k1a():
    import torch
    a, rca, la, sa = run_trainer(TRAIN_REF, "k1a-sm189-run")
    b, rcb, lb, sb = run_trainer(R, "k1a-sm202-run")
    res = {"exit": [rca, rcb], "seconds": [sa, sb], "log_lines": [len(la), len(lb)]}
    if rca or rcb:
        return {**res, "ok": False}
    ta = torch.load(a / "master.pth", map_location="cpu", weights_only=True)
    tb = torch.load(b / "master.pth", map_location="cpu", weights_only=True)
    base = torch.load(BASE, map_location="cpu", weights_only=True)
    res["keys_equal"] = sorted(ta) == sorted(tb)
    res["tensors_unequal"] = [k for k in ta if k in tb and not torch.equal(ta[k], tb[k])]
    res["tensors_changed_vs_base"] = sum(not torch.equal(ta[k], base[k]) for k in ta)
    res["ce_equal"] = [l["ce"] for l in la] == [l["ce"] for l in lb]
    res["ok"] = res["keys_equal"] and not res["tensors_unequal"] and res["ce_equal"] and res["tensors_changed_vs_base"] > 0
    return res


def score_rows(tree, tag, arch, path, name, labels=(REF, T24)):
    WORK.mkdir(parents=True, exist_ok=True)
    users = WORK / "users-k.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-{name}.jsonl"
    out.unlink(missing_ok=True)
    cmd = [PY, "-X", "utf8", str(tree / "scripts" / "small_model_heldout.py"), "--device", "cpu", "--pool", "732",
           "--users-file", str(users), "--model", f"{tag}=expertium:{arch}:{path}"]
    for label in labels:
        cmd += ["--only", f"{tag}/{label}"]
    cmd += ["--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows",
            "--out", str(out)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=tree, env=env_of(), capture_output=True, text=True)
    (WORK / f"score-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got.setdefault(r["label"].split("/", 1)[1].split("@")[0], {})[r["user_id"]] = [
                    r["benchmark"]["instant"]["LogLoss"], r["benchmark"]["ahead"]["LogLoss"]]
    return {"exit": p.returncode, "seconds": round(time.time() - t0), "rows": got}


def max_diff(a, b):
    if not a or not b or set(a) != set(b) or any(set(a[l]) != set(USERS) or set(b[l]) != set(USERS) for l in a):
        return None
    return max(abs(a[l][u][h] - b[l][u][h]) for l in a for u in USERS for h in (0, 1))


def k1b():
    ref = score_rows(SCORE_REF, "io", ARCH, BASE, "k1b-sm201-run")
    mine = score_rows(R, "io", ARCH, BASE, "k1b-sm202-run")
    d = max_diff(ref["rows"], mine["rows"])
    return {"sm201_run": ref, "sm202_run": mine, "max_abs": d, "ok": d == 0.0}


def preset_hash(tree):
    code = ("import os, sys, hashlib; os.environ['RWKV_NO_JIT']='1'; sys.path.insert(0, r'%s'); import torch; "
            "from expertium import variants; torch.manual_seed(0); m = variants.build('%s'); h = hashlib.sha256(); "
            "[h.update(k.encode()) or h.update(v.float().numpy().tobytes()) for k, v in m.state_dict().items()]; "
            "print(h.hexdigest())" % (tree, ARCH))
    p = subprocess.run([PY, "-X", "utf8", "-c", code], cwd=tree, env=env_of(), capture_output=True, text=True)
    return p.stdout.strip().splitlines()[-1] if p.returncode == 0 else f"exit {p.returncode}: {p.stderr[-300:]}"


def k1c():
    a, b = preset_hash(SCORE_REF), preset_hash(R)
    return {"sm201_run": a, "sm202_run": b, "ok": a == b and len(a) == 64}


def model_part():
    """K2, K4 and the counts, in-process (run tree imports)."""
    sys.path.insert(0, str(R))
    os.chdir(R)
    import importlib
    import torch
    from expertium import variants
    from expertium.model import sm202_lora as L
    train = importlib.import_module("scripts.sm189_train")
    from scripts import compress_quant as cq
    out = {}
    cpu = torch.device("cpu")
    torch.manual_seed(2025)
    m_s, c_s, _ = train.build(BASE, "ctl", cpu)
    rng_s = torch.get_rng_state()
    torch.manual_seed(2025)
    m_r, c_r, _ = train.build(BASE, "ctl", cpu, 16, 2025)
    rng_r = torch.get_rng_state()
    out["K2_rng_state_after_build_equal"] = bool(torch.equal(rng_s, rng_r))
    new = [n for n, _ in m_r.named_parameters() if L.is_new(n)]
    out["new_parameter_tensors"], out["new_parameters"] = len(new), sum(
        p.numel() for n, p in m_r.named_parameters() if L.is_new(n))
    _, batch, n = train.load_user((USERS[0], 1200, 2025))
    out["user"], out["reviews"] = USERS[0], n
    m_s.eval(), m_r.eval(), c_s.eval(), c_r.eval()
    with torch.no_grad():
        f_s, _ = train.logits_of(m_s, None, batch, 3, 1)
        f_r, _ = train.logits_of(m_r, None, batch, 3, 1)
        b_s, _ = train.logits_of(c_s, None, batch, 3, 1)
        b_r, _ = train.logits_of(c_r, None, batch, 3, 1)
    out["K2_fp32_logits_bitwise"] = bool(torch.equal(f_s, f_r))
    out["K2_bf16_copy_logits_bitwise"] = bool(torch.equal(b_s, b_r))
    # train mode (dropout on) with the same seed, then the gradients of every stock parameter
    m_s.train(), m_r.train()
    from expertium.model.sm189_writeback import instant_losses
    grads = {}
    for tag, m in (("s", m_s), ("r", m_r)):
        torch.manual_seed(7)
        m.zero_grad(set_to_none=True)
        lg, _ = train.logits_of(m, None, batch, 3, 1)
        ce, _, _ = instant_losses(lg, batch.labels)
        ce.backward()
        grads[tag] = (lg.detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
    out["K2_train_mode_logits_bitwise"] = bool(torch.equal(grads["s"][0], grads["r"][0]))
    gs, gr = grads["s"][1], grads["r"][1]
    out["K2_stock_gradients_compared"] = len(gs)
    out["K2_stock_gradients_unequal"] = [k for k in gs if k not in gr or not torch.equal(gs[k], gr[k])]
    out["K2_new_out_side_gradient_nonzero"] = all(float(gr[k].abs().sum()) > 0 for k in gr
                                                   if k.endswith((".B_x.weight",)) or k.endswith("lora_B_g.weight_x"))
    # merged layout (scorer) at step 0
    split_sd = {k: v.detach().clone() for k, v in m_r.state_dict().items()}
    merged_sd = L.merged_state_dict(split_sd)
    merged = variants.build(ARCH16).float()
    merged.load_state_dict(merged_sd, strict=True)
    merged.eval()
    with torch.no_grad():
        f_m, _ = train.logits_of(merged, None, batch, 3, 1)
    out["K2_merged_step0_max_abs_logit"] = float((f_m - f_s).abs().max())
    # K4 layouts
    back = L.split_state_dict(merged_sd)
    out["K4_split_of_merged_bitwise"] = sorted(back) == sorted(split_sd) and all(torch.equal(back[k], split_sd[k])
                                                                                  for k in split_sd)
    again = L.merged_state_dict(back)
    out["K4_merged_round_trip_bitwise"] = all(torch.equal(again[k], merged_sd[k]) for k in merged_sd)
    step0 = WORK / "step0-r16-merged.pth"
    torch.save(merged_sd, step0)
    out["step0_checkpoint"] = str(step0)
    # stock arch refuses a merged rank-16 checkpoint (no silent rank-4 read)
    try:
        variants.build(ARCH).load_state_dict(merged_sd, strict=True)
        out["stock_arch_refuses_r16"] = False
    except RuntimeError:
        out["stock_arch_refuses_r16"] = True
    # counts
    base = torch.load(BASE, map_location="cpu", weights_only=True)
    out["parameters"] = {"base": sum(v.numel() for v in base.values()),
                         "r16": sum(v.numel() for v in merged_sd.values())}
    out["parameters"]["added"] = out["parameters"]["r16"] - out["parameters"]["base"]
    out["parameters"]["added_pct"] = round(100 * out["parameters"]["added"] / out["parameters"]["base"], 3)
    out["int8_model_bytes"] = {k: cq.weight_bytes(sd, cq.linear_weight_names(sd), 8, None)
                               for k, sd in (("base", base), ("r16", merged_sd))}
    out["int8_model_bytes"]["added"] = out["int8_model_bytes"]["r16"]["total"] - out["int8_model_bytes"]["base"]["total"]
    per_row = ("features2card.", "rwkv_modules.", "prehead_norm.", "head_p.", "p_linear.")
    macs = {k: sum(v.numel() for n, v in sd.items() if n.endswith(".weight") and v.dim() == 2 and n.startswith(per_row))
            for k, sd in (("base", base), ("r16", merged_sd))}
    out["weight_macs_per_row"] = {**macs, "added": macs["r16"] - macs["base"],
                                  "added_pct": round(100 * (macs["r16"] - macs["base"]) / macs["base"], 3)}
    out["ok"] = bool(out["K2_rng_state_after_build_equal"] and out["K2_fp32_logits_bitwise"]
                     and out["K2_bf16_copy_logits_bitwise"] and out["K2_train_mode_logits_bitwise"]
                     and not out["K2_stock_gradients_unequal"] and out["K2_stock_gradients_compared"] > 50
                     and out["K2_new_out_side_gradient_nonzero"] and out["K2_merged_step0_max_abs_logit"] < 1e-4
                     and out["K4_split_of_merged_bitwise"] and out["K4_merged_round_trip_bitwise"]
                     and out["stock_arch_refuses_r16"] and out["parameters"]["added"] == 9216
                     and out["new_parameters"] == 9216)
    return out


def k3():
    import torch
    out_dir, rc, lines, secs = run_trainer(R, "k3-r16", "--lora-rank", "16")
    res = {"exit": rc, "seconds": secs, "log": lines[-2:]}
    if rc:
        return {**res, "ok": False}
    finite = bool(lines) and all(math.isfinite(l["ce"]) for l in lines)
    r = json.loads((out_dir / "result.json").read_text())
    res["lora"] = r.get("lora")
    res["trunk_parameters"] = r.get("trunk_parameters")
    sys.path.insert(0, str(R))
    from expertium import variants
    from expertium.model import sm202_lora as L
    sd = torch.load(out_dir / "master.pth", map_location="cpu", weights_only=True)
    sp = L.split_state_dict(sd)
    out_side = [k for k in sp if k.endswith((".B_x.weight", "lora_B_g.weight_x"))]
    res["out_side_nonzero"] = all(float(sp[k].abs().max()) > 0 for k in out_side) and len(out_side) == 6
    m = variants.build(ARCH16).float()
    m.load_state_dict(sd, strict=True)
    res["loads_as_r16cn"] = True
    res["round_trip_bitwise"] = all(torch.equal(L.merged_state_dict(sp)[k], sd[k]) for k in sd)
    res["path"] = str(out_dir / "master.pth")
    res["ok"] = bool(finite and res["out_side_nonzero"] and res["round_trip_bitwise"]
                     and (r.get("lora") or {}).get("scorer_arch") == ARCH16)
    return res


def k5(step0, trained):
    base = score_rows(R, "io", ARCH, BASE, "k5-base")
    s0 = score_rows(R, "r0", ARCH16, step0, "k5-step0")
    tr = score_rows(R, "r16", ARCH16, trained, "k5-trained")
    d0 = {l: max_diff({l: base["rows"].get(l, {})}, {l: s0["rows"].get(l, {})}) for l in (REF, T24)}
    fin = tr["exit"] == 0 and all(len(tr["rows"].get(l, {})) == 2 and all(math.isfinite(v[0]) for v in
                                                                           tr["rows"][l].values()) for l in (REF, T24))
    dtr = max_diff(base["rows"], tr["rows"])
    return {"base": base, "step0": s0, "trained": tr, "step0_vs_base_max_abs": d0, "tolerance": STEP0_TOL,
            "trained_vs_base_max_abs": dtr, "ok": bool(all(d0[l] is not None and d0[l] <= STEP0_TOL[l] for l in d0) and fin)}


def k6():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    train = set(tiers["gate"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    smoke = {6810} | set(USERS) | {2388, 4676, 1712}
    res = {"train_users": len(train), "set_732": len(s732), "decisive": len(sdec), "sealed": len(sealed),
           "train_and_732": len(train & s732), "train_and_decisive": len(train & sdec),
           "train_and_sealed": len(train & sealed), "732_and_sealed": len(s732 & sealed),
           "decisive_and_sealed": len(sdec & sealed), "smoke_users_and_sealed": len(smoke & sealed),
           "smoke_training_user_6810_in_train": 6810 in train,
           "decisive_sha256": hashlib.sha256(USERSDEC.read_bytes()).hexdigest()}
    res["ok"] = (res["train_and_732"] == res["train_and_decisive"] == res["train_and_sealed"] == res["732_and_sealed"]
                 == res["decisive_and_sealed"] == res["smoke_users_and_sealed"] == 0
                 and res["smoke_training_user_6810_in_train"])
    return res


def part(name, *args):
    p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name, *args], env=env_of(), capture_output=True,
                       text=True)
    (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "exit": p.returncode, "tail": (p.stdout + p.stderr)[-1500:]}


def main():
    if sys.argv[1:2] == ["part"]:
        fn = {"model": model_part, "k3": k3}[sys.argv[2]]
        print(json.dumps(fn()))
        return
    if sys.argv[1:] != ["cpu"]:
        raise SystemExit(__doc__)
    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    res = {"trees": {"run_tree_head": git(R, "rev-parse", "HEAD"), "train_ref_head": git(TRAIN_REF, "rev-parse", "HEAD"),
                     "score_ref_head": git(SCORE_REF, "rev-parse", "HEAD")}}
    res["K0"] = k0()
    res["K6_data"] = k6()
    res["K1a_trainer_default"] = k1a()
    res["K1c_preset_default"] = k1c()
    res["K1b_scorer_default"] = k1b()
    res["K2_K4_model"] = part("model")
    res["K3_r16_trains"] = part("k3")
    if res["K2_K4_model"].get("step0_checkpoint") and res["K3_r16_trains"].get("path"):
        res["K5_scorer"] = k5(res["K2_K4_model"]["step0_checkpoint"], res["K3_r16_trains"]["path"])
    else:
        res["K5_scorer"] = {"ok": False, "reason": "K2 or K3 failed"}
    keys = ("K0", "K6_data", "K1a_trainer_default", "K1c_preset_default", "K1b_scorer_default", "K2_K4_model",
            "K3_r16_trains", "K5_scorer")
    res["pass"] = all(res[k].get("ok") for k in keys)
    res["seconds"] = round(time.time() - started)
    (HERE / "check-cpu-sm202.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({**{k: res[k].get("ok") for k in keys}, "pass": res["pass"], "seconds": res["seconds"]}, indent=1))


if __name__ == "__main__":
    main()

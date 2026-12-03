"""SM199 CPU proofs (HANDOFF.md step 4): python sm199_check.py cpu  ->  check-cpu-sm199.json

CPU only (CUDA hidden). Run tree wt/sm199-run = the Small write-back run tree (SM195) 7b7a86c7 + the shared-bottleneck
writer (expertium/model/sm189_writeback.py: SharedBottleneckWriters, PicardShared, install_scorer's shared branch) and
the from-scratch trainer scripts/sm199_train.py. Writer and recipe suggested by Logic (Anki RWKV Discord), ported by
hand from Logiquo/anki-rwkv@08fc4c59 (+ 5bfa2b74). Proof models with real weights: the six-layer Tiny Instant-Only
with session inputs (SM183) and its five-layer cut (deck:1 = rwkv_modules.1.blocks.1.* removed, as SM190's).

  C0  run tree: the only files changed since 7b7a86c7 are the writer module and the new trainer; no source edits
  C1  defaults = SM195's path bitwise: in wt/sm195-run (7b7a86c7) and in wt/sm199-run, SM189's two-writer Picard on
      the six-layer model (training path K = 3 unroll 2: logits and every gradient; scorer hook fp32 and w8 install:
      the interleaved-stream output) are equal bit for bit
  C2  parameter counts (session inputs): writer 18,424; five-layer 166,100 + 18,424 = 184,524; six-layer 185,825;
      six-layer + writer 204,249; layer steps; h_sup source = user:0 (step 4 of both); written steps card:0, deck:0,
      note:0 = steps 0, 1, 2; the writer's init values
  C3  the writer equals design.md section 1's formulas, written out independently, on random inputs (float32)
  C4  writers off / zero gate = stock bitwise: the trainer's no-writer path equals the stock forward; the shared
      writer with every gate at zero equals the stock forward (logits) and the stock gradients (every trunk parameter),
      on the five-layer cut and the six-layer model
  C5  no leak: rows before a perturbation are unchanged (future rows); an answer row's inputs do not reach its own
      query (or anything before it); the writes change the logits; deck / note answer rows = card answer rows
  C6  Picard K = 8 equals the true online recurrence (one answer row at a time, PicardShared.online) on two users
      within 1e-4 (logits), at the init gates and with every gate raised (W_g bias 0); K = 3 reported
  C7  scorer (small_model_heldout.py --emulate-gpu-path, REF, 2 users, session inputs): the shared writer with the
      zero gate (SM189_ZERO_GATE=1) equals the stock rows (0.0) on the five-layer cut and the six-layer model; the
      writers' init changes the rows; the rows carry 166,100 / 185,825 parameters. T24 needs the GPU path: GPU smoke G3
  C8  trainer smoke (CPU, from scratch, 1 user, 1,200 reviews): arms a (five + writer), b (six), c (six + writer)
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
R = Path("C:/Users/jonat/workspace/wt/sm199-run")
R195 = Path("C:/Users/jonat/workspace/wt/sm195-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm199/work/sm199-check")
BASE = ("C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/E89-F65e-F77a/"
        "master.pth")
SIX, FIVE = "w64-c1-d2p1u1", "w64-c1-d1p1u1"
DROP = "rwkv_modules.1.blocks.1."
RUN_BASE = "7b7a86c7"
CHANGED = ["expertium/model/sm189_writeback.py", "scripts/sm199_train.py"]
USERS_732 = [2388, 4676]
CAP = 1200


def tree(path):
    sys.path.insert(0, str(path))
    os.chdir(path)


def load(arch):
    import torch
    from expertium import variants
    sd = torch.load(BASE, map_location="cpu", weights_only=True)
    if arch == FIVE:
        sd = {k: v for k, v in sd.items() if not k.startswith(DROP)}
    m = variants.build(arch).float()
    m.load_state_dict(sd, strict=True)
    return m.eval(), sd


def batch_of(user, cap=CAP):
    from scripts.sm195_train import load_user
    _, batch, n = load_user((user, cap, 2025))
    return batch, n


# ------------------------------------------------------------------ C1 (run in each tree)
def defaults_part(which):
    import torch
    tree(R195 if which == "sm195" else R)
    from scripts import sm195_train as t
    from expertium.model import sm189_writeback as wb
    model, _ = load(SIX)
    torch.manual_seed(199)
    writers = wb.Writers()
    batch, _ = batch_of(USERS_732[0])
    model.zero_grad(set_to_none=True)
    logits, _ = t.logits_of(model, writers, batch, 3, 2, source="user_id:0")
    ce, _, _ = wb.instant_losses(logits, batch.labels)
    ce.backward()
    out = {"logits": logits.detach()}
    out.update({"g:" + k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})
    out.update({"gw:" + k: p.grad.clone() for k, p in writers.named_parameters() if p.grad is not None})
    WORK.mkdir(parents=True, exist_ok=True)
    wpath = WORK / "sm189-writers-seed199.pth"
    torch.save(writers.state_dict(), wpath)
    for weights in ("fp32", "w8"):
        m2, _ = load(SIX)
        wb.install_scorer(m2, str(wpath), k=3, weights=weights, zero_gate=False)
        start = batch.start.to(m2.features2card[0].weight.dtype)
        with torch.no_grad():
            x0 = m2.features2card(start)
            out[f"scorer_{weights}"] = m2._interleaved_streams(x0, batch.sub_gather, batch.sub_gather_lens,
                                                               batch.time_shift_selects, batch.skips)
    torch.save(out, WORK / f"defaults-{which}.pt")
    return {"tensors": len(out), "ok": True}


def defaults():
    import torch
    res = {}
    for which in ("sm195", "sm199"):
        res[which] = sub("defaults_" + which)
    a, b = torch.load(WORK / "defaults-sm195.pt"), torch.load(WORK / "defaults-sm199.pt")
    diff = sorted(k for k in a if k not in b or not torch.equal(a[k], b[k]))
    res.update({"tensors": len(a), "same_keys": set(a) == set(b), "not_bitwise": diff,
                "grad_tensors": sum(k.startswith("g") for k in a)})
    res["ok"] = res["same_keys"] and not diff and res["grad_tensors"] > 10 and all(
        res[w].get("ok") for w in ("sm195", "sm199"))
    return res


# ------------------------------------------------------------------ C2 / C3
def counts():
    import torch
    tree(R)
    from expertium import variants
    from expertium.model import sm189_writeback as wb
    five, six = variants.build(FIVE), variants.build(SIX)
    torch.manual_seed(5)
    w = wb.SharedBottleneckWriters()
    pw = sum(p.numel() for p in w.parameters())
    p5, p6 = sum(p.numel() for p in five.parameters()), sum(p.numel() for p in six.parameters())
    pc5, pc6 = wb.PicardShared(five, w), wb.PicardShared(six, w)
    steps5, steps6 = [list(s) for s in five.layer_steps], [list(s) for s in six.layer_steps]
    shared = {n: p.numel() for n, p in w.named_parameters() if not n.startswith(("heads.", "stream_bias."))}
    per = {s: sum(p.numel() for n, p in w.named_parameters() if n.startswith((f"heads.{s}.", f"stream_bias.{s}")))
           for s in w.streams}
    init = {}
    for s in w.streams:
        h = w.heads[s]
        init[s] = {"W_g_bias": sorted({float(x) for x in h["W_g"].bias}), "W_g_weight_zero": bool((h["W_g"].weight == 0).all()),
                   "W_v_scale_bias": sorted({float(x) for x in h["W_v_scale"].bias}),
                   "W_v_scale_weight_zero": bool((h["W_v_scale"].weight == 0).all()),
                   "W_a_zero_weight_bias": bool((h["W_a"].weight == 0).all() and (h["W_a"].bias == 0).all()),
                   "W_v_bias_zero": bool((h["W_v"].bias == 0).all()), "W_v_weight_std": round(float(h["W_v"].weight.std()), 4),
                   "stream_bias_zero": bool((w.stream_bias[s] == 0).all())}
    res = {"writer": pw, "writer_shared_part": sum(shared.values()), "writer_per_stream": per, "five": p5, "six": p6,
           "a_total": p5 + pw, "c_total": p6 + pw, "layer_steps_five": steps5, "layer_steps_six": steps6,
           "source_step_five": steps5.index(list(pc5.source)), "source_step_six": steps6.index(list(pc6.source)),
           "written_steps_five": [steps5.index([i, 0]) for i in pc5.targets],
           "written_steps_six": [steps6.index([i, 0]) for i in pc6.targets], "init": init}
    res["ok"] = (pw == 18424 and res["writer_shared_part"] == 3352 and all(v == 5024 for v in per.values())
                 and p5 == 166100 and p5 + pw == 184524 and p6 == 185825 and p6 + pw == 204249
                 and res["source_step_five"] == res["source_step_six"] == 4 and list(pc5.source) == [4, 0]
                 and res["written_steps_five"] == res["written_steps_six"] == [0, 1, 2]
                 and steps6 == steps5 + [[1, 1]]
                 and all(v["W_g_bias"] == [-2.5 if s == "card" else -3.0] and v["W_g_weight_zero"]
                         and v["W_v_scale_bias"] == [-1.0] and v["W_v_scale_weight_zero"] and v["W_a_zero_weight_bias"]
                         and v["W_v_bias_zero"] and 0.07 <= v["W_v_weight_std"] <= 0.09 and v["stream_bias_zero"]
                         for s, v in init.items()))
    return res


def formulas():
    """design.md section 1 written out with plain tensor algebra (no nn.functional): LayerNorm = (x - mean) /
    sqrt(var + 1e-5) * w + b; SiLU = x sigmoid(x); unit vectors per 16-wide head; gates as products of sigmoids."""
    import torch
    tree(R)
    from expertium.model import sm189_writeback as wb
    g = torch.Generator().manual_seed(3)
    torch.manual_seed(11)
    w = wb.SharedBottleneckWriters()
    with torch.no_grad():   # random every parameter, so no zero-init hides a term
        for p in w.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    M = 37
    hs, hx = torch.randn(M, 64, generator=g), torch.randn(M, 64, generator=g)

    def ln(x, mod):
        mu = x.mean(-1, keepdim=True)
        var = ((x - mu) ** 2).mean(-1, keepdim=True)
        return (x - mu) / torch.sqrt(var + 1e-5) * mod.weight + mod.bias

    def lin(x, mod):
        return x @ mod.weight.T + (mod.bias if mod.bias is not None else 0.0)

    def unit(x):
        x = x.view(M, 4, 16)
        return x / torch.clamp(torch.sqrt((x * x).sum(-1, keepdim=True)), min=1e-12)

    def sig(x):
        return 1.0 / (1.0 + torch.exp(-x))
    worst = {}
    with torch.no_grad():
        for s in w.streams:
            h = w.heads[s]
            pre = lin(ln(hs, w.norm_sup), w.fc_sup) + lin(ln(hs - hx, w.norm_delta), w.fc_delta) + w.stream_bias[s]
            z = pre * sig(pre)
            k_hat = unit(lin(z, h["W_k"]))
            v = sig(lin(z, h["W_v_scale"])).view(M, 4, 1) * unit(lin(z, h["W_v"]))
            a = sig(lin(z, h["W_g"])).view(M, 4, 1) * sig(lin(z, h["W_a"])).view(M, 4, 16)
            kd2, k2, v2, a2, _ = w.stream(s, hs, hx)
            worst[s] = max(float((kd2 - k_hat).abs().max()), float((k2 - k_hat * a).abs().max()),
                           float((v2 - v).abs().max()), float((a2 - a).abs().max()))
            # the write itself: S <- S + (v - S k_hat)(a * k_hat)^T per head, against one RWKV-7 step (w 1, r 0)
        from expertium.model.rwkv_ops import single_timestep
        S = torch.randn(M, 4, 16, 16, generator=g)
        kd2, k2, v2, a2, _ = w.stream("deck", hs, hx)
        _, nxt = single_timestep(torch.zeros(M, 4, 16), k2, v2, torch.ones(M, 4, 16), a2, kd2, S)
        Sk = (S @ kd2.unsqueeze(-1)).squeeze(-1)
        delta = S + (v2 - Sk).unsqueeze(-1) @ (a2 * kd2).unsqueeze(-2)
        write_err = float((nxt - delta).abs().max())
    res = {"max_abs_per_stream": worst, "write_step_max_abs": write_err}
    res["ok"] = all(v <= 1e-6 for v in worst.values()) and write_err <= 1e-5
    return res


# ------------------------------------------------------------------ C4 / C5 / C6
def zero_gate():
    import torch
    tree(R)
    from scripts import sm199_train as t
    from expertium.model import sm189_writeback as wb
    batch, n = batch_of(USERS_732[0])
    res = {"user": USERS_732[0], "reviews": n}
    for arch in (FIVE, SIX):
        model, _ = load(arch)
        torch.manual_seed(199)
        w = wb.SharedBottleneckWriters()
        with torch.no_grad():
            stock = model.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens,
                                                batch.time_shift_selects, batch.skips, batch.num_data)[3]
            off, _ = t.instant_logits_of(model, None, batch, 3, 2, "user_id:0")
            zg, _ = t.instant_logits_of(model, w, batch, 3, 2, "user_id:0", zero_gate=True)
            live, _ = t.instant_logits_of(model, w, batch, 3, 2, "user_id:0")
        grads = {}
        for tag, writers, zgate in (("off", None, False), ("zero", w, True)):
            model.zero_grad(set_to_none=True)
            logits, _ = t.instant_logits_of(model, writers, batch, 3, 2, "user_id:0", zero_gate=zgate)
            ce, _, _ = wb.instant_losses(logits, batch.labels)
            ce.backward()
            grads[tag] = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        same_keys = set(grads["off"]) == set(grads["zero"])
        not_bitwise = sorted(k for k in grads["off"] if k in grads["zero"]
                             and not torch.equal(grads["off"][k], grads["zero"][k]))
        res[arch] = {"off_equals_stock_bitwise": bool(torch.equal(off, stock)),
                     "zero_gate_equals_stock_bitwise": bool(torch.equal(zg, stock)),
                     "gradients": len(grads["off"]), "gradient_keys_same": same_keys,
                     "gradients_not_bitwise": not_bitwise,
                     "gradients_max_abs": max(float((grads["off"][k] - grads["zero"][k]).abs().max())
                                              for k in grads["off"] if k in grads["zero"]),
                     "writes_change_logits_max_abs": float((live - stock).abs().max())}
    res["ok"] = all(res[a]["off_equals_stock_bitwise"] and res[a]["zero_gate_equals_stock_bitwise"]
                    and res[a]["gradient_keys_same"] and not res[a]["gradients_not_bitwise"]
                    and res[a]["writes_change_logits_max_abs"] > 0 for a in (FIVE, SIX))
    return res


def causality():
    import torch
    tree(R)
    from scripts import sm199_train as t
    from expertium.model import sm189_writeback as wb
    model, _ = load(FIVE)
    torch.manual_seed(199)
    w = wb.SharedBottleneckWriters()
    with torch.no_grad():   # stronger writes than the init (gate bias 0) so a leak could not hide in a small gate
        for s in w.streams:
            w.heads[s]["W_g"].bias.zero_()
    batch, n = batch_of(USERS_732[0])
    out = {"user": USERS_732[0], "reviews": n}
    with torch.no_grad():
        base, st = t.instant_logits_of(model, w, batch, 3, 1, "user_id:0")
        stock, _ = t.instant_logits_of(model, None, batch, 3, 1, "user_id:0")
    pc = wb.PicardShared(model, w)
    x0 = model.features2card(batch.start.to(model.features2card[0].weight.dtype))
    _, upd, ans = pc._setup(x0, batch.sub_gather, batch.skips)
    out["answer_rows"] = int(ans.numel())
    out["deck_note_answer_rows_equal_card"] = bool(torch.equal(upd[0], upd[1]) and torch.equal(upd[0], upd[2]))
    out["writes_change_logits_max_abs"] = float((base - stock).abs().max())
    out["gate_means"] = {k: round(v, 5) for k, v in st.items() if k.startswith("a_mean")}
    N = batch.start.shape[0]
    flat = base.reshape(N, 4)
    labels = batch.labels.float().reshape(-1, batch.labels.shape[-1])
    is_query = labels[:, 6] > 0.5
    cut_at = N // 2
    pert = batch.start.clone()
    pert[cut_at:] += 5.0
    with torch.no_grad():
        p_cut, _ = t.instant_logits_of(model, w, dataclasses.replace(batch, start=pert), 3, 1, "user_id:0")
    out["future_perturbation_max_abs"] = float((p_cut.reshape(N, 4)[:cut_at] - flat[:cut_at]).abs().max())
    out["future_perturbation_changes_later_rows"] = float((p_cut.reshape(N, 4)[cut_at:] - flat[cut_at:]).abs().max())
    worst, checked = 0.0, 0
    q_rows = torch.nonzero(is_query[:-1] & ~is_query[1:]).flatten()
    for rq in q_rows[torch.linspace(0, len(q_rows) - 1, 6).long()].tolist():
        pert = batch.start.clone()
        pert[rq + 1] += 10.0   # the answer row right after query rq
        with torch.no_grad():
            p_ans, _ = t.instant_logits_of(model, w, dataclasses.replace(batch, start=pert), 3, 1, "user_id:0")
        worst = max(worst, float((p_ans.reshape(N, 4)[:rq + 1] - flat[:rq + 1]).abs().max()))
        checked += 1
    out["answer_to_own_query_max_abs"], out["answer_rows_checked"] = worst, checked
    out["ok"] = (out["deck_note_answer_rows_equal_card"] and out["writes_change_logits_max_abs"] > 0
                 and out["future_perturbation_max_abs"] == 0.0 and out["future_perturbation_changes_later_rows"] > 0
                 and out["answer_to_own_query_max_abs"] == 0.0 and checked == 6)
    return out


def online():
    import torch
    tree(R)
    from expertium.model import sm189_writeback as wb
    from expertium.model.sm189_writeback import instant_logits
    model, _ = load(FIVE)
    res = {}
    for gates in ("init", "raised"):
        torch.manual_seed(199)
        w = wb.SharedBottleneckWriters().eval()
        if gates == "raised":
            with torch.no_grad():
                for s in w.streams:
                    w.heads[s]["W_g"].bias.zero_()
        for user in USERS_732:
            batch, n = batch_of(user, 150)
            x0 = model.features2card(batch.start.to(model.features2card[0].weight.dtype))
            args = (x0, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects, batch.skips)
            with torch.no_grad():
                ref = instant_logits(model, wb.PicardShared(model, w).online(*args).view(batch.num_data, -1, 64))
                d = {}
                for K in (1, 3, 8):
                    x = wb.PicardShared(model, w, k=K).streams(*args)
                    d[f"K{K}"] = float((instant_logits(model, x.view(batch.num_data, -1, 64)) - ref).abs().max())
            res[f"{gates}_{user}"] = {"reviews": n, "max_abs_vs_online": d}
    res["ok"] = all(v["max_abs_vs_online"]["K8"] <= 1e-4 and v["max_abs_vs_online"]["K1"] > v["max_abs_vs_online"]["K8"]
                    for k, v in res.items() if isinstance(v, dict))
    return res


# ------------------------------------------------------------------ C7 scorer, C8 trainer smoke
def scorer_runs():
    import torch
    tree(R)
    from expertium.model.sm189_writeback import SharedBottleneckWriters
    WORK.mkdir(parents=True, exist_ok=True)
    users = WORK / "users-c7.json"
    users.write_text(json.dumps({"users": USERS_732}))
    sd = torch.load(BASE, map_location="cpu", weights_only=True)
    torch.save({k: v for k, v in sd.items() if not k.startswith(DROP)}, WORK / "five-cut.pth")
    torch.manual_seed(199)
    wpath = WORK / "writers-init.pth"
    torch.save(SharedBottleneckWriters().state_dict(), wpath)
    runs = {}
    for name, arch, pth, extra in (
            ("five_stock", FIVE, WORK / "five-cut.pth", {}),
            ("five_zero", FIVE, WORK / "five-cut.pth", {"SM189_WRITERS": str(wpath), "SM189_ZERO_GATE": "1"}),
            ("five_init", FIVE, WORK / "five-cut.pth", {"SM189_WRITERS": str(wpath)}),
            ("six_stock", SIX, BASE, {}),
            ("six_zero", SIX, BASE, {"SM189_WRITERS": str(wpath), "SM189_ZERO_GATE": "1"})):
        out = WORK / f"rows-c7-{name}.jsonl"
        out.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                                  "SM189_SOURCE", "RWKV_DELETED_CARDS",
                                                                  "EXPERTIUM_END_TO_START", "SM11_INPUTS")}
        env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "4", "SM179_INPUTS": "session",
                    **extra})
        cmd = [PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--device", "cpu",
               "--emulate-gpu-path", "--pool", "732", "--users-file", str(users), "--model",
               f"m=expertium:{arch}:{pth}", "--only", "m/w8+s8hx8", "--inputs", "e2s-query",
               "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows", "--out", str(out)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=R, env=env, capture_output=True, text=True)
        (WORK / f"c7-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        got = {}
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if "benchmark" in r:
                    got[r["user_id"]] = (r["benchmark"]["instant"]["LogLoss"], r.get("instant_log_loss"),
                                         r.get("parameters"))
        runs[name] = {"exit": p.returncode, "seconds": round(time.time() - t0), "users": got,
                      "hook_line": next((ln[:1500] for ln in p.stdout.splitlines() if "SM189 {" in ln), None)}

    def diff(a, b):
        ua, ub = runs[a]["users"], runs[b]["users"]
        if len(ua) != len(USERS_732) or set(ua) != set(ub):
            return None
        return max(max(abs(ua[u][0] - ub[u][0]), abs((ua[u][1] or 0) - (ub[u][1] or 0))) for u in ua)
    res = {"runs": runs, "five_zero_vs_stock": diff("five_zero", "five_stock"),
           "six_zero_vs_stock": diff("six_zero", "six_stock"), "five_writers_live": diff("five_init", "five_stock"),
           "parameters": {k: sorted({v[2] for v in r["users"].values()}) for k, r in runs.items()}}
    res["ok"] = (res["five_zero_vs_stock"] == 0.0 and res["six_zero_vs_stock"] == 0.0
                 and (res["five_writers_live"] or 0) > 0 and res["parameters"]["five_stock"] == [166100]
                 and res["parameters"]["six_stock"] == [185825]
                 and all("'sm199_writer': 'shared'" in (runs[k]["hook_line"] or "") for k in
                         ("five_zero", "five_init", "six_zero")))
    return res


def trainer_smoke():
    res = {}
    for arm, arch, writer in (("a", FIVE, "shared24"), ("b", SIX, "none"), ("c", SIX, "shared24")):
        out = WORK / f"train-smoke-{arm}"
        env = dict(os.environ, SM179_INPUTS="session", CUDA_VISIBLE_DEVICES="-1")
        for k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START"):
            env.pop(k, None)
        t0 = time.time()
        p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm199_train.py"), "--arch", arch, "--writer", writer,
                            "--out", str(out), "--user-list", str(USERS_732[0]), "--max-reviews", str(CAP),
                            "--workers", "1", "--log-every", "1"], cwd=R, env=env, capture_output=True, text=True)
        (WORK / f"train-smoke-{arm}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        r = {"exit": p.returncode, "seconds": round(time.time() - t0)}
        try:
            j = json.loads((out / "result.json").read_text())
            r.update({k: j.get(k) for k in ("status", "users", "steps", "reviews", "trunk_parameters",
                                            "writer_parameters", "arch", "writer", "streams", "optimizer_groups",
                                            "writer_gate_means_last_window", "nonfinite_users")})
            logs = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{\"users\"")]
            r["ce"] = [x["ce"] for x in logs]
        except Exception:
            r["tail"] = (p.stdout + p.stderr)[-1200:]
        want = {"a": (166100, 18424), "b": (185825, 0), "c": (185825, 18424)}[arm]
        r["ok"] = (p.returncode == 0 and r.get("status") == "smoke" and r.get("steps") == 1
                   and (r.get("trunk_parameters"), r.get("writer_parameters")) == want
                   and r.get("nonfinite_users") == 0 and bool(r.get("ce")) and all(0 < c < 5 for c in r["ce"]))
        res[arm] = r
    res["ok"] = all(res[a]["ok"] for a in "abc")
    return res


def sub(name):
    env = dict(os.environ, SM179_INPUTS="session")
    p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env, capture_output=True, text=True)
    (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "exit": p.returncode, "tail": (p.stdout + p.stderr)[-1500:]}


PARTS = {"C1_defaults_sm195_path": defaults, "C2_counts": counts, "C3_formulas": formulas,
         "C4_zero_gate": zero_gate, "C5_causality": causality, "C6_online": online, "C7_scorer": scorer_runs,
         "C8_trainer": trainer_smoke}
INNER = {"defaults_sm195": lambda: defaults_part("sm195"), "defaults_sm199": lambda: defaults_part("sm199"), **PARTS}


def main():
    if sys.argv[1:2] == ["part"]:
        print(json.dumps(INNER[sys.argv[2]]()))
        return
    if sys.argv[1:2] != ["cpu"]:
        raise SystemExit(__doc__)
    only = sys.argv[2:] or list(PARTS)
    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    head = subprocess.check_output(["git", "-C", str(R), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(R), "diff", "--name-only", RUN_BASE, head], text=True).split()
    t = {"run_tree_head": head, "changed_since_sm195_run": changed,
         "run_tree_dirty": bool(subprocess.check_output(["git", "-C", str(R), "status", "--porcelain", "rwkv",
                                                         "scripts", "expertium"], text=True).strip())}
    t["ok"] = changed == CHANGED and not t["run_tree_dirty"]
    res = {"C0_tree": t}
    for name in only:
        res[name] = PARTS[name]() if name == "C1_defaults_sm195_path" else sub(name)
        print(name, res[name].get("ok"), flush=True)
    res["all_ok"] = all(res[k]["ok"] for k in ["C0_tree"] + list(PARTS)) if not sys.argv[2:] else False
    res["seconds"] = round(time.time() - started)
    target = HERE / ("check-cpu-sm199.json" if not sys.argv[2:] else "check-cpu-sm199-partial.json")
    target.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["ok"] if isinstance(v, dict) and "ok" in v else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()

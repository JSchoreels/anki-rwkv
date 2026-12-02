"""SM195 CPU proofs (design.md "Proofs"): python sm195_check.py cpu  ->  check-cpu-sm195.json

Runs on the CPU only (CUDA hidden), in the run tree wt/sm195-run (SM189's writer code + scripts/sm195_train.py).
SM189's proofs (artifacts/small-model/sm189/sm189_check.py on branch sm189) on the Small architecture (w64, 13 layer
steps, writers reading after user:2), for both heads, plus the trainer equivalence with SM189 (K1a).
"""
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # an empty value is dropped on Windows
os.environ["RWKV_NO_JIT"] = "1"
os.environ["PYTORCH_JIT"] = "0"
HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm195-run")
SM189_RUN_COMMIT = "37b5561b"
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm195/work/sm195-check")
TRACK = "E89-F65e-F77a"
RS = "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/"
BASES = {"th": RS + "sm185-th-ses-p2/expertium/" + TRACK + "/master.pth",     # Small two-head with session inputs
         "io": RS + "sm185-io-ses-p2/expertium/" + TRACK + "/master.pth",     # Small Instant-Only with session inputs
         "tiny": RS + "sm183-io-ses-p2/expertium/" + TRACK + "/master.pth"}   # SM189 arm B's base (K1a only)
ARCH = "w64"
SOURCE = "user_id:2"
USERS_732 = [2388, 4676]          # the two smallest users of the 732 set (3,685 and 3,716 reviews)
TRAIN_USER_CAP = 1200             # reviews of the batches used for the model-level proofs (CPU reference loops)
FORMATS = ("w8+s8hx8", "w8+lr2.16.4q8x8", "w8+lr2.16.4q6x8")   # REF, T24, F6 (Small's shipped format)


def outputs(model, batch):
    with __import__("torch").no_grad():
        return model.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens,
                                           batch.time_shift_selects, batch.skips, batch.num_data)


def model_proofs(base_key):
    """K1b, K2-K4 on one Small base: stock vs routed Picard gate 0 (bitwise, every head output and the loss),
    causality and update-only writes, parameter counts."""
    sys.path.insert(0, str(R))
    os.chdir(R)
    import torch
    from expertium import variants
    from expertium.model import sm189_writeback as wb
    import importlib
    train = importlib.import_module("scripts.sm195_train")
    torch.manual_seed(195)
    sd = torch.load(BASES[base_key], map_location="cpu", weights_only=True)

    def fresh():
        m = variants.build(ARCH).float()
        m.load_state_dict(sd, strict=True)
        return m.eval()
    model = fresh()
    writers = wb.Writers().eval()
    out = {"base": BASES[base_key], "layer_steps": [list(s) for s in model.layer_steps],
           "source_step": list(wb.parse_source(model, SOURCE)),
           "trunk_parameters": sum(p.numel() for p in model.parameters()),
           "writer_parameters": sum(p.numel() for p in writers.parameters())}
    user, batch, n = train.load_user((USERS_732[0], TRAIN_USER_CAP, 2025))
    out["user"], out["reviews"] = user, n
    names = ("ahead_logits", "w", "w_log_p", "p_logits", "s_raw", "d_raw")
    stock = outputs(model, batch)
    with torch.no_grad():
        stock_loss = model.get_loss(batch).average_loss
    # K1b: the control path (Routed without writers) leaves the model's class method in place
    ctl = fresh()
    train.Routed(ctl, None, 3, SOURCE)
    out["K1b_ctl_route_untouched"] = "_interleaved_streams" not in ctl.__dict__
    out["K1b_ctl_equals_stock_bitwise"] = all(torch.equal(a, b) for a, b in zip(outputs(ctl, batch), stock))

    def routed(k, zero_gate=False, b=batch):
        m = fresh()
        train.Routed(m, writers, k, SOURCE, zero_gate=zero_gate)
        o = outputs(m, b)
        with torch.no_grad():
            loss = m.get_loss(b).average_loss
        return o, loss
    zero, zero_loss = routed(3, zero_gate=True)
    on1, _ = routed(1)
    on3, on3_loss = routed(3)
    on4, _ = routed(4)
    out["K2_zero_gate_equals_stock_bitwise"] = {nm: bool(torch.equal(a, b)) for nm, a, b in zip(names, zero, stock)}
    out["K2_zero_gate_loss_equal"] = bool(torch.equal(zero_loss, stock_loss))
    out["K2_picard1_equals_stock_bitwise"] = all(torch.equal(a, b) for a, b in zip(on1, stock))
    out["K3_writes_change_max_abs"] = {nm: float((a.float() - b.float()).abs().max()) for nm, a, b in
                                       zip(names, on3, stock) if a.numel() > 1}
    out["K3_loss_stock_vs_writes"] = [float(stock_loss), float(on3_loss)]
    out["K3_picard_k3_vs_k4_max_abs_p_logit"] = float((on3[3] - on4[3]).abs().max())
    # the instant path of SM189 (logits_of) on the same writers agrees with the routed path
    with torch.no_grad():
        il, st3 = train.logits_of(model, writers, batch, 3, 1, source=SOURCE)
    out["instant_path_vs_routed_max_abs"] = float((il - on3[3]).abs().max())
    out["answer_rows"], out["rows"] = st3["answer_rows"], int(batch.start.shape[0])
    labels = batch.labels.float().reshape(-1, batch.labels.shape[-1])
    is_query = labels[:, 6] > 0.5
    out["answer_rows_equal_non_query_rows"] = int((~is_query).sum()) == st3["answer_rows"]
    # causality: future rows perturbed -> earlier outputs unchanged; an answer row perturbed -> its own query unchanged
    N = batch.start.shape[0]

    def flat(o):
        return torch.cat([o[3].reshape(N, -1).float(), o[1].reshape(N, -1).float(), o[4].reshape(N, -1).float(),
                          o[5].reshape(N, -1).float()], 1)
    ref = flat(on3)
    cut = N // 2
    pert = batch.start.clone()
    pert[cut:] += 5.0
    p_cut, _ = routed(3, b=dataclasses.replace(batch, start=pert))
    out["K4_future_perturbation_max_abs_before_cut"] = float((flat(p_cut)[:cut] - ref[:cut]).abs().max())
    worst = 0.0
    q_rows = torch.nonzero(is_query[:-1] & ~is_query[1:]).flatten()
    for rq in q_rows[torch.linspace(0, len(q_rows) - 1, 5).long()].tolist():
        pert = batch.start.clone()
        pert[rq + 1] += 10.0
        p_ans, _ = routed(3, b=dataclasses.replace(batch, start=pert))
        worst = max(worst, float((flat(p_ans)[:rq + 1] - ref[:rq + 1]).abs().max()))
    out["K4_answer_to_own_query_max_abs"] = worst
    ok = out["K1b_ctl_route_untouched"] and out["K1b_ctl_equals_stock_bitwise"] \
        and all(out["K2_zero_gate_equals_stock_bitwise"].values()) and out["K2_zero_gate_loss_equal"] \
        and out["K2_picard1_equals_stock_bitwise"] and out["K3_writes_change_max_abs"]["p_logits"] > 0 \
        and (base_key == "io" or out["K3_writes_change_max_abs"]["w"] > 0) \
        and out["instant_path_vs_routed_max_abs"] == 0.0 \
        and out["K4_future_perturbation_max_abs_before_cut"] == 0.0 and out["K4_answer_to_own_query_max_abs"] == 0.0 \
        and out["answer_rows_equal_non_query_rows"] and out["writer_parameters"] == 85136 \
        and out["source_step"] == [4, 2]
    out["ok"] = bool(ok)
    return out


def trainer_equivalence():
    """K1a: scripts/sm195_train.py with SM189's settings (Tiny arch, instant loss, h_sup after user:0) trains exactly as
    scripts/sm189_train.py (both in this run tree, unchanged from 37b5561b): control and write-back, 2 users, 600
    reviews each, both phases; every saved tensor equal."""
    import torch
    res = {}
    env = {k: v for k, v in os.environ.items() if k not in ("SM189_WRITERS", "SM189_ZERO_GATE")}
    env.update({"SM179_INPUTS": "session", "CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "4"})
    common = ["--base", BASES["tiny"], "--users", "2388,4676", "--max-reviews", "600", "--workers", "1",
              "--log-every", "1"]
    for arm in ("ctl", "wb"):
        outs = {}
        for script, extra in (("sm189_train.py", []),
                              ("sm195_train.py", ["--arch", "w64-c1-d2p1u1", "--loss", "instant", "--source",
                                                  "user_id:0"])):
            o = WORK / f"k1a-{arm}-{script[:5]}"
            p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / script), "--arm", arm, "--out", str(o)]
                               + common + extra, cwd=R, env=env, capture_output=True, text=True)
            (WORK / f"k1a-{arm}-{script[:5]}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
            outs[script] = (p.returncode, o)
        same = True
        for f in ("master.pth",) + (("writers.pth",) if arm == "wb" else ()):
            a = torch.load(outs["sm189_train.py"][1] / f, weights_only=True)
            b = torch.load(outs["sm195_train.py"][1] / f, weights_only=True)
            same = same and set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
        res[arm] = {"exits": [outs[s][0] for s in outs], "bitwise": bool(same)}
    res["ok"] = all(res[a]["bitwise"] and res[a]["exits"] == [0, 0] for a in ("ctl", "wb"))
    return res


def codec_proofs():
    """K5: the write-aware codec loops with every write a no-op equal the scorer's stock card WKV codecs (REF int8 rows;
    T24 and F6 low-rank) on real card:0 tensors of Small two-head with session inputs (SM185)."""
    sys.path.insert(0, str(R))
    os.chdir(R)
    import torch
    from expertium import variants
    from expertium.model import sm189_writeback as wb
    from scripts import state_vq, state_lowrank
    from scripts.small_model_heldout import parse_variant
    import importlib
    train = importlib.import_module("scripts.sm195_train")
    sd = torch.load(BASES["th"], map_location="cpu", weights_only=True)
    model = variants.build(ARCH).float()
    model.load_state_dict(sd, strict=True)
    model.eval()
    _, batch, _ = train.load_user((USERS_732[1], TRAIN_USER_CAP, 2025))
    maps = wb.stream_maps(batch.sub_gather, batch.start.shape[0], torch.device("cpu"))
    out = {}
    with torch.no_grad():
        x0 = model.features2card(batch.start)
        fg, fs, _, _ = maps[0]
        s = max(range(len(fs)), key=lambda j: batch.sub_gather_lens[0][j])   # the split of the longest cards
        L = batch.sub_gather_lens[0][s]
        x_in = x0.index_select(0, fg).split(fs)[s].view(-1, L, model.d_model)
        sel, sk = batch.time_shift_selects[0][s].view(-1, L), batch.skips[0][s].view(-1, L)
        r, k, v, w, a, kd, _, _ = wb.pre_wkv(model.rwkv_modules[0].blocks[0].time_mixer, x_in, sel)
        zeros = [torch.zeros_like(r) for _ in range(4)]
        for label in FORMATS:
            _, bits = parse_variant(label)
            if isinstance(bits, state_lowrank.LowRankCodec):
                codec = state_lowrank.LowRankScoreCodec(bits)
            else:
                codec = state_vq.int_score_codecs(bits.wkv_bits, bits.shift_bits)[0]
            state_vq.SCORE.clear()
            state_vq.SCORE[0] = codec
            stock = state_vq.score_wkv(r, k, v, w, a, kd, sk, 0)
            mine = wb.coded_wkv(codec, r, k, v, w, a, kd, sk, *zeros, span_write=False)
            spanned = wb.coded_wkv(codec, r, k, v, w, a, kd, sk, *zeros)
            out[label] = {"cards": int(r.shape[0]), "steps": int(L), "max_abs": float((stock - mine).abs().max()),
                          "bitwise": bool(torch.equal(stock, mine)),
                          "with_write_column_max_abs": float((stock - spanned).abs().max())}
    state_vq.SCORE.clear()
    out["ok"] = all(v["bitwise"] for v in out.values() if isinstance(v, dict))
    return out


def scorer_runs():
    """K6: the scorer on 2 small 732-set users, REF, CPU (--emulate-gpu-path), Small two-head with session inputs
    (SM185): SM189_WRITERS with every write a no-op == flag unset (both heads); with the writers' real init both heads'
    predictions change (the hook is live and the source user_id:2 is accepted)."""
    import torch
    WORK.mkdir(parents=True, exist_ok=True)
    users = WORK / "users-k6.json"
    users.write_text(json.dumps({"users": USERS_732}))
    sys.path.insert(0, str(R))
    from expertium.model.sm189_writeback import Writers
    torch.manual_seed(195)
    wpath = WORK / "writers-init.pth"
    torch.save(Writers().state_dict(), wpath)
    src = {"SM189_SOURCE": SOURCE}
    runs = {"run_tree": {}, "zero_gate": {"SM189_WRITERS": str(wpath), "SM189_ZERO_GATE": "1", **src},
            "init_writers": {"SM189_WRITERS": str(wpath), **src}}
    rows = {}
    for name, extra in runs.items():
        out = WORK / f"rows-k6-{name}.jsonl"
        out.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                                  "SM189_SOURCE", "RWKV_DELETED_CARDS",
                                                                  "EXPERTIUM_END_TO_START", "SM11_INPUTS")}
        env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "4",
                    "SM179_INPUTS": "session", **extra})
        cmd = [PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--device", "cpu",
               "--emulate-gpu-path", "--pool", "732", "--users-file", str(users), "--model",
               f"th=expertium:{ARCH}:{BASES['th']}", "--only", "th/w8+s8hx8", "--inputs", "e2s-query",
               "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows", "--out", str(out)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=R, env=env, capture_output=True, text=True)
        log = (p.stdout + p.stderr)[-3000:]
        (WORK / f"k6-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        got = {}
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if "benchmark" in r:
                    got[r["user_id"]] = (r["benchmark"]["instant"]["LogLoss"], r["benchmark"]["ahead"]["LogLoss"])
        rows[name] = {"exit": p.returncode, "seconds": round(time.time() - t0), "users": got,
                      "sm189_line": [l for l in log.splitlines() if "SM189" in l][-1:] or None}

    def diff(a, b):
        ua, ub = rows[a]["users"], rows[b]["users"]
        if len(ua) != 2 or set(ua) != set(ub):
            return None
        return max(max(abs(ua[u][0] - ub[u][0]), abs(ua[u][1] - ub[u][1])) for u in ua)
    res = {"runs": rows, "zero_gate_vs_run_tree": diff("zero_gate", "run_tree"),
           "init_vs_run_tree": diff("init_writers", "run_tree")}
    res["ok"] = (res["zero_gate_vs_run_tree"] is not None and res["zero_gate_vs_run_tree"] <= 1.5e-6
                 and (res["init_vs_run_tree"] or 0) > 0)
    return res


def part(name):
    """One proof in its own process (the torch operator libraries register once per process)."""
    env = dict(os.environ)
    env["SM179_INPUTS"] = "session"    # every base of SM195 is a session model
    p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env, capture_output=True, text=True)
    (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "exit": p.returncode, "tail": (p.stdout + p.stderr)[-1500:]}


def main():
    if sys.argv[1:2] == ["part"]:
        name = sys.argv[2]
        fn = {"model_th": lambda: model_proofs("th"), "model_io": lambda: model_proofs("io"),
              "trainer": trainer_equivalence, "codecs": codec_proofs, "scorer": scorer_runs}[name]
        print(json.dumps(fn()))
        return
    if sys.argv[1:] != ["cpu"]:
        raise SystemExit(__doc__)
    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    git = lambda *a: subprocess.check_output(["git", "-C", str(R)] + list(a), text=True).strip()   # noqa: E731
    tree = {"run_tree_head": git("rev-parse", "HEAD"),
            "run_tree_dirty": bool(git("status", "--porcelain", "rwkv", "scripts", "expertium")),
            # K1c: the scorer, model and writer code are SM189's run tree's (37b5561b) unchanged: only the trainer added
            "changed_vs_sm189_run": git("diff", "--name-only", SM189_RUN_COMMIT, "HEAD", "--", "rwkv", "scripts",
                                        "expertium").splitlines()}
    tree["K1c_only_trainer_added"] = tree["changed_vs_sm189_run"] == ["scripts/sm195_train.py"]
    res = {"tree": tree}
    for name in ("model_th", "model_io", "trainer", "codecs", "scorer"):
        res[name] = part(name)
        print(name, res[name].get("ok"), flush=True)
    res["all_ok"] = all(res[k]["ok"] for k in ("model_th", "model_io", "trainer", "codecs", "scorer")) \
        and not tree["run_tree_dirty"] and tree["K1c_only_trainer_added"]
    res["seconds"] = round(time.time() - started)
    (HERE / "check-cpu-sm195.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["ok"] if isinstance(v, dict) and "ok" in v else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()

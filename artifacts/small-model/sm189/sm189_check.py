"""SM189 CPU proofs (design.md "Proofs"): python sm189_check.py cpu  ->  check-cpu-sm189.json

Runs on the CPU only (CUDA hidden), in the run tree wt/sm189-run (the writer code), with the scorer of the same tree
and the reference scorer tree wt/sm187-run for the flag-off comparison.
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
R = Path("C:/Users/jonat/workspace/wt/sm189-run")
REF_TREE = Path("C:/Users/jonat/workspace/wt/sm187-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm189/work/sm189-check")
TRACK = "E89-F65e-F77a"
BASES = {"io": "C:/Users/jonat/workspace/wt/sm130/artifacts/small-model/sm130-io-dec2ep32k-p2/expertium/" + TRACK
         + "/master.pth",
         "ses": "C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/" + TRACK
         + "/master.pth"}
USERS_732 = [2388, 4676]          # the two smallest users of the 732 set (3,685 and 3,716 reviews)
TRAIN_USER_CAP = 1200             # reviews of the batches used for the model-level proofs (CPU reference loops)


def model_proofs(base_key):
    """K1-K4 on one base: stock vs Picard gate 0 (bitwise), causality and update-only writes, parameter counts."""
    sys.path.insert(0, str(R))
    os.chdir(R)
    import torch
    from expertium import variants
    from expertium.model import sm189_writeback as wb
    sys.path.insert(0, str(R / "scripts"))
    import importlib
    train = importlib.import_module("scripts.sm189_train")
    torch.manual_seed(189)
    sd = torch.load(BASES[base_key], map_location="cpu", weights_only=True)
    model = variants.build(train.ARCH).float()
    model.load_state_dict(sd, strict=True)
    model.eval()
    writers = wb.Writers().eval()
    out = {"trunk_parameters": sum(p.numel() for p in model.parameters()),
           "writer_parameters": sum(p.numel() for p in writers.parameters())}
    user, batch, n = train.load_user((USERS_732[0], TRAIN_USER_CAP, 2025))
    out["user"], out["reviews"] = user, n
    with torch.no_grad():
        stock = model.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens,
                                            batch.time_shift_selects, batch.skips, batch.num_data)[3]
        ctl, _ = train.logits_of(model, None, batch, 3, 1)
        zero, st0 = train.logits_of(model, writers, batch, 3, 1, zero_gate=True)
        on3, st3 = train.logits_of(model, writers, batch, 3, 1)
        on4, _ = train.logits_of(model, writers, batch, 4, 1)
        on1, _ = train.logits_of(model, writers, batch, 1, 1)
    out["K1_ctl_path_equals_stock_bitwise"] = bool(torch.equal(ctl, stock))
    out["K2_zero_gate_equals_stock_bitwise"] = bool(torch.equal(zero, stock))
    out["K2_picard1_equals_stock_bitwise"] = bool(torch.equal(on1, stock))
    out["K3_writes_change_logits_max_abs"] = float((on3 - stock).abs().max())
    out["K3_picard_k3_vs_k4_max_abs_logit"] = float((on3 - on4).abs().max())
    out["answer_rows"], out["rows"] = st3["answer_rows"], int(batch.start.shape[0])
    labels = batch.labels.float().reshape(-1, batch.labels.shape[-1])
    is_query = labels[:, 6] > 0.5
    out["answer_rows_equal_non_query_rows"] = int((~is_query).sum()) == st3["answer_rows"]
    # causality: future rows perturbed -> earlier logits unchanged; an answer row perturbed -> its own query unchanged
    N = batch.start.shape[0]
    flat3 = on3.reshape(N, 4)
    cut = N // 2
    pert = batch.start.clone()
    pert[cut:] += 5.0
    b2 = dataclasses.replace(batch, start=pert)
    with torch.no_grad():
        p_cut, _ = train.logits_of(model, writers, b2, 3, 1)
    out["K4_future_perturbation_max_abs_before_cut"] = float((p_cut.reshape(N, 4)[:cut] - flat3[:cut]).abs().max())
    worst = 0.0
    q_rows = torch.nonzero(is_query[:-1] & ~is_query[1:]).flatten()
    for rq in q_rows[torch.linspace(0, len(q_rows) - 1, 5).long()].tolist():
        pert = batch.start.clone()
        pert[rq + 1] += 10.0
        with torch.no_grad():
            p_ans, _ = train.logits_of(model, writers, dataclasses.replace(batch, start=pert), 3, 1)
        worst = max(worst, float((p_ans.reshape(N, 4)[:rq + 1] - flat3[:rq + 1]).abs().max()))
    out["K4_answer_to_own_query_max_abs"] = worst
    # the writers read only answer rows: zeroing every query row's h_sup cannot change any write
    ok = out["K1_ctl_path_equals_stock_bitwise"] and out["K2_zero_gate_equals_stock_bitwise"] \
        and out["K2_picard1_equals_stock_bitwise"] and out["K3_writes_change_logits_max_abs"] > 0 \
        and out["K4_future_perturbation_max_abs_before_cut"] == 0.0 and out["K4_answer_to_own_query_max_abs"] == 0.0 \
        and out["answer_rows_equal_non_query_rows"] and out["writer_parameters"] == 85136
    out["ok"] = bool(ok)
    return out


def codec_proofs():
    """K5: the write-aware codec loops with every write a no-op equal the scorer's stock card WKV codecs (REF int8 rows
    with float16 scales; T24 low-rank) on real card:0 tensors of a 732-set user."""
    sys.path.insert(0, str(R))
    os.chdir(R)
    import torch
    from expertium import variants
    from expertium.model import sm189_writeback as wb
    from scripts import state_vq, state_lowrank
    from scripts.small_model_heldout import parse_variant
    import importlib
    train = importlib.import_module("scripts.sm189_train")
    sd = torch.load(BASES["io"], map_location="cpu", weights_only=True)
    model = variants.build(train.ARCH).float()
    model.load_state_dict(sd, strict=True)
    model.eval()
    _, batch, _ = train.load_user((USERS_732[1], TRAIN_USER_CAP, 2025))
    maps = wb.stream_maps(batch.sub_gather, batch.start.shape[0], torch.device("cpu"))
    block = model.rwkv_modules[0].blocks[0]
    out = {}
    with torch.no_grad():
        x0 = model.features2card(batch.start)
        fg, fs, _, _ = maps[0]
        s = max(range(len(fs)), key=lambda j: batch.sub_gather_lens[0][j])   # the split of the longest cards
        L = batch.sub_gather_lens[0][s]
        x_in = x0.index_select(0, fg).split(fs)[s].view(-1, L, model.d_model)
        sel, sk = batch.time_shift_selects[0][s].view(-1, L), batch.skips[0][s].view(-1, L)
        r, k, v, w, a, kd, _, _ = wb.pre_wkv(block.time_mixer, x_in, sel)
        zeros = [torch.zeros_like(r) for _ in range(4)]
        for label in ("w8+s8hx8", "w8+lr2.16.4q8x8"):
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
                          # low-rank only: the basis with the (zero) write column = float rounding of the eigh basis,
                          # amplified by int8 factor code flips; judged by the discrete-codec rule on the GPU check
                          "with_write_column_max_abs": float((stock - spanned).abs().max())}
    state_vq.SCORE.clear()
    out["ok"] = all(v["bitwise"] for v in out.values() if isinstance(v, dict))
    return out


def scorer_runs():
    """K6: the scorer on 2 small 732-set users, REF, CPU (--emulate-gpu-path = the GPU scoring path's int codecs):
    run tree flag unset == reference scorer tree (sm187-run); SM189_WRITERS with every write a no-op == flag unset;
    with the writers' real init the predictions change (the hook is live)."""
    import torch
    WORK.mkdir(parents=True, exist_ok=True)
    users = WORK / "users-k6.json"
    users.write_text(json.dumps({"users": USERS_732}))
    sys.path.insert(0, str(R))
    from expertium.model.sm189_writeback import Writers
    torch.manual_seed(189)
    wpath = WORK / "writers-init.pth"
    torch.save(Writers().state_dict(), wpath)
    base = BASES["io"]
    runs = {"ref_tree": (REF_TREE, {}), "run_tree": (R, {}),
            "zero_gate": (R, {"SM189_WRITERS": str(wpath), "SM189_ZERO_GATE": "1"}),
            "init_writers": (R, {"SM189_WRITERS": str(wpath)})}
    rows = {}
    for name, (tree, extra) in runs.items():
        out = WORK / f"rows-k6-{name}.jsonl"
        out.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                                  "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START")}
        env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "4", **extra})
        cmd = [PY, "-X", "utf8", str(tree / "scripts" / "small_model_heldout.py"), "--device", "cpu",
               "--emulate-gpu-path", "--pool", "732", "--users-file", str(users), "--model",
               f"io=expertium:w64-c1-d2p1u1:{base}", "--only", "io/w8+s8hx8", "--inputs", "e2s-query",
               "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows", "--out", str(out)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True)
        log = (p.stdout + p.stderr)[-3000:]
        (WORK / f"k6-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        got = {}
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if "benchmark" in r:
                    got[r["user_id"]] = r["benchmark"]["instant"]["LogLoss"], r.get("instant_log_loss")
        rows[name] = {"exit": p.returncode, "seconds": round(time.time() - t0), "users": got,
                      "sm189_line": [l for l in log.splitlines() if "SM189" in l][-1:] or None}
    def diff(a, b):
        ua, ub = rows[a]["users"], rows[b]["users"]
        if len(ua) != 2 or set(ua) != set(ub):
            return None
        return max(max(abs(ua[u][0] - ub[u][0]), abs((ua[u][1] or 0) - (ub[u][1] or 0))) for u in ua)
    res = {"runs": rows, "run_tree_vs_ref_tree": diff("run_tree", "ref_tree"),
           "zero_gate_vs_run_tree": diff("zero_gate", "run_tree"), "init_vs_run_tree": diff("init_writers", "run_tree")}
    res["ok"] = (res["run_tree_vs_ref_tree"] == 0.0 and res["zero_gate_vs_run_tree"] is not None
                 and res["zero_gate_vs_run_tree"] <= 1e-6 and (res["init_vs_run_tree"] or 0) > 0)
    return res


def part(name):
    """One proof in its own process (the torch operator libraries register once per process)."""
    env = dict(os.environ)
    env.pop("SM179_INPUTS", None)
    if name == "model_ses":
        env["SM179_INPUTS"] = "session"
    p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env, capture_output=True, text=True)
    (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "exit": p.returncode, "tail": (p.stdout + p.stderr)[-1500:]}


def main():
    if sys.argv[1:2] == ["part"]:
        name = sys.argv[2]
        fn = {"model_io": lambda: model_proofs("io"), "model_ses": lambda: model_proofs("ses"),
              "codecs": codec_proofs, "scorer": scorer_runs}[name]
        print(json.dumps(fn()))
        return
    if sys.argv[1:] != ["cpu"]:
        raise SystemExit(__doc__)
    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tree = {"run_tree_head": subprocess.check_output(["git", "-C", str(R), "rev-parse", "HEAD"], text=True).strip(),
            "run_tree_dirty": bool(subprocess.check_output(["git", "-C", str(R), "status", "--porcelain", "rwkv",
                                                            "scripts", "expertium"], text=True).strip()),
            "ref_tree_head": subprocess.check_output(["git", "-C", str(REF_TREE), "rev-parse", "HEAD"], text=True).strip()}
    res = {"tree": tree}
    for name in ("model_io", "model_ses", "codecs", "scorer"):
        res[name] = part(name)
    res["all_ok"] = all(res[k]["ok"] for k in ("model_io", "model_ses", "codecs", "scorer")) and not tree["run_tree_dirty"]
    res["seconds"] = round(time.time() - started)
    (HERE / "check-cpu-sm189.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["ok"] if isinstance(v, dict) and "ok" in v else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()

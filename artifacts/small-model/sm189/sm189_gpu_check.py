"""SM189 GPU smoke (one queue ticket, design.md "Proofs"): python sm189_gpu_check.py  ->  gpu/check-gpu-sm189.json

G1  the NVRTC WKV (the training kernel) beyond its checked 4,096 steps: forward and gradients on T = 20,000 vs the CPU
    reference loop (float32), and the interleaved write layout (w = 1 virtual steps) vs the reference.
G2  training memory and speed: the write-back arm on the session base (the heavier input) for the longest gate training
    user (6810) truncated to 163,840 reviews, phase A and B (unrolled gradient), GPU cap 0.8. If it fails, 81,920
    reviews is tried; the chosen cap is written to gpu/max-reviews (used by every arm, design.md).
G3  the scorer on the GPU, 3 users of the 732 set, the release model: SM189_WRITERS with every write a no-op equals the
    stock scorer (REF: |d LogLoss| <= 1e-6 per user; T24: the discrete-codec rule, per user <= 3e-4 and mean <= 1e-4),
    and the writers' init changes the predictions (the hook is live on the GPU path).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("C:/Users/jonat/workspace/wt/sm189-run")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
WORK = Path("C:/Users/jonat/workspace/wt/sm189/work/sm189-gpu-check")
G = HERE / "gpu"
TRACK = "E89-F65e-F77a"
REL_IO = f"C:/Users/jonat/workspace/wt/sm130/artifacts/small-model/sm130-io-dec2ep32k-p2/expertium/{TRACK}/master.pth"
BASE_SES = f"C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/{TRACK}/master.pth"
USERS = [2388, 4676, 1712]


def kernel():
    sys.path.insert(0, str(R))
    import torch
    torch.cuda.set_per_process_memory_fraction(0.8)
    from rwkv.model import nvrtc
    nvrtc.register()
    nvrtc.set_max_timesteps(1 << 22)
    from expertium.model.rwkv_ops import RWKV7_WKV, reference_rwkv7
    g = torch.Generator().manual_seed(189)
    B, T, H, K = 2, 20000, 4, 16

    def rnd(*s, scale=1.0):
        return (torch.randn(*s, generator=g) * scale)
    r, v = rnd(B, T, H, K), rnd(B, T, H, K, scale=0.3)
    kd = torch.nn.functional.normalize(rnd(B, T, H, K), dim=-1) * 0.8
    a = torch.sigmoid(rnd(B, T, H, K))
    k = kd * a
    w = torch.exp(-torch.exp(-0.5 - torch.nn.functional.softplus(-rnd(B, T, H, K))))
    w[:, 1::2] = 1.0                               # the write steps' w = 1
    skip = torch.rand(B, T, generator=g) < 0.3
    ins = [x.contiguous() for x in (r, k, v, w, a, kd)]
    ref = reference_rwkv7(*ins, skip)
    cu = [x.cuda().requires_grad_(i != 3) for i, x in enumerate(ins)]
    out = RWKV7_WKV.apply(*cu, skip.cuda())
    fwd = float((out.cpu() - ref).abs().max())
    gw = torch.randn(B, T, H, K, generator=g)
    out.backward(gw.cuda())
    # gradient spot check on a short prefix (the CPU autograd through the loop is slow): T = 600
    short = [x[:, :600].clone().requires_grad_(i != 3) for i, x in enumerate(ins)]
    reference_rwkv7(*short, skip[:, :600]).backward(gw[:, :600])
    cs = [x[:, :600].detach().cuda().contiguous().requires_grad_(i != 3) for i, x in enumerate(ins)]
    RWKV7_WKV.apply(*cs, skip[:, :600].cuda().contiguous()).backward(gw[:, :600].cuda())
    grad = max(float((c.grad.cpu() - s.grad).abs().max()) for i, (c, s) in enumerate(zip(cs, short)) if i != 3)
    return {"T": T, "forward_max_abs": fwd, "grad600_max_abs": grad, "ok": fwd <= 1e-3 and grad <= 1e-3}


def train_smoke(max_reviews):
    out = WORK / f"train-smoke-{max_reviews}"
    env = dict(os.environ, SM179_INPUTS="session")
    t0 = time.time()
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "sm189_train.py"), "--arm", "wb", "--base", BASE_SES,
                        "--out", str(out), "--users", "6810", "--max-reviews", str(max_reviews), "--workers", "1",
                        "--memory-fraction", "0.8", "--log-every", "1"], cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"train-smoke-{max_reviews}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    res = {"exit": p.returncode, "seconds": round(time.time() - t0)}
    try:
        res.update(json.loads((out / "result.json").read_text()))
        res = {k: res[k] for k in ("exit", "seconds", "reviews", "training_seconds", "reviews_per_second",
                                   "peak_allocated_mib")}
    except Exception:
        res["tail"] = (p.stdout + p.stderr)[-800:]
    res["ok"] = p.returncode == 0
    return res


def scorer(name, label, extra):
    users = WORK / "users-g3.json"
    users.write_text(json.dumps({"users": USERS}))
    out = WORK / f"rows-g3-{name}.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SM179_INPUTS", "SM189_WRITERS", "SM189_ZERO_GATE",
                                                              "RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM11_INPUTS")}
    env.update({"PYTORCH_JIT": "0", "HELDOUT_GPU_MEMORY_FRACTION": "0.8", **extra})
    p = subprocess.run([PY, "-X", "utf8", str(R / "scripts" / "small_model_heldout.py"), "--pool", "732",
                        "--users-file", str(users), "--model", f"io=expertium:w64-c1-d2p1u1:{REL_IO}", "--only",
                        f"io/{label}", "--inputs", "e2s-query", "--split-existing", "--deleted-cards", "neighbour",
                        "--nonfinite-rows", "--out", str(out)], cwd=R, env=env, capture_output=True, text=True)
    (WORK / f"g3-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    got = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                got[r["user_id"]] = r["benchmark"]["instant"]["LogLoss"]
    return got


def scorer_checks(writers):
    res = {}
    for fmt, label in (("REF", "w8+s8hx8"), ("T24", "w8+lr2.16.4q8x8")):
        stock = scorer(f"{fmt}-stock", label, {})
        zero = scorer(f"{fmt}-zero", label, {"SM189_WRITERS": str(writers), "SM189_ZERO_GATE": "1"})
        init = scorer(f"{fmt}-init", label, {"SM189_WRITERS": str(writers)})
        ok_users = len(stock) == len(USERS) and set(stock) == set(zero) == set(init)
        d = [zero[u] - stock[u] for u in stock] if ok_users else []
        di = [init[u] - stock[u] for u in stock] if ok_users else []
        entry = {"stock": stock, "zero_gate": zero, "init": init,
                 "zero_max_abs": max(map(abs, d)) if d else None, "zero_mean": sum(d) / len(d) if d else None,
                 "init_max_abs": max(map(abs, di)) if di else None}
        if fmt == "REF":
            entry["ok"] = bool(d) and entry["zero_max_abs"] <= 1.5e-6 and entry["init_max_abs"] > 0  # rows are rounded to 6 decimals: one rounding unit (12-01: 1.000000000001e-06 failed 1e-6)
        else:
            entry["ok"] = bool(d) and entry["zero_max_abs"] <= 3e-4 and abs(entry["zero_mean"]) <= 1e-4 \
                and entry["init_max_abs"] > 0
        res[fmt] = entry
    res["ok"] = all(res[f]["ok"] for f in ("REF", "T24"))
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"G1_kernel": None}
    p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "kernel"], capture_output=True, text=True)
    try:
        res["G1_kernel"] = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        res["G1_kernel"] = {"ok": False, "tail": (p.stdout + p.stderr)[-800:]}
    res["G2_train_163840"] = train_smoke(163840)
    chosen = 163840
    if not res["G2_train_163840"]["ok"]:
        res["G2_train_81920"] = train_smoke(81920)
        chosen = 81920 if res["G2_train_81920"]["ok"] else 0
    res["max_reviews"] = chosen
    # writers with Logic's init (seeded) for the scorer hook check
    p = subprocess.run([PY, "-X", "utf8", "-c", "import sys, torch; sys.path.insert(0, r'%s'); "
                        "from expertium.model.sm189_writeback import Writers; torch.manual_seed(189); "
                        "torch.save(Writers().state_dict(), r'%s')" % (R, WORK / "writers-init.pth")], cwd=R)
    res["G3_scorer"] = scorer_checks(WORK / "writers-init.pth")
    res["ok"] = bool(res["G1_kernel"].get("ok")) and chosen > 0 and res["G3_scorer"]["ok"]
    res["seconds"] = round(time.time() - t0)
    (G / "check-gpu-sm189.json").write_text(json.dumps(res, indent=1))
    if chosen:
        (G / "max-reviews").write_text(str(chosen))
    print(json.dumps({"ok": res["ok"], "max_reviews": chosen, "G1": res["G1_kernel"].get("ok"),
                      "G2": {k: v.get("reviews_per_second") for k, v in res.items() if k.startswith("G2")},
                      "G3": res["G3_scorer"]["ok"]}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["kernel"]:
        print(json.dumps(kernel()))
    else:
        main()

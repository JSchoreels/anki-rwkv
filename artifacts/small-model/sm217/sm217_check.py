"""SM217 CPU proofs (design.md "Proofs"):  python sm217_check.py cpu  ->  check-cpu-sm217.json (CUDA hidden; ALL OK
before launch).

P0  trees and inputs: wt/sm195-run at 7b7a86c7 and wt/sm179-run at cd220759, clean in rwkv/ scripts/ expertium/; sha256
    of the bases (sm204tio, sm205sio, sm209tth) and of SM216's k2 / control masters (tk2, tc, sc); sm216_train.py here is
    byte-identical to origin/sm216's (so SM216's G1 bitwise and its proofs K1/K2 hold for every Instant-Only arm);
    SM216's G1 verdict is "bitwise"; sm209_train.py of wt/sm209 equals origin/sm209's (P1a's reference).
P1  the two-head wrapper (sm217_train.py) on the real trainer path, six-layer Tiny two-head sm209tth, --loss both,
    2 users x 600 reviews, both phases, CPU:
      a. --kappa 1 --curve-weight 2 = sm209_train.py --curve-weight 2 bit for bit (every saved tensor, every logged
         line), result.json records kappa 1.0, curve weight 2.0, 0 patched calls;
      b. --kappa 0.2 --curve-weight 2 and c. --kappa 0 --curve-weight 2: run, every logged loss finite, the master
         differs from (a), result.json records the kappa, the patched cross-entropy ran once per get_loss (= 4: 2 users
         x 2 phases).
P2  what the patch computes:
      a. synthetic logits (normal and extreme, 4,000 rows) and labels 0-3: the patched per-row loss equals
         K * CE4 + (1 - K) * F.binary_cross_entropy(clamp(1 - softmax[:, 0], 1e-5, 1 - 1e-5), y) within 1e-6
         (K = 0, 0.2, 0.5, 1);
      b. one real batch (user 2388, 600 reviews, the FP32 master of sm209tth, the stock get_loss): the instant term
         imm_avg at K = 0 equals the stock binary LogLoss of p_imm on the labelled query rows (1e-6), the curve terms
         (ahead_avg, ahead_raw_avg) are identical at every K, imm_avg is linear in K and equals CE4 at K = 1.
P3  the Instant-Only wrapper at kappa 0 (sm216_train.py --kappa 0, sm204tio, 2 users x 600 reviews): runs, finite,
    result.json records 0.0, the master differs from the stock trainer's.
P4  report selftest (sm217_report.py selftest): SM214's ensemble (sm209tth + sm204tio at 0.66 vs sm204tio alone, T24,
    732 set) and SM216's tk2 vs sm204tio (732 REF, instant and the grade-given-pass part) reproduced.
P5  data separation: the 5,000 gate users overlap neither the 732 set, nor the 765 decisive users, nor the 500 sealed
    final-test users; no smoke or proof user is sealed.
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path("C:/Users/jonat/workspace/wt")
REPO = Path("C:/Users/jonat/workspace/anki-rwkv")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
PASS, PASS_COMMIT = W / "sm195-run", "7b7a86c7"
COOL, COOL_COMMIT = W / "sm179-run", "cd220759"
TRACK = "E89-F65e-F77a"
RS = COOL / "artifacts/small-model"
BASES = {"sm204tio": (RS / f"sm204-io-lo-p2/expertium/{TRACK}/master.pth",
                      "2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080"),
         "sm205sio": (RS / f"sm205-io-lo-p2/expertium/{TRACK}/master.pth",
                      "27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487"),
         "sm209tth": (W / "sm209/work/sm209-train/sm209-x2/master.pth",
                      "ec767ed658ed2a50ea134c85e36481c08291452569309e80e3f2985411f2bc33"),
         "sm216-tk2": (W / "sm216/work/sm216-train/sm216-tk2/master.pth",
                       "224010cabd2ffb2a662bfc7b1a1fefbf7d3b9972e87c683c7e9feea9dc7c7c85"),
         "sm216-tc": (W / "sm216/work/sm216-train/sm216-tc/master.pth",
                      "b26c561b69b5c4e34b0d8e1ac8bbe69d68a196815c96b488cd2dbee425f37cba")}
SM216_WRAPPER = "2c2a39878e5899f5cf87f1183e0fa5cd6002332fdafe869a1a2ee80b41edfae8"
SM209_WRAP = W / "sm209/artifacts/small-model/sm209/sm209_train.py"
USERS732 = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
USERSDEC = HERE / "users-decisive.json"
WORK = W / "sm217/work/sm217-check"
TINY = "w64-c1-d2p1u1"
SMOKE_USERS = {2388, 4676, 1712, 6810}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_show(src):
    return subprocess.run(["git", "-C", str(REPO), "show", src], capture_output=True, check=True).stdout


def env_cpu(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
                                                              "SM189_WRITERS", "SM189_ZERO_GATE", "SM11_INPUTS")}
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTORCH_JIT": "0", "RWKV_NO_JIT": "1", "OMP_NUM_THREADS": "4",
                "SM179_INPUTS": "session"})
    env.update(extra)
    return env


def log_lines(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith('{"phase"')]


def p0():
    res = {}
    for tree, want in ((PASS, PASS_COMMIT), (COOL, COOL_COMMIT)):
        dirty = subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain", "rwkv", "scripts",
                                         "expertium"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "--short=8", "HEAD"], text=True).strip()
        res[tree.name] = {"head": head, "clean": not dirty, "ok": head == want and not dirty}
    for k, (p, want) in BASES.items():
        got = sha256(p) if p.exists() else None
        res[k] = {"path": str(p), "sha256": got, "ok": got == want}
    here = sha256(HERE / "sm216_train.py")
    org = hashlib.sha256(git_show("origin/sm216:artifacts/small-model/sm216/sm216_train.py")).hexdigest()
    res["sm216_wrapper"] = {"here": here, "origin_sm216": org, "ok": here == org == SM216_WRAPPER}
    g1 = json.loads(git_show("origin/sm216:artifacts/small-model/sm216/gpu/check-ctl-sm216.json"))
    res["sm216_g1"] = {"verdict": g1.get("verdict"), "ok": g1.get("verdict") == "bitwise"}
    org209 = hashlib.sha256(git_show("origin/sm209:artifacts/small-model/sm209/sm209_train.py")).hexdigest()
    res["sm209_wrapper"] = {"local": sha256(SM209_WRAP), "origin_sm209": org209,
                            "ok": sha256(SM209_WRAP) == org209}
    res["ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    return res


def train(script, out, base, loss, extra=()):
    cmd = [PY, "-X", "utf8", str(script)] + list(extra) + [
        "--arm", "ctl", "--arch", TINY, "--loss", loss, "--source", "user_id:0", "--base", str(base),
        "--out", str(out), "--users", "2388,4676", "--max-reviews", "600", "--workers", "1", "--log-every", "1"]
    p = subprocess.run(cmd, cwd=PASS, env=env_cpu(), capture_output=True, text=True)
    Path(str(out) + ".log").write_text(p.stdout + p.stderr, encoding="utf-8")
    return p.returncode, log_lines(p.stdout)


def same_tensors(a, b):
    import torch
    x = torch.load(Path(a) / "master.pth", weights_only=True)
    y = torch.load(Path(b) / "master.pth", weights_only=True)
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def result_of(d):
    f = Path(d) / "result.json"
    return json.loads(f.read_text()) if f.exists() else {}


def strip(xs):
    return [{k: v for k, v in x.items() if k != "reviews_per_second"} for x in xs]


def finite_lines(xs):
    return bool(xs) and all(math.isfinite(x["ce"]) and math.isfinite(x.get("curve", 0.0)) for x in xs)


def p1():
    base = BASES["sm209tth"][0]
    a, b, c, d = WORK / "p1-sm209-w2", WORK / "p1-k1-w2", WORK / "p1-k02-w2", WORK / "p1-k0-w2"
    for x in (a, b, c, d):
        shutil.rmtree(x, ignore_errors=True)
    ra, la = train(SM209_WRAP, a, base, "both", ["--curve-weight", "2"])
    rb, lb = train(HERE / "sm217_train.py", b, base, "both", ["--kappa", "1", "--curve-weight", "2"])
    res = {"P1a": {"exits": [ra, rb], "lines": [len(la), len(lb)],
                   "lines_equal": strip(la) == strip(lb) and len(la) == 4,
                   "tensors_equal": ra == rb == 0 and same_tensors(a, b),
                   "result": {k: result_of(b).get(k) for k in ("kappa", "curve_loss_weight", "patched_calls")}}}
    res["P1a"]["ok"] = bool(res["P1a"]["lines_equal"] and res["P1a"]["tensors_equal"]
                            and res["P1a"]["result"] == {"kappa": 1.0, "curve_loss_weight": 2.0, "patched_calls": 0})
    for key, out, k in (("P1b", c, 0.2), ("P1c", d, 0.0)):
        rc, lc = train(HERE / "sm217_train.py", out, base, "both", ["--kappa", str(k), "--curve-weight", "2"])
        r = result_of(out)
        res[key] = {"exit": rc, "lines": strip(lc), "finite": finite_lines(lc),
                    "master_differs": rc == 0 and not same_tensors(a, out),
                    "result": {x: r.get(x) for x in ("kappa", "curve_loss_weight", "patched_calls", "get_loss_calls",
                                                      "status")}}
        res[key]["ok"] = bool(rc == 0 and res[key]["finite"] and res[key]["master_differs"]
                              and r.get("kappa") == k and r.get("curve_loss_weight") == 2.0
                              and r.get("patched_calls") == r.get("get_loss_calls") == 4)
    res["ok"] = all(res[k]["ok"] for k in ("P1a", "P1b", "P1c"))
    return res


def p2():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(PASS))
    os.chdir(PASS)
    import sm217_train as WR
    # a. synthetic
    g = torch.Generator().manual_seed(217)
    x = torch.randn(4000, 4, generator=g, dtype=torch.float32) * 3.0
    x[:200] *= 10.0                                   # extremes (clamped probabilities)
    t = torch.randint(0, 4, (4000,), generator=g)
    stock = F.cross_entropy
    worst = {}
    for k in (0.0, 0.2, 0.5, 1.0):
        got = WR.mixed_loss(k, stock)(x, t, reduction="none")
        p_bin = torch.clamp(1.0 - torch.softmax(x, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
        want = k * stock(x, t, reduction="none") + (1 - k) * F.binary_cross_entropy(p_bin, (t != 0).float(),
                                                                                    reduction="none")
        worst[str(k)] = float((got - want).abs().max())
    a = {"max_abs": worst, "ok": all(v <= 1e-6 for v in worst.values())}
    # b. real batch through the stock get_loss of the FP32 master
    from scripts import sm195_train as T
    import dataclasses
    master, _model, _ = T.build(str(BASES["sm209tth"][0]), "ctl", torch.device("cpu"), TINY)
    master.curve_loss_weight = 2.0
    user, batch, n = T.load_user((2388, 600, 2025))
    batch = dataclasses.replace(batch, start=batch.start.to(master.features2card[0].weight.dtype))
    master.eval()
    out = {}
    with torch.no_grad():
        for k in (1.0, 0.2, 0.0):
            if k == 1.0:
                st = master.get_loss(batch)
            else:
                F.cross_entropy = WR.mixed_loss(k, stock)
                try:
                    st = master.get_loss(batch)
                finally:
                    F.cross_entropy = stock
            out[k] = st
    st0 = out[0.0]
    m = (st0.is_query * st0.has_label).bool()
    y = (st0.label_rating[m] > 0).float()
    bce = float(F.binary_cross_entropy(st0.p_imm[m].float(), y))
    imm = {k: float(v.imm_avg) for k, v in out.items()}
    ahead = {k: (float(v.ahead_avg), float(v.ahead_raw_avg)) for k, v in out.items()}
    lin = abs(imm[0.2] - (0.2 * imm[1.0] + 0.8 * imm[0.0]))
    b = {"user": user, "reviews": n, "query_rows": int(m.sum()), "imm_avg_by_kappa": {str(k): v for k, v in imm.items()},
         "stock_binary_logloss": bce, "k0_vs_binary_abs": abs(imm[0.0] - bce), "linearity_abs": lin,
         "curve_terms_identical": len(set(ahead.values())) == 1,
         "grade_given_pass_share_of_ce4": (imm[1.0] - imm[0.0]) / imm[1.0]}
    b["ok"] = bool(b["k0_vs_binary_abs"] <= 1e-6 and lin <= 1e-6 and b["curve_terms_identical"]
                   and imm[1.0] > imm[0.2] > imm[0.0] > 0)
    return {"P2a": a, "P2b": b, "ok": a["ok"] and b["ok"]}


def p3():
    base = BASES["sm204tio"][0]
    a, c = WORK / "p3-stock", WORK / "p3-k0"
    for x in (a, c):
        shutil.rmtree(x, ignore_errors=True)
    ra, la = train(PASS / "scripts" / "sm195_train.py", a, base, "instant")
    rc, lc = train(HERE / "sm216_train.py", c, base, "instant", ["--kappa", "0"])
    r = result_of(c)
    res = {"exits": [ra, rc], "lines": strip(lc), "finite": finite_lines(lc),
           "master_differs": ra == rc == 0 and not same_tensors(a, c), "result_kappa": r.get("kappa"),
           "ce4_bce_logged": [r.get("instant_ce4_mean"), r.get("instant_bce_mean")]}
    res["ok"] = bool(ra == rc == 0 and res["finite"] and res["master_differs"] and r.get("kappa") == 0.0)
    return res


def p4():
    p = subprocess.run([PY, "-X", "utf8", str(HERE / "sm217_report.py"), "selftest"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2"), cwd=str(HERE))
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "error": (p.stdout + p.stderr)[-2000:]}
    out["ok"] = p.returncode == 0 and out["ok"]
    return out


def p5():
    tiers = json.loads((REPO / "artifacts" / "accuracy" / "tiers.json").read_text())["tiers"]
    gate = set(tiers["gate"]["train_users"])
    sealed = set(tiers["final"]["final_test_users"])
    s732 = set(json.loads(USERS732.read_text())["users"])
    sdec = set(json.loads(USERSDEC.read_text())["users"])
    res = {"gate": len(gate), "set_732": len(s732), "decisive": len(sdec), "gate_and_732": len(gate & s732),
           "gate_and_decisive": len(gate & sdec), "gate_and_sealed": len(gate & sealed),
           "732_and_sealed": len(s732 & sealed), "decisive_and_sealed": len(sdec & sealed),
           "smoke_and_sealed": len(SMOKE_USERS & sealed), "decisive_sha256": sha256(USERSDEC)}
    res["ok"] = (res["gate"] == 5000 and all(res[k] == 0 for k in (
        "gate_and_732", "gate_and_decisive", "gate_and_sealed", "732_and_sealed", "decisive_and_sealed",
        "smoke_and_sealed")) and res["decisive_sha256"] == "3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f")
    return res


PARTS = {"p0": p0, "p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5}


def part(name):
    WORK.mkdir(parents=True, exist_ok=True)
    out = PARTS[name]()
    (WORK / f"part-{name}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def cpu():
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for name in ("p0", "p5", "p4", "p2", "p3", "p1"):
        f = WORK / f"part-{name}.json"
        f.unlink(missing_ok=True)
        p = subprocess.run([PY, "-X", "utf8", str(Path(__file__)), "part", name], env=env_cpu(), capture_output=True,
                           text=True)
        (WORK / f"part-{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        res[name] = json.loads(f.read_text()) if p.returncode == 0 and f.exists() else \
            {"error": (p.stdout + p.stderr)[-2000:]}
    res["checks"] = {k.upper(): bool(res[k].get("ok")) for k in PARTS}
    res["all_ok"] = all(res["checks"].values())
    res["seconds"] = round(time.time() - t0)
    res["wrapper_sha256"] = {"sm217_train.py": sha256(HERE / "sm217_train.py"),
                             "sm216_train.py": sha256(HERE / "sm216_train.py")}
    (HERE / "check-cpu-sm217.json").write_text(json.dumps(res, indent=1, default=str))
    print(("ALL OK " if res["all_ok"] else "FAIL ") + json.dumps(res["checks"]))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "part":
        print(json.dumps(part(sys.argv[2]), default=str)[:3000])
        sys.exit(0)
    if sys.argv[1:2] == ["cpu"]:
        sys.exit(cpu())
    raise SystemExit(__doc__)

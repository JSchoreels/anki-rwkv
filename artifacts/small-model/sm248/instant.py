"""SM248 (design.md): MIT RWKV-Instant models, and the GPU order of the MIT family. Detached, resumable (rerun = continue). Stop between tickets: gpu/STOP.
  family                    wait for MIT Small's constant epochs, then Tiny instant, Small two-head cooldown, Small instant
  run <size>                one RWKV-Instant model: 4 constant epochs, long cooldown, scores
  smoke                     trainer smoke test of both stages and sizes (needs the dry folders)
  dry <size> <epoch>        write the first constant and the first cooldown folder in scratch folders and compare the options"""
import copy, hashlib, importlib.util, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; G = S / "gpu"; M = S.parent / "sm247"; W = S.parents[3]; COOL = W / "sm226-run"; HEAD2 = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
REL = W / "sm130/artifacts/small-model/sm130-io-dec2ep32k-p1/decay.json"; KAPPA, CONST = 0.2, 4; BLEND = 0.74
sys.path.insert(0, str(M)); import cooldown, history
NEWIO = {s: S.parent / f"sm245/masters/{k}.pth" for s, k in (("tiny", "sm243io"), ("small", "sm242io"))}


def log(m):
    with open(G / "family.log", "a", encoding="utf-8") as f: f.write(f"[sm248 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def load(size):
    """chain.py's helpers, with this folder's log, stop file and queue owner."""
    c = cooldown.load(size); c["hashlib"] = hashlib; src = (M / "chain.py").read_text(encoding="utf-8"); src = src[:src.index('log("start")')]
    for a, b in (('"--owner", "sm247"', '"--owner", "sm248"'), ("(SM247)", "(SM248)")): assert a in src; src = src.replace(a, b)
    argv, sys.argv = sys.argv, ["chain.py", size]; c = {"__file__": str(M / "chain.py"), "__name__": "chain"}; exec(compile(src, "chain.py", "exec"), c); sys.argv = argv
    c.update(log=log, G=G, OUTIO=c["RUN"] / f"artifacts/small-model/sm248-{size}-io", OUTC=COOL / f"artifacts/small-model/sm248-{size}-io", hashlib=hashlib); return c


def clean(c):
    for t, h in ((c["RUN"], c["HEAD"]), (COOL, HEAD2)):
        q = lambda *a: subprocess.check_output(["git", "-C", str(t), *a], text=True).strip()
        assert q("rev-parse", "HEAD") == h and not q("status", "--porcelain", "scripts", "rwkv", "expertium"), f"{t} changed"


def last(c):
    n = 0
    while (r := c["OUT"] / f"e{n + 1}" / c["END"] / "result.json").exists() and c["J"](r).get("status") == "complete" and not c["J"](r).get("smoke_only"): n += 1
    return n


def constant(c, size, n, start, offset, first, out=None):
    """One constant epoch: SM247's own folder, plus curve_loss_weight 0."""
    out = out or c["OUTIO"] / f"i{n}"
    if out.exists(): return out
    keep, c["OUT"] = c["OUT"], c["RUN"] / f"artifacts/small-model/sm248-build-{size}"; shutil.rmtree(c["OUT"], ignore_errors=True); t = c["folder"]("e", first + n, start, offset); c["OUT"] = keep
    d, p = c["J"](t / "decay.json"), c["J"](t / "protocol.json"); d["options"]["curve_loss_weight"] = 0.0; d.update(kind="sm248 constant epoch, RWKV-Instant only", arm=f"mit-{size}-io", note=f"MIT {size.title()} RWKV-Instant (SM248): donations only, no teacher"); p["full_run"]["control_dir"] = (out / "control").relative_to(c["RUN"]).as_posix()
    [(t / a).write_text(json.dumps(b, indent=1)) for a, b in (("protocol.json", p), ("decay.json", d))]; out.parent.mkdir(parents=True, exist_ok=True); __import__("steady").move(t, out); return out


def cool(c, size, n, start, offset, epoch, out=None):
    """One cooldown epoch: SM247's own folder, with curve_loss_weight 0 and the 20% grade weight, in the tree that has it."""
    out = out or c["OUTC"] / f"c{n}"
    if out.exists(): return out
    t = c["RUN"] / f"artifacts/small-model/sm248-build-{size}-c"; shutil.rmtree(t, ignore_errors=True); cooldown.folder(c, size, n, epoch, start, offset, t)
    d, p = c["J"](t / "decay.json"), c["J"](t / "protocol.json"); d["options"].update(curve_loss_weight=0.0, instant_recall_kappa=KAPPA); d.update(kind=f"sm248 long cooldown, RWKV-Instant only, pass {n} of 2", arm=f"mit-{size}-io", note=f"MIT {size.title()} RWKV-Instant (SM248): donations only, no teacher"); p["full_run"]["control_dir"] = (out / "control").relative_to(COOL).as_posix()
    [(t / a).write_text(json.dumps(b, indent=1)) for a, b in (("protocol.json", p), ("decay.json", d))]; out.parent.mkdir(parents=True, exist_ok=True); __import__("steady").move(t, out); return out


def train(c, size, out, tree, what, speed):
    res = out / c["END"] / "result.json"; d = c["J"](out / "decay.json"); R = d["training_reviews"]; env = dict(RWKV_DELETED_CARDS="neighbour", PYTHONDONTWRITEBYTECODE="1"); dec = str(tree / "scripts/expertium_decay.py"); ok = G / f"smoke-{size}-{tree.name}.ok"; clean(c)
    if not ok.exists(): c["ticket"](f"MIT {size.title()} RWKV-Instant: trainer smoke test", 6, f"smoke-{size}.out", [c["PY"], "-X", "utf8", dec, "smoke", "--out", str(out)], env); ok.touch()
    if not (res.exists() and c["J"](res).get("status") == "complete" and not c["J"](res).get("smoke_only")): c["ticket"](f"MIT {size.title()} RWKV-Instant: {what}", round(R / speed / 60) + 5, f"train-{size}.out", [c["PY"], "-X", "utf8", dec, "run", "--out", str(out)], env, ("gpu", "training-source"))
    r = c["J"](res); assert r["status"] == "complete" and r["review_presentations"] == R and r["progress_users"] == d["training_users"] and r["curve_loss_weight"] == 0.0 and r.get("instant_recall_kappa") == d["options"].get("instant_recall_kappa"), "pass incomplete or wrong loss"
    log(f"{size} {what}: {r['training_seconds'] / 60:.0f} min, {r['reviews_per_second']:.0f} reviews/s"); return out / c["END"], r["update_offset_end"]


def keep(tag, case, groups):
    f = history.KEEP / f"checkpoints/{tag}.pth"
    if not f.exists(): history.write(f, (case / "master.pth").read_bytes())
    for g, k in groups: assert history.losses(g, tag, k) is not None, (tag, g)


def run(size):
    c = load(size); first = last(c); assert first, "no two-head epoch"; two = c["OUT"] / f"e{first}" / c["END"]; case, offset = two, c["J"](two / "result.json")["update_offset_end"]; log(f"{size}: RWKV-Instant only, from two-head epoch {first}")
    for n in range(1, CONST + 1):
        case, offset = train(c, size, constant(c, size, n, case, offset, first), c["RUN"], f"epoch {n} of {CONST}", dict(tiny=200_000, small=112_000)[size]); tag = f"mit-{size}-io-i{n}"
        x = c["score"]("stop", 6, **{tag: case / "master.pth"})[tag]; log(f"{size} epoch {n}: stopping donors instant {x['instant']}"); keep(tag, case, [("stop", 300)])
    start = case
    for n in (1, 2): case, offset = train(c, size, cool(c, size, n, case, offset, first + CONST), COOL, f"long cooldown, epoch {n} of 2", dict(tiny=64_000, small=28_700)[size])
    tag = f"mit-{size}-io-cool"
    for g, m, k in (("stop", 6, 300), ("test", 14, 700), ("public", 16, 678)):
        mod = {tag: case / "master.pth"} | ({} if g == "stop" else {f"anki-{size}-io": NEWIO[size]}); r = c["score"](g, m, **mod); [log(f"{g}: {t} instant {v['instant']}") for t, v in r.items()]
        for t, q in mod.items():
            assert history.losses(g, t, k) is not None
    keep(tag, case, []); log(f"INSTANT DONE {size}")


def better(size, a, b):
    """True if epoch a beats epoch b on the stopping donors, curve and instant mean, whole 95% interval."""
    x, y = (history.losses("stop", f"mit-{size}-e{n}", 300) for n in (a, b)); assert np.array_equal(x["user"], y["user"]); i = np.random.default_rng(0).integers(0, 300, (5000, 300)); s = lambda z: (z["curve"] + z["instant"])[i].sum(1)
    hi = float(np.percentile(100 * (s(x) / s(y) - 1), 97.5)); log(f"{size}: epoch {a} against epoch {b} on the stopping donors, upper limit {hi:+.3f}%"); return hi < 0


def family():
    log("family start: waiting for LONG DONE small"); chain = M / "gpu/chain.log"
    while not (m := re.findall(r"LONG DONE small: best pass (\d+)", chain.read_text(encoding="utf-8"))): time.sleep(30)
    c = load("small"); end, best = last(c), int(m[-1]); time.sleep(330); log(f"MIT Small's constant epochs are done: {end}, best {best}")
    if "INSTANT DONE tiny" not in (G / "family.log").read_text(encoding="utf-8"): run("tiny")
    f = G / "small-start.txt"
    if not f.exists(): f.write_text(str(best if best != end and better("small", best, end) else end))
    if "COOLDOWN DONE small" not in chain.read_text(encoding="utf-8"):
        log(f"MIT Small's long cooldown from epoch {f.read_text()}")
        if subprocess.call([c["PY"], "-X", "utf8", str(M / "cooldown.py"), "run", "small", f.read_text()], cwd=c["ROOT"], **c["NW"]): raise RuntimeError("Small's cooldown stopped, see sm247/gpu/chain.log")
    run("small"); log("FAMILY DONE")


def dry(size, epoch):
    c = load(size); case = c["OUT"] / f"e{epoch}" / c["END"]; o = c["J"](case / "result.json")["update_offset_end"]; J = c["J"]; base = c["RUN"] / f"artifacts/small-model"; a = constant(c, size, 1, case, o, epoch, base / f"sm248-dry-{size}-i"); b = cool(c, size, 1, case, o, epoch, COOL / f"artifacts/small-model/sm248-dry-{size}-c")
    diff = lambda x, y: {k: (x.get(k, "-"), y.get(k, "-")) for k in x.keys() | y.keys() if x.get(k, "-") != y.get(k, "-") and k != "distillation"}
    print("constant against SM247:", diff(J(a / "decay.json")["options"], J(c["OUT"] / f"e{epoch}/decay.json")["options"])); print("cooldown against Anki Tiny's Instant release:", diff(J(b / "decay.json")["options"], J(REL)["options"])); print("distillation present:", ["distillation" in J(x / "decay.json")["options"] for x in (a, b)])
    for x in (a, b): f = J(x / "protocol.json"); print({k: v for k, v in f["full_run"].items() if k != "evaluation_set"}, len(f["rows"]), f["rows"][0], f["dataset_path"][-40:])
    print(a, b, sep="\n")


def smoke():
    """Both trainers on both sizes, in the dry folders, between two epochs of the running training."""
    for size in ("tiny", "small"):
        c = load(size)
        for t, x in ((c["RUN"], "i"), (COOL, "c")):
            out = t / f"artifacts/small-model/sm248-dry-{size}-{x}"; clean(c); c["ticket"](f"MIT {size.title()} RWKV-Instant: trainer smoke test {x}", 6, f"smoke-{size}.out", [c["PY"], "-X", "utf8", str(S / "smoke_keep.py"), str(t / "scripts/expertium_decay.py"), str(out), str(G / f"smoke-{size}-{x}.json")], dict(RWKV_DELETED_CARDS="neighbour", PYTHONDONTWRITEBYTECODE="1"))
            r = c["J"](G / f"smoke-{size}-{x}.json"); log(f"smoke {size} {x}: {r['status']}, curve weight {r.get('curve_loss_weight')}, grade weight {r.get('instant_recall_kappa')}"); assert r["curve_loss_weight"] == 0.0 and r.get("instant_recall_kappa") == (KAPPA if x == "c" else None)
    log("SMOKE DONE")


if __name__ == "__main__":
    try: dict(family=family, run=run, smoke=smoke, dry=lambda s, e: dry(s, int(e)))[sys.argv[1]](*sys.argv[2:])
    except BaseException as e:
        if sys.argv[1] != "dry": log(f"SM248 STOP: {type(e).__name__}: {str(e)[:300]}")
        raise

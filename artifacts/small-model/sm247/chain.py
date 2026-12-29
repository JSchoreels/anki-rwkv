"""SM247: MIT Tiny (or Small: chain.py small) from zero on the donations (design.md). Detached; every GPU step is a queue ticket; resumable. Stop between tickets: gpu/STOP."""
import copy, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent; G = S / "gpu"; G.mkdir(exist_ok=True); W = S.parents[3]; ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe")
SIZE = sys.argv[1] if len(sys.argv) > 1 else "tiny"; ARCH, SPEED, ANKI = dict(tiny=("w64-c1-d2p1u1", 180_000, "sm130/artifacts/small-model/sm130-th-dec2ep32k-p2"), small=("w64", 86_000, "sm118/artifacts/small-model/sm118-e26-dec2ep32k-t91s2-p2"))[SIZE]
RUN = W / "sm174-run"; HEAD = "cea0f931460996830736bdaa06e3a7d66418479b"; OUT = RUN / f"artifacts/small-model/sm247-{SIZE}"; END = "expertium/E89-F65e-F77a"; TMPL = RUN / "artifacts/small-model/sm174/n8000/e01"
L = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm247"; DATA = ROOT / "data/mit-donors-20261226-answer-time"; CMAX = 3; J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith(("SM1", "HELDOUT", "RWKV_", "EXPERTIUM"))}, "PYTORCH_JIT": "0"}; NW = dict(stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def log(m):
    with open(G / "chain.log", "a", encoding="utf-8") as f: f.write(f"[sm247-{SIZE} {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def stop(m): log(f"SM247 STOP: {m}"); sys.exit(1)


def ticket(purpose, minutes, out, cmd, env=None, claims=("gpu",)):
    if (G / "STOP").exists(): stop("stop file")
    log(f"ticket: {purpose}")
    with open(G / out, "a") as f:
        rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm247", "--purpose", f"{purpose} (SM247)", *(x for c in claims for x in ("--claim", c)), "--expected-minutes", str(minutes), "--launched-by", "detached chain.py", "--", *cmd], cwd=ROOT, env={**ENV, **(env or {})}, stdout=f, stderr=subprocess.STDOUT, **NW)
    if rc: stop(f"exit {rc} in {purpose}")


def folder(kind, n, start=None, offset=0):
    """One pass. Everything except the donors, the start and the schedule is SM174's 8,000-user no-teacher pass."""
    out = OUT / f"{kind}{n}"
    if out.exists(): return out
    g = J(L / "groups.json"); trim = {int(k): v for k, v in J(L / "trims.json").items()}; us = [u for u in g["train"] if trim.get(u) != 0]; random.Random(247_000 + (n if kind == "e" else 100 + n)).shuffle(us)
    p, d = J(TMPL / "protocol.json"), J(TMPL / "decay.json"); f = p["full_run"]; p.update(dataset_path=str(DATA), dataset_revision="mit-donors-20261226", evaluation_rows=[], label_window_trims=[], rows=[dict(user_id=u, available_reviews=g["rows"][str(u)], train_range=[0, trim.get(u, g["rows"][str(u)])], validation_range=[0, g["rows"][str(u)]]) for u in us])
    R = sum(r["train_range"][1] for r in p["rows"]); f.update(epoch=n, control_dir=(out / "control").relative_to(RUN).as_posix(), update_offset=offset); f.pop("benchmark_db", None); f["benchmark_db"] = "none"
    if start: f.update(init_master=(start / "master.pth").as_posix(), init_optimizer=(start / "optimizer.pth").as_posix())
    if kind == "d": f["lr_schedule"] = dict(decay_start=0.0, decay_end=1.0, shape="one_minus_sin", final=0.0); f["lr_resume"] = dict(total_reviews=R, reviews_offset=0, segment=True)
    d["options"]["architecture"] = ARCH; d.update(kind=f"sm247 {'constant pass' if kind == 'e' else 'final pass'}", epoch=n, arm=f"mit-{SIZE}", arm_users=len(us), architecture=ARCH, training_users=len(us), training_reviews=R, start=str(start or "random"), note=f"MIT {SIZE.title()} (SM247): donations only, no teacher", lr="7e-4 constant" if kind == "e" else "7e-4 to 0, one_minus_sin"); [d.pop(k, None) for k in ("template", "template_decay_sha256")]
    tmp = out.with_name(out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); [(tmp / a).write_text(json.dumps(b, indent=1)) for a, b in (("protocol.json", p), ("decay.json", d))]; __import__("steady").move(tmp, out); return out


def train(kind, n, start=None, offset=0):
    out = folder(kind, n, start, offset); case = out / END; res = case / "result.json"; R = J(out / "decay.json")["training_reviews"]; dec = str(RUN / "scripts/expertium_decay.py"); env = dict(RWKV_DELETED_CARDS="neighbour")
    if not (G / f"smoke-{SIZE}.ok").exists(): ticket(f"MIT {SIZE.title()}: trainer smoke test", 6, f"smoke-{SIZE}.out", [PY, "-X", "utf8", dec, "smoke", "--out", str(out)], env); (G / f"smoke-{SIZE}.ok").touch()
    while "SM246 DONE" not in (S.parent / "sm246/gpu/run.log").read_text() and "SM246 STOP" not in "".join((S.parent / "sm246/gpu/run.log").read_text().splitlines(True)[7:]): time.sleep(20)     # the dataset comparison goes first
    if not (res.exists() and J(res).get("status") == "complete" and not J(res).get("smoke_only")): ticket(f"MIT {SIZE.title()} on donations: {'pass ' + str(n) if kind == 'e' else 'final pass'}", round(R / SPEED / 60) + 5, f"train-{SIZE}.out", [PY, "-X", "utf8", dec, "run", "--out", str(out)], env, ("gpu", "training-source"))
    r = J(res); assert r["status"] == "complete" and r["review_presentations"] == R and r["progress_users"] == J(out / "decay.json")["training_users"], "pass incomplete"
    log(f"{kind}{n}: {r['training_seconds'] / 60:.0f} min, {r['reviews_per_second']:.0f} reviews/s, {R} reviews, {r['progress_users']} donors"); return case, r["update_offset_end"]


def score(group, minutes, **models):
    out = f"score-{SIZE}.out"; ticket(f"MIT {SIZE.title()}: scoring on {group} users", minutes, out, [PY, "-X", "utf8", str(S / "evaluate2.py"), group, *(f"{k}={ARCH}:{v}" for k, v in models.items())])
    r = {}
    for l in open(G / out, encoding="utf-8", errors="replace"):
        if l.startswith("SCORES "): x = json.loads(l[7:]); r[x["group"], x["model"]] = x
    return {k: r[group, k] for k in models}


log("start"); assert subprocess.check_output(["git", "-C", str(RUN), "rev-parse", "HEAD"], text=True).strip() == HEAD and not subprocess.check_output(["git", "-C", str(RUN), "status", "--porcelain", "scripts", "rwkv", "expertium"], text=True).strip()
name = f"mit-{SIZE}"; prev, best = (None, 0), None; losses = []
for n in range(1, CMAX + 1):
    prev = train("e", n, *prev); x = score("stop", 6, **{f"{name}-e{n}": prev[0] / "master.pth"})[f"{name}-e{n}"]; losses.append(x["mean"]); log(f"pass {n}: stopping donors curve {x['curve']}, instant {x['instant']}, mean {x['mean']}")
    if best and x["mean"] > best[1] * (1 - 5e-4):
        if x["mean"] < best[1]: best = (prev, x["mean"], n)
        log(f"stop: pass {n} gained under 0.05%"); break
    best = (prev, x["mean"], n)
log(f"final pass starts from pass {best[2]}"); last, _ = train("d", 1, *best[0]); anki = W / ANKI / END / "master.pth"
for g, m in (("test", 12), ("public", 15)): [log(f"{g}: {k} {v}") for k, v in score(g, m, **{name: last / "master.pth", f"anki-{SIZE}": anki}).items()]
log("SM247 DONE")

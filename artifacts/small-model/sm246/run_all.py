"""SM246: from-zero Tiny on public or donated reviews, then the 2x2 evaluation. Every GPU step is one queue ticket; resumable. Stop: gpu/STOP (between tickets)."""
import json, os, subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent; G = S / "gpu"; G.mkdir(exist_ok=True); ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe")
RUN = Path("C:/Users/jonat/workspace/wt/sm246-run"); PLAN = str(Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm196/plan.json"); PASSES, REVIEWS = 5, 99_603_332
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith(("SM1", "HELDOUT", "RWKV_", "EXPERTIUM"))}, "PYTORCH_JIT": "0"}


def log(m):
    with open(G / "run.log", "a", encoding="utf-8") as f: f.write(f"[sm246 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def ticket(purpose, minutes, out, *cmd, claims=("gpu",)):
    if (G / "STOP").exists(): log("SM246 STOP: stop file"); sys.exit(1)
    log(f"ticket: {purpose}")
    with open(G / out, "a") as f:
        rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm246", "--purpose", purpose, *(x for c in claims for x in ("--claim", c)), "--expected-minutes", str(minutes), "--launched-by", "detached run_all.py", "--", PY, "-X", "utf8", *cmd],
                             cwd=ROOT, env=ENV, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    if rc: log(f"SM246 STOP: exit {rc} in {purpose}"); sys.exit(1)


def train(arm, seed):
    out = RUN / f"work/train/{arm}{seed}"; res = out / "result.json"
    if not res.exists():
        ticket(f"Tiny from zero on {arm} reviews, seed {seed} (SM246)", 120, f"train-{arm}{seed}.out", str(RUN / "scripts/sm199_train.py"), "--arch", "w64-c1-d2p1u1", "--writer", "none", "--seed", str(seed), "--out", str(out), "--plan", PLAN, "--passes", str(PASSES), *(["--donors"] if arm == "donated" else []), claims=("gpu", "training-source"))
    r = json.loads(res.read_text()); assert r["status"] == "complete" and r["reviews"] == PASSES * REVIEWS and r["steps"] == PASSES * 2500 and not r["dirty"] and r["sm179_inputs"] == "", "training incomplete or unmatched"
    log(f"{arm}{seed}: {r['training_seconds'] / 60:.0f} min, {r['reviews_per_second']} reviews/s, {r['reviews']} reviews")


def evaluate(name, minutes):
    done = G / f"eval-{name}.done"
    if not done.exists():
        ticket(f"Scoring on public and donated users: {name} (SM246)", minutes, f"eval-{name}.out", str(S / "evaluate.py"), name)
        assert "EVAL DONE" in (G / f"eval-{name}.out").read_text(); done.touch()
    with open(G / "report.out", "a") as f: log(f"report {name} exit {subprocess.call([PY, '-X', 'utf8', str(S / 'report.py')], stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)}")


log("start"); assert not subprocess.check_output(["git", "-C", str(RUN), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
evaluate("app", 45)
for seed in (2025, 2026):
    for arm in ("public", "donated"): train(arm, seed)
    evaluate(f"s{seed}", 40)
log("SM246 DONE")

"""After chain2.py: Tiny's second seed and scoring, then nearby cards (SM244) and scoring. Detached; rerun after a reboot (finished parts are skipped)."""
import subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe")
NW = dict(cwd=ROOT, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def log(m):
    with open(H / "chain.log", "a", encoding="utf-8") as f: f.write(f"[chain3 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def halted():
    if (H / "STOP").exists(): log("CHAIN3 STOP: stop file"); sys.exit(1)


def step(name, script, trainlog, size, out, purpose, minutes):
    halted(); done = lambda: trainlog.exists() and "TRAIN DONE" in trainlog.read_text(encoding="utf-8")
    if not done():
        log(f"{name} training start"); subprocess.call([PY, "-B", "-X", "utf8", str(script)], **NW)
    if not done(): return log(f"{name} training did not finish")
    halted()
    if (out / "passed.json").exists(): return
    if out.exists() and any(out.glob("*.npz")): return log(f"{name} partial scores, look before rerunning")
    with open(script.parent / f"gpu/{out.name}.out", "a") as f:
        rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", script.parent.name, "--purpose", purpose, "--claim", "gpu", "--claim", "cpu-heavy", "--expected-minutes", str(minutes),
            "--launched-by", "detached chain3.py", "--", PY, "-B", "-X", "utf8", str(H / "score_one.py"), size, "run"], stdout=f, stderr=subprocess.STDOUT, **NW)
    log(f"{name} SCORE " + ("DONE" if rc == 0 else f"exit {rc}"))


log("start")
while not any(x in (H / "chain.log").read_text(encoding="utf-8") for x in ("CHAIN2 DONE", "CHAIN2 STOP")): halted(); time.sleep(30)
step("sm243-b", H / "sm243/run_trainb.py", H / "sm243/gpu/trainb.log", "tiny-b", H / "sm243/score-b", "Tiny without session inputs, 20% grade weight, second seed (SM243-MIXB): scoring", 75)
step("sm244", H / "sm244/run_train.py", H / "sm244/gpu/train.log", "nearby", H / "sm244/score", "Small with nearby cards (SM244-NEARBY): scoring", 100)
log("CHAIN3 DONE")

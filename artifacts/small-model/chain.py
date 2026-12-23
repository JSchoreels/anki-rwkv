"""After SM242 trains: score it, then train and score SM243 (Tiny). Detached; rerun after a reboot (finished parts are skipped)."""
import subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe")
NW = subprocess.CREATE_NO_WINDOW


def log(m):
    with open(H / "chain.log", "a", encoding="utf-8") as f: f.write(f"[chain {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def trained(s):
    p = H / s / "gpu/train.log"; t = p.read_text(encoding="utf-8") if p.exists() else ""
    return "TRAIN DONE" in t, "TRAIN STOP" in t.split("pass 1 start")[-1]


def score(size, s, minutes):
    out = H / s / "score"
    if (out / "passed.json").exists(): return log(f"{s} already scored")
    if out.exists() and any(out.glob("*.npz")): return log(f"SCORE STOP {s}: partial output, look before rerunning")
    with open(H / s / "gpu/score.out", "a") as f:
        rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", s, "--purpose", f"{size.title()} without session inputs, 20% grade weight: scoring ({s.upper()})",
            "--claim", "gpu", "--claim", "cpu-heavy", "--expected-minutes", str(minutes), "--launched-by", "detached chain.py", "--",
            PY, "-B", "-X", "utf8", str(H / "score_one.py"), size, "run"], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=NW)
    log(f"{s} SCORE " + ("DONE" if rc == 0 else f"STOP exit {rc}"))


def wait(s):
    while True:
        done, stop = trained(s)
        if (H / "STOP").exists(): log("CHAIN STOP: stop file"); sys.exit(1)
        if done: return True
        if stop: log(f"{s} training stopped"); return False
        time.sleep(30)


log("start")
if wait("sm242"): score("small", "sm242", 100)
if (H / "STOP").exists(): log("CHAIN STOP: stop file"); sys.exit(1)
if not trained("sm243")[0]:
    log("sm243 training start")
    subprocess.call([PY, "-B", "-X", "utf8", str(H / "sm243/run_train.py")], cwd=ROOT, stdin=subprocess.DEVNULL, creationflags=NW)
if trained("sm243")[0]: score("tiny", "sm243", 60)
log("CHAIN DONE")

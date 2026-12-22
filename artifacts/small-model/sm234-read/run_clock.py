"""One queue ticket: SM231's 23 user blocks for SM234-MIX. Resumable per block."""
import subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv")
PY = str(ROOT / ".venv/Scripts/python.exe")
G = S / "clock/gpu"
G.mkdir(exist_ok=True)
def log(m):
    with open(S / "gpu/launch.log", "a", encoding="utf-8") as f:
        f.write(f"[sm234-clock {time.strftime('%m-%d %H:%M:%S')}] {m}\n")
if sys.argv[1:] == ["work"]:
    t0 = time.time(); log("clock start")
    for b in range(23):
        if (G / f"mix-{b}-passed.json").exists(): continue
        if (S / "STOP").exists() or time.time() - t0 > 150 * 60: log("CLOCK STOP: stop file or budget"); sys.exit(1)
        for p in (G / f"mix-{b}-users.json", G / f"mix-{b}-raw.jsonl"): p.unlink(missing_ok=True)
        with open(S / "gpu/clock.out", "a", encoding="utf-8") as f:
            rc = subprocess.call([PY, "-B", "-X", "utf8", str(S / "clock/score.py"), "sweep", str(b), "current"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        log(f"block {b} exit {rc}")
        if rc: log("CLOCK STOP: block failed"); sys.exit(rc)
    log(f"CLOCK DONE, {(time.time() - t0) / 60:.1f} GPU minutes"); sys.exit(0)
rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm234-read", "--purpose",
    "Grade-weight read-out (SM234/SM235): Small at 20% at the previous answer, 723 users", "--claim", "gpu", "--expected-minutes", "100",
    "--launched-by", "detached run_clock.py", "--", PY, "-B", "-X", "utf8", str(S / "run_clock.py"), "work"], cwd=ROOT, stdin=subprocess.DEVNULL,
    stdout=open(S / "gpu/clock-queue.out", "a"), stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
if rc: log(f"CLOCK STOP: ticket exit {rc}")

"""Pause SM244 at the end of its first pass for the fork work (D-1225-03), then resume it (second pass and scoring) after the heads and chain4."""
import json, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe"); S = H / "sm244"; P2 = Path("C:/Users/jonat/workspace/wt/sm244-run/artifacts/small-model/sm244-nearby-p2")
NW = dict(cwd=ROOT, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW); read = lambda p: p.read_text(encoding="utf-8") if p.exists() else ""


def log(m):
    with open(H / "chain.log", "a", encoding="utf-8") as f: f.write(f"[chain5 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


log("start")
if not (S / "gpu/paused").exists():
    while "pass 1 complete" not in read(S / "gpu/train.log"):
        if "TRAIN STOP" in read(S / "gpu/train.log"): log("CHAIN5 STOP: SM244 stopped by itself"); sys.exit(1)
        time.sleep(5)
    q = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*sm244*run_train.py*work*' -and $_.CommandLine -notlike '*r01_queue*' } | ForEach-Object { $_.ProcessId }"], capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    pids = q.stdout.split(); log(f"pause after pass 1: stopping my worker {pids}")
    for p in pids: subprocess.run(["taskkill", "/PID", p, "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(20); (S / "gpu/paused").write_text(time.strftime("%F %T"))
    if P2.exists(): P2.rename(P2.with_name(P2.name + "-paused-at-start"))
    log("SM244 paused")
while not ("CHAIN4 DONE" in read(H / "chain.log") and "HEADS DONE" in read(H / "sm245/gpu/heads.log")):
    if (H / "STOP").exists(): log("CHAIN5 STOP: stop file"); sys.exit(1)
    time.sleep(30)
log("SM244 resume (second pass)"); subprocess.call([PY, "-B", "-X", "utf8", str(S / "run_train.py")], **NW)
if "TRAIN DONE" not in read(S / "gpu/train.log"): log("CHAIN5 STOP: SM244 did not finish"); sys.exit(1)
with open(S / "gpu/score.out", "a") as f:
    rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm244", "--purpose", "Small with nearby cards (SM244-NEARBY): scoring", "--claim", "gpu", "--claim", "cpu-heavy", "--expected-minutes", "100", "--launched-by", "detached chain5.py", "--", PY, "-B", "-X", "utf8", str(H / "score_one.py"), "nearby", "run"], stdout=f, stderr=subprocess.STDOUT, **NW)
log(f"CHAIN5 DONE, scoring exit {rc}")

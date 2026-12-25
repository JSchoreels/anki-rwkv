"""After chain3.py: Tiny's two remaining checks (sm243/design-gaps.md) and their read-out. Detached; rerun after a reboot."""
import subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"


def log(m):
    with open(H / "chain.log", "a", encoding="utf-8") as f: f.write(f"[chain4 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


log("start")
while not any(x in (H / "chain.log").read_text(encoding="utf-8") for x in ("CHAIN3 DONE", "CHAIN3 STOP")): time.sleep(30)
for step in ("previous", "wide", "report"):
    if (H / "STOP").exists() or (H / "sm243/STOP").exists(): log("CHAIN4 STOP: stop file"); sys.exit(1)
    with open(H / "sm243/gpu/gaps.out", "a") as f: rc = subprocess.call([PY, "-B", "-X", "utf8", str(H / "sm243/gaps.py"), step], cwd=H, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    log(f"{step} exit {rc}")
log("CHAIN4 DONE")

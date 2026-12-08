"""speed-0093 launcher gate.

  python speed_wait.py ended  -> exit 0 when the SM208 launcher log's last non-empty line ends with "SM208 DONE" or
                                 "SM208 STOP", else 1 (prints the reason)
  python speed_wait.py queue  -> exit 0 when scripts/r01_queue.py status shows no running and no waiting ticket, else 1
  python speed_wait.py cpu    -> prints the system CPU percent over 5 s (psutil); exit 0 if <= 10, else 1
"""
import re
import subprocess
import sys
from pathlib import Path

SM208_LOG = Path("C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/gpu/launch-sm208-gpu.log")
PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
QUEUE = "C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py"


def ended():
    try:
        lines = [l for l in SM208_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    except FileNotFoundError:
        print("SM208 log missing")
        return 1
    last = lines[-1] if lines else ""
    if re.search(r"SM208 (DONE|STOP)\s*$", last):
        print(f"SM208 ended: {last.strip()[:160]}")
        return 0
    print(f"SM208 running: {last.strip()[:160]}")
    return 1


def queue():
    out = subprocess.run([PY, QUEUE, "status"], capture_output=True, text=True).stdout
    ok = "[queue] running: none" in out and "[queue] waiting: none" in out
    print("queue empty" if ok else "queue busy: " + " | ".join(l.strip() for l in out.splitlines()[:3])[:300])
    return 0 if ok else 1


def cpu():
    import psutil
    value = psutil.cpu_percent(interval=5)
    print(f"{value:.1f}")
    return 0 if value <= 10 else 1


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    funcs = {"ended": ended, "queue": queue, "cpu": cpu}
    if not cmd or cmd[0] not in funcs:
        raise SystemExit(__doc__)
    sys.exit(funcs[cmd[0]]())

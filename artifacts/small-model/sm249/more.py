"""SM249: the launcher started on January 1, 15:59 stops after epoch 10. When it logs BIG DONE, start big.py again: it skips finished epochs and goes on, up to epoch 20. Ends if the launcher is gone without BIG DONE (a crash or a restart needs a look)."""
import subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent; L = S / "gpu/big.log"; pid = sys.argv[1]; NW = subprocess.CREATE_NO_WINDOW
def alive(): return pid in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, creationflags=NW).stdout
while alive(): time.sleep(30)
if L.read_text(encoding="utf-8").rstrip().endswith("BIG DONE") and not (S / "gpu/STOP").exists():
    with open(L, "a", encoding="utf-8") as f: f.write(f"[sm249 {time.strftime('%m-%d %H:%M:%S')}] continuing, up to 20 epochs\n")
    subprocess.call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(S / "launch.ps1")], creationflags=NW)

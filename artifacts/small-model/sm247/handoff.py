"""SM247: let the cooldown's final scoring run right after its second pass. While that pass runs, stop MIT Small's chain before its next epoch (gpu/STOP-LONG); once the cooldown is done (or stopped), remove the file and start long.py small again (it continues from its last epoch)."""
import subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent; LOG, F = S / "gpu/chain.log", S / "gpu/STOP-LONG"; N = len(LOG.read_text(encoding="utf-8").splitlines()); new = lambda: LOG.read_text(encoding="utf-8").splitlines()[max(0, N - 3):]
def seen(size, *words): return any(f"[sm247-{size} " in l and all(w in l for w in words) for l in new())
def note(m):
    with open(LOG, "a", encoding="utf-8") as f: f.write(f"[sm247-handoff {time.strftime('%m-%d %H:%M:%S')}] {m}\n")
over = lambda: seen("tiny", "COOLDOWN DONE") or seen("tiny", "SM247 STOP")
note("waiting for the cooldown's second pass")
while not over():
    small = [l for l in new() if "[sm247-small " in l]
    if seen("tiny", "ticket: MIT Tiny long cooldown: pass 2") and not F.exists() and small and "scoring on stop users" in small[-1]: F.touch(); note("MIT Small pauses before its next epoch")
    time.sleep(5)
paused = F.exists(); F.unlink(missing_ok=True)
while paused and not seen("small", "SM247 STOP: stop file"): time.sleep(5)
if paused: subprocess.Popen([sys.executable, "-X", "utf8", str(S / "long.py"), "small"], cwd="C:/Users/jonat/workspace/anki-rwkv", stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP); note("MIT Small continues")

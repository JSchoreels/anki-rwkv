"""After chain.py: SM242 on the decisive set; if that passes, its second seed and scoring. Detached; rerun after a reboot (finished parts are skipped)."""
import json, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe"); S = H / "sm242"
NW = dict(cwd=ROOT, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def log(m):
    with open(H / "chain.log", "a", encoding="utf-8") as f: f.write(f"[chain2 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def stop(m): log("CHAIN2 STOP: " + m); sys.exit(1)


log("start")
while "CHAIN DONE" not in (t := (H / "chain.log").read_text(encoding="utf-8")):
    if (H / "STOP").exists() or "CHAIN STOP" in t: stop("stop file or first chain stopped")
    time.sleep(30)
if (H / "STOP").exists(): stop("stop file")
if not (S / "gpu/readout-decisive.json").exists():
    with open(S / "gpu/wide.out", "a") as f:
        if subprocess.call([PY, "-B", "-X", "utf8", str(S / "wide.py"), "score"], stdout=f, stderr=subprocess.STDOUT, **NW): stop("decisive scoring failed")
        subprocess.call([PY, "-B", "-X", "utf8", str(S / "wide.py"), "report"], stdout=f, stderr=subprocess.STDOUT, **NW)
r = json.loads((S / "gpu/readout-decisive.json").read_text()); log(f"DECISIVE {'PASS' if r['passed'] else 'FAIL'}: vs app {r['mix-app']['logloss']}, vs control {r['mix-none']['logloss']}")
if not r["passed"]: stop("decisive set failed, no second seed")
tl = S / "gpu/trainb.log"
if not (tl.exists() and "TRAIN DONE" in tl.read_text(encoding="utf-8")):
    log("second seed start"); subprocess.call([PY, "-B", "-X", "utf8", str(S / "run_trainb.py")], **NW)
if "TRAIN DONE" not in tl.read_text(encoding="utf-8"): stop("second seed did not finish")
if not (S / "score-b/passed.json").exists():
    with open(S / "gpu/score-b.out", "a") as f:
        rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm242", "--purpose", "Small without session inputs, 20% grade weight, second seed (SM242-MIXB): scoring",
            "--claim", "gpu", "--claim", "cpu-heavy", "--expected-minutes", "95", "--launched-by", "detached chain2.py", "--", PY, "-B", "-X", "utf8", str(H / "score_one.py"), "small-b", "run"], stdout=f, stderr=subprocess.STDOUT, **NW)
    if rc: stop(f"second seed scoring exit {rc}")
log("CHAIN2 DONE")

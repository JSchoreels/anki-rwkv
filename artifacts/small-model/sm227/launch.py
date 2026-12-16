"""One detached synthetic diagnostic. No replay or nested queue."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path.cwd()
here=Path(__file__).resolve().parent
gpu=here/"gpu"
log=gpu/"launch-sm227-gpu.log"
stop=gpu/"STOP"
pause=root/"artifacts/factory-page/codex/PAUSE"
def stamp(message):
    with log.open("a",encoding="utf-8") as f:
        print(datetime.datetime.now().isoformat(timespec="seconds"),message,file=f)

if __name__=="__main__":
    if sys.argv[1:]==["bounded"]:
        if stop.exists() or pause.exists():
            raise SystemExit(2)
        start=time.monotonic()
        try:
            rc=subprocess.run([sys.executable,"-B","-X","utf8",str(here/"fixture.py"),"cuda"],timeout=285).returncode
        except subprocess.TimeoutExpired:
            rc=124
        stamp(f"child seconds {time.monotonic()-start:.3f} exit {rc}")
        raise SystemExit(rc)
    assert __debug__ and sys.argv[1:]==[] and not stop.exists() and not pause.exists()
    assert json.loads((gpu/"cpu.json").read_text())["ok"] and not (gpu/"gpu.json").exists()
    log.touch(exist_ok=False)
    stamp("Synthetic six-bit arithmetic (SM227) registered, cap 5 GPU minutes")
    try:
        with (gpu/"check.out").open("x",encoding="utf-8") as output:
            cmd=[sys.executable,"-B","-X","utf8",str(root/"scripts/r01_queue.py"),"run",
                "--owner","sm227","--claim","gpu","--expected-minutes","2","--purpose",
                "Synthetic six-bit arithmetic (SM227): frozen matrix and recurrence checks",
                "--",sys.executable,"-B","-X","utf8",str(here/"launch.py"),"bounded"]
            subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT,check=True)
        assert json.loads((gpu/"gpu.json").read_text())["ok"]
    except BaseException:
        stop.touch()
        stamp("SM227 STOP")
        raise
    stamp("SM227 DONE")

"""One timed Tiny training prefix. No replay or nested queue."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path.cwd()
here=Path(__file__).resolve().parent
gpu=here/"gpu"
log=gpu/"launch-sm228-gpu.log"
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
            import psutil
            child=subprocess.Popen([sys.executable,"-B","-X","utf8",str(here/"phase.py"),"timed"])
            rc=child.wait(timeout=275)
        except subprocess.TimeoutExpired:
            for proc in reversed(psutil.Process(child.pid).children(recursive=True)):
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
            child.kill()
            child.wait()
            rc=124
        stamp(f"child seconds {time.monotonic()-start:.3f} exit {rc}")
        raise SystemExit(rc)
    assert __debug__ and sys.argv[1:]==[] and not stop.exists() and not pause.exists()
    assert (gpu/"original.json").read_bytes()==(gpu/"isolated.json").read_bytes() and not (gpu/"sample").exists()
    log.touch(exist_ok=False)
    stamp("Full Tiny update timing (SM228) registered, cap 5 GPU minutes")
    try:
        with (gpu/"check.out").open("x",encoding="utf-8") as output:
            cmd=[sys.executable,"-B","-X","utf8",str(root/"scripts/r01_queue.py"),"run",
                "--owner","sm228","--claim","gpu","--timing","--expected-minutes","2","--purpose",
                "Full Tiny update timing (SM228): 25 mixed training updates without evaluation",
                "--",sys.executable,"-B","-X","utf8",str(here/"launch.py"),"bounded"]
            subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT,check=True)
        assert json.loads((gpu/"passed.json").read_text())["matched"]
    except BaseException:
        stop.touch()
        stamp("SM228 STOP")
        raise
    stamp("SM228 DONE")

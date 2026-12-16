"""Queue exactly one bounded public query-gap pilot from the main checkout."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path.cwd()
here=Path(__file__).resolve().parent
gpu=here/"gpu"
log=gpu/"launch-sm229-gpu.log"
stop=gpu/"STOP"
pause=root/"artifacts/factory-page/codex/PAUSE"

def stamp(message):
    with log.open("a",encoding="utf-8") as f:
        print(datetime.datetime.now().isoformat(timespec="seconds"),message,file=f)

if __name__=="__main__":
    assert __debug__ and not stop.exists() and not pause.exists()
    if sys.argv[1:]==["bounded"]:
        import psutil
        start=time.monotonic()
        child=subprocess.Popen([sys.executable,"-B","-X","utf8",str(here/"score.py"),"sweep"])
        try:
            rc=child.wait(timeout=570)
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
    assert sys.argv[1:]==[] and (gpu/"ready.json").is_file()
    assert not any((gpu/f).exists() for f in ("raw.jsonl","partial.json","passed.json","score.out"))
    log.touch(exist_ok=False)
    stamp("Small query-gap sensitivity (SM229) registered, cap 10 GPU minutes")
    try:
        with (gpu/"score.out").open("x",encoding="utf-8") as output:
            cmd=[sys.executable,"-B","-X","utf8",str(root/"scripts/r01_queue.py"),"run",
                "--owner","sm229","--claim","gpu","--expected-minutes","3","--purpose",
                "Small query-gap sensitivity (SM229): three held-out public users at twelve fixed gaps",
                "--",sys.executable,"-B","-X","utf8",str(here/"launch.py"),"bounded"]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace") as proc:
                for line in proc.stdout:
                    print(line,end="",file=output,flush=True)
                    if "[queue]" in line:
                        stamp(line.strip())
                assert proc.wait()==0
        assert json.loads((gpu/"passed.json").read_text())["n"]==6790
    except BaseException:
        stop.touch()
        stamp("SM229 STOP")
        raise
    stamp("SM229 DONE")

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
log=gpu/"launch-sm230-gpu.log"
stop=gpu/"STOP"
pause=root/"artifacts/factory-page/codex/PAUSE"

def stamp(message):
    with log.open("a",encoding="utf-8") as f:
        print(datetime.datetime.now().isoformat(timespec="seconds"),message,file=f)

if __name__=="__main__":
    assert __debug__ and not stop.exists() and not pause.exists()
    if sys.argv[1:]==["arms"]:
        for arm in ("current","prior"):
            subprocess.run([sys.executable,"-B","-X","utf8",str(here/"score.py"),"sweep",arm],check=True)
            assert (gpu/(arm+"-passed.json")).read_bytes()==(gpu/(arm+"-ready.json")).read_bytes()
        (gpu/"passed.json").write_text(json.dumps({"arms":2}))
        raise SystemExit(0)
    if sys.argv[1:]==["bounded"]:
        import psutil
        start=time.monotonic()
        child=subprocess.Popen([sys.executable,"-B","-X","utf8",str(here/"launch.py"),"arms"])
        try:
            rc=child.wait(timeout=860)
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
    assert sys.argv[1:]==[] and all((gpu/(a+"-ready.json")).is_file() for a in ["prior","current"])
    assert not any((gpu/f).exists() for f in ("raw.jsonl","partial.json","passed.json","score.out"))
    log.touch(exist_ok=False)
    stamp("Small scheduling at the answer boundary (SM230) registered, cap 15 GPU minutes")
    try:
        with (gpu/"score.out").open("x",encoding="utf-8") as output:
            cmd=[sys.executable,"-B","-X","utf8",str(root/"scripts/r01_queue.py"),"run",
                "--owner","sm230","--claim","gpu","--expected-minutes","6","--timing","--purpose",
                "Small scheduling at the answer boundary (SM230): public paired forecasts and Ascending R on fixed pools",
                "--",sys.executable,"-B","-X","utf8",str(here/"launch.py"),"bounded"]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace") as proc:
                for line in proc.stdout:
                    print(line,end="",file=output,flush=True)
                    if "[queue]" in line:
                        stamp(line.strip())
                assert proc.wait()==0
        assert json.loads((gpu/"passed.json").read_text())["arms"]==2
    except BaseException:
        stop.touch()
        stamp("SM230 STOP")
        raise
    stamp("SM230 DONE")

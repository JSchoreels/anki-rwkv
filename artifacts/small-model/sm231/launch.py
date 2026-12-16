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
log=gpu/"launch-sm231-gpu.log"
stop=gpu/"STOP"
pause=root/"artifacts/factory-page/codex/PAUSE"

def stamp(message):
    with log.open("a",encoding="utf-8") as f:
        print(datetime.datetime.now().isoformat(timespec="seconds"),message,file=f)

if __name__=="__main__":
    assert __debug__ and not stop.exists() and not pause.exists()
    if sys.argv[1:]==["arms"]:
        import numpy as np
        plan=json.loads((gpu/"cohort.json").read_text())
        users=plan["users"]
        started=time.monotonic()
        matched=events=failures=0
        durations=[]
        for i,group in enumerate(plan['blocks']):
            elapsed=time.monotonic()-started
            if durations and elapsed+max(durations)*1.25+180>28750:
                stamp(f"Stopping at matched block {i} for budget")
                break
            before=time.monotonic()
            excluded=set()
            for arm in ("current","prior"):
                assert not pause.exists() and not stop.exists()
                stamp(f"block {i+1}/23 {arm} started")
                subprocess.run([sys.executable,"-B","-X","utf8",str(here/"score.py"),"sweep",str(i),arm],check=True)
                excluded.update(json.loads((gpu/f"{arm}-{i}-passed.json").read_text())["missed"])
            failures+=len(excluded)
            assert failures<=8
            for u in group:
                if u in excluded:continue
                k=users.index(u)
                with np.load(gpu/f"current-{k}.npz") as a,np.load(gpu/f"prior-{k}.npz") as b:
                    for col in ("keys","y","cards","overlap"):assert np.array_equal(a[col],b[col])
                    assert len(a['keys'])==plan["expected"][str(u)]
                    matched+=1
                    events+=len(a['keys'])
            durations.append(time.monotonic()-before)
            result=dict(blocks=i+1,matched=matched,events=events,missing=failures,seconds=time.monotonic()-started)
            (gpu/f"matched-{i:02d}.json").write_text(json.dumps(result))
            stamp(f"matched {matched} users, {events} events, {failures} excluded")
        assert durations
        (gpu/"passed.json").write_text(json.dumps(result))
        raise SystemExit(0)
    if sys.argv[1:]==["bounded"]:
        import psutil
        start=time.monotonic()
        child=subprocess.Popen([sys.executable,"-B","-X","utf8",str(here/"launch.py"),"arms"])
        try:
            rc=child.wait(timeout=28750)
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
    stamp("Matched six-bit Small scheduling (SM231) registered, cap 480 GPU minutes")
    try:
        with (gpu/"score.out").open("x",encoding="utf-8") as output:
            cmd=[sys.executable,"-B","-X","utf8",str(root/"scripts/r01_queue.py"),"run",
                "--owner","sm231","--claim","gpu","--expected-minutes","360","--timing","--purpose",
                "Matched six-bit Small scheduling (SM231): standard public cohort, matched F6 and Ascending R",
                "--",sys.executable,"-B","-X","utf8",str(here/"launch.py"),"bounded"]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace") as proc:
                for line in proc.stdout:
                    print(line,end="",file=output,flush=True)
                    if "[queue]" in line:
                        stamp(line.strip())
                assert proc.wait()==0
        assert json.loads((gpu/"passed.json").read_text())["blocks"]>0
    except BaseException:
        stop.touch()
        stamp("SM231 STOP")
        raise
    stamp("SM231 DONE")

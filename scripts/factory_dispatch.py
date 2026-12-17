"""One-way handoff from reviewed Factory work to the existing FIFO GPU queue.

The intent is durable before enqueue. The exact ticket is bound before a child
can run. Ambiguous submissions stay quarantined for reconciliation on restart.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from . import factory_tasks as jobs
    from .factory_dag import TICKET, quiet, require
    from .factory_reserve import read_packet, sha
else:
    import factory_tasks as jobs
    from factory_dag import TICKET, quiet, require
    from factory_reserve import read_packet, sha


ROOT = jobs.ROOT
HOME = jobs.DB.parent
PY = [sys.executable, "-B", "-X", "utf8"]
QUEUE = PY + [str(ROOT/"scripts/r01_queue.py")]
SELF = str(Path(__file__).resolve())


def enabled():
    return not os.environ.get("R01_COORDINATION_ROOT") and (HOME/"automatic-dispatch").is_file() and not any(
        (HOME/name).exists() for name in ("PAUSE","watchdog-off","events-off"))


def command_args(task, permit):
    claims = ["gpu"]
    if permit["training_source"]:
        claims.append("training-source")
    if task.get("timing"):
        claims.append("cpu-heavy")
    return ["--owner",permit["owner"],"--purpose",task["title"]+" ("+task["id"]+")",
            *[s for claim in claims for s in ("--claim",claim)]]


def enqueue(args):
    result = subprocess.run(QUEUE+["enqueue",*args,"--hold-minutes","3"],cwd=ROOT,
                            capture_output=True,text=True,timeout=40,check=True)
    ticket = result.stdout.splitlines()[0].strip()
    require(TICKET.fullmatch(ticket), "Unknown queue response")
    return ticket


def submit(task, permit, ticket, args):
    directory = jobs.PACKETS/task["id"]
    command = QUEUE+["run",*args,"--ticket",ticket,"--expected-minutes",str(task["minutes"]),
                     "--launched-by","Factory Log approved dispatch","--heartbeat-seconds","45"]
    if task.get("timing"):
        command.append("--timing")
    command.extend(["--",*PY,SELF,"guard",task["id"],ticket])
    with (directory/"queue.log").open("xb") as log:
        subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def launch(task, permit, *, transact=jobs.transact, reserve=enqueue, start=submit, active=enabled):
    key = task["id"]
    require(active(), "Dispatch stopped")
    intent = transact("dispatch",key,detail=task["dispatch"])
    args = command_args(task,permit)
    require(active(), "Dispatch stopped before reservation")
    ticket = reserve(args)
    transact("attach",key,intent["token"],ticket)
    require(active(), "Dispatch stopped before submission")
    start(task,permit,ticket,args)
    return ticket


def registered(key):
    # Read the effective task including generated prerequisites, not just
    # the registry's original list of edges.
    task = next(t for t in jobs.registry(jobs.PLAN)[0]["tasks"] if t["id"]==key).copy()
    graph = jobs.transact("view")
    node = next(n for n in graph["nodes"] if n["id"]==key)
    task.pop("factory_work",None)
    task["needs"] = node["needs"]
    permit = read_packet(jobs.PACKETS,task,jobs.environment()["now"])
    return task,permit,node


def dispatch_ready(graph):
    if not enabled() or graph["paused"] or any(a.startswith(
            ("unlinked-gpu","missing-","stale:")) for a in graph["alerts"]):
        return None
    gpu = {n["id"]:n for n in graph["nodes"] if n["lane"]=="GPU"}
    key = next((k for k in graph["ready"] if k in gpu),None)
    if key and gpu[key].get("automatic"):
        task,permit,node = registered(key)
        if node["state"]=="ready":
            return launch(task,permit)
    return None


def check_ticket(key,ticket):
    require(enabled() and TICKET.fullmatch(ticket), "Disabled or invalid ticket")
    task,permit,node = registered(key)
    env = jobs.environment()
    row = env["live"][ticket]
    required = {"gpu"}
    if permit["training_source"]:
        required.add("training-source")
    if task.get("timing"):
        required.add("cpu-heavy")
    require(not env["paused"] and not quiet(task,env), "Quiet window or pause")
    require(node["state"]=="running" and row["state"]=="running" and
            row["owner"]==permit["owner"] and required <= set(row["held"]), "Resource mismatch")
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(jobs.DB.as_uri()+"?mode=ro",uri=True)) as db:
        rec = json.loads(db.execute("SELECT payload FROM tasks WHERE id=?",(key,)).fetchone()[0])
    require(rec["state"]=="bound" and rec["ticket"]==ticket and
            rec["dispatch"]==task["dispatch"], "Ticket binding changed")
    return task,permit


def guard(key,ticket):
    """Run exactly once with an independent wall clock and process-tree cutoff."""
    task,permit = check_ticket(key,ticket)
    folder = jobs.PACKETS/key
    started = jobs.PACKETS/"started"
    started.mkdir(exist_ok=True)
    with (started/permit["work_id"]).open("x") as f:
        f.write(ticket+"\n")
    deadline = time.monotonic() + 60*task["minutes"]-10
    from r01_queue import _bind_child_lifetime
    proc = subprocess.Popen([*PY,SELF,"execute",key,ticket],cwd=ROOT,stdin=subprocess.DEVNULL)
    job = _bind_child_lifetime(proc)
    try:
        require(job, "Missing Windows job object")
        # The child waits for this guard before importing any training code.
        with (folder/"admitted").open("x") as marker:
            marker.write(ticket)
        while True:
            if time.monotonic() >= deadline or (folder/"STOP").exists() or (HOME/"PAUSE").exists():
                raise TimeoutError("Factory stop or time limit")
            try:
                status = proc.wait(timeout=2)
                require(status==0 and (folder/"complete.json").is_file(), "Missing success evidence")
                require(jobs.read(folder/"complete.json")["ticket"]==ticket, "Wrong receipt")
                return
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if job:
            import ctypes
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job))


def execute(key,ticket):
    folder = jobs.PACKETS/key
    for _ in range(100):
        if (folder/"admitted").exists() and (folder/"admitted").read_text()==ticket:
            break
        time.sleep(.1)
    else:
        raise TimeoutError("Guard absent")
    _,permit = check_ticket(key,ticket)
    path = folder/"run.py"
    code = path.read_bytes()
    require(sha(code)==permit["launcher"], "Unreviewed program")
    with (folder/"executed").open("x") as marker:
        marker.write(ticket)
    # Consume exactly the verified bytes. Never invoke a shell or interpolate
    # public fields into the launcher.
    namespace = {"__name__":"factory_packet","__file__":str(path)}
    exec(compile(code,str(path),"exec"),namespace)
    result = namespace["run"](folder,ticket)
    require(isinstance(result,dict) and result, "Empty receipt")
    with (folder/"complete.json").open("x", encoding="utf-8") as f:
        json.dump({"ticket":ticket,"evidence":result},f,allow_nan=False)


if __name__=="__main__":
    require(len(sys.argv)==4 and sys.argv[1] in ("guard","execute"), "Use the Factory dispatcher")
    (guard if sys.argv[1]=="guard" else execute)(*sys.argv[2:])

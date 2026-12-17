"""Transactional Factory Log operator CLI and read-only public graph projection."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import secrets
import sqlite3

if __package__:
    from .factory_dag import TICKET, digest, identity, require, schedule, validate
    from .factory_milestones import project, review_milestones
else:
    from factory_dag import TICKET, digest, identity, require, schedule, validate
    from factory_milestones import project, review_milestones

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "scripts/factory_tasks.json"
MILESTONES = ROOT / "scripts/factory_milestones.json"
DB = ROOT / "artifacts/factory-page/codex/tasks.sqlite3"
QUEUE = ROOT / "artifacts/coordination/queue"


def read(path):
    return json.loads(path.read_bytes())


def environment():
    """Never sweep the queue or probe Windows PIDs from the auditor."""
    live = {}
    for path in (QUEUE/"tickets").glob("*.json"):
        try:
            row = read(path)
        except FileNotFoundError:
            continue  # atomic dequeue between listing and open
        require(row["ticket"] == path.stem, "Queue file mismatch")
        live[path.stem] = row
    history = {}
    with (QUEUE/"history.jsonl").open("rb") as f:
        for line in f:
            if line.endswith(b"\n") and b'"gpu"' in line:
                row = json.loads(line)
                if "gpu" in row.get("claims", []):
                    history[row["ticket"]] = row
    windows = []
    quiet = QUEUE/"quiet.json"
    for row in read(quiet) if quiet.exists() else []:
        start, end = [datetime.fromisoformat(row[k]).astimezone().replace(tzinfo=None) for k in ("start","end")]
        require(start < end, "Invalid quiet window")
        windows.append((start,end,row.get("scope","all")))
    backlog = read(ROOT/"pages/data/factory-curated.json")["backlog"]
    return dict(now=datetime.now(timezone.utc), paused=(DB.parent/"PAUSE").exists(),
                planned={t["id"] for t in backlog if t.get("status")=="next"},
                live=live, history=history, windows=windows,
                gpu_busy=(QUEUE.parent/"claims/gpu").exists())


def init(db=DB):
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as con, con:
        con.executescript("""
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, at TEXT NOT NULL,
            plan TEXT NOT NULL, op TEXT NOT NULL, task TEXT, detail TEXT NOT NULL);
        COMMIT;
        """)


def inspect_graph(con, plan, env):
    rows = {k:json.loads(v) for k,v in con.execute("SELECT id,payload FROM tasks")}
    return rows, schedule(plan, rows, env)


def graph_times(con, graph, plan, records, env):
    """Project public clocks from this snapshot. Never expose private evidence or claim deadlines."""
    definitions = {task["id"]: task for task in plan["tasks"]}
    finishes = dict(con.execute("SELECT task,at FROM events WHERE op='finish' ORDER BY seq"))
    for node in graph["nodes"]:
        key = node["id"]
        rec = records.get(key, {})
        task = definitions[key]
        ticket = rec.get("ticket") or task.get("ticket")
        stamps = {}
        if ticket:
            row = env["live"].get(ticket) or env["history"].get(ticket, {})
            stamps.update(started_at=row.get("started"), ended_at=row.get("finished"))
            if node["state"] == "queued":
                stamps["queued_at"] = row.get("created")
            # The queue often carries the hard cap as its expected duration.
            minutes = row.get("expected_minutes")
            if (node["state"] == "running" and row.get("started") and
                    isinstance(minutes, (int, float)) and 0 < minutes < task["minutes"]):
                start = datetime.fromisoformat(row["started"])
                stamps["eta_at"] = (start + timedelta(minutes=minutes)).isoformat()
        elif "since" in rec:
            stamps["assigned_at"] = datetime.fromtimestamp(rec["since"], timezone.utc).isoformat()
            if rec["state"] == "done":
                stamps["ended_at"] = finishes.get(key)
        if task.get("eta_at") and node["state"] in ("running","queued","ready","claimed","waiting"):
            stamps["eta_at"] = task["eta_at"]
        for field, stamp in stamps.items():
            if not stamp:
                continue
            moment = datetime.fromisoformat(stamp)
            if moment.tzinfo is None or (field == "eta_at" and moment <= env["now"]):
                continue
            node[field] = moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def audit_event(con, now, plan, action, task, data):
    con.execute("INSERT INTO events(at,plan,op,task,detail) VALUES(?,?,?,?,?)",
                (now.isoformat(),digest(plan),action,task,json.dumps(data)))


def summary(graph):
    active = [n["id"]+"="+n["state"] for n in graph["nodes"]
              if n["state"] in ("running","queued","claimed")]
    result = {"taken":active, "next":next(iter(graph["ready"]),None), "alerts":graph["alerts"]}
    if graph.get("reviews"):
        result["reviews"] = graph["reviews"]
    return result


def transact(op, key=None, token=None, detail=None, *, db=DB, source=PLAN, clock=environment):
    """Changes, their evidence and successor reservation commit atomically."""
    with closing(sqlite3.connect(db.as_uri()+"?mode=rw", uri=True, timeout=8)) as con, con:
        con.execute("BEGIN" if op=="view" else "BEGIN IMMEDIATE")
        plan = read(source)
        env = clock()
        try:
            records, graph = inspect_graph(con, plan, env)
        except (ValueError, KeyError, TypeError) as error:
            if op == "audit":
                audit_event(con, env["now"], plan, "invalid", None, str(error))
                con.commit()
            raise
        if source == PLAN and op in ("audit","view"):
            try:
                if op=="view":
                    graph_times(con, graph, plan, records, env)
                definitions = read(MILESTONES)
                graph["reviews"] = review_milestones(graph, definitions)
                graph["milestones"] = project(graph, definitions)
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                # The queue and the full job list remain available during a plan edit.
                graph["alerts"].append("missing-milestone")
        elif op=="view":
            graph_times(con, graph, plan, records, env)
        if op=="view":
            return graph
        now = env["now"]
        def log(action, task, data):
            audit_event(con, now, plan, action, task, data)
        if op=="audit":
            result = summary(graph)
            log(op, None, result)
            return result
        tasks,_ = validate(plan)
        def save(action, name, row):
            records[name] = row
            con.execute("INSERT OR REPLACE INTO tasks VALUES (?,?)",(name,json.dumps(row)))
            log(action, name, {k:v for k,v in row.items() if k != "token"})
        if op!="take":
            require(key in tasks and key in records, "No matching reservation")
            rec = records[key]
            if op=="resume":
                require(rec["state"]=="blocked" and detail and detail.strip(), "Give a resolution for a blocked task")
                con.execute("DELETE FROM tasks WHERE id=?", (key,))
                log(op,key,detail)
                del records[key]
            else:
                require(rec["state"]=="claimed" and token and secrets.compare_digest(rec["token"], token),
                        "Wrong or superseded claim")
                require(detail and detail.strip(), "Supply evidence, blocker or exact ticket")
                if op=="renew":
                    require(not env["paused"], "Factory paused")
                    rec.update(expires=now.timestamp()+60*tasks[key]["minutes"], note=detail)
                elif op=="attach":
                    require(tasks[key]["lane"]=="GPU" and TICKET.fullmatch(detail), "Expected an exact GPU ticket")
                    ticket = env["live"].get(detail) or env["history"].get(detail)
                    require(ticket and "gpu" in ticket["claims"], "No corresponding GPU ticket")
                    require(datetime.fromisoformat(ticket["created"]).timestamp() >= rec["since"]-1,
                            "Ticket predates the reservation")
                    rec.update(state="bound",ticket=detail)
                elif op=="finish":
                    require(tasks[key]["lane"]=="CPU", "Attach the real GPU ticket instead")
                    require(rec["expires"] > now.timestamp(), "Inspect and renew expired work first")
                    rec.update(state="done",evidence=detail)
                elif op=="block":
                    require(not (tasks[key]["lane"]=="GPU" and graph["alerts"].count("unlinked-gpu")),
                            "Reconcile the live GPU before blocking its reservation")
                    rec.update(state="blocked",note=detail)
                else:
                    raise ValueError("Unknown transition")
                save(op,key,rec)
            graph = schedule(plan,records,env)
        result = {}
        # Renewals extend existing work. No unrelated reservation on a renewal.
        if graph["ready"] and op!="renew":
            name = graph["ready"][0]
            task = tasks[name]
            rec = dict(identity=identity(task),state="claimed",token=secrets.token_hex(12),
                       since=now.timestamp(),expires=now.timestamp()+60*task["minutes"])
            save("take",name,rec)
            result.update(claim=name,token=rec["token"],action=task["action"])
            graph = schedule(plan,records,env)
        require(digest(read(source)) == digest(plan), "Plan changed, retry")
        result.update(summary(graph))
        log("check",key,summary(graph))
        return result


def audit_flag():
    """Shared by the hourly/event gate and the detailed status readers. Fail visibly."""
    try:
        report = transact("audit")
        return " ".join("graph-"+flag for flag in report["alerts"])
    except Exception as error:
        return "graph-error-" + type(error).__name__


def public_graph():
    # Operator notes, receipt paths and queue command lines must never reach Pages.
    try:
        return transact("view")
    except Exception:
        return dict(version=1, nodes=[], ready=[], paused=False, alerts=["graph-unavailable"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["init","view","audit","take","finish","attach","block","resume","renew","claims"])
    parser.add_argument("key",nargs="?")
    parser.add_argument("--token")
    parser.add_argument("--detail")
    args = parser.parse_args()
    if args.op=="init":
        validate(read(PLAN))
        init()
        args.op="audit"
    if args.op=="claims":
        with closing(sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)) as con:
            print(json.dumps({k:r for k,v in con.execute("SELECT id,payload FROM tasks")
                  if (r:=json.loads(v))["state"] in ("claimed","blocked")}, indent=2))
        return
    print(json.dumps(transact(args.op,args.key,args.token,args.detail),indent=2))


if __name__=="__main__":
    main()

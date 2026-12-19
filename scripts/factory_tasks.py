"""Transactional Factory Log operator CLI and read-only public graph projection."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import secrets
import sqlite3
import time

if __package__:
    from .factory_dag import TICKET, digest, identity, require, schedule, validate, validate_gate
    from .factory_prerequisites import expand, include_prerequisites
    from .factory_milestones import project, review_milestones
    from .factory_reserve import approved, reserve
else:
    from factory_dag import TICKET, digest, identity, require, schedule, validate, validate_gate
    from factory_prerequisites import expand, include_prerequisites
    from factory_milestones import project, review_milestones
    from factory_reserve import approved, reserve

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "scripts/factory_tasks.json"
MILESTONES = ROOT / "scripts/factory_milestones.json"
PROGRAMS = ROOT / "scripts/factory_programs.json"
DB = ROOT / "artifacts/factory-page/codex/tasks.sqlite3"
QUEUE = ROOT / "artifacts/coordination/queue"
PACKETS = DB.parent / "approved"


def read(path):
    return json.loads(path.read_bytes())


def registry(source):
    plan = read(source)
    if source.resolve()==Path(__file__).with_name("factory_tasks.json").resolve() and PROGRAMS.exists():
        extra = read(PROGRAMS)
        require(extra["version"]==1, "Unknown program registry")
        plan["tasks"].extend(extra["tasks"])
        return plan,extra["milestones"]
    return plan,[]


def supervision(home, now):
    pulse = home/"watchdog-pulse"
    if (home/"PAUSE").exists() or (home/"events-off").exists():
        return "paused"
    if (home/"watchdog-off").exists() or not (home/"automatic-dispatch").is_file():
        return "off"
    if not pulse.exists() or now.timestamp()-pulse.stat().st_mtime>150:
        return "overdue"
    return "active"


def read_ticket(path):
    """A Windows atomic replacement can briefly deny sharing at queue exit."""
    for delay in (.02,.05,.1):
        try:
            return read(path)
        except PermissionError:
            time.sleep(delay)
    return read(path)  # Persistent access failures must still stop admission.


def environment():
    """Never sweep the queue or probe Windows PIDs from the auditor."""
    live = {}
    for path in (QUEUE/"tickets").glob("*.json"):
        try:
            row = read_ticket(path)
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
    if "reserve" in graph:
        result["reserve"] = graph["reserve"]
    return result


def transact(op, key=None, token=None, detail=None, *, db=DB, source=PLAN, clock=environment,
             gate=None, work=None, packets=None):
    """Changes, their evidence and successor reservation commit atomically."""
    with closing(sqlite3.connect(db.as_uri()+"?mode=rw", uri=True, timeout=8)) as con, con:
        con.execute("BEGIN" if op=="view" else "BEGIN IMMEDIATE")
        original,program_groups = registry(source)
        if packets is None:
            packets = db.parent / "approved"
        env = clock()
        now = env["now"]
        require(op=="block" or (gate is None and work is None), "Blocker fields require block")
        require(gate is None or work is None, "Choose an outside dependency or factory work")
        def read_records():
            return {k:json.loads(v) for k,v in con.execute("SELECT id,payload FROM tasks")}
        records = read_records()
        con.execute("SAVEPOINT prepare_graph")
        try:
            plan, links, created = expand(con, original, records, now=None if op=="view" else now)
            tasks,_ = validate(plan)
            def snapshot():
                state = schedule(plan,records,env)
                permits, errors = approved(tasks,state["nodes"],packets,now)
                if errors:
                    state = schedule(plan,records,dict(env,unapproved=errors))
                for node in state["nodes"]:
                    name = node["id"]
                    if name in permits:
                        node["automatic"] = True
                    if name in errors:
                        state["alerts"].append("check-approval:"+name)
                return state, permits
            graph, permits = snapshot()
            for node in graph["nodes"]:
                if node["id"] in links:
                    node["prepares"] = links[node["id"]]
        except (ValueError, KeyError, TypeError) as error:
            if op == "audit":
                con.execute("ROLLBACK TO prepare_graph")
                audit_event(con, now, original, "invalid", None, str(error))
                con.commit()
            raise
        con.execute("RELEASE prepare_graph")
        if source == PLAN and op in ("audit","view","dispatch"):
            try:
                if op=="view":
                    graph_times(con, graph, plan, records, env)
                definitions = include_prerequisites(read(MILESTONES)+program_groups, links)
                graph["reviews"] = review_milestones(graph, definitions)
                graph["milestones"] = project(graph, definitions)
                timed = {k for k,t in tasks.items() if t.get("timing")}
                graph["reserve"] = reserve(graph,permits,now,env["windows"],timed)
                graph["reserve"]["watchdog"] = supervision(db.parent,now)
                if graph["reserve"]["watchdog"]=="overdue":
                    graph["alerts"].append("watchdog-overdue")
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                # The queue and the full job list remain available during a plan edit.
                graph["alerts"].append("missing-milestone")
        elif op=="view":
            graph_times(con, graph, plan, records, env)
        if op=="view":
            return graph
        def log(action, task, data):
            audit_event(con, now, plan, action, task, data)
        def report():
            require(digest(registry(source)) == digest((original,program_groups)), "Plan changed, retry")
            result = summary(graph)
            if created:
                for item in created:
                    log("prerequisite", item["id"], item)
                result["created"] = created
            return result
        if op=="audit":
            result = report()
            log(op, None, result)
            return result
        def save(action, name, row):
            records[name] = row
            con.execute("INSERT OR REPLACE INTO tasks VALUES (?,?)",(name,json.dumps(row)))
            log(action, name, {k:v for k,v in row.items() if k != "token"})
        if op=="dispatch":
            # Only the independent dispatcher can request a sealed GPU task.
            # Recheck rank under the same lock as the durable launch intent.
            first = next((k for k in graph["ready"] if tasks[k]["lane"]=="GPU"),None)
            require(key in permits and first==key and tasks[key]["dispatch"]==detail, "Dispatch no longer eligible")
            require(not any(a.startswith(("unlinked-gpu","missing-","stale:"))
                            for a in graph["alerts"]), "Reconcile graph before dispatch")
            rec = dict(identity=identity(tasks[key]),state="claimed",token=secrets.token_hex(12),
                       since=now.timestamp(),expires=now.timestamp()+300,dispatch=detail)
            save("dispatch",key,rec)
            report()
            return dict(claim=key,token=rec["token"])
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
                    if "dispatch" in rec:
                        require(key in permits and ticket.get("owner")==permits[key]["owner"]
                                and ticket.get("state")=="queued" and not env["paused"]
                                and rec["expires"]>now.timestamp(), "Dispatch reservation mismatch")
                    rec.update(state="bound",ticket=detail)
                elif op=="finish":
                    require(tasks[key]["lane"]=="CPU", "Attach the real GPU ticket instead")
                    require(rec["expires"] > now.timestamp(), "Inspect and renew expired work first")
                    rec.update(state="done",evidence=detail)
                elif op=="block":
                    require(not (tasks[key]["lane"]=="GPU" and graph["alerts"].count("unlinked-gpu")),
                            "Reconcile the live GPU before blocking its reservation")
                    if gate is not None:
                        require(isinstance(gate,dict) and set(gate) <= {"owner","resume_when","user_action"},
                                "Invalid public gate fields")
                        validate_gate(gate)
                        rec.update(state="blocked", note=detail, gate=gate)
                    else:
                        # Revoke the old claim before the new edge is added. A
                        # dependency may never be inserted under a live receipt.
                        require(key not in links or isinstance(work, dict) and work.get("id"),
                                "Give a distinct named prerequisite for nested factory work")
                        con.execute("DELETE FROM tasks WHERE id=?", (key,))
                        records = read_records()
                        log("block", key, {"note":detail, "owner":"Factory Log"})
                        plan, links, extra = expand(con, original, records, now=now,
                                                   addition=(key, work if work is not None else {}, detail))
                        created.extend(extra)
                        tasks,_ = validate(plan)
                else:
                    raise ValueError("Unknown transition")
                if key in records:
                    save(op,key,rec)
            graph, permits = snapshot()
        result = {}
        # Renewals extend existing work. No unrelated reservation on a renewal.
        first_gpu = next((k for k in graph["ready"] if tasks[k]["lane"]=="GPU"),None)
        manual = [n for n in graph["ready"] if "dispatch" not in tasks[n] and
                  (tasks[n]["lane"]!="GPU" or n==first_gpu)]
        if manual and op!="renew" and not (op=="attach" and "dispatch" in rec):
            name = manual[0]
            task = tasks[name]
            rec = dict(identity=identity(task),state="claimed",token=secrets.token_hex(12),
                       since=now.timestamp(),expires=now.timestamp()+60*task["minutes"])
            save("take",name,rec)
            result.update(claim=name,token=rec["token"],action=task["action"])
            graph, permits = snapshot()
        result.update(report())
        log("check",key,summary(graph))
        return result


def private_claims(db=DB):
    """Make the original obstacle available to a replacement operator only."""
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True)) as con:
        con.execute("BEGIN")
        claims = {k:r for k,v in con.execute("SELECT id,payload FROM tasks")
                  if (r:=json.loads(v))["state"] in ("claimed","blocked")}
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='prerequisites'").fetchone():
            for name, note in con.execute("SELECT id,note FROM prerequisites WHERE note IS NOT NULL"):
                if name in claims:
                    claims[name]["obstacle"] = note
        return claims


def audit_flag():
    """Shared by the hourly/event gate and the detailed status readers. Fail visibly."""
    try:
        report = transact("audit")
        if report.get("reserve",{}).get("needs_refill"):
            report["alerts"].append("refill-reserve")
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
    parser.add_argument("--factory-work", type=json.loads, help="Public CPU prerequisite as JSON")
    parser.add_argument("--owner", help="Public external owner")
    parser.add_argument("--resume-when", help="Public condition for resuming")
    parser.add_argument("--user-action", help="Public decision needed from Jonathan")
    args = parser.parse_args()
    if args.op=="init":
        init()
        args.op="audit"
    if args.op=="claims":
        print(json.dumps(private_claims(), indent=2))
        return
    gate = {k:v for k,v in vars(args).items() if k in ("owner","resume_when","user_action") and v is not None}
    print(json.dumps(transact(args.op,args.key,args.token,args.detail,gate=gate or None,
                              work=args.factory_work),indent=2))


if __name__=="__main__":
    main()

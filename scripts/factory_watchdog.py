"""Local watchdog independent of the completion watcher and the owning chat.

Use the existing Factory Log thread for exceptional conditions only. No
training, claim recovery, approval or chat is inferred from free-form notes.
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
import traceback

if __package__:
    from . import factory_dispatch as dispatch, factory_tasks as jobs
else:
    import factory_dispatch as dispatch, factory_tasks as jobs

HOME = jobs.DB.parent
DB = HOME/"watchdog.sqlite3"
PULSE = HOME/"watchdog-pulse"
THREAD = "01a2700a-a1c7-7df0-8ea0-fc3d6e100c8d"


def conditions(graph, now, home=HOME, queue=jobs.QUEUE):
    """Map findings to grace periods. Never sweep the live queue from here."""
    if graph["paused"]:
        return {}
    found = {}
    reserve = graph["reserve"]
    if reserve["gpu_minutes"] < reserve["refill_minutes"]:
        found["refill-gpu"] = 0
    if reserve["cpu_milestones"] < reserve["cpu_target"]:
        found["refill-cpu"] = 0
    if reserve["shortfall_minutes"]:
        found["below-floor"] = 0
    if "review-backlog" in graph["alerts"]:
        found["exhausted"] = 120
    for alert in graph["alerts"]:
        if alert.startswith(("failed:","stale:","check-approval:","unlinked-gpu","missing-","classify:")):
            found[alert] = 60
    for node in graph["nodes"]:
        if node["state"]=="ready":
            found["idle-"+node["lane"]] = 90
        if node["state"]=="claimed" and node["lane"]=="GPU" and node.get("assigned_at"):
            age = now - datetime.fromisoformat(node["assigned_at"]).timestamp()
            if age >= 300:
                found["unbound:"+node["id"]] = 0
    pulse = home/"events-pulse"
    if not pulse.exists() or now-pulse.stat().st_mtime>150:
        found["event-watcher"] = 0
    for path in (queue/"tickets").glob("*.json"):
        try:
            if now-path.stat().st_mtime>240:
                found["stale-ticket"] = 0
        except FileNotFoundError:
            pass
    state = jobs.read(home/"event-state.json")
    pending = [event for event in state["events"] if now-event["sent"]>=300
               and not (home/("ack-"+event["id"])).exists()]
    if pending or any(i.startswith("failed:") for i in found):
        # A single audit heading can cover multiple tickets. Keep failed
        # graph nodes and their study stops, suppress only redundant wakes.
        log = (home.parents[2]/"docs/FLOW_AUDIT_LOG.md").read_text(encoding="utf-8")
        covered = {ticket for line in log.splitlines() if line.startswith("## ")
                   for ticket in re.findall(r"\b(\d{6})-",line)}
        for node in graph["nodes"]:
            if node.get("ticket") in covered:
                found.pop("failed:"+node["id"],None)
        for event in pending:
            if set(event["tickets"])-covered:
                found["missed:"+event["id"]] = 0
    return found


def reconcile(db, findings, now):
    """Durably coalesce a condition until it clears. At most one delayed retry.

    Record before sending. A retry asks for reconciliation, never resubmission.
    """
    with closing(sqlite3.connect(db,timeout=8)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        con.execute("""CREATE TABLE IF NOT EXISTS incidents(
            id INTEGER PRIMARY KEY, issue TEXT, since REAL, last REAL, attempts INTEGER DEFAULT 0,
            acknowledged REAL, resolved REAL)""")
        active = dict(con.execute("SELECT issue,id FROM incidents WHERE resolved IS NULL"))
        for issue in active.keys()-findings.keys():
            con.execute("UPDATE incidents SET resolved=? WHERE id=?",(now,active[issue]))
        for issue in sorted(findings.keys()-active.keys()):
            con.execute("INSERT INTO incidents(issue,since) VALUES(?,?)",(issue,now))
        due = []
        for number,issue,since,last,attempts in con.execute(
                "SELECT id,issue,since,last,attempts FROM incidents WHERE resolved IS NULL AND acknowledged IS NULL"):
            if now-since >= findings[issue] and (not attempts or attempts==1 and now-last>=900):
                due.append(number)
        con.executemany("UPDATE incidents SET attempts=attempts+1,last=? WHERE id=?",[(now,n) for n in due])
        return due


def acknowledge(db, ids):
    with closing(sqlite3.connect(db)) as con, con:
        con.executemany("UPDATE incidents SET acknowledged=? WHERE id=? AND acknowledged IS NULL",
                        [(time.time(),n) for n in ids])


def outstanding(db):
    if not db.exists():
        return []
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as con:
        return con.execute("SELECT id,issue,attempts,acknowledged IS NOT NULL FROM incidents "
                           "WHERE resolved IS NULL ORDER BY id").fetchall()


def signal(cli, ids):
    # No task titles, private details, ticket commands or external text in a wake.
    numbers = " ".join(str(int(i)) for i in ids)
    message = (f"[Factory Log watchdog] Run .venv/Scripts/python.exe -B scripts/factory_watchdog.py ack {numbers} "
               "then inspect status and follow the operator HANDOFF.md. Reconcile only unresolved conditions "
               "with current claims, queue, evidence and approvals. For a reserve shortfall start independent "
               "authorized preparation now. Do not duplicate launches, acknowledge a ticket here, or ping Results.")
    subprocess.run([cli,"queue","--thread",THREAD,"--message",message,"--resume"],cwd=jobs.ROOT,
                   stdin=subprocess.DEVNULL,timeout=45,creationflags=subprocess.CREATE_NO_WINDOW,check=True)


def tick(cli):
    if (HOME/"PAUSE").exists() or (HOME/"events-off").exists():
        return
    try:
        graph = jobs.transact("view")
        ticket = dispatch.dispatch_ready(graph)
        if ticket:
            print("bound",ticket,flush=True)
            graph = jobs.transact("view")
        findings = conditions(graph,time.time())
    except Exception:
        traceback.print_exc()
        # Preserve open incidents across transient file/plan failures.
        findings = {issue:0 for _,issue,_,_ in outstanding(DB)}
        findings["check-scheduler"] = 30
    due = reconcile(DB,findings,time.time())
    if due and not (HOME/"PAUSE").exists():
        signal(cli,due)


def serve(cli):
    import msvcrt
    from r01_queue import _Watcher
    with (HOME/"watchdog.lock").open("a+b") as lock, _Watcher(jobs.QUEUE.parent) as watcher:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        while not (HOME/"watchdog-off").exists():
            before = time.monotonic()
            try:
                tick(cli)
                PULSE.touch()
            except Exception:
                traceback.print_exc()
            watcher.wait(30)
            # A burst of ticket files should trigger one local read.
            time.sleep(max(0, 3-(time.monotonic()-before)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="op",required=True)
    cmd.add_parser("serve").add_argument("cli",type=Path)
    cmd.add_parser("ack").add_argument("ids",type=int,nargs="+")
    cmd.add_parser("status")
    args = parser.parse_args()
    if args.op=="serve":
        serve(args.cli)
    else:
        if args.op=="ack":
            acknowledge(DB,args.ids)
        print(json.dumps({"enabled":dispatch.enabled(),"open":outstanding(DB),
                          "pulse_age":round(time.time()-PULSE.stat().st_mtime) if PULSE.exists() else None,
                          "reserve":jobs.transact("view").get("reserve")},indent=2))

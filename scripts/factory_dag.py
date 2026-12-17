"""Factory task DAG. Pure validation, priority propagation and scheduling.

The graph contains no executable instructions. The operator owns execution
and r01_queue is the sole authority for the GPU.
"""
from datetime import datetime, timedelta
from graphlib import TopologicalSorter
import hashlib
import json
import re

TICKET = re.compile(r"[0-9]{6}-[A-Za-z0-9_-]+")
KEY = re.compile(r"[A-Z][A-Z0-9-]{1,39}")
LANES = ("GPU", "CPU")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_gate(task):
    """Public external and decision gates must have a concrete exit condition."""
    for field in ("owner", "resume_when", "user_action"):
        if field in task:
            require(isinstance(task[field], str) and task[field].strip(), f"Empty {field}")
    if "user_action" in task:
        require("owner" not in task and "resume_when" not in task, "Choose one gate type")
    else:
        require("owner" in task and "resume_when" in task, "Give the external owner and restart condition")
        require(task["owner"].strip().lower() not in ("factory", "factory log", "operator", "internal"),
                "Use factory_work for a factory-owned requirement")


def validate(plan):
    require(set(plan) == {"version", "tasks"} and plan["version"] == 1, "Unknown plan version")
    require(isinstance(plan["tasks"], list) and plan["tasks"], "No registered tasks")
    tasks = {}
    required = {"id", "title", "priority", "lane", "needs", "minutes", "action"}
    for task in plan["tasks"]:
        require(required <= task.keys() <= required | {"hold", "ticket", "done", "timing", "ref", "eta_at",
                                                      "user_action", "owner", "resume_when", "dispatch"}, "Invalid task fields")
        key = task["id"]
        require(KEY.fullmatch(key) and key not in tasks, f"Bad or repeated ID {key}")
        require(task["lane"] in LANES and type(task.get("timing", False)) is bool, f"Invalid lane {key}")
        for field in ("priority", "minutes"):
            require(type(task[field]) is int and 1 <= task[field] <= 10080, f"Invalid {field} {key}")
        for field in ("title", "action", "hold", "ref", "done", "user_action"):
            if field in task:
                require(isinstance(task[field], str) and task[field].strip(), f"Empty {field} at {key}")
        require(len(task.keys() & {"ticket", "done", "hold"}) <= 1, f"Conflicting state at {key}")
        if task.keys() & {"owner", "resume_when", "user_action"}:
            require("hold" in task, f"Gate requires an explicit hold at {key}")
            validate_gate(task)
        if "ticket" in task:
            require(task["lane"] == "GPU" and TICKET.fullmatch(task["ticket"]), f"Invalid ticket {key}")
        if "dispatch" in task:
            require(task["lane"] == "GPU" and not task.keys() & {"ticket","done","hold"}
                    and re.fullmatch("[0-9a-f]{64}",task["dispatch"]), f"Invalid dispatch {key}")
        if "eta_at" in task:
            require(datetime.fromisoformat(task["eta_at"]).tzinfo is not None, f"ETA needs an offset at {key}")
        deps = task["needs"]
        require(isinstance(deps, list) and len(deps) == len(set(deps)), f"Invalid edges {key}")
        tasks[key] = task
    for key, task in tasks.items():
        require(set(task["needs"]) <= tasks.keys(), f"Missing dependency at {key}")
    order = list(TopologicalSorter({k: t["needs"] for k, t in tasks.items()}).static_order())
    return tasks, order


def identity(task):
    # Reordering the queue is allowed. Reusing an old receipt for new work is not.
    return digest({k: v for k, v in task.items() if k not in ("priority", "eta_at")})


def ticket_status(ticket, env):
    if ticket in env["live"]:
        row = env["live"][ticket]
        require("gpu" in row["claims"], "Ticket lacks GPU claim")
        beat = datetime.fromisoformat(row.get("heartbeat") or row["created"])
        if (env["now"] - beat).total_seconds() > 240 and row["state"] in ("running","waiting"):
            return "stale", "Queue heartbeat overdue"
        return ("running", "") if row["state"] == "running" else ("queued", "Waiting in the GPU queue")
    row = env["history"].get(ticket)
    if row is None:
        return "stale", "Missing queue receipt"
    require("gpu" in row["claims"], "Receipt lacks GPU claim")
    if row["state"] == "finished" and row.get("exit_code") == 0:
        return "done", ""
    return "failed", "Queue job ended without a clean exit"


def quiet(task, env):
    now = env["now"].astimezone().replace(tzinfo=None)
    for start, end, scope in env["windows"]:
        if scope == "timing" and not task.get("timing"):
            continue
        if scope != "all" and task["lane"] != "GPU":
            continue
        if now < end and now + timedelta(minutes=task["minutes"]) > start:
            return True
    return False


def schedule(plan, records, env):
    tasks, order = validate(plan)
    nodes, tickets, occupied, alerts = {}, set(), set(), []
    for key, rec in records.items():
        if key not in tasks:
            resolved = rec["state"] == "done"
            if rec["state"] == "bound":
                resolved = ticket_status(rec["ticket"], env)[0] == "done"
            require(resolved, f"Unresolved task removed: {key}")
        else:
            require(rec["identity"] == identity(tasks[key]), f"Task changed under a receipt: {key}")
    for key in order:
        task = tasks[key]
        lane, deps = task["lane"], task["needs"]
        rec = records.get(key, {})
        ticket = rec.get("ticket") or task.get("ticket")
        state, reason = "pending", ""
        if ticket:
            require(ticket not in tickets, "Duplicate ticket binding")
            tickets.add(ticket)
            state, reason = ticket_status(ticket, env)
        elif rec.get("state") == "claimed":
            if rec["expires"] <= env["now"].timestamp():
                state, reason = "stale", "Claim expired. Check the original work."
            else:
                state, reason = "claimed", "Taken by Factory Log"
        elif rec.get("state") == "blocked" or "hold" in task:
            state, reason = "held", task.get("hold", "Waiting for operator review")
        elif rec.get("state") == "done" or "done" in task:
            state = "done"
        unmet = [d for d in deps if nodes[d]["state"] != "done"]
        if unmet and state not in ("pending", "held"):
            raise ValueError(f"{key} taken before prerequisites")
        if state in ("running", "queued", "claimed", "stale"):
            occupied.add(lane)
        if state in ("stale", "failed"):
            alerts.append(f"{state}:{key}")
        nodes[key] = dict(id=key, title=task["title"], lane=lane, needs=deps,
                          priority=task["priority"], effective=task["priority"],
                          level=1+max((nodes[d]["level"] for d in deps), default=-1),
                          minutes=task["minutes"], state=state, reason=reason,
                          ticket=ticket[:6] if ticket else None, action=task["action"], ref=task.get("ref"))
        if state == "held":
            node = nodes[key]
            gate = rec.get("gate", task)
            if unmet:
                # Surface only the first actionable gate in a chain.
                node.update(state="waiting", wait_for="dependencies", reason="Waiting for prerequisites")
            elif gate.get("user_action"):
                node.update(user_action=gate["user_action"], owner="Jonathan", resume_when=gate["user_action"])
            elif gate.get("owner"):
                node.update(owner=gate["owner"], resume_when=gate["resume_when"])
                if "gate" in rec:
                    node["reason"] = "Waiting for an external requirement"
            else:
                node.update(state="waiting", wait_for="review", reason="Unclassified requirement")
                alerts.append("classify:" + key)
    for ticket, row in env["live"].items():
        if "gpu" in row["claims"]:
            occupied.add("GPU")
            if ticket not in tickets:
                alerts.append("unlinked-gpu")
    if env["gpu_busy"]:
        occupied.add("GPU")
    if env.get("planned",set()) - {t.get("ref", k) for k,t in tasks.items()
                                   if nodes[k]["state"] != "done"}:
        alerts.append("missing-plan")
    # Propagate priority and remaining critical path through viable ancestors.
    # A branch with a hard blocker cannot monopolize an unrelated lane.
    blocked, length = set(), {}
    for key, node in nodes.items():
        if node["state"] in ("held", "failed", "stale", "waiting") or blocked.intersection(node["needs"]):
            blocked.add(key)
        length[key] = node["minutes"]
    for key in reversed(order):
        if key in blocked or nodes[key]["state"] == "done":
            continue
        for parent in nodes[key]["needs"]:
            if nodes[parent]["state"] == "done":
                continue
            nodes[parent]["effective"] = min(nodes[parent]["effective"], nodes[key]["effective"])
            length[parent] = max(length[parent], nodes[parent]["minutes"] + length[key])
    failed = {tasks[k].get("ref",k) for k,n in nodes.items() if n["state"]=="failed"}
    ready = []
    for key, node in nodes.items():
        if node["state"] != "pending":
            continue
        if any(nodes[d]["state"] != "done" for d in node["needs"]):
            node.update(state="waiting", wait_for="dependencies", reason="Waiting for prerequisites")
        elif "dispatch" in tasks[key] and tasks[key].get("ref",key) in failed:
            node.update(state="waiting", wait_for="review", reason="A related run failed. Review its evidence first.")
        elif key in env.get("unapproved",()):
            node.update(state="waiting",wait_for="review",reason="Review the launch approval and frozen inputs.")
        elif env["paused"]:
            node.update(state="waiting", wait_for="pause", reason="Factory paused")
        elif quiet(tasks[key], env):
            node.update(state="waiting", wait_for="window", reason="Quiet window")
        elif node["lane"] in occupied:
            node.update(state="waiting", wait_for="lane", reason=f'{node["lane"]} already reserved')
        else:
            node.update(state="ready")
            ready.append(key)
    # Keep scheduling states stable. Show the actionable roots of a blockage,
    # even through diamonds or descendants with additional gates of their own.
    for node in nodes.values():
        roots = {}
        for parent in node["needs"]:
            previous = nodes[parent]
            if previous.get("blocked_by"):
                roots.update(dict.fromkeys(previous["blocked_by"]))
            elif previous["state"] in ("held", "failed", "stale") or previous.get("wait_for") == "review":
                roots[parent] = None
        if roots:
            node["blocked_by"] = list(roots)
    for key, node in nodes.items():
        node["path_minutes"] = length[key]
    ready.sort(key=lambda k: (nodes[k]["effective"], -length[k], nodes[k]["priority"], k))
    for lane in LANES:
        first = next((k for k in ready if nodes[k]["lane"] == lane), None)
        if first:
            alerts.append("unclaimed:" + first)
    # A running GPU must not hide an exhausted independent work list.
    if not ready and not env["paused"] and "CPU" not in occupied:
        if not any(n["reason"] == "Quiet window" and n["lane"] == "CPU" for n in nodes.values()):
            alerts.append("review-backlog")
    return dict(version=1, paused=env["paused"], nodes=list(nodes.values()),
                ready=ready, alerts=sorted(set(alerts)))

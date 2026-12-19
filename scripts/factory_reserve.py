"""Verify reviewed launch packets and measure the unstarted Factory reserve."""
from datetime import datetime, timedelta
import hashlib
import json
import re

if __package__:
    from .factory_dag import KEY, identity, require
else:
    from factory_dag import KEY, identity, require

MIN_GPU = 24 * 60
MIN_CPU = 3
REFILL_GPU = 30 * 60
OWNER = re.compile(r"sm[0-9]+(?:[a-z]|score)?")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_packet(root, task, now):
    """Two independent pins: private approval of the task and public manifest digest.

    Never interpret an action, user note, dashboard field or path as a command.
    Only the operator can stage a local packet. Check it again inside the ticket.
    """
    key = task["id"]
    require(KEY.fullmatch(key) and task["lane"] == "GPU", "Invalid dispatch task")
    folder = root / key
    require(folder.resolve().parent == root.resolve() and folder.resolve().name == key, "Bad packet path")
    raw = (folder/"approval.json").read_bytes()
    require(sha(raw) == task["dispatch"], "Approval changed")
    packet = json.loads(raw)
    require(set(packet) == {"task", "owner", "authority", "expires", "minutes", "estimate_basis",
                            "launcher", "protocol", "training_source", "work_id"}, "Invalid packet fields")
    require(packet["task"] == identity({k:v for k,v in task.items() if k != "dispatch"}), "Task changed")
    require(OWNER.fullmatch(packet["owner"]) and KEY.fullmatch(packet["work_id"]), "Invalid owner or study")
    for field in ("authority","estimate_basis"):
        require(isinstance(packet[field], str) and packet[field].strip(), f"Missing {field}")
    require(type(packet["training_source"]) is bool, "Invalid source claim")
    require(type(packet["minutes"]) is int and 0 < packet["minutes"] <= task["minutes"], "Invalid estimate")
    expiry = datetime.fromisoformat(packet["expires"])
    require(expiry.tzinfo and expiry > now + timedelta(minutes=task["minutes"]), "Approval expires too soon")
    for field, name in (("launcher","run.py"), ("protocol","protocol.md")):
        path = folder / name
        require(path.resolve().parent == folder.resolve() and sha(path.read_bytes()) == packet[field],
                f"Changed {field}")
    require(not (folder/"STOP").exists(), "Program stopped")
    return packet


def approved(tasks, nodes, root, now):
    """Reject duplicate work even if two different task IDs were registered."""
    valid, errors, seen = {}, set(), {}
    for node in nodes:
        key = node["id"]
        task = tasks[key]
        if "dispatch" not in task or node["state"] in ("done","running","queued","failed","stale"):
            continue
        try:
            packet = read_packet(root, task, now)
            work = packet["work_id"]
            require(not (root/"started"/work).exists(), "Work already attempted")
            if work in seen:
                errors.update((seen[work],key))
                valid.pop(seen[work],None)
                continue
            seen[work] = key
            valid[key] = packet
        except (ValueError, KeyError, TypeError, OSError, OverflowError):
            errors.add(key)
    return valid, errors


def reserve(graph, packets, now, windows=(), timed=()):
    """A reserved lane can hide eligible work. A result gate cannot.

    Pack the ready frontier in dispatch order. Credit only estimated minutes,
    but bound the latest finish by preceding hard limits. A future quiet window
    or an expiring permit must not make today's reserve look deployable.
    """
    nodes = graph["nodes"]
    frontier = [n for n in nodes if n["state"] == "ready" or n.get("wait_for") == "lane"]
    cpu = {n["milestone"] for n in frontier if n["lane"] == "CPU" and n.get("milestone")}
    current = [n for n in nodes if n["lane"]=="GPU" and n["state"] in ("claimed","running","queued","stale")]
    latest = sum(n["minutes"] for n in current)
    gpu = 0
    jobs = []
    for n in sorted(frontier, key=lambda n: (n["effective"], -n["path_minutes"], n["priority"], n["id"])):
        packet = packets.get(n["id"])
        if not packet or n["lane"] != "GPU":
            continue
        # A permit that cannot be counted at the latest slot may still run
        # earlier. Include its cap when bounding work farther down the queue.
        latest += n["minutes"]
        finish = now + timedelta(minutes=latest)
        if datetime.fromisoformat(packet["expires"]) <= finish:
            continue
        earliest = now.astimezone().replace(tzinfo=None)
        if any((scope != "timing" or n["id"] in timed) and earliest < end
               and finish.astimezone().replace(tzinfo=None) > start for start,end,scope in windows):
            continue
        jobs.append(n["id"])
        gpu += packet["minutes"]
    # Trigger planning before starting a large job would consume the floor.
    refill = max(REFILL_GPU, MIN_GPU + max((packets[k]["minutes"] for k in jobs), default=0))
    return dict(gpu_minutes=gpu, target_minutes=MIN_GPU, refill_minutes=refill,
                shortfall_minutes=max(0, MIN_GPU-gpu), gpu_jobs=jobs,
                cpu_milestones=len(cpu), cpu_target=MIN_CPU,
                needs_refill=gpu < refill or len(cpu) < MIN_CPU)

"""Group task receipts into decision-level milestones for the public dashboard."""
from graphlib import TopologicalSorter

# This projection never grants permission to run a task or advances a gate.
ORDER = ("running", "claimed", "queued", "ready", "waiting", "failed", "stale", "held", "done")
SIZES = {"Big", "Medium", "Small", "Tiny"}


def project(graph, definitions):
    tasks = {n["id"]: n for n in graph["nodes"]}
    owners, groups = {}, {}
    for spec in definitions:
        key = spec["id"]
        if not isinstance(spec["members"], list) or not spec["members"] or key in groups:
            raise ValueError(f"Missing members or duplicate milestone {key}")
        if (not all(isinstance(spec[field], str) and spec[field].strip() for field in ("id", "title", "action", "goal"))
                or not isinstance(spec["sizes"], list) or not set(spec["sizes"]) <= SIZES
                or len(set(spec["sizes"])) != len(spec["sizes"])
                or not isinstance(spec["models"], list)
                or any(not isinstance(model, str) or not model.strip() for model in spec["models"])):
            raise ValueError(f"Missing decision or invalid model references for {key}")
        groups[key] = spec
        for member in spec["members"]:
            if member in owners or member not in tasks:
                raise ValueError(f"Duplicate or unknown milestone member {member}")
            owners[member] = key
    if tasks.keys() != owners.keys():
        raise ValueError("Unassigned steps: " + ", ".join(tasks.keys() - owners.keys()))

    def parents(spec):
        return list(dict.fromkeys(owners[parent] for member in spec["members"]
                                  for parent in tasks[member]["needs"] if owners[parent] != spec["id"]))
    edges = {k: parents(g) for k, g in groups.items()}
    result = {}
    for key in TopologicalSorter(edges).static_order():
        spec = groups[key]
        steps = [tasks[k] for k in spec["members"]]
        remaining = [n for n in steps if n["state"] != "done"]
        # A chain can end in several independent outputs. Surface those exact
        # job IDs, even when a short intermediate check is currently active.
        internal = {p for n in steps for p in n["needs"] if owners[p] == key}
        deliverables = [n for n in steps if n["id"] not in internal]
        # A downstream wait is not runnable when the upstream gate is closed.
        frontier = [n for n in remaining if not n.get("blocked_by")] or remaining or deliverables
        leader = min(frontier, key=lambda n: (ORDER.index(n["state"]), not n.get("user_action"),
                                               n["effective"], n["id"]))
        data = {field: spec[field] for field in ("id", "title", "action", "goal", "sizes", "models", "members")}
        data.update({field: leader[field] for field in ("state", "priority", "effective", "reason", "wait_for", "user_action")
                     if field in leader})
        data.update(needs=edges[key], level=1+max((result[p]["level"] for p in edges[key]), default=-1),
                    lane=leader["lane"], ticket=leader["ticket"] if remaining else None,
                    focus=leader["id"], deliverables=[n["id"] for n in deliverables],
                    completed=len(steps)-len(remaining))
        if leader.get("blocked_by"):
            data["blocked_by"] = list(dict.fromkeys(owners[p] for p in leader["blocked_by"] if owners[p] != key))
        # Never pass off one subtask's deadline as the entire milestone's ETA.
        starts = [(n[field], field) for n in steps for field in ("started_at", "assigned_at") if n.get(field)]
        if starts:
            stamp, field = min(starts)
            data[field] = stamp
        if not remaining:
            ends = [n["ended_at"] for n in steps if n.get("ended_at")]
            if ends and all(n.get("ended_at") for n in deliverables):
                data["ended_at"] = max(ends)
            if spec.get("outcome"):
                data["outcome"] = spec["outcome"]
        elif len(remaining) == 1 and leader.get("eta_at"):
            data["eta_at"] = leader["eta_at"]
        if len(steps) == 1 and leader.get("queued_at"):
            data["queued_at"] = leader["queued_at"]
        result[key] = data
    for task in tasks.values():
        task["milestone"] = owners[task["id"]]
    return list(result.values())

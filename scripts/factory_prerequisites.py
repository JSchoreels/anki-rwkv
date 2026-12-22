"""Expand factory-owned obstacles into durable CPU steps in the operator transaction.

The public registry supplies outcomes. SQLite holds the generated definitions,
original edges and private evidence. A dashboard read may preview a new step,
but never reserves work, edits the plan or writes to the database.
"""
from copy import deepcopy
import json

if __package__:
    from .factory_dag import KEY, digest, identity, require, validate
else:
    from factory_dag import KEY, digest, identity, require, validate


def prerequisite(parent, work, existing, *, runtime=False):
    """Only public work descriptions may override the safe defaults."""
    if isinstance(work, str):
        work = {"action": work}
    require(isinstance(work, dict) and set(work) <= {"id", "title", "action", "minutes"},
            "Factory work can only describe a CPU prerequisite")
    key = parent["id"]
    prefix = "FIX-" if runtime else "PRE-"
    default = prefix + key
    if len(default) > 36:
        default = default[:25] + "-" + digest(key)[:10].upper()
    name = work.get("id", default)
    if runtime and "id" not in work:
        number = 1
        while name in existing:
            number += 1
            name = f"{default}-{number}"
    require(isinstance(name, str) and KEY.fullmatch(name) and name != key,
            f"Invalid prerequisite ID for {key}")
    require("action" in work or runtime and not work, f"Describe the required outcome for {key}")
    return dict(id=name, title=work.get("title", "Resolve prerequisite for " + parent["title"]),
                action=work.get("action", f"Resolve the recorded obstacle for {key} within current permissions. "
                                "Verify the result or record the specific outside requirement."),
                minutes=work.get("minutes", 30), priority=parent["priority"], lane="CPU",
                needs=list(parent["needs"]))


def ensure_table(con):
    con.execute("""CREATE TABLE IF NOT EXISTS prerequisites(
        id TEXT PRIMARY KEY, target TEXT NOT NULL, definition TEXT NOT NULL,
        note TEXT, created TEXT NOT NULL)""")


def expand(con, source, records, *, now=None, addition=None):
    """Build the same effective DAG for view, audit, take and every transition."""
    plan = deepcopy(source)
    targets = {task["id"]: task for task in plan["tasks"]}
    declared = {k: t.pop("factory_work") for k, t in targets.items() if "factory_work" in t}
    validate(plan)
    # Older plans and reservations may have only a free-text hold. Give the
    # operator real work, but do not infer consent from its wording. Keep the
    # original gate until the operator explicitly resolves or classifies it.
    legacy = {}
    for key, task in targets.items():
        rec = records.get(key, {})
        if rec.get("state") == "blocked" and not rec.get("gate"):
            require(rec["identity"] == identity(task), f"Changed blocked task {key}")
            legacy[key] = rec
        elif "hold" not in task or "owner" in task or "user_action" in task:
            continue
        declared.setdefault(key, {
            "title": "Resolve the requirement for " + task["title"],
            "action": "Resolve the requirement within current permissions and update the gate. "
                      "If external, record its owner and restart condition. "
                      + task.get("hold", "See the local operator record."),
        })
    created = []
    links = {}
    if now is not None:
        ensure_table(con)
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='prerequisites'").fetchone():
        rows = con.execute("SELECT id,target,definition FROM prerequisites ORDER BY rowid")
        for name, key, payload in rows:
            require(name not in targets, f"Generated ID collides with registered task: {name}")
            if key not in targets:
                require(records.get(name, {}).get("state") == "done",
                        f"Unfinished prerequisite lost its parent: {name}")
                continue
            step = json.loads(payload)
            parent = targets[key]
            require(step["id"] == name and step["needs"] == parent["needs"],
                    f"Prerequisites changed under {name}")
            step["priority"] = parent["priority"]
            links[name] = key
            parent["needs"].append(name)
            targets[name] = step
            plan["tasks"].append(step)

    def add(key, work, note=None):
        parent = targets[key]
        step = prerequisite(parent, work, targets, runtime=note is not None)
        name = step["id"]
        if name in targets:
            old = targets[name]
            require(note is None and links.get(name) == key and
                    old == dict(step, needs=old["needs"]), f"Conflicting prerequisite {name}")
            return
        require((key not in records or key in legacy) and not ({"ticket", "done"} & parent.keys()),
                f"Cannot change prerequisites of active or completed task {key}")
        require(name not in records, f"Existing receipt for prerequisite {name}")
        links[name] = key
        parent["needs"].append(name)
        targets[name] = step
        plan["tasks"].append(step)
        if now is not None:
            con.execute("INSERT INTO prerequisites VALUES(?,?,?,?,?)",
                        (name, key, json.dumps(step), note, now.isoformat()))
            created.append({"id": name, "target": key})

    for key, work in declared.items():
        if not isinstance(work, list):
            add(key, work)
            continue
        # A newly discovered follow-up must extend, never silently reorder,
        # the chain already seen by the operator. Each step inherits all
        # preceding edges, even when a previous step already has a receipt.
        require(work and all(isinstance(item, dict) and isinstance(item.get("id"), str)
                             for item in work), f"Give every prerequisite of {key} an ID")
        names = [item["id"] for item in work]
        for item in work:
            add(key, item)
        require(names == [name for name in targets[key]["needs"] if name in names],
                f"Duplicate or reordered prerequisites of {key}")
    if addition:
        add(*addition)
    # The legacy receipt was checked against its original task above. Adapt
    # only the in-memory copy for this projection, never the saved receipt.
    for key, rec in legacy.items():
        records[key] = dict(rec, identity=identity(targets[key]))
    validate(plan)
    return plan, links, created


def include_prerequisites(definitions, links):
    """Assign each generated step to the milestone owning its dependent."""
    # The transaction checks the original program registry again before committing.
    # Generated memberships belong only to this projection.
    definitions = [dict(spec, members=list(spec["members"])) for spec in definitions]
    owners = {key: spec for spec in definitions for key in spec["members"]}
    for name, target in links.items():
        if target in owners:
            owners[name] = owners[target]
            owners[name]["members"].append(name)
    return definitions

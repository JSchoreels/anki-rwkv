"""Fail closed on normalized synthetic scoring plans. Never import or invoke the scorer."""
import ast
from copy import deepcopy
from hashlib import sha256
from math import isfinite
import subprocess

from check_session_evidence import reject, require

REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
SOURCE = "8117f45097217a81636438c9e36cb57a7f6be014489066d8356b09658ac324c1"


def inspect_source():
    source = subprocess.check_output(["git", "show", REV + ":scripts/small_model_heldout.py"])
    require(sha256(source).hexdigest() == SOURCE)
    nodes = {n.lineno: ast.unparse(n) for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.stmt)}
    markers = {564: "wanted = set(", 565: "for u in users if u in wanted",
               568: "users[args.start:", 573: "specs[tag] =", 576: "grid = args.only",
               595: "'error' not in row", 676: "HELDOUT_EXTRA_LABEL_DB",
               684: "found = read_labels", 834: "'error':"}
    require(all(text in nodes[line] for line, text in markers.items()))
    require(any("'nonfinite':" in row and "rows.append" in row
                for line, row in nodes.items() if 821 <= line < 833))
    return len(markers)+1


def unique(values):
    require(values and len(set(values)) == len(values))


def admit(plan, request):
    """Plan is a trusted independent manifest. Request includes effective flags."""
    users, models = plan["users"], plan["models"]
    require(all(type(u) is int and u >= 0 for u in users))
    unique(users)
    unique([tag for tag, _, _ in models])
    require(all(type(v) is str and v for model in models for v in model))
    require(type(plan["cap"]) is int and plan["cap"] > 0)
    require(set(plan["labels"]) == set(users))
    require(all(type(v) is int and v > 0 for v in plan["labels"].values()))
    # Both original order and the actual post-filter order must agree.
    expected = dict(users=users, effective=users, models=models, revision=REV,
                    existing=False, extra_labels=False, only=False, sliced=False,
                    label_source=plan["label_source"], dirty=False)
    require(request == expected and all(type(u) is int for k in ("users", "effective")
                                        for u in request[k]))
    require(all(request[k] is False for k in ("existing", "extra_labels", "only", "sliced", "dirty")))
    return [(u, tag, variant, checkpoint, plan["labels"][u])
            for u in users for tag, variant, checkpoint in models]


def validate(plan, request, receipt):
    """No partial result. The ordered envelope must come from a trusted collector."""
    pairs = admit(plan, request)
    require(set(receipt) == {"rows", "exit", "elapsed"})
    require(type(receipt["exit"]) is int and receipt["exit"] == 0)
    t = receipt["elapsed"]
    require(type(t) in (float, int) and 0 <= t <= plan["cap"])
    for key, row in zip(pairs, receipt["rows"], strict=True):
        fields = ("user", "tag", "variant", "checkpoint", "count")
        require(set(row) == {*fields, "loss", "coverage", "source"})
        require(tuple(row[f] for f in fields) == key)
        require(type(row["user"]) is int and type(row["count"]) is int)
        require(row["source"] == plan["label_source"])
        require(type(row["coverage"]) in (int, float) and row["coverage"] == 1)
        require(type(row["loss"]) in (int, float) and isfinite(row["loss"]) and row["loss"] >= 0)
    return len(pairs)


def check():
    branches = inspect_source()
    cases = pairs = faults = 0
    for size, variant in (("small", "F6"), ("tiny", "T24")):
        users = [19, 3, 8]
        models = [(tag, variant, size+"-"+tag) for tag in ("control", "history")]
        plan = dict(users=users, models=models, cap=100, label_source="invented",
                    labels={19: 4, 3: 2, 8: 3})
        request = dict(users=users[:], effective=users[:], models=models[:], revision=REV,
                       existing=False, extra_labels=False, only=False, sliced=False,
                       label_source="invented", dirty=False)
        rows = [dict(user=u, tag=tag, variant=v, checkpoint=c, count=plan["labels"][u],
                     loss=.5, coverage=1, source="invented")
                for u in users for tag, v, c in models]
        receipt = dict(rows=rows, exit=0, elapsed=100)
        pairs += validate(plan, request, receipt)
        cases += 1
        # A set intersection may leave the same size while reversing the roster.
        effective = [u for u in sorted(users) if u in set(users)]
        changes = [dict(users=users+[3]), dict(effective=effective), dict(effective=users[:-1]),
                   dict(models=models[::-1]), dict(models=models+[models[0]]),
                   dict(models=models[:1]), dict(revision="other"), dict(label_source="fallback")]
        changes += [{k: True} for k in ("existing", "extra_labels", "only", "sliced", "dirty")]
        for change in changes:
            reject(validate, plan, {**request, **change}, receipt)
            faults += 1
        for field in ("users", "models"):
            values = plan[field]
            reject(validate, {**plan, field: values+[values[0]]}, request, receipt)
            faults += 1
        for change in (dict(rows=rows[:-1]), dict(rows=rows+[rows[0]]), dict(rows=rows[::-1]),
                       dict(rows=[rows[1], *rows[1:]]), dict(exit=1), dict(elapsed=101)):
            reject(validate, plan, request, {**receipt, **change})
            faults += 1
        for change in (dict(nonfinite="loss"), dict(error="OOM"), dict(loss=float("nan")),
                       dict(loss=-1), dict(count=3), dict(source="fallback"), dict(coverage=.5),
                       dict(variant="other"), dict(checkpoint="other"), dict(user=3)):
            bad = deepcopy(receipt)
            bad["rows"][0].update(change)
            reject(validate, plan, request, bad)
            faults += 1
    return dict(branches=branches, cases=cases, pairs=pairs, rejected=faults, verdict=None)

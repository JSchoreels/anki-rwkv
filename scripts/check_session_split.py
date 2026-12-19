"""Synthetic-only proof of the historical screen rules. No tier or identity file access."""
import ast
import hashlib
import json
from pathlib import Path
import random
import subprocess
import textwrap

from check_session_evidence import reject, require
from check_session_roster import historical_order

PIN = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def sources():
    def read(name):
        return subprocess.check_output(["git", "show", f"{PIN}:scripts/{name}.py"],
                                       cwd=Path(__file__).resolve().parents[1]).decode()

    def fragment(code, start, end):
        return textwrap.dedent("\n".join(code.splitlines()[start-1:end]))

    tree = ast.parse(read("run_full_training"))
    fn, = [f for f in tree.body if getattr(f, "name", "") == "stratified_split"]
    env = dict(random=random)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<stratification>", "exec"), env)
    tier = read("accuracy_loop")
    require("TIER_SEED = 20261014" in tier)
    pool = read("eval_pools")
    select, = [f for f in ast.parse(pool).body if getattr(f, "name", "") == "pool_users"]
    branch, = [n for n in select.body if isinstance(n, ast.If) and ast.unparse(n.test) == "pool == 464"]
    key = branch.body[-1]
    require(isinstance(key, ast.Return))
    bind = ast.Assign(targets=[ast.Name(id="reference", ctx=ast.Store())], value=key.value)
    tree = ast.fix_missing_locations(ast.Module(body=[*branch.body[:-1], bind], type_ignores=[]))
    heldout = read("small_model_heldout")
    order = fragment(heldout, 83, 85) + "\n" + fragment(heldout, 86, 90)
    return env["stratified_split"], fragment(tier, 96, 98), compile(tree, "<pool>", "exec"), order


def verify(split, tier, approved, attest, stratify):
    """External pins must be supplied by a trusted caller. This is not an issuer or a roster reader."""
    require(isinstance(attest, dict) and attest.get("source") == PIN and attest.get("pool") == 464)
    require(set(split) == {"quick", "validation", "counts"} and set(tier) == {"screen"})
    for ids in (split["quick"], split["validation"], tier["screen"], approved):
        require(type(ids) is list and ids and all(type(i) is int and i >= 0 for i in ids))
        require(len(set(ids)) == len(ids))
    quick, validation, counts = split["quick"], split["validation"], split["counts"]
    require(len(quick) == 300 and set(quick) <= set(validation) and len(validation) >= 1000)
    require(set(counts) == set(validation) and all(type(n) is int and n > 0 for n in counts.values()))
    pins = dict(split=digest(split), tier=digest(tier), subset=digest(approved))
    require(all(attest.get(key) == value for key, value in pins.items()))
    for gate in ("training_disjoint", "protected_excluded"):
        require(attest.get(gate) == digest([gate, PIN, 464, pins, True]))
    selected = set(quick)
    others = [u for u in validation if u not in selected]
    extra = stratify(others, counts, {"extra": 700, "rest": len(others)-700}, 20261015)["extra"]
    require(tier["screen"] == sorted(quick + extra))
    order = historical_order([u for u in tier["screen"] if u < 5000], counts, set())
    require(approved == order[:len(approved)])
    return tuple(approved)


def check():
    stratify, select, pool, order = sources()
    validation = list(range(4100, 6100))
    quick = validation[::6][:300]
    counts = {i: 1 + (i*37) % 271 for i in validation}
    env = dict(validation=validation, quick=quick, counts=counts, stratified_split=stratify, TIER_SEED=20261014)
    exec(select, env)
    screen = env["screen_eval"]
    tiers = {"tiers": {"screen": {"eval_users": screen, "eval_users_list": screen}}}
    # These isolated selector fragments receive in-memory fixtures only.
    env.update(tiers=tiers, pool=464, FORK_SEEN_FROM=5000, counts={str(i): n for i, n in counts.items()})
    exec(pool, env)
    exec(order, env)
    require(env["reference"] == sorted(env["order"]))
    split = dict(quick=quick, validation=validation, counts=counts)
    tier = dict(screen=screen)
    subset = env["order"][:83]
    pins = dict(split=digest(split), tier=digest(tier), subset=digest(subset))
    proof = dict(source=PIN, pool=464, **pins)
    for gate in ("training_disjoint", "protected_excluded"):
        proof[gate] = digest([gate, PIN, 464, pins, True])
    require(verify(split, tier, subset, proof, stratify) == tuple(subset))
    for key in proof:
        reject(verify, split, tier, subset, {k: v for k, v in proof.items() if k != key}, stratify)
    for mode in (732, 1500, 2225):
        reject(verify, split, tier, subset, {**proof, "pool": mode}, stratify)
    for invalid in (subset[::-1], subset + [subset[0]], subset[:-1], [5000], []):
        reject(verify, split, tier, invalid, proof, stratify)
    reject(verify, split, dict(screen=screen[::-1]), subset, proof, stratify)
    reject(verify, {**split, "counts": {}}, tier, subset, proof, stratify)
    print("Synthetic screen and ordering agree. Rejected 17 incomplete or incompatible cases.")


if __name__ == "__main__":
    check()

"""Trace historical metadata on invented export tables. No data readers or weights."""
import ast
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import subprocess
import textwrap

from check_session_endpoints import Review, pair, table
from check_session_evidence import reject, require
from session_adapter import Entity

REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"


def sources():
    root = Path(__file__).resolve().parents[1]
    return {path: subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=root)
            for path in ("rwkv/data_processing.py", "scripts/sm71_leak.py")}


def pins():
    return {k: hashlib.sha256(v).hexdigest() for k, v in sources().items()}


@dataclass(frozen=True)
class Record:
    entity: Entity
    review: Review
    missing: tuple


def historical():
    """Extract only the join, flag and neighbour logic. Replace table access with in-memory inputs."""
    import numpy as np

    files = sources()
    code = files["rwkv/data_processing.py"].decode()
    placeholder, = [ast.literal_eval(node.value) for node in ast.parse(code).body
                    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "ID_PLACEHOLDER"]
    join = compile(textwrap.dedent("\n".join(code.splitlines()[225:247])), "<join>", "exec")
    fn, = [node for node in ast.parse(files["scripts/sm71_leak.py"]).body
           if isinstance(node, ast.FunctionDef) and node.name == "neutralise"]
    imports = [node for node in ast.walk(fn) if isinstance(node, ast.ImportFrom)]
    require(len(imports) == 1 and imports[0].module == "rwkv.data_processing")
    fn.body.remove(imports[0])
    env = dict(np=np, ID_PLACEHOLDER=placeholder, card_tables=lambda data, user: data)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<neighbour>", "exec"), env)
    return join, env["neutralise"], placeholder


def project(rules, order, cards, decks):
    import pandas as pd

    join, neutralise, placeholder = rules
    inputs = dict(df=pd.DataFrame(dict(card_id=order, day_offset=0, duration=5)),
                  df_len=len(order), df_cards=cards, df_decks=decks, ID_PLACEHOLDER=placeholder)
    exec(join, inputs)
    before = inputs["df"]
    require(all(int(v) == placeholder for v in before.loc[before.deck_id_is_nan == 1, "deck_id"]))
    after, stats = neutralise(before, "neighbour", (cards, decks), 7)
    columns = ["note_id_is_nan", "deck_id_is_nan", "preset_id_is_nan"]
    require(not after[columns].to_numpy().any() and after.card_id.tolist() == list(order))
    rows = []
    for i, (row, flags) in enumerate(zip(after.itertuples(), before[columns].to_numpy(), strict=True), 1):
        missing = tuple(map(bool, flags))
        entity = Entity(int(row.card_id), int(row.note_id), int(row.deck_id), int(row.preset_id), 7,
                        substituted=any(missing))
        rows.append(Record(entity, Review(entity.card, i*100, 5, substituted=any(missing)), missing))
    return rows, stats


def match_prefix(reference, candidate):
    """Stop causal use on any provenance or input change, even if the review keys still match."""
    require(len(candidate) >= len(reference) > 0)
    actual = candidate[:len(reference)]
    indices = pair(table([r.review for r in reference]), table([r.review for r in actual]))
    previous = {}
    for expected, observed in zip(reference, actual, strict=True):
        entity = observed.entity
        require(observed == expected and entity.card == observed.review.card)
        require(entity.substituted == observed.review.substituted == any(observed.missing))
        require(previous.setdefault(entity.card, (entity, observed.missing)) == (entity, observed.missing))
    return indices


def check():
    import pandas as pd

    rules = historical()
    # Keep placeholder-bearing IDs exact. NumPy astype in the historical neighbour
    # routine accepts object columns, but not pandas extension dtypes.
    card_types = {"note_id": "Int64", "deck_id": object}
    cards = pd.DataFrame([(100, 1, 10), (200, 1, 20), (300, 3, 30)],
                         columns=["card_id", "note_id", "deck_id"]).astype(card_types)
    decks = pd.DataFrame([(10, 11), (20, 22)], columns=["deck_id", "preset_id"]).astype(object)
    order = [100, 150, 200, 300, 150, 300]
    base, stats = project(rules, order, cards, decks)
    require(stats["deleted_reviews"] == stats["preset_only_reviews"] == 2)
    require(base[0].entity.note == base[2].entity.note == 1)
    require(base[0].entity != base[2].entity and not base[0].entity.substituted)
    deleted, preset = base[1], base[3]
    require(deleted.missing == (True, True, True) and preset.missing == (False, False, True))
    require(deleted.entity == Entity(150, rules[2]+150, 10, 11, 7, True))
    require(preset.entity == Entity(300, 3, 30, rules[2], 7, True))
    # An additional answer alone cannot change already projected inputs.
    extended, _ = project(rules, order+[100], cards, decks)
    require(match_prefix(base, extended) == [5, 6])
    # But a closer card in the export can, even without any review of that new card.
    extra = pd.DataFrame([(151, 4, 20)], columns=cards.columns).astype(card_types)
    changed, _ = project(rules, order, pd.concat([cards, extra], ignore_index=True), decks)
    require(151 not in order and changed[1].entity == replace(deleted.entity, deck=20, preset=22))
    require([i for i, (a, b) in enumerate(zip(base, changed, strict=True), 1) if a != b] == [2, 5])
    reject(match_prefix, base, changed)
    wrong = replace(base[4], review=replace(base[4].review, substituted=False))
    reject(match_prefix, base, [*base[:4], wrong, base[5]])
    reject(match_prefix, base, base[:-1])
    reject(match_prefix, base, [*base[:3], replace(preset, missing=deleted.missing), *base[4:]])
    return dict(reviews=len(order), deleted=stats["deleted_reviews"], preset_only=stats["preset_only_reviews"],
                changed_prior=2, rejected=4, causal_admission=False)

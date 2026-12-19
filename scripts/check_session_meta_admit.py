"""Audit the pinned reader using temporary invented Parquet tables and literal truth."""
import ast
import subprocess
import tempfile
import textwrap
from pathlib import Path

REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("card_id", "note_id", "deck_id")
CONFIG = ("deck_id", "preset_id")
# Independently specified truth for the two tables and the full join.
NOTES = {100: (9007199254740992, 10), 200: (9007199254740993, 20)}
PRESETS = {10: 11, 20: 22}
EXPECTED = {
    100: (9007199254740992, 10, 11),
    200: (9007199254740993, 20, 22),
    150: (314159265358979473, 314159265358979323, 314159265358979323),
    151: (314159265358979474, 314159265358979323, 314159265358979323),
}


def historical(pd):
    code = subprocess.check_output(["git", "show", f"{REV}:rwkv/data_processing.py"], cwd=ROOT).decode()
    tree = ast.parse(code)
    fn, = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "read_user_metadata"]
    placeholder, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x, ast.Assign)
                    and ast.unparse(x.targets[0]) == "ID_PLACEHOLDER"]
    env = dict(pd=pd)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<reader>", "exec"), env)
    statements = textwrap.dedent("\n".join(code.splitlines()[225:247]))
    return env["read_user_metadata"], compile(statements, "<join>", "exec"), placeholder


def inspect_table(frame, columns, truth):
    if any(str(frame[col].dtype) != "int64" for col in columns):
        return "unsafe type"
    if frame[columns[0]].duplicated().any():
        return "duplicate"
    actual = {k: tuple(values) for k, *values in frame[list(columns)].itertuples(index=False, name=None)}
    return "exact" if actual == truth else "changed key"


def check():
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not __debug__:
        raise RuntimeError("Assertions required")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    read, join, placeholder = historical(pd)
    assert placeholder == 314159265358979323
    report = {"pandas": pd.__version__, "arrow": pa.__version__, "schemas": {}, "joins": {}}

    with tempfile.TemporaryDirectory(prefix="synthetic-meta-") as directory:
        root = Path(directory)

        def write(label, columns, rows, user=7):
            dest = root / label / f"user_id={user}" / "part.parquet"
            dest.parent.mkdir(parents=True)
            data = pa.table(dict(zip(columns, zip(*rows), strict=True)))
            pq.write_table(data, dest)
            report["schemas"][f"{label}-{user}"] = [str(field.type) for field in pq.read_schema(dest)]

        cards = [(100, 9007199254740992, 10), (200, 9007199254740993, 20)]
        decks = [(10, 11), (20, 22)]
        write("cards", FIELDS, cards)
        write("decks", CONFIG, decks)
        write("cards", FIELDS, [(100, 8, 70)], user=8)
        write("decks", CONFIG, [(70, 99)], user=8)
        raw = read(root / "cards", 7)
        config = read(root / "decks", 7)
        assert raw.user_id.tolist() == config.user_id.tolist() == [7, 7]
        assert inspect_table(raw, FIELDS, NOTES) == "exact"
        assert inspect_table(config, CONFIG, {k: (v,) for k, v in PRESETS.items()}) == "exact"
        for table, columns in (("cards", FIELDS), ("decks", CONFIG)):
            empty = read(root / table, 9)
            assert empty.empty and "user_id" in empty and inspect_table(empty, columns, {}) == "exact"
        report["read"] = [str(x.dtype) for x in (raw.note_id, raw.deck_id, config.preset_id)]

        for label, order in (("complete", [200, 100, 200]), ("missing", [100, 150, 151, 200, 150])):
            env = dict(df=pd.DataFrame(dict(card_id=order, day_offset=0, duration=5)), df_len=len(order),
                       df_cards=raw.drop(columns="user_id"), df_decks=config.drop(columns="user_id"),
                       ID_PLACEHOLDER=placeholder)
            exec(join, env)
            frame = env["df"]
            assert frame.card_id.tolist() == order
            keys = ["note_id", "deck_id", "preset_id"]
            observed = [tuple(map(int, row)) for row in frame[keys].itertuples(index=False, name=None)]
            exact = [row == EXPECTED[card] for card, row in zip(order, observed, strict=True)]
            types = [str(frame[c].dtype) for c in keys]
            report["joins"][label] = dict(types=types, exact=exact,
                                         eligible=all(exact) and types == ["int64"]*3)
        assert report["joins"]["complete"]["eligible"]

        rounded = int(float(9007199254740993))
        cases = [
            ("recast", [cards[0], (200, rounded, 20)], "changed key"),
            ("duplicate", cards + [cards[0]], "duplicate"),
            ("floating", [(k, float(n), d) for k, n, d in cards], "unsafe type"),
            ("merged", [(100, 9007199254740993, 10), cards[1]], "changed key"),
        ]
        for label, rows, reason in cases:
            write(label, FIELDS, rows)
            assert inspect_table(read(root / label, 7), FIELDS, NOTES) == reason
        report.update(empty_tables=2, rejected=len(cases))
    return report


if __name__ == "__main__":
    print(check())

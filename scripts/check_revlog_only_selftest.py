"""Self-tests of the revlog-only conformer and checker on synthetic collections (no real data).

Run: python scripts/check_revlog_only.py --self-test   (or python scripts/check_revlog_only_selftest.py)

Builds schema 18 and schema 11 collections with sqlite3 in a temp dir, full of marker text ("private-...-8672"):
nested decks, a deck whose parent is missing, filtered decks with searches, presets with searches and add-on data,
note types with CSS, LaTeX, field descriptions and templates, notes with HTML and media references, tags, GUIDs,
stale sort fields, cards with custom data, revlog rows of deleted cards, a card whose note is missing, a note
without cards, add-on tables, Anki config with scripts and searches, media files in the package, Fushi tables. Then:
the raw packages fail the checker; the conformed copies pass, hold no marker byte, keep every revlog row and card
scheduling column, and keep the structure; single mutations of a conformed copy fail again; re-runs skip up-to-date
outputs and --prune removes copies of withdrawn inputs.
"""

import io
import json
import os
import shutil
import sqlite3
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_revlog_only as C  # noqa: E402
import conform_revlog_only as F  # noqa: E402
import revlog_only_rules as R  # noqa: E402
from donor_inventory import zstd_decompress_stream  # noqa: E402

V, L, F32 = R.VARINT, R.LEN, R.FIXED32
MARK = b"private-"
FAILS = []


def check(cond, what):
    if not cond:
        FAILS.append(what)
        print(f"  FAIL {what}")


def s(text):
    return text.encode()


def msg(*fields):
    return R.encode_message(list(fields))


def f32(x):
    return struct.pack("<f", x)


# ---------------------------------------------------------------- synthetic collections

NOTE_FLDS = '<b>private-front-8672</b>\x1f<img src="private-media-8672.jpg"> [sound:private-sound-8672.mp3]\x1f'
CARD_DATA = json.dumps({"s": 1.5, "d": 5.0, "pos": 3, "lrt": 1700000000, "s_int": 1.25, "rwkv_reset_after": 9,
                        "cd": '{"x":"private-custom-8672"}', "junk": "private-junk-8672", "dr": "private-dr-8672"})


def _common_rows(con):
    con.executemany("insert into notes values (?,?,?,?,?,?,?,?,?,?,?)", [
        (100, "private-guid-8672", 1000, 5, -1, " private-tag-8672 ", NOTE_FLDS, "private-sfld-8672", 123, 1,
         "private-data-8672"),
        (101, "g2", 1000, 5, -1, "", "private-orphannote-8672\x1f\x1f", "", 0, 0, "")])
    con.executemany("insert into cards values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
        (200, 100, 11, 0, 7, -1, 2, 2, 400, 10, 2500, 5, 1, 0, 0, 0, 3, CARD_DATA),
        (201, 100, 13, 1, 7, -1, 2, 2, 401, 11, 2500, 6, 0, 0, 380, 12, 0, "not json private-bad-8672"),
        (202, 999, 11, 0, 7, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, "")])
    con.executemany("insert into revlog values (?,?,?,?,?,?,?,?,?)", [
        (1700000000000, 200, -1, 3, 10, 5, 2500, 8000, 1), (1700000100000, 201, -1, 1, -600, 11, 2300, 12000, 1),
        (1700000200000, 202, -1, 2, 1, 0, 0, 3000, 0), (1700000300000, 300, -1, 4, 30, 20, 2600, 5000, 1),
        (1700000400000, 200, -1, 0, 0, 10, 2500, 0, 4)])
    con.execute("create table addon_private (x text)")
    con.execute("insert into addon_private values ('private-addon-8672')")


def build_v18(path):
    con = sqlite3.connect(path)
    con.create_collation("unicase", R.unicase)
    for sql in R.DDL_V18.values():
        con.execute(sql)
    for sql in R.INDEXES_V18:
        con.execute(sql)
    con.execute("insert into col values (1, 1600000000, 5, 5, 18, 0, 0, 0, '', '', '', '', '')")
    _common_rows(con)
    nt_config = msg((1, V, 0), (2, V, 1), (3, L, s("/* private-css-8672 */")), (5, L, s("private-latexpre-8672")),
                    (6, L, s("private-latexpost-8672")), (8, L, msg((1, V, 0), (2, V, 1), (3, L, bytes([0])))),
                    (9, V, 1), (10, V, 777), (255, L, s('{"private-other-8672":1}')), (77, L, s("private-unk-8672")))
    con.execute("insert into notetypes values (1000, 'private-notetype-8672', 5, -1, ?)", (nt_config,))
    con.execute("insert into notetypes values (1001, 'private-unusednt-8672', 5, -1, x'')")
    for ord_ in range(3):
        fc = msg((3, L, s("Arial")), (4, V, 20), (5, L, s("private-desc-8672")), (9, V, 4242 + ord_),
                 (255, L, s('{"private-fother-8672":1}')))
        con.execute("insert into fields values (1000, ?, ?, ?)", (ord_, f"private-fieldname{ord_}-8672", fc))
    for ord_ in range(2):
        tc = msg((1, L, s("private-qfmt-8672 {{private-fieldname0-8672}}")), (2, L, s("private-afmt-8672")),
                 (6, L, s("private-bfont-8672")), (8, V, 99))
        con.execute("insert into templates values (1000, ?, ?, 5, -1, ?)", (ord_, f"private-template{ord_}-8672", tc))
    common_other = s('{"jschoreels.rwkv.respect_subdeck_minimums":true,"private-dother-8672":"x"}')
    normal = lambda conf, desc: msg((1, L, msg((1, V, conf), (4, L, s(desc)), (6, V, 50),  # noqa: E731
                                              (8, L, msg((1, V, 9), (2, V, 19000))))))
    decks = [(1, "Default", msg((1, V, 1)), normal(1, "")),
             (10, "private-parent-8672", msg(), normal(20, "private-deckdesc-8672")),
             (11, "private-parent-8672\x1fprivate-child-8672", msg((3, V, 19000), (255, L, common_other)),
              normal(20, "private-deckdesc2-8672")),
             (12, "private-missing-8672\x1fprivate-orphan-8672", msg(), normal(1, "")),
             (13, "private-filtered-8672", msg(), msg((2, L, msg((1, V, 1), (2, L, msg((1, L, s("private-search-8672")),
                                                                                     (2, V, 100), (3, V, 6))),
                                                                (3, L, f32(10.0)), (7, V, 60))))),
             (14, "private-unused-8672", msg(), normal(21, ""))]
    con.executemany("insert into decks values (?,?,5,-1,?,?)", decks)
    other = s(json.dumps({"fsrs7IncludeSameDayOptimize": True, "fsrsEvaluationSearch": "private-evalsearch-8672",
                          "jschoreels.deckoptions": {"intraday_learning_mix": 1,
                                                     "new_card_gather_field": "private-gather2-8672"}}))
    preset = msg((1, L, f32(1.0) + f32(10.0)), (9, V, 7), (37, F32, f32(0.83)), (39, L, s("private-weightsearch-8672")),
                 (45, L, s("private-paramsearch-8672")), (46, L, s("2024-01-01")),
                 (89, L, s("private-gatherfield-8672")), (255, L, other))
    con.executemany("insert into deck_config values (?,?,5,-1,?)", [
        (1, "Default", msg((9, V, 20))), (20, "private-preset-8672", preset), (21, "private-unused-8672", msg())])
    cfg = {"rollover": 2, "creationOffset": -60, "localOffset": -120, "sched2021": True, "sortType": "noteFld",
           "cardStateCustomizer": "private-js-8672", "defaultSearchText": "private-dsearch-8672",
           "curModel": 1000, "fsrs": "private-notbool-8672"}
    con.executemany("insert into config values (?, 0, 0, ?)", [(k, s(json.dumps(v))) for k, v in cfg.items()])
    con.execute("insert into tags values ('private-tag-8672', 0, 0, null)")
    con.execute("insert into graves values (555, 0, -1)")
    con.commit()
    con.close()


def build_v11(path, fushi=False):
    con = sqlite3.connect(path)
    for sql in R.DDL_V11.values():
        con.execute(sql)
    for sql in R.INDEXES_COMMON:
        con.execute(sql)
    _common_rows(con)
    models = {"1000": {"id": "1000", "name": "private-notetype-8672", "type": 0, "mod": 5, "usn": -1, "sortf": 1,
                       "did": 11, "css": "private-css-8672", "latexPre": "private-latexpre-8672",
                       "latexPost": "private-latexpost-8672", "latexsvg": False, "req": [[0, "any", [0]]],
                       "tags": ["private-lasttag-8672"], "vers": [], "private-addon-8672": "x",
                       "flds": [{"name": f"private-fieldname{i}-8672", "ord": i, "sticky": False, "rtl": False,
                                 "font": "Arial", "size": 20, "description": "private-desc-8672",
                                 "media": ["private-m-8672"]} for i in range(3)],
                       "tmpls": [{"name": f"private-template{i}-8672", "ord": i, "qfmt": "private-qfmt-8672",
                                  "afmt": "private-afmt-8672", "bqfmt": "", "bafmt": "", "did": None,
                                  "bfont": "private-bfont-8672", "bsize": 0, "id": 5} for i in range(2)]},
              "1001": {"id": 1001, "name": "private-unusednt-8672", "flds": [], "tmpls": []}}
    today = {"lrnToday": [0, 0], "revToday": [19000, 9], "newToday": [0, 0], "timeToday": [0, 0]}
    deck = lambda did, name, **kw: {"id": did, "name": name, "mod": 5, "usn": -1, "collapsed": False,  # noqa: E731
                                    "browserCollapsed": False, "desc": kw.pop("desc", ""), "dyn": 0, "conf": 1,
                                    "extendNew": 0, "extendRev": 0, **today, **kw}
    decks = {"1": deck(1, "Default"), "10": deck(10, "private-parent-8672", desc="private-deckdesc-8672", conf=20),
             "11": deck(11, "private-parent-8672::private-child-8672", conf=20, mid=1000,
                        **{"jschoreels.rwkv.respect_subdeck_minimums": True, "private-key-8672": "private-val-8672"}),
             "12": deck(12, "private-missing-8672::private-orphan-8672"),
             "13": {"id": 13, "name": "private-filtered-8672", "mod": 5, "usn": -1, "collapsed": False, "dyn": 1,
                    "desc": "", "resched": True, "terms": [["private-search-8672", 100, 6]], "separate": True,
                    "delays": None, "previewDelay": 10, **today},
             "14": deck(14, "private-unused-8672", conf=21)}
    dconf = {"1": {"id": 1, "name": "Default", "mod": 5, "usn": -1, "new": {"perDay": 20}},
             "20": {"id": "20", "name": "private-preset-8672", "mod": "5", "usn": -1, "maxTaken": 60,
                    "weightSearch": "private-weightsearch-8672", "ignoreRevlogsBeforeDate": "private-date-8672",
                    "rwkvReviewJapaneseKanjiField": "private-kanjifield-8672", "desiredRetention": 0.83,
                    "new": {"perDay": 7, "delays": [1.0, 10.0], "private-newkey-8672": 1},
                    "rev": {"perDay": 200}, "lapse": {"delays": [10.0], "leechAction": 0},
                    "fsrs7IncludeSameDayOptimize": True, "fsrsEvaluationSearch": "private-evalsearch-8672",
                    "jschoreels.deckoptions": {"intraday_learning_mix": 1, "new_card_gather_field": "private-g-8672"}},
             "21": {"id": 21, "name": "private-unused-8672"}}
    conf = {"rollover": 4, "creationOffset": -60, "sortType": "noteFld", "activeDecks": [1],
            "cardStateCustomizer": "private-js-8672", "donationCampaignCollectionId": "private-cid-8672"}
    con.execute("insert into col values (1, 1600000000, 5, 5, 11, 0, 0, 0, ?, ?, ?, ?, ?)",
                (json.dumps(conf), json.dumps(models), json.dumps(decks), json.dumps(dconf),
                 json.dumps({"private-tag-8672": 0})))
    con.execute("insert into graves values (-1, 555, 0)")
    if fushi:
        for sql in R.FUSHI_DDL.values():
            con.execute(sql)
        con.executemany("insert into fushi_revlog_origin values (?, ?)",
                        [(1700000000000, "anki"), (1700000100000, "fushi"), (1, "private-origin-8672")])
        con.executemany("insert into fushi_donation_meta values (?, ?)",
                        [("format", "fushi-srs-donation"), ("donor_id", "0f4a"), ("note", "private-meta-8672")])
    con.commit()
    con.close()


def package(db, out, v18, media=True):
    with zipfile.ZipFile(out, "w") as zf:
        if v18:
            zf.writestr("meta", R.META_V3)
            buf = io.BytesIO()
            with open(db, "rb") as src:
                F.zstd_compress_stream(src, buf)
            zf.writestr("collection.anki21b", buf.getvalue())
            entries = R.encode_message([(1, L, msg((1, L, s("private-media-8672.jpg")), (2, V, 3)))]) if media else b""
            zf.writestr("media", F.zstd_bytes(entries))
        else:
            zf.write(db, "collection.anki2")
            zf.writestr("media", json.dumps({"0": "private-media-8672.jpg"} if media else {}))
        if media:
            zf.writestr("0", b"private-media-bytes-8672")


def unpack_db(pkg, dst):
    with zipfile.ZipFile(pkg) as zf:
        name = next(n for n in R.COLLECTION_MEMBERS if n in zf.namelist())
        with zf.open(name) as src, open(dst, "wb") as out:
            if name.endswith("anki21b"):
                zstd_decompress_stream(src, out)
            else:
                shutil.copyfileobj(src, out)
    return name


# ---------------------------------------------------------------- tests

def test_codec():
    fields = [(1, V, 3), (2, L, b"abc"), (3, F32, f32(1.5)), (300, V, 2**63 + 5), (4, R.FIXED64, b"\0" * 8)]
    check(R.parse_message(R.encode_message(fields)) == fields, "wire codec round trip")
    check(R.clean_message({1: "v"}, R.encode_message([(1, L, b"x")])) == b"", "wrong wire type dropped")
    check(R.clean_message({1: "pf"}, R.encode_message([(1, L, b"abc")])) == b"", "packed float length checked")
    try:
        R.parse_message(b"\x0a\x05ab")
        check(False, "truncated message raises")
    except ValueError:
        pass
    check(R.clean_card_data('{"s":1,"s":"private"}') == "{}", "duplicate card data key keeps last value only")
    check(R.clean_card_data('{"pos":true,"lrt":1.5}') == "{}", "card data integer keys typed")
    names = R.deck_display_names({5: "a::b::c", 7: "a::b::d", 9: "a::b", 3: "x::y::z", 4: "x::y::w"}, "::")
    check(names == {5: "Deck 5-0::Deck 9::Deck 5", 7: "Deck 5-0::Deck 9::Deck 7", 9: "Deck 5-0::Deck 9",
                    3: "Deck 3-0::Deck 3-1::Deck 3", 4: "Deck 3-0::Deck 3-1::Deck 4"},
          f"missing levels share one placeholder per level {names}")


def _conform_and_check(tmp, name, build, v18, **kw):
    print(f"- {name}")
    raw = tmp / f"{name}.sqlite"
    build(raw, **kw)
    pkg = tmp / (f"{name}.colpkg" if v18 else f"{name}.apkg")
    package(raw, pkg, v18)
    bad_raw = C.check_package(pkg)
    check(len(bad_raw) > 10, f"{name}: raw package fails the checker ({len(bad_raw)} violations)")
    check(any("media" in b for b in bad_raw), f"{name}: media detected in raw package")
    out = tmp / f"{name}-out.colpkg"
    kind, _sha, stats = F.conform_file(pkg, out, tmp)
    check(kind == "package" and len(stats) == 1, f"{name}: one collection conformed")
    st = stats[0]
    check(st["v18"] == v18, f"{name}: schema kept")
    check(st["input"] == st["output"], f"{name}: revlog and card scheduling digests equal")
    check(st["output"]["revlog"][0] == 5 and st["output"]["cards"][0] == 3, f"{name}: all revlog rows and cards kept")
    check(st["revlog_rows_without_card"] == 1, f"{name}: deleted-card revlog row kept")
    check(st["notes_dropped_without_cards"] == 1, f"{name}: note without cards dropped")
    bad = C.check_package(out)
    check(bad == [], f"{name}: conformed package passes the checker {bad[:5]}")
    with zipfile.ZipFile(out) as zf:
        names = sorted(zf.namelist())
        check(names == (["collection.anki21b", "media", "meta"] if v18 else ["collection.anki21", "media"]),
              f"{name}: package members {names}")
        for n in names:
            check(MARK not in zf.read(n), f"{name}: no marker in member {n}")
    db = tmp / f"{name}-out.sqlite"
    unpack_db(out, db)
    data = db.read_bytes()
    check(MARK not in data, f"{name}: no marker byte in the conformed database")
    if MARK in data:
        i = data.index(MARK)
        print("    near:", data[max(0, i - 40):i + 40])
    con = sqlite3.connect(db)
    con.create_collation("unicase", R.unicase)
    check(con.execute("select flds, sfld, csum, tags, guid from notes").fetchall() ==
          [("\x1f\x1f", "", R.EMPTY_CSUM, "", "100")], f"{name}: note blanked, field count kept")
    cd = json.loads(con.execute("select data from cards where id = 200").fetchone()[0])
    check(cd == {"s": 1.5, "d": 5.0, "pos": 3, "lrt": 1700000000, "s_int": 1.25, "rwkv_reset_after": 9},
          f"{name}: card data whitelist {cd}")
    check(con.execute("select data from cards where id = 201").fetchone()[0] == "{}", f"{name}: invalid data -> {{}}")
    if v18:
        decks = dict(con.execute("select id, name from decks"))
        check(decks == {1: "Deck 1", 10: "Deck 10", 11: "Deck 10\x1fDeck 11", 12: "Deck 12-0\x1fDeck 12",
                        13: "Deck 13"}, f"{name}: deck tree anonymized {decks}")
        common = con.execute("select common from decks where id = 11").fetchone()[0]
        other = [v for n, w, v in R.parse_message(common) if n == 255]
        check(other and json.loads(other[0]) == {R.DECK_OTHER_FLAG: True}, f"{name}: deck flag kept")
        cfg = dict(con.execute("select id, config from deck_config"))
        check(sorted(cfg) == [1, 20], f"{name}: used presets only")
        p = {n: v for n, w, v in R.parse_message(cfg[20])}
        check(p.get(9) == 7 and p.get(46) == b"2024-01-01" and 45 not in p and 89 not in p and 39 not in p,
              f"{name}: preset options kept, searches dropped")
        check(json.loads(p[255]) == {"fsrs7IncludeSameDayOptimize": True,
                                     "jschoreels.deckoptions": {"intraday_learning_mix": 1}},
              f"{name}: preset other whitelist")
        nt = dict((n, v) for n, w, v in R.parse_message(con.execute("select config from notetypes").fetchone()[0]))
        check(nt.get(2) == 1 and nt.get(10) == 777 and 3 not in nt and 255 not in nt, f"{name}: notetype structure")
        check(con.execute("select group_concat(name, '|') from fields").fetchone()[0] == "Field 1|Field 2|Field 3",
              f"{name}: field names")
        check(con.execute("select count(*) from templates where length(config) = 0").fetchone()[0] == 2,
              f"{name}: templates reset")
        conf = {k: json.loads(v) for k, v in con.execute("select key, val from config")}
    else:
        conf, models, decks, dconf = (json.loads(x) for x in con.execute(
            "select conf, models, decks, dconf from col").fetchone())
        names = {int(k): d["name"] for k, d in decks.items()}
        check(names == {1: "Deck 1", 10: "Deck 10", 11: "Deck 10::Deck 11", 12: "Deck 12-0::Deck 12", 13: "Deck 13"},
              f"{name}: deck tree anonymized {names}")
        check(decks["11"].get(R.DECK_OTHER_FLAG) is True and decks["11"]["conf"] == 20, f"{name}: deck flag + preset")
        check(sorted(dconf) == ["1", "20"] and dconf["20"]["new"] == {"perDay": 7, "delays": [1.0, 10.0]},
              f"{name}: preset options kept")
        check(dconf["20"]["ignoreRevlogsBeforeDate"] == "" and dconf["20"]["weightSearch"] == "",
              f"{name}: preset text emptied")
        check(sorted(models) == ["1000"] and [f["name"] for f in models["1000"]["flds"]] ==
              ["Field 1", "Field 2", "Field 3"], f"{name}: note type structure")
    expect = {"rollover", "creationOffset", R.COLLECTION_ID_KEY, R.RULES_KEY} | ({"localOffset", "sched2021"}
                                                                                 if v18 else set())
    check(set(conf) == expect, f"{name}: config whitelist {sorted(conf)}")
    check(R.UUID4.fullmatch(conf[R.COLLECTION_ID_KEY]) is not None, f"{name}: collection id is a uuid4")
    if kw.get("fushi"):
        check(con.execute("select count(*) from fushi_revlog_origin").fetchone()[0] == 2, f"{name}: fushi origins")
        check(dict(con.execute("select key, value from fushi_donation_meta")) ==
              {"format": "fushi-srs-donation", "donor_id": "0f4a"}, f"{name}: fushi meta whitelist")
    con.close()
    _mutations(tmp, name, db, v18)
    return out


def _mutations(tmp, name, db, v18):
    """Each single change to a conformed database must fail the checker."""
    muts = [("tag", "update notes set tags = ' x '"), ("field", "update notes set flds = 'x' || flds"),
            ("sfld", "update notes set sfld = 'x'"), ("guid", "update notes set guid = 'x'"),
            ("card data", "update cards set data = '{\"cd\":\"x\"}' where id = 200"),
            ("grave", "insert into graves (oid, type, usn) values (1, 0, 0)"),
            ("extra table", "create table t (x)")]
    if v18:
        muts += [("deck name", "update decks set name = 'x' where id = 10"),
                 ("preset name", "update deck_config set name = 'x' where id = 1"),
                 ("notetype name", "update notetypes set name = 'x'"),
                 ("template", "update templates set config = x'0a0178' where ord = 0"),
                 ("css", "update notetypes set config = config || x'1a0178'"),
                 ("deck desc", "update decks set kind = x'0a03220178' where id = 1"),
                 ("config key", "insert into config values ('sortType', 0, 0, cast('\"noteFld\"' as blob))"),
                 ("preset unknown field", "update deck_config set config = config || x'ba02017a' where id = 1"),
                 ("tags row", "insert into tags values ('x', 0, 0, null)"),
                 ("rules", "delete from config where key = 'donationCampaignRules'")]
    else:
        muts += [("col tags", "update col set tags = '{\"x\":0}'"),
                 ("models", "update col set models = replace(models, '\"css\": \"\"', '\"css\": \"x\"')"),
                 ("decks", "update col set decks = replace(decks, '\"Deck 13\"', '\"x\"')"),
                 ("conf", "update col set conf = replace(conf, '{', '{\"sortType\": \"noteFld\", ')")]
    for what, sql in muts:
        m = tmp / f"{name}-mut.sqlite"
        shutil.copyfile(db, m)
        con = sqlite3.connect(m)
        con.create_collation("unicase", R.unicase)
        con.execute(sql)
        con.commit()
        con.close()
        check(C.check_sqlite(m) != [], f"{name}: mutation '{what}' detected")
        m.unlink()


def test_package_mutation(tmp, out):
    bad_pkg = tmp / "mut.colpkg"
    with zipfile.ZipFile(out) as src, zipfile.ZipFile(bad_pkg, "w") as dst:
        for n in src.namelist():
            dst.writestr(n, src.read(n))
        dst.writestr("0", b"media")
    check(any("media file" in b for b in C.check_package(bad_pkg)), "package with a media file fails")


def test_files_and_state(tmp):
    print("- plain .anki21, .zip, .revlog, state, prune")
    folder = tmp / "Donations"
    folder.mkdir()
    build_v11(folder / "a.anki21")
    db = tmp / "z.sqlite"
    build_v18(db)
    package(db, tmp / "inner.colpkg", True, media=False)
    with zipfile.ZipFile(folder / "b.zip", "w") as zf:
        zf.write(tmp / "inner.colpkg", "x/inner.colpkg")
        zf.write(tmp / "inner.colpkg", "inner2.apkg")
    (folder / "c.revlog").write_bytes(b"\x0a\x00")
    (folder / "_fushi_batches.json").write_text('{"donors": {}}')
    old = 1_600_000_000
    for f in folder.iterdir():
        os.utime(f, (old, old))
    out = tmp / "out"
    st = tmp / "state"
    if True:
        agg = F.run([folder], out, workers=1, settle=120, quiet=True, state_dir=st)
        check(agg["conformed"] == 3 and agg["failed"] == 0 and agg["collections"] == 3,
              f"three files conformed {agg}")
        names = sorted(p.name for p in (out / "Donations").iterdir() if not p.name.startswith("_"))
        check(names == ["a.anki21", "b.zip", "c.revlog"], f"output names {names}")
        for n in names:
            si, so = (folder / n).stat(), (out / "Donations" / n).stat()
            check(si.st_mtime_ns == so.st_mtime_ns and abs(si.st_birthtime - so.st_birthtime) < 1e-3,
                  f"file times copied ({n})")
        check(C.check_package(out / "Donations" / "a.anki21") == [] and zipfile.is_zipfile(out / "Donations" / "b.zip")
              and not zipfile.is_zipfile(out / "Donations" / "a.anki21"), "bare SQLite input gives bare SQLite")
        with zipfile.ZipFile(out / "Donations" / "b.zip") as zf:
            check(sorted(zf.namelist()) == ["inner2.apkg", "x/inner.colpkg"], "zip members conformed")
        check((out / "Donations" / "_fushi_batches.json").read_text() == '{"donors": {}}', "Fushi state copied")
        # the state record proves the copy's bytes; a copy replaced at the same path afterwards is refused
        rec = json.loads((st / "Donations" / "a.anki21.json").read_text(encoding="utf-8"))
        copy = out / "Donations" / "a.anki21"
        check(rec.get("output_sha256") == F.sha256_file(copy) and F.output_matches_state(copy, rec),
              "state output_sha256 matches the conformed file")
        check(not F.output_matches_state(copy, {k: v for k, v in rec.items() if k != "output_sha256"}),
              "a record without output_sha256 fails closed")
        saved = copy.read_bytes()
        t = copy.stat()
        replaced = bytearray(saved)
        replaced[-1] ^= 1
        copy.write_bytes(bytes(replaced))
        os.utime(copy, ns=(t.st_atime_ns, t.st_mtime_ns))
        check(not F.output_matches_state(copy, rec), "a replaced output is detected")
        copy.write_bytes(saved)
        os.utime(copy, ns=(t.st_atime_ns, t.st_mtime_ns))
        dir_agg = C.check_dir(out)
        check(dir_agg["failed"] == 0 and dir_agg["passed"] == 2, f"checker passes the output folder {dir_agg}")
        agg2 = F.run([folder], out, workers=1, settle=120, quiet=True, state_dir=st)
        check(agg2["up_to_date"] == 3 and agg2["conformed"] == 0, "second run skips up-to-date outputs")
        (folder / "c.revlog").unlink()
        (folder / "_fushi_batches.json").unlink()  # a folder without a feed state (campaign uploads)
        agg3 = F.run([folder], out, workers=1, settle=120, do_prune=True, quiet=True, state_dir=st)
        check(agg3.get("pruned") == 0 and (out / "Donations" / "c.revlog").exists(),
              "a deleted original keeps its copy (originals are cleaned up later)")
        check(F.pending([folder], out, state_dir=st) == 0, "a kept copy without original is not pending")
        (folder / "_fushi_batches.json").write_text('{"donors": {"a": "1-1", "b": "1-1"}}')
        agg3 = F.run([folder], out, workers=1, settle=120, do_prune=True, quiet=True, state_dir=st)
        check(agg3.get("pruned") == 1 and not (out / "Donations" / "c.revlog").exists(),
              "prune removes a donor the feed state no longer lists")
        (folder / "_fushi_batches.json").write_text('{"donors": {}}')
        (folder / "d.anki2").write_bytes(b"not a database")
        os.utime(folder / "d.anki2", (old, old))
        agg4 = F.run([folder], out, workers=1, settle=120, quiet=True, state_dir=st)
        check(agg4["failed"] == 1 and not (out / "Donations" / "d.anki2").exists(), "corrupt input fails cleanly")
        (folder / "e.anki2").write_bytes(b"new")
        agg5 = F.run([folder], out, workers=1, settle=120, quiet=True, state_dir=st)
        check(agg5["settling"] == 1, "fresh file waits to settle")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="revlog-only-selftest-"))
    try:
        print("- wire codec")
        test_codec()
        out = _conform_and_check(tmp, "v18", build_v18, True)
        _conform_and_check(tmp, "v11", build_v11, False)
        _conform_and_check(tmp, "v11fushi", build_v11, False, fushi=True)
        test_package_mutation(tmp, out)
        test_files_and_state(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'FAILED' if FAILS else 'PASSED'}: {len(FAILS)} failures")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

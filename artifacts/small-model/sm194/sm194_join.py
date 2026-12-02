"""SM194 data join check: the original export (anki-revlogs-10k-original-20261011, the training dataset) against the
"-id" export (anki-revlogs-10k, revision 93a7e824...). Aggregates only; no raw rows are written.

Per user:
  revlogs: same length and the same set of parquet row indices (the -id rows can be in another order: aligned by
           that index, as the session inputs (SM179) do); rating, state, duration equal row by row; day_offset,
           elapsed_days, elapsed_seconds are recomputed from show times in the -id export and only counted; the
           (original card_id, -id card_id) pairs form a bijection.
  cards:   same length; row i of both tables is the same card (checked through the revlog bijection for every card
           with reviews); (note, -id note) and (deck, -id deck) pairs are bijections; the deleted cards (revlog card
           ids missing from the cards table) are the same set under the bijection.
  decks:   same length; row-wise deck pairs agree with the cards' deck bijection; parent and preset pairs are
           bijections.
  order:   whether the original factorised ids are ranks of the -id values (creation order).

  python sm194_join.py OUT.json [--users N] [--workers K]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("C:/Users/jonat/workspace/anki-rwkv/data")
A = ROOT / "anki-revlogs-10k-original-20261011"
B = ROOT / "anki-revlogs-10k"
RCOLS = ["day_offset", "rating", "state", "duration", "elapsed_days", "elapsed_seconds"]


def bijection(x, y):
    p = pd.DataFrame({"x": np.asarray(x), "y": np.asarray(y)}).drop_duplicates()
    return bool(p["x"].is_unique and p["y"].is_unique), p


def meta(root, table, user):
    part = root / table / f"user_id={user}"
    if not part.is_dir():
        return None
    return pd.read_parquet(part)


def check(user):
    out = {"user": user, "problems": []}
    bad = out["problems"]
    try:
        ra = pd.read_parquet(A / "revlogs" / f"user_id={user}", columns=["card_id"] + RCOLS)
        rb = pd.read_parquet(B / "revlogs" / f"user_id={user}", columns=["card_id"] + RCOLS + ["review_time"])
        out["rows"] = len(ra)
        if len(ra) != len(rb) or not (ra.index.is_unique and rb.index.is_unique) or set(ra.index) != set(rb.index):
            bad.append("revlog length/index set")
            return out
        out["row_order_differs"] = not ra.index.equals(rb.index)
        rb = rb.reindex(ra.index)   # SM179's alignment: the shared parquet row index
        for c in ("rating", "state", "duration"):
            if not np.array_equal(ra[c].to_numpy(), rb[c].to_numpy()):
                bad.append(f"revlog {c}")
        for c in ("day_offset", "elapsed_days", "elapsed_seconds"):   # recomputed from show times in the -id export
            out[f"rows_{c}_differ"] = int((ra[c].to_numpy() != rb[c].to_numpy()).sum())
        ok, cp = bijection(ra["card_id"], rb["card_id"])
        if not ok:
            bad.append("revlog card bijection")
            return out
        cmap = dict(zip(cp["x"].tolist(), cp["y"].tolist()))
        out["cards_reviewed"] = len(cp)
        ca, cb = meta(A, "cards", user), meta(B, "cards", user)
        if (ca is None) != (cb is None):
            bad.append("cards partition presence")
            return out
        if ca is None:
            ca = pd.DataFrame({c: np.zeros(0, dtype=np.int64) for c in ("card_id", "note_id", "deck_id")})
            cb = ca.copy()
        out["cards"] = len(ca)
        if len(ca) != len(cb):
            bad.append("cards length")
            return out
        a_ids, b_ids = ca["card_id"].to_numpy(), cb["card_id"].to_numpy()
        if len(set(a_ids.tolist())) != len(a_ids) or len(set(b_ids.tolist())) != len(b_ids):
            bad.append("cards not unique")
        mapped = np.array([cmap.get(c, None) for c in a_ids.tolist()], dtype=object)
        has = np.array([m is not None for m in mapped], dtype=bool)
        if not all(int(m) == int(b) for m, b in zip(mapped[has], b_ids[has])):
            bad.append("cards row order (reviewed cards)")
        out["cards_without_reviews"] = int((~has).sum())
        # cards without reviews in the original must also be without reviews in -id
        rb_set = set(rb["card_id"].tolist())
        if any(int(b) in rb_set for b in b_ids[~has]):
            bad.append("cards without reviews differ")
        for col in ("note_id", "deck_id"):
            ok, _ = bijection(ca[col], cb[col])
            if not ok:
                bad.append(f"cards {col} bijection")
        dmap = dict(zip(ca["deck_id"].tolist(), cb["deck_id"].tolist()))
        del_a = set(ra["card_id"].tolist()) - set(a_ids.tolist())
        del_b = set(rb["card_id"].tolist()) - set(b_ids.tolist())
        out["deleted_cards"] = len(del_a)
        out["deleted_reviews"] = int(ra["card_id"].isin(del_a).sum())
        if {cmap[c] for c in del_a} != del_b:
            bad.append("deleted card sets")
        da, db = meta(A, "decks", user), meta(B, "decks", user)
        if (da is None) != (db is None):
            bad.append("decks partition presence")
        elif da is not None:
            out["decks"] = len(da)
            if len(da) != len(db):
                bad.append("decks length")
            else:
                for col in ("deck_id", "parent_id", "preset_id"):
                    ok, _ = bijection(da[col], db[col])
                    if not ok:
                        bad.append(f"decks {col} bijection")
                rowmap = dict(zip(da["deck_id"].tolist(), db["deck_id"].tolist()))
                if any(rowmap.get(k, v) != v for k, v in dmap.items()):
                    bad.append("decks row order vs cards' deck pairs")
                out["card_decks_missing_in_decks"] = int(sum(k not in rowmap for k in dmap))
        # creation order: is the factorised id a rank of the -id value?
        x, y = cp["x"].to_numpy(), cp["y"].to_numpy()
        o = np.argsort(y, kind="stable")
        out["card_rank_order"] = bool(np.all(np.diff(x[o]) > 0))
        if len(ca):
            n = pd.DataFrame({"x": ca["note_id"].to_numpy(), "y": cb["note_id"].to_numpy()}).drop_duplicates()
            o = np.argsort(n["y"].to_numpy(), kind="stable")
            out["note_rank_order"] = bool(np.all(np.diff(n["x"].to_numpy()[o]) > 0))
        # timestamp plausibility (2006-01-01 .. 2025-12-31 in ms) and first review vs card creation
        lo, hi = 1136073600000, 1767225600000
        cid = rb["card_id"].to_numpy()
        out["card_id_ts_share"] = float(np.mean((cid >= lo) & (cid <= hi))) if len(cid) else np.nan
        first = rb.groupby("card_id")["review_time"].min()
        ts = (first.index.to_numpy() >= lo) & (first.index.to_numpy() <= hi)
        out["first_review_before_creation"] = int((first.to_numpy()[ts] < first.index.to_numpy()[ts]).sum())
        out["cards_ts"] = int(ts.sum())
        if len(cb):
            nid = cb["note_id"].to_numpy()
            out["note_id_ts_share"] = float(np.mean((nid >= lo) & (nid <= hi)))
            # card created before its note? (card id < note id)
            out["card_before_note"] = int((cb["card_id"].to_numpy() < nid).sum())
        if db is not None and len(db):
            did = db["deck_id"].to_numpy()
            out["deck_id_ts_share"] = float(np.mean((did >= lo) & (did <= hi)))
    except Exception as e:  # noqa: BLE001
        bad.append(f"error {e!r}")
    return out


def main():
    out_path = sys.argv[1]
    users = int(sys.argv[sys.argv.index("--users") + 1]) if "--users" in sys.argv else 0
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    ids = sorted(int(p.name.split("=")[1]) for p in (B / "revlogs").iterdir())
    if users:
        ids = ids[:: max(1, len(ids) // users)][:users]
    if "--only" in sys.argv:
        ids = [int(x) for x in sys.argv[sys.argv.index("--only") + 1].split(",")]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(check, ids, chunksize=8))
    probs = [r for r in res if r["problems"]]
    agg = {
        "users": len(res), "users_with_problems": len(probs),
        "problem_kinds": pd.Series([p for r in probs for p in r["problems"]]).value_counts().to_dict() if probs else {},
        "problem_users_first20": [r["user"] for r in probs[:20]],
        "rows": int(sum(r.get("rows", 0) for r in res)),
        "users_row_order_differs": int(sum(bool(r.get("row_order_differs")) for r in res)),
        **{f"rows_{c}_differ": int(sum(r.get(f"rows_{c}_differ", 0) for r in res))
           for c in ("day_offset", "elapsed_days", "elapsed_seconds")},
        "cards": int(sum(r.get("cards", 0) for r in res)),
        "deleted_cards": int(sum(r.get("deleted_cards", 0) for r in res)),
        "deleted_reviews": int(sum(r.get("deleted_reviews", 0) for r in res)),
        "cards_without_reviews": int(sum(r.get("cards_without_reviews", 0) for r in res)),
        "card_decks_missing_in_decks": int(sum(r.get("card_decks_missing_in_decks", 0) for r in res)),
        "users_card_rank_order": int(sum(bool(r.get("card_rank_order")) for r in res)),
        "users_note_rank_order": int(sum(bool(r.get("note_rank_order")) for r in res)),
        "card_id_ts_share_mean": float(np.nanmean([r.get("card_id_ts_share", np.nan) for r in res])),
        "note_id_ts_share_mean": float(np.nanmean([r.get("note_id_ts_share", np.nan) for r in res])),
        "deck_id_ts_share_mean": float(np.nanmean([r.get("deck_id_ts_share", np.nan) for r in res])),
        "first_review_before_creation": int(sum(r.get("first_review_before_creation", 0) for r in res)),
        "cards_ts": int(sum(r.get("cards_ts", 0) for r in res)),
        "card_before_note": int(sum(r.get("card_before_note", 0) for r in res)),
        "seconds": round(time.time() - t0, 1),
    }
    Path(out_path).write_text(json.dumps({"aggregate": agg, "per_user_problems": probs[:200]}, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()

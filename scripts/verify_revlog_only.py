"""Verify that conformed revlog-only copies keep every review the inventory and training read.

Usage: python scripts/verify_revlog_only.py [--out D:/anki-rwkv-revlog-only] [--workers 4] [FOLDER ...]

For every donation file with an "ok" conformer state (scripts/conform_revlog_only.py), reads the original (from the
Collection Archive when scripts/archive_donations.py moved it there) and the
conformed copy with scripts/donor_inventory.py's own readers (entry_sources + read_collection) and compares, per
collection: the inventory row (revlog rows, reviews, cards reviewed, cards, notes, dates, review days) except the
text-derived content categories, the answered review ids, their row keys and their review-dedup event rows. Also runs
scripts/check_revlog_only.py on the copy. Prints aggregate counts only (no file or donor names); the list of
mismatching files goes to %LOCALAPPDATA%/anki-rwkv-donations/revlog-only-verify.json (local, names).
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_revlog_only as C  # noqa: E402
import conform_revlog_only as F  # noqa: E402
import donations_to_dataset as ds  # noqa: E402
import donor_inventory as di  # noqa: E402

IGNORED = ("reviews_by_category",)  # from deck names / note text: dropped by the rules


def _read_all(entry, scratch, tag):
    out = []
    for label, path, kind, _sha in di.entry_sources(entry, scratch, tag):
        try:
            row, ids, _cats, keys, ev = di.read_collection(path, keys=True, events=True)
            dataset = ds.extract_arrays(path)  # what the training data builder reads
        finally:
            if Path(path).parent == Path(scratch):
                Path(path).unlink(missing_ok=True)
        out.append(({k: v for k, v in row.items() if k not in IGNORED}, ids, keys, ev, dataset))
    return out


def verify_entry(entry, out_file, state=None):
    scratch = Path(tempfile.mkdtemp(prefix="verify-revlog-only-", dir=str(F.HOME)))
    try:
        a = _read_all(Path(entry), scratch, "a")
        b = _read_all(Path(out_file), scratch, "b")
        bad = []
        if len(a) != len(b):
            bad.append("collection count differs")
        for (ra, ia, ka, ea, da), (rb, ib, kb, eb, db) in zip(a, b):
            for k in sorted(set(ra) | set(rb)):
                if ra.get(k) != rb.get(k):
                    bad.append(f"inventory field {k} differs")
            if not (np.array_equal(ia, ib) and np.array_equal(ka, kb)):
                bad.append("review ids or keys differ")
            if ea.tobytes() != eb.tobytes():
                bad.append("review events differ")
            # training builder: same revlog and card arrays and day config; the copy's decks are the original's
            # decks that hold cards (and their ancestors): every deck a card uses is there with the same parent/preset
            if da[0].tobytes() != db[0].tobytes() or da[1].tobytes() != db[1].tobytes():
                bad.append("dataset revlog or card arrays differ")
            if da[3] != db[3]:
                bad.append("dataset day config differs")
            deck_a = {int(r["id"]): r.tobytes() for r in da[2]}
            deck_b = {int(r["id"]): r.tobytes() for r in db[2]}
            used = {int(x) for x in da[1]["did"]} if da[1].size else set()
            if any(deck_a.get(k) != v for k, v in deck_b.items()) or any(
                    k in deck_a and deck_a[k] != deck_b.get(k) for k in used):
                bad.append("dataset decks differ")
        si, so = Path(entry).stat(), Path(out_file).stat()
        if si.st_mtime_ns != so.st_mtime_ns or abs(getattr(si, "st_birthtime", 0) - getattr(so, "st_birthtime", 0)) > 1e-3:
            bad.append("file times differ (upload time)")
        if state is not None and not F.output_matches_state(out_file, state):
            bad.append("output_sha256 of the state record does not match the copy")
        violations = C.check_package(out_file)
        reviews = sum(r["reviews"] for r, *_ in a)
        return {"ok": not bad and not violations, "equal": not bad, "checker_ok": not violations,
                "problems": bad + violations[:5], "reviews": reviews, "collections": len(a)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "equal": False, "checker_ok": False, "problems": [f"{type(e).__name__}: {e}"[:300]],
                "reviews": 0, "collections": 0}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--out", default=str(F.DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.folders:
        folders = args.folders
    else:
        from publish_donations_page import ORIGINAL_FOLDERS
        folders = [str(f) for f in ORIGINAL_FOLDERS]
    t0 = time.time()
    jobs = []
    for folder in folders:
        for e in F.donation_entries(folder):
            state = F._state_path(F.STATE, Path(folder).name, e.name)
            out_file = Path(args.out) / Path(folder).name / F.output_name(e.name)
            try:
                st = json.loads(state.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                st = {}
            # an original moved into the Collection Archive (scripts/archive_donations.py) is compared from there
            archived = st.get(F.ARCHIVE_KEY) if isinstance(st.get(F.ARCHIVE_KEY), dict) else None
            source = Path(archived["path"]) if archived else e
            if st.get("status") == "ok" and out_file.exists() and source.is_file():
                jobs.append((str(source), str(out_file), st))
    agg = {"files": len(jobs), "equal": 0, "checker_ok": 0, "both_ok": 0, "collections": 0, "reviews": 0,
           "problems": {}}
    local = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(verify_entry, e, o, st): e for e, o, st in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            agg["equal"] += r["equal"]
            agg["checker_ok"] += r["checker_ok"]
            agg["both_ok"] += r["ok"]
            agg["collections"] += r["collections"]
            agg["reviews"] += r["reviews"]
            for p in set(r["problems"]):
                key = p.split(":")[0]
                agg["problems"][key] = agg["problems"].get(key, 0) + 1
            if not r["ok"]:
                local.append({"input": futs[fut], "problems": r["problems"]})
            if n % 200 == 0:
                print(f"[verify] {n}/{len(jobs)} files, {time.time() - t0:.0f} s", flush=True)
    agg["seconds"] = round(time.time() - t0, 1)
    (F.HOME / "revlog-only-verify.json").write_text(json.dumps(local, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(agg, indent=1))
    sys.exit(0 if agg["both_ok"] == agg["files"] else 1)


if __name__ == "__main__":
    main()

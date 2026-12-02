"""Move original donation files into the Collection Archive and put their revlog-only copies in their place.

User decision 12-02: the main donation folders (publish_donations_page.ARCHIVED_FOLDERS: Anki Data, Jarrett User
Collections, Expertium Survey Collections) keep only revlog-only files, under the original names; each original moves
to ARCHIVE_ROOT/<folder name>/<file name> (D:/Dropbox/Collection Archive, inside Dropbox, same drive: a rename that
keeps the file times). The Fushi folder is never touched (the Fushi sync writes there). .revlog files (Anki's research
export, revlog-only by construction) stay where they are.

Usage:
  python scripts/archive_donations.py              dry run: aggregate plan, nothing is touched (hashes every candidate)
  python scripts/archive_donations.py --no-hash    dry run on stat only (fast)
  python scripts/archive_donations.py --apply      move the originals and place the copies
  python scripts/archive_donations.py --verify     re-hash every archived original and placed copy (aggregate)
  options: --quiet (one line, for scripts/donations_watcher.py), --workers N, --settle S, --folder F (repeatable),
           --archive-root, --out (conformed root), --state (conformer state dir)

A file is moved only when ALL of these hold, otherwise it stays in place and is counted by reason:
  - the conformer's state record (scripts/conform_revlog_only.py) is "ok" for the current rules and conformer version
    and holds both the input SHA-256 and output_sha256;
  - the file has not changed for --settle seconds and its size and mtime are those the record saw;
  - its SHA-256 equals the record's input hash;
  - the conformed copy (CONFORMED_ROOT/<folder name>/<file name>) hashes to output_sha256 (hashed while it is streamed
    to a staging file) and every collection in it carries donationCampaignRules = the current rules version;
  - no file of that name is in the archive yet.
Steps for one file (under the conformer's lock for that output, so a conformer run cannot rewrite it meanwhile):
  1. stream the copy to a staging file outside Dropbox on the same drive (--out/.archive-staging), hashing it, and give
     it the original's creation and modification times;
  2. rename the original into the archive (never over an existing file);
  3. rename the staged copy to the original's path (never over an existing file; if that fails the original is renamed
     back);
  4. add an "archive" block to the state record (archive path, placed size, mtime and SHA-256) and append a "moved"
     line to the manifest.
The conformer then recognises the placed copy (size and mtime as placed, or else the placed hash plus the marker) and
reads the archived original instead: it is never conformed as a new donation, never counted twice (the inventory
still reads only CONFORMED_ROOT), and the state record keeps mapping the original's hash to output_sha256.

Resumable and idempotent: a placed copy is skipped; an original found in the archive without a copy at its main path
(interrupted between steps 2 and 3) gets its copy placed; a copy found in place with its original in the archive but
no archive block (interrupted before step 4) is recorded. Never deletes or rewrites a donation file (only the staging
file it created itself). A placed copy that is older than the conformed copy (after a rules change) is reported, not
replaced.

Manifest (names, so never in the repository): %LOCALAPPDATA%/anki-rwkv-donations/collection-archive-manifest.jsonl,
one JSON line per event {event, time, original, archive, input_sha256, output_sha256}. Per-file report of the last run:
collection-archive-report.json next to it. Stdout: aggregate counts only, never file or donor names.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conform_revlog_only as F  # noqa: E402
import revlog_only_rules as R  # noqa: E402
from publish_donations_page import ARCHIVE_ROOT, ARCHIVED_FOLDERS, CONFORMED_ROOT  # noqa: E402

HOME = F.HOME
MANIFEST = HOME / "collection-archive-manifest.jsonl"
REPORT = HOME / "collection-archive-report.json"
LOCK = HOME / "collection-archive.lock"
_manifest_lock = threading.Lock()


class Ctx:
    def __init__(self, archive_root=ARCHIVE_ROOT, out_dir=CONFORMED_ROOT, state_dir=None, manifest=MANIFEST,
                 settle=120, staging=None):
        self.archive_root = Path(archive_root)
        self.out_dir = Path(out_dir)
        self.state_dir = Path(state_dir or F.STATE)
        self.manifest = Path(manifest)
        self.settle = settle
        self.staging = Path(staging) if staging else self.out_dir / ".archive-staging"

    def paths(self, folder_name, name):
        return (self.archive_root / folder_name / name, self.out_dir / folder_name / F.output_name(name),
                F._state_path(self.state_dir, folder_name, name))


def _record_ok(st):
    return (st.get("status") == "ok" and st.get("rules") == R.RULES_VERSION and st.get("conformer") == F.CONFORMER_VERSION
            and isinstance(st.get("sha256"), str) and isinstance(st.get("output_sha256"), str))


def _log(ctx, event, original, archive, st, **extra):
    line = {"event": event, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "original": str(original),
            "archive": str(archive), "input_sha256": st.get("sha256"), "output_sha256": st.get("output_sha256"),
            **extra}
    with _manifest_lock:
        ctx.manifest.parent.mkdir(parents=True, exist_ok=True)
        with open(ctx.manifest, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def _rename(src, dst, tries=5):
    """os.rename that never overwrites (checked first; Windows refuses anyway) and retries while another program (the
    Dropbox client, an indexer) briefly holds the file."""
    for k in range(tries):
        if Path(dst).exists():
            raise FileExistsError("destination exists")
        try:
            os.rename(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(2)


def _stage_copy(ctx, out_file, original):
    """Stream the conformed copy to a new staging file, hashing what is written; give it the original's times."""
    ctx.staging.mkdir(parents=True, exist_ok=True)
    staged = ctx.staging / f"{uuid.uuid4().hex}.staging"
    h = hashlib.sha256()
    try:
        with open(out_file, "rb") as src, open(staged, "wb") as dst:
            for block in iter(lambda: src.read(1 << 20), b""):
                h.update(block)
                dst.write(block)
        F.copy_file_times(original, staged)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged, h.hexdigest()


def _same_volume(a, b):
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def assess(ctx, entry, do_hash):
    """Plan for one file of a main folder: (action, reason). Actions: keep (nothing to do), move, record, refuse."""
    entry = Path(entry)
    if entry.suffix.lower() == ".revlog":
        return "keep", "revlog upload (stays in place)"
    arch, out_file, state_file = ctx.paths(entry.parent.name, entry.name)
    st = F._read_state(state_file)
    if not _record_ok(st):
        if st.get("status") == "failed":
            return "refuse", "conform failed"
        if not st:
            return "refuse", "not conformed yet"
        return "refuse", "conform record not current"
    kind, _ = F.archived_source(entry, st)  # hashes only when the stat check fails
    if kind == "copy":
        if st[F.ARCHIVE_KEY].get("placed_sha256") != st["output_sha256"]:
            return "refuse", "placed copy older than the conformed copy"
        return "keep", "copy already placed"
    if kind == "conflict":
        return "refuse", "unknown file under an archived name"
    # an original in place (no archive block, or the original came back)
    if arch.exists():
        if not do_hash:
            return "record", "archive holds this name (resume check)"
        if F.sha256_file(entry) == st["output_sha256"] and F.sha256_file(arch) == st["sha256"]:
            return "record", "copy placed, record missing"
        return "refuse", "archive name taken"
    s = entry.stat()
    if time.time() - s.st_mtime < ctx.settle:
        return "refuse", "settling"
    if (s.st_size, s.st_mtime_ns) != (st.get("size"), st.get("mtime_ns")):
        return "refuse", "changed since conformed"
    if not out_file.is_file() or out_file.stat().st_size != st.get("out_bytes"):
        return "refuse", "conformed copy missing or changed"
    if do_hash and F.sha256_file(entry) != st["sha256"]:
        return "refuse", "input hash mismatch"
    return "move", "ready"


def assess_orphan(ctx, arch):
    """An archived original without any file at its main path (interrupted between the two renames, or the placed
    copy was removed): (action, reason, main path)."""
    folder_name = arch.parent.name
    main = Path(ctx.main_folders[folder_name]) / arch.name
    _, out_file, state_file = ctx.paths(folder_name, arch.name)
    st = F._read_state(state_file)
    if not _record_ok(st):
        return "refuse", "archived original without a valid record", main
    if (arch.stat().st_size, arch.stat().st_mtime_ns) != (st.get("size"), st.get("mtime_ns")):
        return "refuse", "archived original differs from its record", main
    if not out_file.is_file() or out_file.stat().st_size != st.get("out_bytes"):
        return "refuse", "conformed copy missing or changed", main
    return "place", "archived original without its copy", main


def _staged_copy(ctx, out_file, st, original_for_times, name):
    """The conformed copy streamed to a staging file and verified: ("ok", staged path) or ("refuse", reason)."""
    staged, sha = _stage_copy(ctx, out_file, original_for_times)
    if sha == st["output_sha256"] and F.has_rules_marker(staged, name):
        return "ok", staged
    staged.unlink(missing_ok=True)
    return "refuse", ("conformed copy hash mismatch" if sha != st["output_sha256"]
                      else "conformed copy without the rules marker")


def _finish(ctx, main, arch, st, state_file, sha, event):
    p = Path(main).stat()
    block = {"path": str(arch), "placed_sha256": sha, "placed_size": p.st_size, "placed_mtime_ns": p.st_mtime_ns,
             "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    F._write_json(Path(state_file), dict(st, **{F.ARCHIVE_KEY: block}))
    _log(ctx, event, main, arch, st)


def apply_one(ctx, action, main, arch):
    """Carry out one planned action (under the conformer's output lock). Returns (result, reason)."""
    main, arch = Path(main), Path(arch)
    folder_name = main.parent.name
    _, out_file, state_file = ctx.paths(folder_name, main.name)
    lock = out_file.with_name(out_file.name + ".lock")
    if not F._lock(lock):
        return "refuse", "conformer busy on this file"
    try:
        st = F._read_state(state_file)
        if not _record_ok(st):
            return "refuse", "conform record not current"
        if action == "record":
            if F.sha256_file(main) != st["output_sha256"] or F.sha256_file(arch) != st["sha256"]:
                return "refuse", "archive name taken"
            _finish(ctx, main, arch, st, state_file, st["output_sha256"], "recorded")
            return "recorded", "copy placed, record missing"
        if action == "place":
            if main.exists():
                return "refuse", "main path taken"
            if F.sha256_file(arch) != st["sha256"]:
                return "refuse", "archived original hash mismatch"
            ok, staged = _staged_copy(ctx, out_file, st, arch, main.name)
            if ok != "ok":
                return ok, staged
            try:
                _rename(staged, main)
            finally:
                staged.unlink(missing_ok=True)
            _finish(ctx, main, arch, st, state_file, st["output_sha256"], "placed")
            return "placed", "archived original without its copy"
        # move
        s = main.stat()
        if (s.st_size, s.st_mtime_ns) != (st.get("size"), st.get("mtime_ns")) or time.time() - s.st_mtime < ctx.settle:
            return "refuse", "changed since conformed"
        if F.sha256_file(main) != st["sha256"]:
            return "refuse", "input hash mismatch"
        ok, staged = _staged_copy(ctx, out_file, st, main, main.name)
        if ok != "ok":
            return ok, staged
        try:
            arch.parent.mkdir(parents=True, exist_ok=True)
            _log(ctx, "intent", main, arch, st)
            _rename(main, arch)
            try:
                _rename(staged, main)
            except BaseException:
                try:
                    _rename(arch, main)  # put the original back; the next run tries again
                    _log(ctx, "rolled-back", main, arch, st)
                except BaseException:
                    pass  # the original stays in the archive: the next run places its copy (assess_orphan)
                raise
        finally:
            staged.unlink(missing_ok=True)
        a = arch.stat()
        if (a.st_size, a.st_mtime_ns) != (st.get("size"), st.get("mtime_ns")):
            return "error", "archived original changed size or time"
        _finish(ctx, main, arch, st, state_file, st["output_sha256"], "moved")
        return "moved", "ready"
    finally:
        lock.unlink(missing_ok=True)


def scan(ctx, folders, do_hash, workers):
    """[(action, reason, main path, archive path)] for every donation file of the folders and every orphan."""
    jobs = []
    ctx.main_folders = {Path(f).name: Path(f) for f in folders}
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for e in F.donation_entries(folder):
            jobs.append(("main", e))
        adir = ctx.archive_root / folder.name
        if adir.is_dir():
            for a in F.donation_entries(adir):
                if not (folder / a.name).exists():
                    jobs.append(("orphan", a))

    def one(job):
        kind, p = job
        try:
            if kind == "orphan":
                action, reason, main = assess_orphan(ctx, p)
                return action, reason, main, p
            action, reason = assess(ctx, p, do_hash)
            return action, reason, p, ctx.archive_root / p.parent.name / p.name
        except OSError as exc:
            return "refuse", f"unreadable ({type(exc).__name__})", p, None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(one, jobs))


def pending_moves(folders, ctx=None):
    """Stat only: settled originals with a valid record and no archive block (would be moved), plus archived
    originals without a file at their main path (would get their copy). For scripts/donations_health.py."""
    ctx = ctx or Ctx()
    n, now = 0, time.time()
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for e in F.donation_entries(folder):
            if e.suffix.lower() == ".revlog":
                continue
            st = F._read_state(ctx.paths(folder.name, e.name)[2])
            s = e.stat()
            if (_record_ok(st) and F.ARCHIVE_KEY not in st and now - s.st_mtime >= ctx.settle
                    and (s.st_size, s.st_mtime_ns) == (st.get("size"), st.get("mtime_ns"))):
                n += 1
        adir = ctx.archive_root / folder.name
        if adir.is_dir():
            n += sum(1 for a in F.donation_entries(adir) if not (folder / a.name).exists())
    return n


def run(ctx, folders, apply=False, do_hash=True, workers=4):
    """Plan (and with apply, act). Returns (aggregate counts, per-file rows with names for the local report)."""
    t0 = time.time()
    if apply:
        ctx.archive_root.mkdir(parents=True, exist_ok=True)
        ctx.staging.mkdir(parents=True, exist_ok=True)
        anchor = next((Path(f) for f in folders if Path(f).is_dir()), None)
        if anchor is not None and not (_same_volume(ctx.staging, anchor) and _same_volume(ctx.archive_root, anchor)):
            raise SystemExit("the staging folder and the archive must be on the same drive as the donation folders")
    plan = scan(ctx, folders, do_hash and not apply, workers)  # apply re-hashes inside apply_one
    rows = []
    agg = Counter()
    bytes_moved = 0

    def act(item):
        action, reason, main, arch = item
        if not apply or action not in ("move", "place", "record"):
            return action, reason, main, arch, 0
        size = Path(main).stat().st_size if action == "move" else 0
        try:
            result, why = apply_one(ctx, action, main, arch)
        except Exception as exc:  # noqa: BLE001 (counted; the file stays where it is or is resumed next run)
            result, why = "error", f"{type(exc).__name__}: {exc}"[:200]
        return result, why, main, arch, size if result == "moved" else 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for result, why, main, arch, size in pool.map(act, plan):
            agg[f"{result}: {why}" if result in ("refuse", "error", "keep") else result] += 1
            bytes_moved += size
            rows.append({"result": result, "reason": why, "main": str(main), "archive": str(arch) if arch else None})
    out = {"files": len(plan), "apply": apply, "hashed": do_hash or apply, "counts": dict(sorted(agg.items())),
           "bytes_moved": bytes_moved, "seconds": round(time.time() - t0, 1)}
    return out, rows


def verify(ctx, folders, workers=4):
    """Every state record with an archive block: the archived original hashes to the record's input SHA-256 (size and
    mtime unchanged) and the main-folder file hashes to the placed SHA-256 = output_sha256 and carries the marker."""
    jobs = []
    for folder in folders:
        folder = Path(folder)
        sdir = ctx.state_dir / folder.name
        if not sdir.is_dir():
            continue
        for sf in sdir.glob("*.json"):
            st = F._read_state(sf)
            if isinstance(st.get(F.ARCHIVE_KEY), dict):
                jobs.append((folder / sf.name[:-5], Path(st[F.ARCHIVE_KEY]["path"]), st))

    def one(job):
        main, arch, st = job
        bad = []
        try:
            a = arch.stat()
            if (a.st_size, a.st_mtime_ns) != (st.get("size"), st.get("mtime_ns")):
                bad.append("archived original size or time differs")
            if F.sha256_file(arch) != st.get("sha256"):
                bad.append("archived original hash differs")
        except OSError:
            bad.append("archived original missing")
        try:
            if F.sha256_file(main) != st[F.ARCHIVE_KEY].get("placed_sha256"):
                bad.append("main-folder copy hash differs from placed")
            if st[F.ARCHIVE_KEY].get("placed_sha256") != st.get("output_sha256"):
                bad.append("placed copy differs from output_sha256")
            if not F.has_rules_marker(main):
                bad.append("main-folder copy without the rules marker")
        except OSError:
            bad.append("main-folder copy missing")
        return main, bad

    agg = Counter()
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for main, bad in pool.map(one, jobs):
            agg["ok" if not bad else "bad"] += 1
            for b in bad:
                agg[b] += 1
            if bad:
                rows.append({"main": str(main), "problems": bad})
    return {"archived_records": len(jobs), **dict(agg)}, rows


def _alive(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _take_lock():
    HOME.mkdir(parents=True, exist_ok=True)
    try:
        held = int(LOCK.read_text().strip()) if LOCK.exists() else 0
    except (OSError, ValueError):
        held = 0
    if held and held != os.getpid() and _alive(held):
        return False
    LOCK.write_text(str(os.getpid()))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true", help="move the originals and place the copies (default: dry run)")
    ap.add_argument("--verify", action="store_true", help="re-hash every archived original and placed copy")
    ap.add_argument("--no-hash", action="store_true", help="dry run on stat only")
    ap.add_argument("--quiet", action="store_true", help="one summary line (for the donations watcher)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settle", type=int, default=120)
    ap.add_argument("--folder", action="append", help="main donation folder (default: ARCHIVED_FOLDERS)")
    ap.add_argument("--archive-root", default=str(ARCHIVE_ROOT))
    ap.add_argument("--out", default=str(CONFORMED_ROOT), help="the conformed root (scripts/conform_revlog_only.py)")
    ap.add_argument("--state", default=str(F.STATE), help="the conformer's state dir")
    args = ap.parse_args()
    folders = [Path(f) for f in (args.folder or ARCHIVED_FOLDERS)]
    if any(f.name.startswith("Fushi") for f in folders):
        sys.exit("the Fushi folder is never archived (the Fushi sync writes there)")
    ctx = Ctx(args.archive_root, args.out, args.state, settle=args.settle)
    if args.verify:
        agg, rows = verify(ctx, folders, args.workers)
        REPORT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(agg, indent=1))
        return 0 if agg.get("bad", 0) == 0 else 1
    if args.apply and not _take_lock():
        print("BUSY: another archive run is going on")
        return 0
    try:
        agg, rows = run(ctx, folders, apply=args.apply, do_hash=not args.no_hash, workers=args.workers)
    finally:
        if args.apply and LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()
    REPORT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    c = agg["counts"]
    done = sum(c.get(k, 0) for k in ("moved", "placed", "recorded"))
    errors = sum(v for k, v in c.items() if k.startswith("error"))
    if args.quiet:
        waiting = sum(v for k, v in c.items() if k.startswith("refuse"))
        if done or errors:
            print(f"ARCHIVED {c.get('moved', 0)} originals moved ({agg['bytes_moved'] / 1e9:.2f} GB), "
                  f"{c.get('placed', 0)} copies placed, {c.get('recorded', 0)} recorded, {errors} errors, "
                  f"{waiting} left in place; {agg['seconds']:.0f} s")
        else:
            print(f"UNCHANGED {c.get('keep: copy already placed', 0)} copies in place, {waiting} left in place")
    else:
        print(json.dumps(agg, indent=1))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

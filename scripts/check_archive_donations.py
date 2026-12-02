"""Self-tests of scripts/archive_donations.py and the Collection Archive handling of scripts/conform_revlog_only.py.

Run: python scripts/check_archive_donations.py   (synthetic folders in a temp dir; no real data, about a minute)

Cases: a move (originals in the archive with unchanged bytes and times, verified copies under the same names, a .revlog
left in place, manifest and state records); the conformer recognising a placed copy (never re-conformed, also after
the copy's mtime changed, and an unknown file under an archived name refused); --prune-missing never deleting a copy
whose original sits in the archive; resume after an interruption (between the two renames, before the record, a
failed second rename rolled back, a stale staging file); refusals (input hash mismatch, conformed copy hash mismatch,
not conformed yet, settling, archive name taken); the Fushi folder refused; a new arrival flowing end to end through
conform + archive; and no double counting (the inventory of the conformed folder is unchanged by the move, and equals
the inventory of the main folder).
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive_donations as A  # noqa: E402
import check_revlog_only as C  # noqa: E402
import check_revlog_only_selftest as T  # noqa: E402
import conform_revlog_only as F  # noqa: E402

FAILS = []
OLD = 1_600_000_000


def check(cond, what):
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        FAILS.append(what)


def make_collection(tmp, out, shift, kind):
    """A synthetic donation file; `shift` moves the review ids so each file holds different reviews."""
    db = tmp / f"build-{shift}.sqlite"
    db.unlink(missing_ok=True)
    (T.build_v18 if kind == "v18" else T.build_v11)(db)
    con = sqlite3.connect(db)
    con.execute("update revlog set id = id + ?", (shift * 1_000_000_000,))
    con.commit()
    con.close()
    if kind == "bare":
        shutil.copyfile(db, out)
    else:
        T.package(db, out, kind == "v18", media=False)
    db.unlink()
    os.utime(out, (OLD + shift, OLD + shift))


class Env:
    def __init__(self, tmp):
        self.tmp = tmp
        self.main = tmp / "Dropbox" / "Anki Data"
        self.archive = tmp / "Dropbox" / "Collection Archive"
        self.out = tmp / "conformed"
        self.state = tmp / "state"
        self.main.mkdir(parents=True)
        self.ctx = A.Ctx(self.archive, self.out, self.state, manifest=tmp / "manifest.jsonl", settle=120)

    def conform(self, **kw):
        return F.run([self.main], self.out, workers=1, settle=120, quiet=True, state_dir=self.state,
                     archive_root=self.archive, **kw)

    def archive_run(self, apply=True, do_hash=True):
        agg, _rows = A.run(self.ctx, [self.main], apply=apply, do_hash=do_hash, workers=2)
        return agg["counts"]

    def record(self, name):
        return json.loads((self.state / "Anki Data" / f"{name}.json").read_text(encoding="utf-8"))

    def snapshot(self, folder):
        return {p.name: F.sha256_file(p) for p in sorted(Path(folder).iterdir()) if p.suffix != ".lock"}

    def inventory(self, folder):
        import donations_incremental as inc
        scratch = self.tmp / f"inv-{time.time_ns()}"
        scratch.mkdir()
        try:
            return inc.full_run([folder], scratch, workers=1)["agg"]
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


def times(p):
    s = Path(p).stat()
    return s.st_mtime_ns, round(s.st_birthtime, 3)


def test_move_and_recognise(env):
    print("- move, conformer recognition, prune")
    make_collection(env.tmp, env.main / "a.colpkg", 1, "v18")
    make_collection(env.tmp, env.main / "b.apkg", 2, "v11")
    make_collection(env.tmp, env.main / "c.anki21", 3, "bare")
    make_collection(env.tmp, env.tmp / "inner.colpkg", 4, "v18")
    import zipfile
    with zipfile.ZipFile(env.main / "d.zip", "w") as zf:
        zf.write(env.tmp / "inner.colpkg", "inner.colpkg")
    os.utime(env.main / "d.zip", (OLD + 4, OLD + 4))
    (env.main / "e.revlog").write_bytes(b"\x0a\x00")
    os.utime(env.main / "e.revlog", (OLD + 5, OLD + 5))
    agg = env.conform()
    check(agg["conformed"] == 5 and agg["failed"] == 0, f"five files conformed {agg['conformed']}")
    conformed_before = env.snapshot(env.out / "Anki Data")
    inv_before = env.inventory(env.out / "Anki Data")
    orig = {n: (F.sha256_file(env.main / n), times(env.main / n)) for n in ("a.colpkg", "b.apkg", "c.anki21", "d.zip")}

    dry = env.archive_run(apply=False)
    check(dry.get("move") == 4 and dry.get("keep: revlog upload (stays in place)") == 1, f"dry run plans 4 moves {dry}")
    check(not env.archive.exists() and env.snapshot(env.main)["a.colpkg"] == orig["a.colpkg"][0],
          "dry run touches nothing")
    res = env.archive_run()
    check(res.get("moved") == 4, f"apply moves 4 originals {res}")
    for n, (sha, t) in orig.items():
        rec = env.record(n)
        check(F.sha256_file(env.archive / "Anki Data" / n) == sha == rec["sha256"]
              and times(env.archive / "Anki Data" / n) == t, f"{n}: archived original unchanged (bytes and times)")
        check(F.sha256_file(env.main / n) == rec["output_sha256"] == rec["archive"]["placed_sha256"]
              and times(env.main / n) == t, f"{n}: main-folder copy = output_sha256, original's times")
    check((env.main / "e.revlog").exists() and not (env.archive / "Anki Data" / "e.revlog").exists(),
          ".revlog stays in place")
    lines = [json.loads(x) for x in (env.tmp / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    check(sum(1 for x in lines if x["event"] == "moved") == 4
          and all(x["input_sha256"] and x["output_sha256"] for x in lines), "manifest: 4 moves with both hashes")
    check(not any(env.ctx.staging.iterdir()), "no staging file left")
    check(C.check_dir(env.main)["failed"] == 0, "checker passes the main folder")
    again = env.archive_run()
    check(again.get("keep: copy already placed") == 4 and "moved" not in again, f"second run is a no-op {again}")

    # the conformer: placed copies are not new donations
    agg = env.conform(do_prune=True)
    check(agg["up_to_date"] == 5 and agg["conformed"] == 0 and agg["failed"] == 0,
          f"conformer: placed copies up to date, nothing re-conformed {agg['up_to_date']}/{agg['conformed']}")
    check(env.snapshot(env.out / "Anki Data") == conformed_before, "conformed folder unchanged")
    check(F.pending([env.main], env.out, state_dir=env.state, archive_root=env.archive) == 0, "nothing pending")
    check(A.pending_moves([env.main], env.ctx) == 0, "no move pending")
    rec_a = env.record("a.colpkg")
    os.utime(env.main / "a.colpkg", (OLD + 99, OLD + 99))  # e.g. a sync client touched the copy
    agg = env.conform()
    rec_a2 = env.record("a.colpkg")
    check(agg["conformed"] == 0 and agg["up_to_date"] == 5 and rec_a2["sha256"] == rec_a["sha256"]
          and rec_a2["archive"]["placed_mtime_ns"] == (OLD + 99) * 10**9,
          "a copy whose mtime changed is recognised by hash + marker, record keeps the original's hash")
    os.utime(env.main / "a.colpkg", ns=(orig["a.colpkg"][1][0], orig["a.colpkg"][1][0]))
    agg = env.conform()  # back to the original mtime: recognised again by hash, placement updated
    check(agg["conformed"] == 0, "restored mtime recognised")
    check(env.inventory(env.out / "Anki Data") == inv_before, "inventory of the conformed folder unchanged by the move")
    check(env.inventory(env.main) == inv_before, "inventory of the main folder equals the conformed folder's")

    # an unknown file under an archived name is never conformed (the record keeps the original's hash)
    saved = (env.main / "b.apkg").read_bytes()
    st = (env.main / "b.apkg").stat()
    (env.main / "b.apkg").write_bytes(b"something else entirely")
    os.utime(env.main / "b.apkg", (OLD, OLD))
    rec_b = env.record("b.apkg")
    agg = env.conform()
    check(agg["failed"] == 1 and agg["errors"].get("ArchivedNameReused") == 1 and env.record("b.apkg") == rec_b,
          "unknown file under an archived name: refused, record untouched")
    check(env.archive_run().get("refuse: unknown file under an archived name") == 1, "archive step refuses it too")
    (env.main / "b.apkg").write_bytes(saved)
    os.utime(env.main / "b.apkg", ns=(st.st_atime_ns, st.st_mtime_ns))

    # --prune-missing: a copy whose original sits in the archive is never pruned, even without the main-folder copy
    hold = env.tmp / "held-copy"
    os.rename(env.main / "c.anki21", hold)
    agg = env.conform(do_prune=True, prune_missing=True)
    check(agg.get("pruned") == 0 and (env.out / "Anki Data" / "c.anki21").exists()
          and (env.state / "Anki Data" / "c.anki21.json").exists(),
          "--prune-missing keeps the copy and record of an archived original")
    os.rename(hold, env.main / "c.anki21")
    return inv_before


def test_resume(env):
    print("- resume after interruptions")
    for k, n in enumerate(("f.colpkg", "g.colpkg", "h.colpkg"), 10):
        make_collection(env.tmp, env.main / n, k, "v18")
    env.conform()
    # (a) interrupted between the two renames: the original is in the archive, nothing at its main path
    os.rename(env.main / "f.colpkg", env.archive / "Anki Data" / "f.colpkg")
    check(A.pending_moves([env.main], env.ctx) >= 1, "orphan counted as pending")
    # (b) interrupted before the record: both renames done, no archive block
    os.rename(env.main / "g.colpkg", env.archive / "Anki Data" / "g.colpkg")
    shutil.copyfile(env.out / "Anki Data" / "g.colpkg", env.main / "g.colpkg")
    F.copy_file_times(env.archive / "Anki Data" / "g.colpkg", env.main / "g.colpkg")
    # (c) a stale staging file from a killed run
    env.ctx.staging.mkdir(parents=True, exist_ok=True)
    (env.ctx.staging / "dead.staging").write_bytes(b"partial")
    # (d) the second rename fails: the original is put back
    real = A._rename
    calls = {"n": 0}

    def flaky(src, dst, tries=5):
        if Path(src).parent == env.ctx.staging and Path(dst).name == "h.colpkg" and calls["n"] == 0:
            calls["n"] += 1
            raise PermissionError("simulated lock")
        return real(src, dst, tries)

    A._rename = flaky
    try:
        res = env.archive_run()
    finally:
        A._rename = real
    check(res.get("placed") == 1 and res.get("recorded") == 1, f"orphan placed, missing record written {res}")
    check(sum(v for k, v in res.items() if k.startswith("error")) == 1 and (env.main / "h.colpkg").exists()
          and not (env.archive / "Anki Data" / "h.colpkg").exists()
          and F.sha256_file(env.main / "h.colpkg") == env.record("h.colpkg")["sha256"],
          "failed second rename: original rolled back to its place, unchanged")
    for n in ("f.colpkg", "g.colpkg"):
        rec = env.record(n)
        check(F.sha256_file(env.main / n) == rec["output_sha256"] and "archive" in rec
              and F.sha256_file(env.archive / "Anki Data" / n) == rec["sha256"], f"{n}: resumed to the final state")
    res = env.archive_run()
    check(res.get("moved") == 1, "the rolled-back file moves on the next run")
    check(set(p.name for p in env.ctx.staging.iterdir()) == {"dead.staging"}, "only the stale staging file remains")
    agg = env.conform()
    check(agg["conformed"] == 0 and agg["failed"] == 0, "conformer: resumed copies recognised")


def test_refusals(env):
    print("- refusals")
    for k, n in enumerate(("i.colpkg", "j.colpkg", "k.colpkg"), 20):
        make_collection(env.tmp, env.main / n, k, "v18")
    env.conform()
    # input hash mismatch: same size and mtime as the record, different bytes
    p = env.main / "i.colpkg"
    st = p.stat()
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    # conformed copy hash mismatch: the copy changed after its record was written (same size)
    q = env.out / "Anki Data" / "j.colpkg"
    qs = q.stat()
    qdata = bytearray(q.read_bytes())
    qdata[-1] ^= 1
    q.write_bytes(bytes(qdata))
    os.utime(q, ns=(qs.st_atime_ns, qs.st_mtime_ns))
    # archive name taken by another file
    (env.archive / "Anki Data" / "k.colpkg").write_bytes(b"another file")
    # not conformed yet / settling
    make_collection(env.tmp, env.main / "l.colpkg", 23, "v18")
    (env.state / "Anki Data" / "l.colpkg.json").unlink(missing_ok=True)
    make_collection(env.tmp, env.main / "m.colpkg", 24, "v18")
    os.utime(env.main / "m.colpkg", None)  # just arrived
    dry = env.archive_run(apply=False)
    check(dry.get("refuse: input hash mismatch") == 1, "dry run: input hash mismatch refused")
    res = env.archive_run()
    check(res.get("refuse: input hash mismatch") == 1 and p.exists()
          and not (env.archive / "Anki Data" / "i.colpkg").exists(), "apply: input hash mismatch left in place")
    check(res.get("refuse: conformed copy hash mismatch") == 1 and (env.main / "j.colpkg").exists()
          and not (env.archive / "Anki Data" / "j.colpkg").exists(), "conformed copy hash mismatch left in place")
    check(res.get("refuse: archive name taken") == 1
          and (env.archive / "Anki Data" / "k.colpkg").read_bytes() == b"another file",
          "archive name taken: nothing overwritten")
    check(res.get("refuse: not conformed yet", 0) == 2, f"unconformed and settling files wait {res}")
    check("moved" not in res and not any(env.ctx.staging.glob("*-*")), "nothing moved")
    # clean up for the next test: restore the copy, remove the blockers
    q.write_bytes(bytes(qdata[:-1] + bytes([qdata[-1] ^ 1])))
    os.utime(q, ns=(qs.st_atime_ns, qs.st_mtime_ns))
    for n in ("i.colpkg", "k.colpkg", "l.colpkg", "m.colpkg"):
        (env.main / n).unlink()
    (env.archive / "Anki Data" / "k.colpkg").unlink()
    env.conform(do_prune=True, prune_missing=True)
    r = subprocess.run([sys.executable, str(Path(A.__file__)), "--folder", str(env.tmp / "Fushi Collections")],
                       capture_output=True, text=True)
    check(r.returncode != 0 and "Fushi" in r.stderr, "the Fushi folder is refused")


def test_new_arrival(env):
    print("- new arrival end to end, no double counting")
    env.archive_run()  # j.colpkg (copy restored) moves now
    inv0 = env.inventory(env.out / "Anki Data")
    make_collection(env.tmp, env.main / "n.colpkg", 30, "v18")
    os.utime(env.main / "n.colpkg", None)  # still settling: neither conformed nor moved
    agg, res = env.conform(), env.archive_run()
    check(agg["settling"] == 1 and "moved" not in res, "a settling arrival waits")
    os.utime(env.main / "n.colpkg", (OLD + 30, OLD + 30))
    agg, res = env.conform(), env.archive_run()
    check(agg["conformed"] == 1 and res.get("moved") == 1, f"settled arrival conformed and moved {res}")
    rec = env.record("n.colpkg")
    check(F.sha256_file(env.main / "n.colpkg") == rec["output_sha256"]
          and F.sha256_file(env.archive / "Anki Data" / "n.colpkg") == rec["sha256"], "arrival: copy placed, original archived")
    agg, res = env.conform(do_prune=True), env.archive_run()
    check(agg["conformed"] == 0 and "moved" not in res and agg.get("pruned") == 0, "next cycle changes nothing")
    inv1 = env.inventory(env.out / "Anki Data")
    check(inv1["collections"] == inv0["collections"] + 1 and inv1["reviews_raw_sum"] > inv0["reviews_raw_sum"],
          "the arrival counts once")
    check(env.inventory(env.main) == inv1, "main folder and conformed folder give the same inventory")
    names = {p.name for p in (env.out / "Anki Data").iterdir() if p.suffix != ".lock"}
    check(names == {p.name for p in env.main.iterdir()}, "one conformed copy per name, no duplicates")
    v = A.verify(env.ctx, [env.main])[0]
    check(v.get("bad", 0) == 0 and v["ok"] == v["archived_records"], f"--verify passes {v}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="archive-donations-selftest-"))
    try:
        env = Env(tmp)
        test_move_and_recognise(env)
        test_resume(env)
        test_refusals(env)
        test_new_arrival(env)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'FAILED' if FAILS else 'PASSED'}: {len(FAILS)} failures")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

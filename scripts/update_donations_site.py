"""Refresh the data campaign page from the donation folders and push it (run by scripts/donations_watcher.py).

Steps: fast-forward main, refresh the consents copy (scripts/refresh_consents.py, at most hourly), refresh incrementally (publish_donations_page.py: reads only new files, adds history points
when 5+ new donors arrived), then commit ONLY pages/data/donations.json and donations-history.json if they changed,
merge origin/main and push. A stats commit left unpushed by an earlier failure is pushed too. Prints one line.

--force recomputes donations.json at the last point (after a change to the inventory's rules); --rebuild-history
recomputes every history point from the first day.

Exit codes: 0 = nothing to do or pushed; 1 = failure (message printed; nothing half-committed is pushed).
The donation folders it reads are the revlog-only copies (publish_donations_page.DEFAULT_FOLDERS, written by
scripts/conform_revlog_only.py), read-only here; extracted collections go to a temp folder that the publisher deletes.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = REPO / ".venv" / "Scripts" / "python.exe"
DATA = "pages/data/donations.json"
HIST = "pages/data/donations-history.json"
IDENT = ["-c", "user.name=Jonathan Schoreels", "-c", "user.email=jonathan.schoreels@gmail.com"]


def git(*args, check=True):
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:300]}")
    return r.stdout.strip()


LOCK = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "anki-rwkv-donations" / "update.lock"


def _alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    # one refresh at a time: the watcher, the health check and manual runs share the inventory's scratch folder
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        held = int(LOCK.read_text().strip()) if LOCK.exists() else 0
    except ValueError:
        held = 0
    if held and held != os.getpid() and _alive(held):
        print(f"BUSY: another refresh is running (pid {held})")
        return 0
    LOCK.write_text(str(os.getpid()))
    try:
        return _main()
    finally:
        if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()


def _main():
    try:
        if git("branch", "--show-current") != "main":
            print("FAIL: the anki-rwkv checkout is not on main")
            return 1
        git("fetch", "-q")
        git("merge", "-q", "--ff-only", "origin/main", check=False)
        force = [a for a in sys.argv[1:] if a in ("--force", "--rebuild-history")]
        # the Worker's consents (read-only SELECT, at most hourly; a failure keeps the last file): the page's dataset
        # milestones follow them without waiting for a new history point
        try:
            subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "refresh_consents.py")], cwd=REPO,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        except Exception:  # noqa: BLE001 - never blocks the refresh
            pass
        pub =subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "publish_donations_page.py"), *force], cwd=REPO,
                             capture_output=True, text=True, encoding="utf-8")
        if pub.returncode:
            print("FAIL: publish_donations_page.py: " + (pub.stderr or pub.stdout).strip()[-300:])
            return 1
        check = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "publish_donations_page.py"), "--check"],
                               cwd=REPO, capture_output=True, text=True, encoding="utf-8")
        # "the folder changed since the json was written" only means new uploads arrived during the inventory run:
        # the json is still valid for the files it saw, so publish it and let the next cycle catch up
        problems = [l for l in check.stdout.strip().splitlines() if l and "folder changed" not in l
                    and "up to date" not in l]
        if check.returncode and problems:
            print("FAIL: privacy/consistency check: " + " | ".join(problems)[-300:])
            return 1
        if not git("status", "--porcelain", "--", DATA, HIST):
            if git("log", "--oneline", "origin/main..HEAD", "--", DATA, HIST):  # committed earlier, push failed
                git("merge", "-q", "origin/main")
                git("push", "-q", "origin", "main")
                print(f"PUSHED {git('rev-parse', '--short', 'HEAD')}: stats committed earlier")
                return 0
            print("UNCHANGED: " + (pub.stdout.strip().splitlines() or ["(no output)"])[-1])
            return 0
        git(*IDENT, "commit", "-q", "-m",
            "Pages: data campaign stats refreshed\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
            "--", DATA, HIST)
        git("fetch", "-q")
        git("merge", "-q", "origin/main")
        git("push", "-q", "origin", "main")
        print(f"PUSHED {git('rev-parse', '--short', 'HEAD')}: " + pub.stdout.strip().splitlines()[-1])
        return 0
    except Exception as exc:  # noqa: BLE001 - report one line and stop
        print(f"FAIL: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

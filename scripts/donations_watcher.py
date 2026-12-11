"""Watch the donation folders and refresh the data campaign page when it changes (replaces the 4-hour schedule).

Every --interval seconds (default 60) it stats the files of every original donation folder (publish_donations_page.
ORIGINAL_FOLDERS: names, sizes, mtimes; no file is opened). When that fingerprint changed since the last refresh, and
in any case every --period seconds (300; 120 while files wait to settle), it first conforms new or changed files to
revlog-only copies (scripts/conform_revlog_only.py --prune: removes the copies of withdrawn files too; the inventory
reads only the copies, publish_donations_page.DEFAULT_FOLDERS), then moves each newly conformed original of the three
non-Fushi folders into the Collection Archive and puts its verified copy under its name (scripts/archive_donations.py
--apply; the conformer recognises those copies and never treats them as new donations), then runs
scripts/update_donations_site.py:
the refresh reads only the new or changed files that have not changed for 2 minutes (a file still being written waits
for the next cycle; scripts/donations_incremental.py), adds history points when 5+ new donors arrived, commits only
the aggregate json files and pushes.
On failure (e.g. a git lock while another commit runs) it retries on a later cycle with a growing back-off.
The refresh first renews the consents copy (scripts/refresh_consents.py, at most hourly); each attempt that failed is
logged as "consents: stale since <time of the last good copy>: <reason>", and the first success after a failure too.
Every 30 minutes it syncs the Fushi donation feed (scripts/fetch_fushi_batch.py; private URL kept outside the repo).
Every 10 minutes it also runs scripts/donations_health.py, which compares the LIVE page with the folders and fixes
what is stale: a failed deploy (fresh deploy of main), stats written but not pushed, or stats older than the folders.

Single instance: a lock file holds the watcher's pid; a second start exits. Log: %LOCALAPPDATA%/anki-rwkv-donations/
watcher.log (outside the repository, aggregate lines only). Stop: create the file STOP next to the log, or kill
the pid in watcher.pid.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from publish_donations_page import ORIGINAL_FOLDERS, fingerprint, read_state  # noqa: E402

PY = REPO / ".venv" / "Scripts" / "python.exe"
HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "anki-rwkv-donations"
LOG, PID, STOP = HOME / "watcher.log", HOME / "watcher.pid", HOME / "STOP"


def log(msg):
    HOME.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def consents_note(seen):
    """One log line per new attempt of scripts/refresh_consents.py (its stamp consents-refresh.json, written by the
    refresh at most hourly): every failure as "consents stale since <time of consents.json>", and the first success
    after a start or a failure. Returns the stamp's time, to pass back as `seen` next cycle."""
    try:
        stamp = json.loads((HOME / "consents-refresh.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return seen
    unix, result = stamp.get("unix"), str(stamp.get("result", ""))
    if unix == seen.get("unix") or result in ("STARTED", "") or result.startswith("SKIPPED"):
        return seen
    if result.startswith("FAIL"):
        try:
            since = datetime.fromtimestamp((HOME / "consents.json").stat().st_mtime)
            age = f"{since:%Y-%m-%d %H:%M} ({(time.time() - since.timestamp()) / 3600:.0f} h ago)"
        except OSError:
            age = "ever (no consents.json)"
        log(f"consents: stale since {age}: {result[:300]}")
    elif seen.get("failed", True):
        log(f"consents: {result[:200]}")
    return {"unix": unix, "failed": result.startswith("FAIL")}


def pid_alive(pid):
    if pid <= 0:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", action="append", help="original donation folder (repeatable; default: "
                                                      "ORIGINAL_FOLDERS)")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--period", type=int, default=300, help="refresh at least this often (seconds)")
    args = ap.parse_args()
    folders = [Path(f) for f in (args.folder or ORIGINAL_FOLDERS)]
    HOME.mkdir(parents=True, exist_ok=True)
    if PID.exists():
        try:
            old = int(PID.read_text().strip())
        except ValueError:
            old = 0
        if old != os.getpid() and pid_alive(old):
            print(f"watcher already running (pid {old})")
            return 0
    PID.write_text(str(os.getpid()))
    STOP.unlink(missing_ok=True)
    log(f"start pid {os.getpid()} folders {len(folders)} interval {args.interval}s period {args.period}s "
        "(incremental refresh)")
    last_ok_fp, next_refresh, backoff_until, fails = None, 0.0, 0.0, 0
    next_deploy_check = 0.0
    next_fushi_sync = 0.0
    consents_seen = {}
    try:
        while not STOP.exists():
            try:
                fp = fingerprint(folders)
            except Exception as exc:  # noqa: BLE001 - folder briefly unavailable (Dropbox, drive sleep)
                log(f"fingerprint failed: {exc}")
                time.sleep(args.interval)
                continue
            now = time.time()
            if now >= next_fushi_sync:
                # every 30 minutes (and first): sync the Fushi donation feed (304 when unchanged); new files land in
                # the Fushi folder and the refresh below picks them up
                next_fushi_sync = now + 1800
                fs = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "fetch_fushi_batch.py")], cwd=REPO,
                                    capture_output=True, text=True, encoding="utf-8")
                last = (fs.stdout.strip().splitlines() or ["(no output)"])[-1]
                if not last.startswith("UNCHANGED"):
                    log("fushi feed: " + last)
                try:
                    fp = fingerprint(folders)
                except Exception:  # noqa: BLE001 - keep the cycle's first fingerprint
                    pass
            if (fp != last_ok_fp or now >= next_refresh) and now >= backoff_until:
                t0 = time.time()
                # revlog-only copies first (new arrivals, changed Fushi exports, withdrawn donors), then the refresh
                c = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "conform_revlog_only.py"), "--prune",
                                    "--workers", "2", "--quiet", *[str(f) for f in folders]], cwd=REPO,
                                   capture_output=True, text=True, encoding="utf-8")
                cline = (c.stdout.strip().splitlines() or [f"(no output) {c.stderr.strip()[-200:]}"])[-1]
                if not cline.startswith("UNCHANGED"):
                    log(f"conform: {cline}")
                # then, in the three non-Fushi folders, move each newly conformed original into the Collection
                # Archive and put its verified copy under its name (user 12-02; files still settling wait)
                a = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "archive_donations.py"), "--apply",
                                    "--quiet", "--workers", "2"], cwd=REPO, capture_output=True, text=True,
                                   encoding="utf-8")
                aline = (a.stdout.strip().splitlines() or [f"(no output) {a.stderr.strip()[-200:]}"])[-1]
                if a.returncode or not aline.startswith("UNCHANGED"):
                    log(f"archive: {aline}")
                r = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "update_donations_site.py")],
                                   cwd=REPO, capture_output=True, text=True, encoding="utf-8")
                line = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
                consents_seen = consents_note(consents_seen)
                waiting = read_state().get("files_waiting", 0)
                next_refresh = time.time() + (120 if waiting else args.period)
                if not line.startswith("UNCHANGED") or time.time() - t0 > 60:
                    log(f"{line} [{time.time() - t0:.0f} s]")
                if r.returncode or line.startswith("FAIL"):
                    fails += 1
                    backoff_until = now + min(3600, 120 * 2 ** min(fails, 5))
                else:
                    fails = 0
                    last_ok_fp = fp
            if now >= next_deploy_check:
                # every 10 minutes: if GitHub's last site deploy failed (transient artifact errors), deploy main afresh
                next_deploy_check = now + 600
                # self-healing: compare the LIVE page with the folders; re-deploy, refresh or push what is stale
                d = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / "donations_health.py")], cwd=REPO,
                                   capture_output=True, text=True, encoding="utf-8")
                line = (d.stdout.strip().splitlines() or ["(no output)"])[-1]
                if not line.startswith("OK"):
                    log("health: " + line)
            time.sleep(args.interval)
        log("stop file found: exit")
    finally:
        if PID.exists() and PID.read_text().strip() == str(os.getpid()):
            PID.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())

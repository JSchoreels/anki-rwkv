"""Self-healing check for the data campaign page: compare the LIVE site with the donation folders and fix what is stale.

Run by the donations watcher every 10 minutes (and by the hourly session check). One line of output:
  OK        the live page matches the folders (or a refresh is already in progress), nothing to do
  FIXED ... a problem was found and the listed actions were taken
  FAIL  ... a problem remains after the actions (the reason is printed; the next run tries again)

Checks, in order:
0. the original folders vs the revlog-only copies the inventory reads (scripts/conform_revlog_only.py): settled files
   not conformed yet, or copies of withdrawn files -> run the conformer (--prune); then conformed originals of the
   three non-Fushi folders not yet moved into the Collection Archive -> scripts/archive_donations.py --apply;
1. the live donations.json (GitHub Pages) vs main: if main is newer but the newest deploy failed, dispatch a fresh
   deploy of main (scripts/ensure_pages_deployed.py; never a re-run of an old run);
2. the folders vs the last refresh (refresh-state.json, written by every refresh): if the folders changed more than
   STALE_MIN minutes ago and no refresh ran since, run scripts/update_donations_site.py (incremental refresh +
   privacy check + commit + push). The published fingerprint only covers the files before the last history point
   (points need 5+ new donors), so it is not compared with the folders;
3. stats written but not committed, or committed but not pushed (a failed push), are pushed by the same script;
4. the donor counts of the page, the upload names and the two Hugging Face datasets agree (scripts/check_donor_counts.py):
   reported only, never fixed here.
Never edits code, never deletes donations, never force-pushes.
"""

import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from publish_donations_page import (ARCHIVE_ROOT, ARCHIVED_FOLDERS, CONFORMED_ROOT, DEFAULT_FOLDERS,  # noqa: E402
                                    ORIGINAL_FOLDERS, OUT, fingerprint, folder_files, read_state)

PY = REPO / ".venv" / "Scripts" / "python.exe"
LIVE = "https://jschoreels.github.io/anki-rwkv/data/donations.json"
DATA, HIST = "pages/data/donations.json", "pages/data/donations-history.json"
STALE_MIN = 20  # minutes the folders may differ from the live page before we act (uploads settle, inventory runs)


def live_doc():
    req = urllib.request.Request(f"{LIVE}?t={int(time.time())}", headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def run(script, *args):
    r = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / script), *args], cwd=REPO, capture_output=True,
                       text=True, encoding="utf-8")
    return r.returncode, (r.stdout.strip().splitlines() or ["(no output)"])[-1]


def main():
    actions, problems = [], []
    try:
        live = live_doc()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL live page unreadable: {exc}")
        return 1
    # 0. revlog-only copies behind the originals (the watcher normally conforms right before each refresh)
    import conform_revlog_only as conform
    behind = conform.pending(ORIGINAL_FOLDERS, CONFORMED_ROOT, archive_root=ARCHIVE_ROOT)
    if behind:
        code, line = run("conform_revlog_only.py", "--prune", "--workers", "2", "--quiet")
        if code or not line.startswith(("CONFORMED", "UNCHANGED")):
            problems.append("conform: " + line[:200])
        elif line.startswith("CONFORMED"):
            actions.append(f"{behind} files behind the originals conformed: " + line[:120])
    # 0b. conformed originals not yet moved into the Collection Archive (scripts/archive_donations.py, user 12-02)
    import archive_donations
    unmoved = archive_donations.pending_moves(ARCHIVED_FOLDERS)
    if unmoved:
        code, line = run("archive_donations.py", "--apply", "--quiet", "--workers", "2")
        if code or not line.startswith(("ARCHIVED", "UNCHANGED", "BUSY")):
            problems.append("archive: " + line[:200])
        elif line.startswith("ARCHIVED"):
            actions.append(f"{unmoved} originals archived: " + line[:120])
    folders = [Path(f) for f in DEFAULT_FOLDERS]
    fp_now = fingerprint(folders)
    newest_change = max((e.stat().st_mtime for e in folder_files(folders)), default=0)
    age_min = (time.time() - newest_change) / 60
    local = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    live_fp, local_fp = live.get("source_fingerprint"), local.get("source_fingerprint")

    # 1. deploy: main has newer data than the live site -> make sure a deploy of main succeeds
    if local_fp and live_fp != local_fp:
        code, line = run("ensure_pages_deployed.py")
        if line.startswith("DISPATCHED"):
            actions.append("fresh deploy of main dispatched")
        elif line.startswith("FAIL"):
            problems.append("deploy check: " + line)

    # 2. stale data: the folders changed and settled, but no refresh has looked at them since (watcher stuck)
    state = read_state()
    state_age_min = (time.time() - state.get("unix", 0)) / 60
    unsaved = subprocess.run(["git", "status", "--porcelain", "--", DATA, HIST], cwd=REPO, capture_output=True,
                             text=True).stdout.strip()
    unpushed = subprocess.run(["git", "log", "--oneline", "origin/main..HEAD", "--", DATA, HIST], cwd=REPO,
                              capture_output=True, text=True).stdout.strip()
    if fp_now != state.get("folders_fp") and age_min >= STALE_MIN and state_age_min >= STALE_MIN:
        code, line = run("update_donations_site.py")
        if line.startswith("BUSY"):
            pass  # a refresh is already running
        elif line.startswith(("PUSHED", "UNCHANGED")):
            actions.append("stats refreshed: " + line[:120])
        else:
            problems.append("refresh: " + line[:200])
    # 3. written locally but never committed or pushed (e.g. a failed check or push) -> the update script pushes it
    elif unsaved or unpushed:
        code, line = run("update_donations_site.py")
        if line.startswith("PUSHED"):
            actions.append("pushed stats that were written but not pushed")
        elif not line.startswith(("UNCHANGED", "BUSY")):
            problems.append("push: " + line[:200])

    # 4. the published donor counts agree with each other
    code, line = run("check_donor_counts.py")
    if code:
        problems.append(line[:400])

    stamp = datetime.now().strftime("%m-%d %H:%M")
    if problems:
        print(f"FAIL {stamp}: " + "; ".join(problems + actions))
        return 1
    if actions:
        print(f"FIXED {stamp}: " + "; ".join(actions))
        return 0
    if local_fp and live_fp != local_fp:
        print(f"OK {stamp}: newer stats ({local.get('inventory_run')}) are on main, deploy in progress "
              f"(live still {live.get('inventory_run')})")
    else:
        print(f"OK {stamp}: live page up to date (inventory {live.get('inventory_run')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

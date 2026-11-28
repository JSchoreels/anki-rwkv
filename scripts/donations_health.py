"""Self-healing check for the data campaign page: compare the LIVE site with the donation folders and fix what is stale.

Run by the donations watcher every 10 minutes (and by the hourly session check). One line of output:
  OK        the live page matches the folders (or a refresh is already in progress), nothing to do
  FIXED ... a problem was found and the listed actions were taken
  FAIL  ... a problem remains after the actions (the reason is printed; the next run tries again)

Checks, in order:
1. the live donations.json (GitHub Pages) vs main: if main is newer but the newest deploy failed, dispatch a fresh
   deploy of main (scripts/ensure_pages_deployed.py; never a re-run of an old run);
2. the folders' fingerprint vs the one published: if the folders changed more than STALE_MIN minutes ago and the live
   page still shows the old state, run scripts/update_donations_site.py (inventory + privacy check + commit + push);
3. a local donations.json that was written but never committed (a failed push) is pushed by the same update script.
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
from publish_donations_page import DEFAULT_FOLDERS, OUT, fingerprint, folder_files  # noqa: E402

PY = REPO / ".venv" / "Scripts" / "python.exe"
LIVE = "https://jschoreels.github.io/anki-rwkv/data/donations.json"
STALE_MIN = 20  # minutes the folders may differ from the live page before we act (uploads settle, inventory runs)


def live_doc():
    req = urllib.request.Request(f"{LIVE}?t={int(time.time())}", headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def run(script):
    r = subprocess.run([str(PY), "-X", "utf8", str(REPO / "scripts" / script)], cwd=REPO, capture_output=True,
                       text=True, encoding="utf-8")
    return r.returncode, (r.stdout.strip().splitlines() or ["(no output)"])[-1]


def main():
    actions, problems = [], []
    try:
        live = live_doc()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL live page unreadable: {exc}")
        return 1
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

    # 2. stale data: folders changed and settled, but neither local nor live reflects it
    if fp_now != live_fp and age_min >= STALE_MIN and fp_now != local_fp:
        code, line = run("update_donations_site.py")
        if line.startswith("BUSY"):
            pass  # a refresh is already running
        elif line.startswith(("PUSHED", "UNCHANGED")):
            actions.append("stats refreshed: " + line[:120])
        else:
            problems.append("refresh: " + line[:200])
    # 3. written locally but never pushed (e.g. a failed check or push) -> the update script commits and pushes it
    elif local_fp and local_fp != live_fp and local_fp == fp_now:
        code, line = run("update_donations_site.py")
        if line.startswith("PUSHED"):
            actions.append("pushed stats that were written but not committed")
        elif not line.startswith(("UNCHANGED", "BUSY")):
            problems.append("push: " + line[:200])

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

"""Refresh the local copy of the donation Worker's consents table (read-only), at most once an hour.

usage: refresh_consents.py [--out FILE] [--min-interval-s 3600] [--force]

Runs, from donation-worker/, the read-only SELECT of donation-worker/README.md:
  npx wrangler@4 d1 execute anki-rwkv-donations-log --remote --json --command "select collection_id, public_sharing,
  recorded_at, text_version, destination from consents"
writes stdout to a temp file next to --out (default %LOCALAPPDATA%/anki-rwkv-donations/consents.json, outside the
repository), checks it with scripts/dx_consent.py's reader (every row with CONSENT_COLUMNS, wrangler success) and
only then renames it over --out. Any failure (wrangler not signed in, network, malformed output) keeps the last file.
Attempts are throttled by a stamp file (consents-refresh.json next to --out: time and result only, no rows), so a
failing wrangler is retried at most once per interval too. Run by scripts/update_donations_site.py before each
refresh. Prints one line (counts only).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dx_consent as dc  # noqa: E402

WORKER = HERE.parent / "donation-worker"
QUERY = "select " + ", ".join(dc.CONSENT_COLUMNS) + " from consents"  # SELECT only: never writes to D1
CMD = ["wrangler@4", "d1", "execute", "anki-rwkv-donations-log", "--remote", "--json", "--command", QUERY]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(dc.DEFAULT_CONSENTS))
    ap.add_argument("--min-interval-s", type=float, default=3600)
    ap.add_argument("--timeout-s", type=float, default=180)
    ap.add_argument("--force", action="store_true", help="ignore the hourly throttle")
    args = ap.parse_args()
    out = Path(args.out)
    stamp = out.with_name("consents-refresh.json")
    try:
        last = json.loads(stamp.read_text(encoding="utf-8")).get("unix", 0)
    except (OSError, ValueError):
        last = 0
    if not args.force and time.time() - last < args.min_interval_s:
        print(f"SKIPPED: last attempt {int((time.time() - last) / 60)} min ago")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)

    def done(result, code):
        stamp.write_text(json.dumps({"unix": time.time(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "result": result}), encoding="utf-8")
        print(result)
        return code

    done("STARTED", 0)  # the attempt counts for the throttle even if this process is killed
    npx = shutil.which("npx")
    if not npx:
        return done("FAIL: npx not found; the last consents file is kept", 1)
    tmp = out.with_name(f"{out.name}.tmp{os.getpid()}")
    err = out.with_name(f"{out.name}.err{os.getpid()}")

    def why():
        """The end of wrangler's stderr for the stamp (local diagnostics; e-mail addresses removed)."""
        try:
            text = " ".join(err.read_text(encoding="utf-8", errors="replace").split())
        except OSError:
            return ""
        return re.sub(r"\S+@\S+", "<email>", text)[-300:]

    try:
        # --no: never install or prompt (a prompt would wait forever); --prefer-offline: the cached wrangler 4.
        # stdin closed and stdout/stderr to files, so no grandchild can hold a pipe of ours; a timeout kills the whole tree.
        with open(tmp, "wb") as f, open(err, "wb") as e:
            proc = subprocess.Popen([npx, "--no", "--prefer-offline", *CMD], cwd=WORKER, stdin=subprocess.DEVNULL,
                                    stdout=f, stderr=e)
            try:
                code = proc.wait(timeout=args.timeout_s)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                return done("FAIL: wrangler timed out; the last consents file is kept", 1)
        if code:
            return done(f"FAIL: wrangler exit {code}; the last consents file is kept. stderr: {why()}", 1)
        try:
            rows = dc.load_consents(tmp)
        except SystemExit as exc:
            return done(f"FAIL: unexpected output ({str(exc)[:120]}); the last consents file is kept", 1)
        except ValueError:
            return done("FAIL: output is not JSON; the last consents file is kept", 1)
        if not rows:
            return done("FAIL: no rows; the last consents file is kept", 1)
        os.replace(tmp, out)
        return done(f"REFRESHED: {len(rows)} consents rows", 0)
    except OSError as exc:
        return done(f"FAIL: {type(exc).__name__}; the last consents file is kept", 1)
    finally:
        for _ in range(10):  # a killed child may hold the file for a moment
            try:
                tmp.unlink(missing_ok=True)
                err.unlink(missing_ok=True)
                break
            except OSError:
                time.sleep(0.5)


def kill_tree(proc):
    """npx.cmd -> node: killing the cmd alone would leave node running (Windows)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.kill()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


if __name__ == "__main__":
    sys.exit(main())

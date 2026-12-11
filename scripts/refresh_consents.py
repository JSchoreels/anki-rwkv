"""Refresh the local copy of the donation Worker's consents table (read-only), at most once an hour.

usage: refresh_consents.py [--out FILE] [--min-interval-s 3600] [--force]

Runs, from donation-worker/, the read-only SELECT of donation-worker/README.md with donation-worker's pinned wrangler
(node node_modules/wrangler/bin/wrangler.js; `npm ci` there installs it) and, on Windows, XDG_CONFIG_HOME=%USERPROFILE%
/.config (ANKI_RWKV_WRANGLER_XDG), the one wrangler login shared by the watcher, shells and agents:
  wrangler d1 execute anki-rwkv-donations-log --remote --json --command "select collection_id, public_sharing,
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
WRANGLER_JS = WORKER / "node_modules" / "wrangler" / "bin" / "wrangler.js"
# one wrangler login for every process on this PC, outside AppData (see wrangler_cmd); env var to move it
WRANGLER_XDG = Path(os.environ.get("ANKI_RWKV_WRANGLER_XDG") or Path.home() / ".config")
CMD = ["wrangler", "d1", "execute", "anki-rwkv-donations-log", "--remote", "--json", "--command", QUERY]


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
                                     "result": result, "runner": runner()}), encoding="utf-8")
        print(result)
        return code

    done("STARTED", 0)  # the attempt counts for the throttle even if this process is killed
    cmd = wrangler_cmd()
    if not cmd:
        return done("FAIL: wrangler not installed (run `npm ci` in donation-worker) or node not on PATH; the last "
                    "consents file is kept", 1)
    login = login_file(wrangler_env())
    if login and not login.exists():
        return done(f"FAIL: wrangler not signed in (no {login}): run `node node_modules/wrangler/bin/wrangler.js login` "
                    f"from donation-worker with XDG_CONFIG_HOME={login.parents[2]}; the last consents file is kept", 1)
    tmp = out.with_name(f"{out.name}.tmp{os.getpid()}")
    err = out.with_name(f"{out.name}.err{os.getpid()}")

    def why():
        """The end of wrangler's stderr for the stamp (local diagnostics; e-mail addresses removed)."""
        try:
            text = " ".join(err.read_text(encoding="utf-8", errors="replace").split())
        except OSError:
            return ""
        return re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}", "<email>", text)[-300:]

    try:
        # stdin closed and stdout/stderr to files, so no grandchild can hold a pipe of ours; a timeout kills the
        # whole tree
        with open(tmp, "wb") as f, open(err, "wb") as e:
            proc = subprocess.Popen(cmd, cwd=WORKER, env=wrangler_env(), stdin=subprocess.DEVNULL, stdout=f,
                                    stderr=e)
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


def wrangler_cmd():
    """donation-worker's pinned wrangler (package.json devDependency, `npm ci` in donation-worker/), run with node
    directly: no npx, so nothing is resolved, downloaded or prompted for. None when node or the install is missing.

    Why not npx (12-12): the Claude and Codex desktop apps are MSIX packages, and Windows redirects what their
    processes write under AppData to a private per-package copy (%LOCALAPPDATA%/Packages/<app>/LocalCache). A wrangler
    that an agent put in npm's npx cache, and its `wrangler login`, therefore existed only inside the app; the
    watcher, started outside it through WMI, saw an empty npx folder ("npx canceled due to missing packages") and no
    login. The pinned install lives in the repository and the login in WRANGLER_XDG, both outside AppData."""
    node = shutil.which("node")
    return [node, str(WRANGLER_JS), *CMD[1:]] if node and WRANGLER_JS.exists() else None


def wrangler_env():
    """The environment for wrangler: on Windows XDG_CONFIG_HOME = WRANGLER_XDG (unless already set), so the watcher,
    shells and agents share ONE login (WRANGLER_XDG/.wrangler/config/default.toml); wrangler refreshes the expired
    access token there with the refresh token and writes it back to the same file. Other systems keep wrangler's
    default."""
    env = dict(os.environ)
    if os.name == "nt":
        env.setdefault("XDG_CONFIG_HOME", str(WRANGLER_XDG))
    return env


def login_file(env):
    """Where wrangler keeps its OAuth login for this env (the path only; the file is never read here)."""
    xdg = env.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / ".wrangler" / "config" / "default.toml"
    if os.name == "nt":
        return Path(env.get("APPDATA") or Path.home()) / "xdg.config" / ".wrangler" / "config" / "default.toml"
    return None


def runner():
    """Local diagnostics for the stamp: how wrangler is started here (paths and flags only, no secrets)."""
    env = wrangler_env()
    login = login_file(env)
    return {"node": shutil.which("node"), "wrangler": str(WRANGLER_JS), "wrangler_installed": WRANGLER_JS.exists(),
            "xdg_config_home": env.get("XDG_CONFIG_HOME"), "login_file": str(login) if login else None,
            "login_present": bool(login and login.exists()), "user": os.environ.get("USERNAME")}


def kill_tree(proc):
    """node -> wrangler's children: killing the parent alone would leave children running (Windows)."""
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

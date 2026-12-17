"""One-line factory liveness check: prints BUSY, QUIET or IDLE and exits 0, 3 or 4.

BUSY  - the GPU queue has a running or waiting ticket, the GPU is loaded, or a launcher/scorer process is alive.
QUIET - nothing runs, but a GPU quiet window (artifacts/coordination/queue/quiet.json) is active, so idle is expected.
IDLE  - nothing runs and no quiet window: the factory is wasting time; start the next backlog item.

Used by the main session's hourly check (cron) so a dead watcher never leaves the GPU idle for hours.

After the verdict line (unchanged, always the first line; the exit code depends only on it), one line per open PR or
issue of JSchoreels/anki-rwkv that waits for a reply from the maintainer (the last comment or review, or the opening
if there is none, is not by JSchoreels):

    ATTENTION: PR #1 "Materialize test-vector members once" by 7huig, 97 h old, last activity by 7huig 97 h ago

If gh fails: one line "ATTENTION: PR/issue check failed: <reason>"; the verdict and exit code are not affected.
(Outside PR #1 waited four days unanswered; see CONTRIBUTING.md.)
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
QUIET = ROOT / "artifacts" / "coordination" / "queue" / "quiet.json"
REPO = "JSchoreels/anki-rwkv"
MAINTAINER = "JSchoreels"
PATTERNS = ("launch-sm", "run-sm", "launch_", "r01_queue.py run", "score_", "train_", "_report.py",
            "cargo", "rustc")


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except Exception as exc:  # noqa: BLE001 - a broken probe must not hide the other probes
        return f"ERROR {exc}"


def queue_state():
    out = _run([str(PY if PY.exists() else sys.executable), str(ROOT / "scripts" / "r01_queue.py"), "status"])
    busy = [line.strip() for line in out.splitlines()
            if line.startswith("[queue] running:") or line.startswith("[queue] waiting:")]
    return [b for b in busy if not b.endswith(": none")]


def gpu_state():
    out = _run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"])
    try:
        util, mem = (int(x) for x in out.strip().splitlines()[0].split(","))
    except Exception:  # noqa: BLE001
        return None, out.strip()[:80]
    return (util >= 20 or mem >= 4000), f"GPU {util}% {mem} MiB"


def processes():
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|bash|cargo|rustc' -and $_.CommandLine } | "
          "ForEach-Object { $_.CommandLine }")
    out = _run(["powershell", "-NoProfile", "-Command", ps])
    hits = []
    for line in out.splitlines():
        if "factory_idle_check" in line or "shell-snapshots" in line:
            continue
        if any(p in line for p in PATTERNS):
            hits.append(line.strip()[:120])
    return hits


def quiet_now():
    try:
        windows = json.loads(QUIET.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - no file or malformed file means no window
        return None
    now = datetime.now()
    for w in windows if isinstance(windows, list) else []:
        try:
            if datetime.fromisoformat(w["start"]) <= now < datetime.fromisoformat(w["end"]):
                return f"{w['start']} to {w['end']} ({w.get('reason', '')})"
        except Exception:  # noqa: BLE001
            continue
    return None


def _when(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _gh_json(args):
    r = subprocess.run(["gh", *args, "-R", REPO, "--state", "open", "--limit", "100"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=60)
    if r.returncode != 0:
        raise RuntimeError(((r.stderr or r.stdout).strip().splitlines() or [f"gh exit {r.returncode}"])[0][:200])
    return json.loads(r.stdout or "[]")


def waiting_items():
    """ATTENTION lines for open PRs and issues whose last word (comment, review, or the opening) is not the
    maintainer's. Never raises: a failure becomes one ATTENTION line."""
    try:
        now = datetime.now(timezone.utc)
        items = [("PR", x) for x in _gh_json(["pr", "list", "--json", "number,title,author,createdAt,comments,reviews"])]
        items += [("issue", x) for x in _gh_json(["issue", "list", "--json", "number,title,author,createdAt,comments"])]
        lines = []
        for kind, x in sorted(items, key=lambda t: t[1]["number"]):
            author = (x.get("author") or {}).get("login") or "?"
            events = [(_when(x["createdAt"]), author)]
            events += [(_when(c["createdAt"]), (c.get("author") or {}).get("login") or "?")
                       for c in x.get("comments") or [] if c.get("createdAt")]
            events += [(_when(r["submittedAt"]), (r.get("author") or {}).get("login") or "?")
                       for r in x.get("reviews") or [] if r.get("submittedAt")]
            last_at, last_by = max(events, key=lambda e: e[0])
            if last_by == MAINTAINER:
                continue
            age = (now - _when(x["createdAt"])).total_seconds() / 3600
            idle = (now - last_at).total_seconds() / 3600
            lines.append(f'ATTENTION: {kind} #{x["number"]} "{x["title"]}" by {author}, {age:.0f} h old, '
                         f"last activity by {last_by} {idle:.0f} h ago")
        return lines
    except Exception as exc:  # noqa: BLE001 - the PR watch must never break the idle check
        return [f"ATTENTION: PR/issue check failed: {type(exc).__name__}: {exc}".splitlines()[0][:300]]


def verdict():
    """(the verdict line, exit code): BUSY 0, QUIET 3, IDLE 4."""
    q = queue_state()
    gpu_busy, gpu_txt = gpu_state()
    procs = processes()
    stamp = datetime.now().strftime("%m-%d %H:%M")
    if q or gpu_busy or procs:
        why = "; ".join(q + ([gpu_txt] if gpu_busy else []) + [f"{len(procs)} job process(es)"] * bool(procs))
        return f"BUSY {stamp}: {why}", 0
    window = quiet_now()
    if window:
        return f"QUIET {stamp}: quiet window {window}; {gpu_txt}", 3
    return f"IDLE {stamp}: queue empty, {gpu_txt}, no launcher or scorer alive", 4


def main():
    try:  # PR titles may hold characters the console code page lacks: never crash on them
        sys.stdout.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
    line, code = verdict()
    print(line, flush=True)
    if __package__:
        from .factory_tasks import audit_flag
    else:
        from factory_tasks import audit_flag
    graph = audit_flag()
    if graph:
        print("ATTENTION: " + graph, flush=True)
    for attention in waiting_items():
        print(attention, flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())

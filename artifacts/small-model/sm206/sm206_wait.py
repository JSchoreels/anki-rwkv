"""SM206 launcher gate: has SM205 ended, and is the factory idle?

  python sm206_wait.py ended  ->  exit 0 when the SM205 log has a line ending "SM205 DONE" or "SM205 STOP", else 1
  python sm206_wait.py idle   ->  scripts/factory_idle_check.py's verdict (queue, GPU load, launcher / scorer processes,
                                  quiet window), with the waiting SM206 / SM207 launchers themselves left out of the
                                  process probe (their command lines match its "launch-sm" pattern, so the plain check
                                  could never say IDLE while they wait); prints the line, exit 4 = IDLE
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, "C:/Users/jonat/workspace/anki-rwkv/scripts")
SM205_LOG = Path("C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.log")
OWN = ("sm206", "sm207")


def ended():
    try:
        text = SM205_LOG.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return 1
    return 0 if re.search(r"SM205 (DONE|STOP)\s*$", text, re.M) else 1


def idle():
    import factory_idle_check as f

    def processes():   # f.processes with the own launchers skipped on the FULL command line (it keeps 120 chars)
        ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|bash|cargo|rustc' -and $_.CommandLine } | "
              "ForEach-Object { $_.CommandLine }")
        hits = []
        for line in f._run(["powershell", "-NoProfile", "-Command", ps]).splitlines():
            if "factory_idle_check" in line or "shell-snapshots" in line or any(o in line for o in OWN):
                continue
            if any(p in line for p in f.PATTERNS):
                hits.append(line.strip()[:120])
        return hits
    f.processes = processes
    line, code = f.verdict()
    print(line, flush=True)
    return code


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["ended"]:
        sys.exit(ended())
    if cmd == ["idle"]:
        sys.exit(idle())
    raise SystemExit(__doc__)

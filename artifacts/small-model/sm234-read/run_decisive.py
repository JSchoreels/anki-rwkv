"""Follow-up of design.md: Small 100% (stock) and 20% (mix) at REF on the decisive set (761 users scored before)."""
import sys
from pathlib import Path
import run_read as R

R.ROWS = R.G / "rows-decisive.jsonl"
R.CAP_MIN = 99.2 + 60      # 60 more GPU minutes at most
_call = R.subprocess.call


def call(cmd, **kw):       # same scorer command, decisive pool
    cmd = list(cmd)
    cmd[cmd.index("--pool") + 1] = "1500"
    p = cmd.index("--purpose") + 1
    cmd[p] = cmd[p].replace("732 set", "decisive set")
    return _call(cmd, **kw)


R.subprocess.call = call
R.log("decisive start")
for t in ("stock", "mix"):
    key = f"{t}/{R.REF}@e2s-query"
    for cap in (0.8, 0.92, 0.92):
        n = len(R.load(R.ROWS).get(key, {}))
        if n >= 761:
            break
        R.score(t, R.REF, R.S / "users-decisive.json", R.ROWS, 18 if n == 0 else 3, cap, dump=False)
    R.log(f"decisive {key}: {len(R.load(R.ROWS).get(key, {}))} of 761 users")
R.log("DECISIVE DONE")

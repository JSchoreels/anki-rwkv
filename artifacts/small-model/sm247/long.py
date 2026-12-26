"""SM247, long training (Jonathan, December 26 evening): 15 constant passes per size before any cooldown. long.py tiny small = one after the other. No final pass here.
Continues the finished passes. Every pass is scored on the stopping donors. Stops a size early only after 4 passes in a row without a new best. Resumable; stop between tickets: gpu/STOP-LONG."""
import json, sys
from pathlib import Path
S = Path(__file__).resolve().parent; SRC = (S / "chain.py").read_text(encoding="utf-8"); SRC = SRC[:SRC.index('log("start")')].replace('(G / "STOP").exists()', '(G / "STOP-LONG").exists()'); N, PATIENCE = 15, 4
assert "STOP-LONG" in SRC


def run(size):
    argv, sys.argv = sys.argv, ["chain.py", size]; c = {"__file__": str(S / "chain.py"), "__name__": "chain"}; exec(compile(SRC, "chain.py", "exec"), c); sys.argv = argv; log = c["log"]; log(f"long training: up to {N} constant passes, no cooldown"); prev, seen = (None, 0), {}
    for n in range(1, N + 1):
        prev = c["train"]("e", n, *prev); tag = f"mit-{size}-e{n}"; f = S / f"gpu/score-{size}.out"; old = [json.loads(l[7:]) for l in open(f, encoding="utf-8", errors="replace") if l.startswith("SCORES ")] if f.exists() else []
        x = next((o for o in old if o["group"] == "stop" and o["model"] == tag and o["users"] == o["of"] == 300), None) or c["score"]("stop", 6, **{tag: prev[0] / "master.pth"})[tag]
        seen[n] = x["mean"]; best = min(seen, key=seen.get); log(f"pass {n} of {N}: stopping donors curve {x['curve']}, instant {x['instant']}, mean {x['mean']} | best so far: pass {best}")
        if n - best >= PATIENCE: log(f"stop: no new best for {PATIENCE} passes"); break
    log(f"LONG DONE {size}: best pass {best}, mean {seen[best]}")


for size in sys.argv[1:]: run(size)

"""SM249: the released Anki Big models (two-head SM91s2, RWKV-Instant SM99; no session inputs) on the same users as the MIT family, for comparison only. One queue ticket; resumable."""
import json, subprocess, sys
from pathlib import Path
W = Path("C:/Users/jonat/workspace/wt"); E = Path(__file__).resolve().parents[1] / "sm247/evaluate2.py"; PY = "C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe"
M = {"anki-big": next((W / "sm91s2/artifacts/small-model/sm91s2-big-showtime/expertium").glob("*/master.pth")), "anki-big-io": W / "sm99/artifacts/small-model/sm99-big-inst-e2/expertium/big-inst/master.pth"}
for g in sys.argv[1:] or ("stop", "test", "public"):
    rc = subprocess.call([PY, "-X", "utf8", str(E), g, *(f"{k}=fork:{v}" for k, v in M.items())])
    if rc: sys.exit(rc)
print("ANKI BIG SCORED")

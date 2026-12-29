"""SM247: today's Anki Small two-head model (sm118) on the test donors and the public users, for the MIT Small comparison. Two queue tickets."""
import sys
from pathlib import Path
S = Path(__file__).resolve().parent; sys.path.insert(0, str(S)); import cooldown, history
c = cooldown.load("small"); m = c["W"] / c["ANKI"] / c["END"] / "master.pth" if "W" in c else Path("C:/Users/jonat/workspace/wt") / c["ANKI"] / c["END"] / "master.pth"; print(m, m.exists(), flush=True)
if "--check" in sys.argv: sys.exit()
for g, t, n in (("test", 12, 700), ("public", 14, 678)): print(g, c["score"](g, t, **{"anki-small": m}), flush=True); assert history.losses(g, "anki-small", n) is not None

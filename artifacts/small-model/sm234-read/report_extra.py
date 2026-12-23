"""Read-out for design-extra.md."""
import json
import report as r
r.SRC.update({"mixx": (r.S226, "mixx"), "stockx": (r.S226, "stockx")})
T24 = "w8+lr2.16.4q8x8"
out = {f"{x}-{y}-{l}": r.compare(x, y, l, 95) for l in (r.REF, T24) for x, y in (("keep", "mixx"), ("keep", "stockx"), ("mixx", "stockx"))}
for k, v in out.items(): print(k, "4-grade", v["ce4"], "grade given pass", v["grade_given_pass"])
(r.G / "readout-extra.json").write_text(json.dumps(out, indent=1))

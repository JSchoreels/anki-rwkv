"""Read-out for design-seed.md: second seed (mixb) alone, then the first seed next to it. Usage: report_seed.py 732|decisive|clock"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
part = sys.argv[1]
if part == "clock":
    src = (H / "report_clock.py").read_text(encoding="utf-8")
    for a, b in (('"clock/gpu"', '"clock-b/gpu"'), ('"mix": (N, "mix")', '"mix": (N, "mixb")'), ("gpu/readout-clock.json", "gpu/readout-seed-clock.json")):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    print('note: "mix" below is the second seed (mixb)')
    exec(compile(src, "report-seed-clock", "exec"), {"__name__": "clock", "__file__": str(H / "report_clock.py")})
else:
    src = (H / "report.py").read_text(encoding="utf-8")
    if part == "decisive":
        src = src.replace("len(us) == 723", "len(us) == 761").replace("/723 |", "/761 |").replace('"rows-732.jsonl"', '"rows-decisive.jsonl"').replace("sm205-rows-732", "sm205-rows-decisive")
    ns = {"__name__": "seed", "__file__": str(H / "report.py")}
    exec(compile(src, "report-seed", "exec"), ns)
    labs = (ns["REF"], ns["F6"]) if part == "732" else (ns["REF"],)
    out = {f"{x}-{y}-{l}": ns["compare"](x, y, l, 95) for l in labs for x, y in (("mixb", "stock"), ("mixb", "sm205"), ("mixb", "mix"), ("mix", "stock"))}
    (ns["G"] / f"readout-seed-{part}.json").write_text(json.dumps(out, indent=1))

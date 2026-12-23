"""Decisive set (761 users), REF: Small 20% vs its 100% control and vs session-input Small (SM205)."""
import json
import report as r
_a = r.compare
src = open(r.__file__, encoding="utf-8").read().replace("len(us) == 723", "len(us) == 761").replace("/723 |", "/761 |").replace('"rows-732.jsonl"', '"rows-decisive.jsonl"').replace("sm205-rows-732", "sm205-rows-decisive")
ns = {"__name__": "dec", "__file__": r.__file__}
exec(compile(src, "report-decisive", "exec"), ns)
out = {f"{x}-{y}": ns["compare"](x, y, ns["REF"], 95) for x, y in (("mix", "stock"), ("mix", "sm205"), ("stock", "sm205"))}
(ns["G"] / "readout-decisive.json").write_text(json.dumps(out, indent=1))

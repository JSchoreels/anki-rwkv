"""Summarize elapsed stages and device events from completed matched runs. CPU only."""
import json
from pathlib import Path
src=Path("C:/Users/jonat/.codex/worktrees/sm224/anki-rwkv/artifacts/small-model/sm224/gpu")
rows=[json.loads(line) for line in (src/"gpu-minutes.jsonl").read_text().splitlines()]
assert len(rows)==16
def phase(s):
    if s.startswith("scoring"): return "scoring"
    if not s.startswith("train"): return "checks"
    return "extra" if "extra pass" in s else "cooldown"
time={g:round(sum(r["minutes"] for r in rows if phase(r["what"])==g),4) for g in ("scoring","checks","extra","cooldown")}
out={}
for arm in ("mix","split"):
    for n in (1,2):
        tag=f"sm224-{arm}-p{n}"
        d=Path("../wt/sm224-run/artifacts/small-model")/tag/"expertium/E89-F65e-F77a"
        r=json.loads((d/"result.json").read_text())
        assert r["status"]=="complete" and not r["provenance"]["git_dirty"]
        u=[json.loads(line) for line in (d/"updates.jsonl").open()]
        assert len(u)==r["updates"]==22063 and sum(x["reviews"] for x in u)==r["review_presentations"]==581442724
        assert all(x["gpu_ms"]>=0 for x in u)
        ds=sum(x["gpu_ms"] for x in u)/1000
        assert 0<ds<=r["training_seconds"]
        out[tag]=dict(seconds=round(r["training_seconds"],2),reviews_s=round(r["review_presentations"]/r["training_seconds"]),device_step_seconds=round(ds,2),outside_step_seconds=round(r["training_seconds"]-ds,2),host_queue_wait_seconds=round(sum(x["queue_wait_seconds"] for x in u),2),copy_seconds=round(r["gpu_copy_milliseconds"]/1000,2),instant_labels=r["training_instant_labels"],buckets={})
        for lo,hi in [(0,8192),(8192,32767),(32767,32768)]:
            v=[x for x in u if lo<x["reviews"]<=hi]
            out[tag]["buckets"][str(hi)]=[len(v),sum(x["reviews"] for x in v),round(sum(x["gpu_ms"] for x in v)/1000,2)]
print(json.dumps(dict(gpu_minutes=time,passes=out,commit=r["provenance"]["git_commit"]),indent=1))

"""SM249, December 30: put the 8-stretch trims (windows8.py) in an epoch folder written before them. Donors already trained keep their range (the scan is stricter than the trainer).  trim_e1.py <folder>"""
import json, os, shutil, sys
from pathlib import Path
out = Path(sys.argv[1]); L = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm247"; J = lambda p: json.loads(p.read_text(encoding="utf-8"))
assert not (out / "protocol.untrimmed.json").exists() and not (out / "protocol.prepared.json").exists(); p, d, t = J(out / "protocol.json"), J(out / "decay.json"), {int(k): v for k, v in J(L / "trims8.json").items()}
done = set(J(next(out.glob("expertium/*/snapshots/latest.json")))["done_users"]); hit = []
for r in p["rows"]:
    e = t.get(r["user_id"], r["train_range"][1]); assert e > 0
    if e != r["train_range"][1] and r["user_id"] not in done: hit.append(r["train_range"][1] - e); r["train_range"][1] = e
R = sum(r["train_range"][1] for r in p["rows"]); assert R == d["training_reviews"] - sum(hit); shutil.copy(out / "protocol.json", out / "protocol.untrimmed.json"); d["training_reviews"] = R
(out / "protocol.json").write_text(json.dumps(p, indent=1)); (out / "decay.json").write_text(json.dumps(d, indent=1)); print(len(hit), "donors trimmed,", sum(hit), "reviews;", R, "reviews left in the epoch,", len(done), "donors done, left as they were trained")

"""SM249: donors for whom an update of 8 stretches x 2,048 reviews holds no usable review (trims.json was made for MIT Small's 16 stretches).
Starts from the donor's MIT Small range; cuts an empty tail, or leaves the donor out (0) if an empty update is elsewhere. -> LOCAL/trims8.json (complete list for MIT Big)."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
L = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm247"; DATA = "C:/Users/jonat/workspace/anki-rwkv/data/mit-donors-20261226-answer-time"; RUN = "C:/Users/jonat/workspace/wt/sm174-run"
J = lambda p: json.loads(p.read_text(encoding="utf-8"))


def one(job):
    sys.path.insert(0, RUN); from scripts.sm72_label_windows import scan
    u, n, start_end = job; end = start_end
    for _ in range(12):
        if end <= 0: break
        r = scan((u, n, 0, end, DATA, 2048, 8))
        if r.get("errors"): return u, 0, r["errors"][0][:160]
        if "trim_to" not in r: return u, end, None
        end = r["trim_to"]
    return u, 0, "nothing left"


if __name__ == "__main__":
    t = time.time(); g = J(L / "groups.json"); n = g["rows"]; old = {int(k): v for k, v in J(L / "trims.json").items()}; us = [u for u in g["train"] if old.get(u) != 0]
    with ProcessPoolExecutor(8) as ex: R = list(ex.map(one, [(u, n[str(u)], old.get(u, n[str(u)])) for u in us], chunksize=16))
    new = {str(k): v for k, v in old.items()}; cut = out = rc = ro = 0
    for u, e, why in R:
        b = old.get(u, n[str(u)])
        if e == b: continue
        new[str(u)] = e
        if e: cut += 1; rc += b - e
        else: out += 1; ro += b; print("left out:", b, "reviews;", why)
    (L / "trims8.json").write_text(json.dumps(new)); print(json.dumps(dict(donors=len(R), newly_cut=cut, reviews_cut=rc, newly_left_out=out, reviews_left_out=ro, training_donors=sum(e > 0 for _, e, _ in R), training_reviews=sum(e for _, e, _ in R), minutes=round((time.time() - t) / 60, 1))))

"""The "MIT models" block of the factory page: how far MIT Tiny, Small and Big are, and their LogLoss next to the Anki model of the same size.

Read-only and aggregate only. Sources: the training folders (finished epochs), the newest training log (live progress), the learning-curve record
(sm247/history.jsonl), per-user loss sums kept in LOCALAPPDATA (paired bootstrap over users) and the RWKV-Instant read-outs (sm248/gpu/readout-*.json).
publish_factory_page.py calls block() on every cycle; a problem here keeps the previous block and never stops the page."""
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

W = Path("C:/Users/jonat/workspace/wt"); S = W / "sm234-read/artifacts/small-model"; A, B = W / "sm174-run/artifacts/small-model", W / "sm226-run/artifacts/small-model"
LOSSES = Path(os.environ.get("LOCALAPPDATA", ".")) / "anki-rwkv-donations/mit-history/20261226/losses"
SIZES = dict(Tiny=dict(id="SM247", planned=15), Small=dict(id="SM247", planned=10, note="stopped after four epochs without a new best"), Big=dict(id="SM249", planned=10))
USERS = dict(stop=300, test=700, public=678); HEADS = ("curve", "instant")
LINE = re.compile(r"([\d.]+)M \|\s+([\d,]+) rev/s avg\s+([\d,]+) now \|\s+\d+s ETA (\d+)s"); J = lambda p: json.loads(Path(p).read_text(encoding="utf-8")); _memo = {}


def complete(folder):
    for f in folder.glob("expertium/*/result.json"):
        r = J(f)
        if r.get("status") == "complete" and not r.get("smoke_only"): return True
    return False


def live(size, folder):
    """Progress of the epoch in `folder`; a resumed epoch counts the donors trained before its snapshot."""
    logs = [p for d in ("sm247", "sm248", "sm249") for p in (S / d / "gpu").glob(f"*{size.lower()}*.out") if p.name.startswith(("train", "cooldown", "io", "family"))]
    if not logs or time.time() - (log := max(logs, key=lambda p: p.stat().st_mtime)).stat().st_mtime > 1200: return None
    with open(log, "rb") as f: f.seek(max(0, log.stat().st_size - 20000)); m = LINE.findall(f.read().decode("utf-8", "replace"))
    if not m: return None
    p = J(folder / "protocol.json"); left = sum(r["train_range"][1] - r["train_range"][0] for r in p["rows"]); q = p["full_run"].get("lr_resume") or {}; before = q.get("reviews_offset", 0) if p["full_run"].get("resumed") else 0
    pct = 100 * min(1, (before + float(m[-1][0]) * 1e6) / (before + left)); return dict(pct=round(pct, 1), rev_s=int(m[-1][2].replace(",", "")), eta=(datetime.now() + timedelta(seconds=int(m[-1][3]))).strftime("%d %b, %H:%M").lstrip("0"))


def model(size):
    c = SIZES[size]; k = size.lower(); T = A / f"sm247-{k}"; done = 0
    while complete(T / f"e{done + 1}"): done += 1
    cool = sorted(T.glob("c*-[12]")); cooled = [d for d in cool if complete(d)]; i = [d for d in (A / f"sm248-{k}-io").glob("i[0-9]") if complete(d)]; ic = [d for d in (B / f"sm248-{k}-io").glob("c[0-9]") if complete(d)]
    finished = len(cooled) == 2 and len(ic) == 2; run = None
    if not finished:
        for label, d in ((f"Epoch {done + 1}", T / f"e{done + 1}"), *((f"Cooldown epoch {x.name[-1]}", x) for x in cool), *((f"RWKV-Instant epoch {n}", A / f"sm248-{k}-io/i{n}") for n in range(1, 5)), *((f"RWKV-Instant cooldown epoch {n}", B / f"sm248-{k}-io/c{n}") for n in (1, 2))):
            if (d / "protocol.json").exists() and not complete(d) and (p := live(size, d)): run = dict(label=label, **p); break
    return dict(size=size, id=c["id"], state="done" if finished else "training" if run else "waiting", epochs=done, planned=c["planned"], note=c.get("note", ""), cooldown=len(cooled), cooldown_from=int(re.match(r"c(\d+)", cool[0].name)[1]) if cool else None, instant=[len(i), len(ic)], live=run)


def sums(tag, group):
    sys.path.insert(0, str(S / "sm247")) if str(S / "sm247") not in sys.path else None
    import history                                                            # its losses() reduces per-review scores to per-user sums, once
    return history.losses(group, tag, USERS[group])


def pair(mit, anki, group, head):
    """LogLoss of both and the change in %, with a 95% interval over users."""
    import numpy as np
    if (key := (mit, anki, group, head)) in _memo: return _memo[key]
    a, b = sums(mit, group), sums(anki, group)
    if a is None: return None
    n = a["reviews"].sum(); out = dict(users=len(a["user"]), mit=round(float(a[head].sum() / n), 8), anki=None, change=None, ci=None)
    if b is not None:
        assert np.array_equal(a["user"], b["user"]) and np.array_equal(a["reviews"], b["reviews"]); r = np.random.default_rng(0).integers(0, len(a["user"]), (5000, len(a["user"]))); d = 100 * (a[head][r].sum(1) / b[head][r].sum(1) - 1)
        out.update(anki=round(float(b[head].sum() / n), 8), change=round(float(100 * (a[head].sum() / b[head].sum() - 1)), 3), ci=[round(float(x), 3) for x in np.percentile(d, (2.5, 97.5))])
    _memo[key] = out; return out


def accuracy(m):
    k = m["size"].lower(); rows = []; tag = f"mit-{k}-e{m['cooldown_from']}-cool"
    if m["cooldown"] < 2: return rows
    for g in ("test", "public"):
        if (LOSSES / f"{tag}-{g}.npz").exists() and (p := pair(tag, f"anki-{k}", g, "curve")): rows.append(dict(size=m["size"], head="curve", group=g, **p))
    f = S / f"sm248/gpu/readout-{k}.json"
    if f.exists():
        r = J(f); a, b = ("pair", "apair") if k == "tiny" else ("io", "aio")                              # the app blends Tiny's two models
        for g in ("test", "public"): x = r[g]; c = x["change"][f"{a} vs {b}"]; rows.append(dict(size=m["size"], head="instant", group=g, users=x["users"], mit=x["logloss"][a], anki=x["logloss"][b], change=c[0], ci=c[1:3]))
    return rows


def block():
    H = [json.loads(l) for l in (S / "sm247/history.jsonl").read_text(encoding="utf-8").splitlines()]; M = [model(s) for s in SIZES]; interim = []
    for m in M:
        if m["state"] != "done" and m["epochs"]:
            for h in HEADS:
                if p := pair(f"mit-{m['size'].lower()}-e{m['epochs']}", f"anki-{m['size'].lower()}", "stop", h): interim.append(dict(size=m["size"], epoch=m["epochs"], head=h, **p))
    ep = {}
    for r in H:
        if r["phase"] == "constant" and "stop" in r: ep.setdefault(r["epoch"], {})[r["model"].split()[1]] = [r["stop"]["curve"], r["stop"]["instant"]]
    return dict(models=M, accuracy=[x for m in M for x in accuracy(m)], interim=interim, epochs=[dict(epoch=e, **v) for e, v in sorted(ep.items())])


def material(b):
    """What makes a new page worth publishing: any score or state, and every 5% of an epoch."""
    return {**b, "models": [{**m, "live": m["live"] and [m["live"]["label"], int(m["live"]["pct"] // 5)]} for m in b["models"]]}


if __name__ == "__main__": print(json.dumps(block(), indent=1))

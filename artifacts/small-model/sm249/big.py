"""SM249 (design.md): MIT Big from zero on the donations. Detached, resumable (rerun = continue). Stop between tickets: gpu/STOP.  big.py dry | run"""
import json, os, random, shutil, subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent; G = S / "gpu"; M = S.parent / "sm247"; F = S.parent / "sm248/gpu/family.log"; EPOCHS = 5; MAX_MIB = 13_200
sys.path.insert(0, str(M)); import history
OLD = Path("C:/Users/jonat/workspace/wt/sm99/artifacts/small-model/sm99-big-inst-e1/decay.json"); CARRY = {"lanes": "strided", "table_gpu_mib": 768}


def load():
    src = (M / "chain.py").read_text(encoding="utf-8"); src = src[:src.index('log("start")')]
    for a, b in (('small=("w64", 86_000,', 'big=("fork", 11_500, "none"), small=("w64", 86_000,'), ('"--owner", "sm247"', '"--owner", "sm249"'), ("(SM247)", "(SM249)"), ('d["options"]["architecture"] = ARCH', 'd["options"] = options(d["options"])'), ("f.update(epoch=n,", "f.update(epoch=n, snapshot_users=100,")): assert src.count(a) >= 1, a; src = src.replace(a, b)
    argv, sys.argv = sys.argv, ["chain.py", "big"]; c = {"__file__": str(M / "chain.py"), "__name__": "chain"}; exec(compile(src, "chain.py", "exec"), c); sys.argv = argv
    def log(m):
        with open(G / "big.log", "a", encoding="utf-8") as f: f.write(f"[sm249 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")
    c.update(log=log, G=G, options=lambda o: options(o, chosen())); return c


def options(small, kind):
    if kind == "small": return {**small, "architecture": "fork", "batch_chunks": 8, "state_carry": CARRY}
    o = json.loads(OLD.read_text(encoding="utf-8"))["options"]; o.pop("curve_loss_weight"); return {**o, "chunk_reviews": 2048, "batch_chunks": 8, "state_carry": CARRY}


def chosen(): f = G / "options.txt"; return f.read_text().strip() if f.exists() else "small"


def clean(c):
    q = lambda *a: subprocess.check_output(["git", "-C", str(c["RUN"]), *a], text=True).strip(); assert q("rev-parse", "HEAD") == c["HEAD"] and not q("status", "--porcelain", "scripts", "rwkv", "expertium"), "run tree changed"


def probe_folder(c, kind):
    """The first epoch's folder cut down to 60 middle-sized donors and the longest history."""
    out = c["OUT"] / f"probe-{kind}"
    if out.exists(): return out
    c["options"] = lambda o: options(o, kind); keep, c["OUT"] = c["OUT"], c["OUT"] / "build"; shutil.rmtree(c["OUT"], ignore_errors=True); t = c["folder"]("e", 1); c["OUT"] = keep; c["options"] = lambda o: options(o, chosen())
    p, d = c["J"](t / "protocol.json"), c["J"](t / "decay.json"); n = lambda r: r["train_range"][1]; mid = sorted((r for r in p["rows"] if 60_000 <= n(r) <= 220_000), key=lambda r: r["user_id"]); p["rows"] = random.Random(249).sample(mid, 60) + [max(p["rows"], key=n)]
    R = sum(map(n, p["rows"])); d.update(kind="sm249 probe", training_users=len(p["rows"]), arm_users=len(p["rows"]), training_reviews=R); p["full_run"]["control_dir"] = (out / "control").relative_to(c["RUN"]).as_posix()
    [(t / a).write_text(json.dumps(b, indent=1)) for a, b in (("protocol.json", p), ("decay.json", d))]; __import__("steady").move(t, out); return out


def probe(c):
    if (G / "options.txt").exists(): return
    got = {}
    for kind in ("small", "old"):
        out = probe_folder(c, kind); res = out / c["END"].rpartition("/")[0]; track = c["J"](out / "decay.json")["track"]; res = out / "expertium" / track / "result.json"; R = c["J"](out / "decay.json")["training_reviews"]
        if not (res.exists() and c["J"](res).get("status") == "complete"):
            c["log"](f"probe with {kind} options, {R} reviews")
            try: c["ticket"](f"MIT Big: speed and memory probe, {kind} options", 20, f"probe-{kind}.out", [c["PY"], "-X", "utf8", str(c["RUN"] / "scripts/expertium_decay.py"), "run", "--out", str(out)], dict(RWKV_DELETED_CARDS="neighbour"), ("gpu", "training-source"))
            except SystemExit:
                if (G / "STOP").exists(): raise
                c["log"](f"probe with {kind} options failed (see gpu/probe-{kind}.out)"); continue
        r = c["J"](res)
        if r.get("status") != "complete": continue
        c["log"](f"probe {kind}: {r['reviews_per_second']:.0f} reviews/s, reserved {r['peak_reserved_mib']:.0f} MiB, allocated {r['peak_allocated_mib']:.0f} MiB")
        if r["peak_reserved_mib"] <= MAX_MIB: got[kind] = (r["reviews_per_second"], res.parent)
    if not got: c["stop"]("no probe passed")
    best = max(got, key=lambda k: got[k][0]); x = c["score"]("stop", 12, **{"mit-big-probe": got[best][1] / "master.pth"})["mit-big-probe"]; assert 0.2 < x["mean"] < 0.6, x; c["log"](f"scorer works on Big: {x}"); (G / "options.txt").write_text(best); c["log"](f"options chosen: {best}")


def run():
    c = load(); log = c["log"]; clean(c); log("start; waiting for MIT Small's RWKV-Instant model")
    while "FAMILY DONE" not in F.read_text(encoding="utf-8"):
        if (G / "STOP").exists(): c["stop"]("stop file")
        time.sleep(30)
    probe(c); prev, seen = (None, 0), {}; other = {(r["model"], r["epoch"]): r["stop"] for r in map(json.loads, history.HIST.read_text().splitlines()) if "stop" in r}
    for n in range(1, EPOCHS + 1):
        clean(c); prev = c["train"]("e", n, *prev); tag = f"mit-big-e{n}"; q = history.losses("stop", tag, 300)
        if q is None: c["score"]("stop", 12, **{tag: prev[0] / "master.pth"}); q = history.losses("stop", tag, 300)
        history.ARCH["big"] = "fork"; history.collect(); t = q["reviews"].sum(); a, b = q["curve"].sum() / t, q["instant"].sum() / t; seen[n] = (a + b) / 2; s = lambda k: (lambda o: f"{o['curve']} / {o['instant']}" if o else "-")(other.get((k, n)))
        log(f"EPOCH DONE {n} of {EPOCHS}: stopping donors curve / instant {a:.6f} / {b:.6f} | same epoch MIT Small {s('MIT Small')}, MIT Tiny {s('MIT Tiny')}")
        o = other.get(("MIT Small", n))
        if n >= 3 and o and seen[n] >= (o["curve"] + o["instant"]) / 2: c["stop"](f"MIT Big is not ahead of MIT Small at epoch {n}")
    log("BIG DONE")


def dry():
    c = load(); c["OUT"] = c["RUN"] / "artifacts/small-model/sm249-dry"; shutil.rmtree(c["OUT"], ignore_errors=True)
    for k in ("small", "old"):
        f = probe_folder(c, k); d, p = c["J"](f / "decay.json"), c["J"](f / "protocol.json"); print(k, d["track"], d["options"], d["training_reviews"], len(p["rows"]), p["full_run"])
    f = c["folder"]("e", 1); d, p = c["J"](f / "decay.json"), c["J"](f / "protocol.json"); s = c["J"](c["RUN"] / "artifacts/small-model/sm247-small/e1/protocol.json"); H = {x["user"] for x in c["J"](history.KEEP / "heldout.json")["donors"]}
    assert [r for r in p["rows"]] == s["rows"] and not H & {r["user_id"] for r in p["rows"]} and "init_master" not in p["full_run"] and "distillation" not in d["options"]; print("epoch 1:", d["training_users"], d["training_reviews"], d["architecture"], d["start"], d["note"], "same donors and order as MIT Small's epoch 1; held-out donors absent; no start model; no teacher"); shutil.rmtree(c["OUT"])


if __name__ == "__main__": {"dry": dry, "run": run}[sys.argv[1]]()

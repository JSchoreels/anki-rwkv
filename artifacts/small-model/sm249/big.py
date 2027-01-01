"""SM249 (design.md): MIT Big from zero on the donations. Detached, resumable (rerun = continue). Stop between tickets: gpu/STOP.  big.py dry | run
Amended 2026-12-30: short learning-rate tests before epoch 1; a crashed epoch resumes from its snapshot at most twice.
Amended 2027-01-01: up to 20 epochs; from epoch 10 on, ends after 4 epochs in a row without a new best (MIT Small's and MIT Tiny's rule)."""
import json, os, random, shutil, subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent; G = S / "gpu"; M = S.parent / "sm247"; F = S.parent / "sm248/gpu/family.log"; EPOCHS, FULL, PATIENCE = 20, 10, 4; MAX_MIB = 13_200
sys.path.insert(0, str(M)); import history
OLD = Path("C:/Users/jonat/workspace/wt/sm99/artifacts/small-model/sm99-big-inst-e1/decay.json"); CARRY = {"lanes": "strided", "table_gpu_mib": 768}


def load():
    src = (M / "chain.py").read_text(encoding="utf-8"); src = src[:src.index('log("start")')]
    for a, b in (('small=("w64", 86_000,', 'big=("fork", 11_500, "none"), small=("w64", 86_000,'), ('"--owner", "sm247"', '"--owner", "sm249"'), ("(SM247)", "(SM249)"), ('d["options"]["architecture"] = ARCH', 'd["options"] = options(d["options"])'), ("f.update(epoch=n,", "f.update(epoch=n, snapshot_users=100,"), ('    if kind == "d":', '    if rate(): f["lr_schedule"] = dict(peak=rate(), warmup_updates=200)\n    if kind == "d":'), ('lr="7e-4 constant"', 'lr=f"{rate() or 7e-4:g} constant"'), ('J(L / "trims.json")', 'J(L / "trims8.json")'), ('r = J(res); assert r["status"]', 'r = whole(out, J(res)); assert r["status"]')): assert src.count(a) >= 1, a; src = src.replace(a, b)
    argv, sys.argv = sys.argv, ["chain.py", "big"]; c = {"__file__": str(M / "chain.py"), "__name__": "chain"}; exec(compile(src, "chain.py", "exec"), c); sys.argv = argv
    def log(m):
        with open(G / "big.log", "a", encoding="utf-8") as f: f.write(f"[sm249 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")
    c.update(log=log, whole=whole, G=G, options=lambda o: options(o, chosen()), rate=rate); return c


def whole(out, r):
    """A resumed epoch's result covers only the donors left after its snapshot. Check that the parts add up to the epoch and return its totals (also in whole.json, read by history.py)."""
    J = lambda p: json.loads(p.read_text(encoding="utf-8"))
    if r["status"] != "complete" or not (out / "resume.json").exists() or not (out / "protocol.prepared.json").exists(): return r
    s, p, q = J(out / "resume.json"), J(out / "protocol.prepared.json"), J(out / "protocol.json"); n = lambda rows: sum(x["train_range"][1] - x["train_range"][0] for x in rows); a, b, done = {x["user_id"] for x in p["rows"]}, {x["user_id"] for x in q["rows"]}, set(s["done_users"])
    if "master" not in s: return r
    assert done | b == a and not done & b and r["review_presentations"] == n(q["rows"]) and r["progress_users"] == len(b), "the parts of the resumed epoch do not add up"
    sec = r["training_seconds"]
    for k in s["attempts"]:
        for f in (out / "attempts" / k).glob("*/*/snapshots/latest.json"):
            stop = J(f)["updates"]
            with open(f.parents[1] / "updates.jsonl", encoding="utf-8") as h: sec += next((json.loads(l)["host_started_s"] for i, l in enumerate(h, 1) if i == stop), 0)
    t = dict(review_presentations=n(p["rows"]), progress_users=len(a), updates=r["update_offset_end"] - p["full_run"].get("update_offset", 0), training_seconds=sec, reviews_per_second=n(p["rows"]) / sec, resumed_from=[len(done), s["attempts"]]); (out / "whole.json").write_text(json.dumps(t, indent=1)); return {**r, **t}


def options(small, kind):
    if kind == "small": return {**small, "architecture": "fork", "batch_chunks": 8, "state_carry": CARRY}
    o = json.loads(OLD.read_text(encoding="utf-8"))["options"]; o.pop("curve_loss_weight"); return {**o, "chunk_reviews": 2048, "batch_chunks": 8, "state_carry": CARRY}


def chosen(): f = G / "options.txt"; return f.read_text().strip() if f.exists() else "small"


def rate(): f = G / "rate.txt"; return float(f.read_text()) if f.exists() else None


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


RATES = dict(half=3.5e-4, same=7e-4, quarter=1.75e-4); DONORS = 340


def rate_test(c):
    """The first 340 donors of epoch 1 (31M reviews, the crash donor included) at three constant learning rates; the best on the stopping donors is used."""
    if (G / "rate.txt").exists(): return
    J, got = c["J"], {}
    for k, lr in RATES.items():
        out = c["OUT"] / f"rate-{k}"
        if not out.exists():
            keep, c["OUT"] = c["OUT"], c["OUT"] / "build"; shutil.rmtree(c["OUT"], ignore_errors=True); c["rate"] = lambda: None if k == "same" else lr; t = c["folder"]("e", 1); c["OUT"] = keep; c["rate"] = rate
            p, d = J(t / "protocol.json"), J(t / "decay.json"); p["rows"] = p["rows"][:DONORS]; R = sum(r["train_range"][1] for r in p["rows"]); d.update(kind="sm249 learning-rate test", training_users=DONORS, arm_users=DONORS, training_reviews=R); p["full_run"]["control_dir"] = (out / "control").relative_to(c["RUN"]).as_posix()
            [(t / a).write_text(json.dumps(b, indent=1)) for a, b in (("protocol.json", p), ("decay.json", d))]; __import__("steady").move(t, out)
        res = out / c["END"] / "result.json"
        if not (res.exists() and J(res).get("status") == "complete"):
            try: c["ticket"](f"MIT Big: learning-rate test, {lr:g}", 28, f"rate-{k}.out", [c["PY"], "-X", "utf8", str(c["RUN"] / "scripts/expertium_decay.py"), "run", "--out", str(out)], dict(RWKV_DELETED_CARDS="neighbour"), ("gpu", "training-source"))
            except SystemExit:
                if (G / "STOP").exists(): raise
                c["log"](f"RATE {k} ({lr:g}): crashed"); continue
        x = c["score"]("stop", 5, **{f"mit-big-rate-{k}": res.parent / "master.pth"})[f"mit-big-rate-{k}"]; got[k] = x["mean"]; c["log"](f"RATE {k} ({lr:g}): stopping donors curve {x['curve']}, instant {x['instant']}")
    small = c["RUN"] / f"artifacts/small-model/sm247-small/e1/{c['END']}/snapshots/users-00400/master.pth"
    if small.exists():
        c["ticket"]("MIT Small after 400 donors: scoring on stop users", 5, "rate-small.out", [c["PY"], "-X", "utf8", str(M / "evaluate2.py"), "stop", f"mit-small-400donors=w64:{small}"]); [c["log"]("RATE reference, MIT Small after 400 donors: " + l[7:].strip()) for l in open(G / "rate-small.out", encoding="utf-8", errors="replace") if l.startswith("SCORES ")]
    if not got: c["stop"]("every learning-rate test crashed")
    best = min(got, key=got.get); (G / "rate.txt").write_text(str(RATES[best])); c["log"](f"RATE chosen: {RATES[best]:g}")


def train(c, n, *prev):
    """One epoch; after a crash, resume from its snapshot at most twice."""
    for a in range(3):
        try: return c["train"]("e", n, *prev)
        except SystemExit:
            if (G / "STOP").exists() or a == 2 or not list((c["OUT"] / f"e{n}").glob("expertium/*/snapshots/latest.json")): raise
            c["log"](f"epoch {n} crashed; resuming from its snapshot, attempt {a + 2} of 3"); time.sleep(60)


def levelled(seen): n = max(seen); return n >= FULL and n - min(seen, key=seen.get) >= PATIENCE


def run():
    c = load(); log = c["log"]; clean(c); log("start; waiting for MIT Small's RWKV-Instant model")
    while "FAMILY DONE" not in F.read_text(encoding="utf-8"):
        if (G / "STOP").exists(): c["stop"]("stop file")
        time.sleep(30)
    probe(c); rate_test(c); prev, seen = (None, 0), {}; other = {(r["model"], r["epoch"]): r["stop"] for r in map(json.loads, history.HIST.read_text().splitlines()) if "stop" in r}
    for n in range(1, EPOCHS + 1):
        clean(c); prev = train(c, n, *prev); tag = f"mit-big-e{n}"; q = history.losses("stop", tag, 300)
        if q is None: c["score"]("stop", 12, **{tag: prev[0] / "master.pth"}); q = history.losses("stop", tag, 300)
        history.ARCH["big"] = "fork"; history.collect(); t = q["reviews"].sum(); a, b = q["curve"].sum() / t, q["instant"].sum() / t; seen[n] = (a + b) / 2; s = lambda k: (lambda o: f"{o['curve']} / {o['instant']}" if o else "-")(other.get((k, n)))
        if f"EPOCH DONE {n} of" not in (G / "big.log").read_text(encoding="utf-8"): log(f"EPOCH DONE {n} of {EPOCHS}: stopping donors curve / instant {a:.6f} / {b:.6f} | same epoch MIT Small {s('MIT Small')}, MIT Tiny {s('MIT Tiny')}")
        o = other.get(("MIT Small", n))
        if n >= 3 and o and seen[n] >= (o["curve"] + o["instant"]) / 2: c["stop"](f"MIT Big is not ahead of MIT Small at epoch {n}")
        if levelled(seen): log(f"no new best for {PATIENCE} epochs; best epoch {min(seen, key=seen.get)}"); break
    log("BIG DONE")


def dry():
    c = load(); c["OUT"] = c["RUN"] / "artifacts/small-model/sm249-dry"; shutil.rmtree(c["OUT"], ignore_errors=True)
    for k in ("small", "old"):
        f = probe_folder(c, k); d, p = c["J"](f / "decay.json"), c["J"](f / "protocol.json"); print(k, d["track"], d["options"], d["training_reviews"], len(p["rows"]), p["full_run"])
    f = c["folder"]("e", 1); d, p = c["J"](f / "decay.json"), c["J"](f / "protocol.json"); s = c["J"](c["RUN"] / "artifacts/small-model/sm247-small/e1/protocol.json"); H = {x["user"] for x in c["J"](history.KEEP / "heldout.json")["donors"]}
    assert [r for r in p["rows"]] == s["rows"] and not H & {r["user_id"] for r in p["rows"]} and "init_master" not in p["full_run"] and "distillation" not in d["options"]; print("epoch 1:", d["training_users"], d["training_reviews"], d["architecture"], d["start"], d["note"], "same donors and order as MIT Small's epoch 1; held-out donors absent; no start model; no teacher"); shutil.rmtree(c["OUT"])


if __name__ == "__main__": {"dry": dry, "run": run}[sys.argv[1]]()

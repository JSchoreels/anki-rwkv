"""SM247: the permanent learning-curve record of the MIT family, so a later training on more donors can be compared epoch by epoch and per review seen.
  collect   for every finished epoch: model copy + checksum, per-user losses (local), one aggregate line in history.jsonl (committed). Idempotent.
  watch     collect every 5 minutes; when a size has all its epochs, score all of them at once on the test donors and the public users (one queue ticket each).
  compare <file A> <file B>   paired comparison of two per-user loss files (same users).
Kept in KEEP: checkpoints/, losses/, heldout.json (which donor files must never be trained on). The test donors' epoch scores are for later comparisons, never for choosing an epoch."""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; L = Path(os.environ["LOCALAPPDATA"]) / "anki-rwkv-donations/sm247"; KEEP = L.parent / "mit-history/20261226"; HIST = S / "history.jsonl"; ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe")
RUN = Path("C:/Users/jonat/workspace/wt/sm174-run/artifacts/small-model"); EV = Path("C:/Users/jonat/workspace/wt/sm246-run/work/mit-eval"); END = "expertium/E89-F65e-F77a"; ARCH = dict(tiny="w64-c1-d2p1u1", small="w64"); J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, b): p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name("tmp-" + p.name); t.write_bytes(b) if isinstance(b, bytes) else np.savez(t, **b); __import__("steady").move(t, p)


def heldout():
    out = KEEP / "heldout.json"
    if out.exists(): return
    g = J(L / "groups.json"); who = {u: k for k in ("stop", "test") for u in g[k]}; uid = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
    D = [dict(user=p["user"], group=who[p["user"]], files=sorted({Path(x).name for x in p["donor"]["paths"]}), collection_ids=sorted({m[0] for x in p["donor"]["paths"] if (m := uid.search(Path(x).name.lower()))})) for p in J(L / "pick.json") if p["user"] in who]; assert len(D) == 1000
    write(out, json.dumps(dict(note="Never train an MIT model on these donors: any later donor group holding one of these files or collection IDs stays held out.", snapshot="2026-12-26", donors=D), indent=1).encode()); [write(KEEP / n, (L / n).read_bytes()) for n in ("groups.json", "trims.json")]


def losses(group, tag, users):
    """Per-user loss sums of one model on one group, or None while a user is missing."""
    f = KEEP / f"losses/{tag}-{group}.npz"
    if f.exists():
        with np.load(f) as z: return {k: z[k] for k in z.files}
    if len(list((EV / group / tag).glob("[0-9]*.npz"))) < users: return None
    R = []
    for p in sorted((EV / group / tag).glob("[0-9]*.npz")):
        with np.load(p) as z: y = z["y"] > 0; R.append([int(p.stem), len(y), y.sum()] + [v for h in ("curve", "instant") for q in [np.clip(z[h].astype(float), 1e-5, 1 - 1e-5)] for v in (-np.where(y, np.log(q), np.log1p(-q)).sum(), q.sum())])
    A = np.array(R, float); d = dict(user=A[:, 0].astype(np.int64), reviews=A[:, 1], recalled=A[:, 2], curve=A[:, 3], curve_p=A[:, 4], instant=A[:, 5], instant_p=A[:, 6]); write(f, d); return d


def collect():
    heldout(); rows = []; done = {}
    for size in ARCH:
        seen = steps = 0
        for n in range(1, 100):
            d = RUN / f"sm247-{size}/e{n}"; r = d / END / "result.json"
            if not r.exists() or J(r).get("status") != "complete" or J(r).get("smoke_only"): break
            x = {**J(r), **(J(d / "whole.json") if (d / "whole.json").exists() else {})}; seen += x["review_presentations"]; steps += x["updates"]; tag = f"mit-{size}-e{n}"; m = d / END / "master.pth"; c = KEEP / f"checkpoints/{tag}.pth"
            if not c.exists(): write(c, m.read_bytes())
            assert sha(c) == sha(m); row = dict(model=f"MIT {size.title()}", snapshot="2026-12-26", phase="constant", epoch=n, donors=x["progress_users"], reviews_per_epoch=x["review_presentations"], reviews_seen=seen, updates=steps, minutes=round(x["training_seconds"] / 60, 1), reviews_per_second=round(x["reviews_per_second"]), learning_rate=float(J(d / "decay.json")["lr"].split()[0]), checkpoint_sha256=sha(c))
            for g, k in (("stop", 300), ("test", 700), ("public", 678)):
                q = losses(g, tag, k)
                if q: t = q["reviews"].sum(); row[g] = dict(users=len(q["user"]), reviews=int(t), curve=round(q["curve"].sum() / t, 6), instant=round(q["instant"].sum() / t, 6), curve_bias=round((q["curve_p"].sum() - q["recalled"].sum()) / t, 5), instant_bias=round((q["instant_p"].sum() - q["recalled"].sum()) / t, 5))
            rows.append(row); done[size] = n
    b = "".join(json.dumps(r) + "\n" for r in rows).encode()
    if not HIST.exists() or HIST.read_bytes() != b: write(HIST, b)
    for tag, g in ((t, g) for t in ("mit-tiny", "anki-tiny", "mit-small", "anki-small") for g in ("test", "public")): losses(g, tag, 700 if g == "test" else 678)      # the short run with its cooldown, and today's Anki models
    return done, rows


def watch():
    while True:
        done, rows = collect(); text = (S / "gpu/chain.log").read_text(encoding="utf-8")
        for size, n in done.items():
            need = [r["epoch"] for r in rows if r["model"] == f"MIT {size.title()}" and not ("test" in r and "public" in r)]
            if f"LONG DONE {size}" in text and need:
                for g in ("test", "public"):
                    with open(S / f"gpu/history-{size}.out", "a") as f: subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm247", "--purpose", f"MIT {size.title()} learning curve: all epochs on {g} users (SM247)", "--claim", "gpu", "--expected-minutes", str(15 if size == "tiny" else 30), "--launched-by", "detached history.py", "--", PY, "-X", "utf8", str(S / "evaluate2.py"), g, *(f"mit-{size}-e{e}={ARCH[size]}:{KEEP / f'checkpoints/mit-{size}-e{e}.pth'}" for e in need)], cwd=ROOT, env={**os.environ, "PYTORCH_JIT": "0"}, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                done, rows = collect()
        if "LONG DONE small" in text and all("test" in r and "public" in r for r in rows): return
        time.sleep(300)


def compare(a, b):
    with np.load(a) as x, np.load(b) as y:
        _, i, j = np.intersect1d(x["user"], y["user"], return_indices=True); assert np.array_equal(x["reviews"][i], y["reviews"][j]); r = np.random.default_rng(0).integers(0, len(i), (5000, len(i))); print(len(i), "users")
        for h in ("curve", "instant"): p, q = x[h][i], y[h][j]; d = 100 * (p[r].sum(1) / q[r].sum(1) - 1); print(h, f"{100 * (p.sum() / q.sum() - 1):+.3f}% [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")


if __name__ == "__main__": m = sys.argv[1]; compare(*sys.argv[2:]) if m == "compare" else print("collected", collect()[0]) if m == "collect" else watch()

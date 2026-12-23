"""After run_seed.py: score SM234-MIXB like the first seed (732 REF + F6, decisive REF, previous answer)."""
import subprocess, sys, time
from pathlib import Path
import run_read as R
S, TAG = R.S, "mixb"
SEED = S / "gpu/seed.log"
R.MODELS[TAG] = (R.SMALL, R.RS / "sm234-mixb-p2" / R.END)
CLOCK = S / "clock-b"

if sys.argv[1:] == ["clock"]:      # inside one queue ticket
    G = CLOCK / "gpu"; G.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for b in range(23):
        if (G / f"mixb-{b}-passed.json").exists(): continue
        if (S / "STOP").exists() or time.time() - t0 > 150 * 60: R.log("SEED SCORE STOP: stop file or budget"); sys.exit(1)
        for x in ("users.json", "raw.jsonl"): (G / f"mixb-{b}-{x}").unlink(missing_ok=True)
        with open(S / "gpu/clock.out", "a", encoding="utf-8") as f:
            rc = subprocess.call([R.PY, "-B", "-X", "utf8", str(CLOCK / "score.py"), "sweep", str(b), "current"], cwd=R.ROOT, stdout=f, stderr=subprocess.STDOUT)
        if rc: R.log(f"SEED SCORE STOP: block {b} exit {rc}"); sys.exit(rc)
    sys.exit(0)

while True:
    t = SEED.read_text(encoding="utf-8") if SEED.exists() else ""
    if "SEED DONE" in t: break
    if "SEED STOP" in t or (S / "STOP").exists(): R.log("SEED SCORE STOP: training stopped"); sys.exit(1)
    time.sleep(30)
R.log("seed scoring start"); R.CAP_MIN = R.used() + 90
_call = subprocess.call
pool = {"v": ("732", "732 set")}


def call(cmd, **kw):
    cmd = list(cmd); cmd[cmd.index("--pool") + 1] = pool["v"][0]
    p = cmd.index("--purpose") + 1
    cmd[p] = cmd[p].replace("Grade-weight read-out (SM234/SM235)", "Small at 20%, second seed (SM234-MIXB)").replace("732 set", pool["v"][1])
    return _call(cmd, **kw)


R.subprocess.call = call
for label, rows, users, target, minutes, pl in (
        (R.REF, "rows-732.jsonl", R.USERS, 723, 14, ("732", "732 set")), (R.F6, "rows-732.jsonl", R.USERS, 723, 18, ("732", "732 set")),
        (R.REF, "rows-decisive.jsonl", S / "users-decisive.json", 761, 18, ("1500", "decisive set"))):
    pool["v"] = pl; key = f"{TAG}/{label}@e2s-query"
    for cap in (0.8, 0.92, 0.92):
        n = len(R.load(R.G / rows).get(key, {}))
        if n >= target: break
        R.score(TAG, label, users, R.G / rows, minutes if n == 0 else 3, cap, dump=False)
    R.log(f"{pl[1]} {key}: {len(R.load(R.G / rows).get(key, {}))} of {target} users")
R.subprocess.call = _call
CLOCK.mkdir(exist_ok=True)
src = (S / "clock/score.py").read_text(encoding="utf-8")
import hashlib
for a, b in (("sm234-mix-p2", "sm234-mixb-p2"), ("arm='mix'", "arm='mixb'"), ("'mix/'+variant", "'mixb/'+variant"),
             ("2e08ede8d7991c34076a130a391beebecdc1f56ce9976404c54d54279384ef7a", hashlib.sha256(R.MODELS[TAG][1].read_bytes()).hexdigest())):
    assert src.count(a) == 1, a
    src = src.replace(a, b)
(CLOCK / "score.py").write_text(src, encoding="utf-8", newline="\n")
(CLOCK / "prefix.py").write_bytes((S / "clock/prefix.py").read_bytes())
with open(S / "gpu/clock-queue.out", "a") as f:
    rc = _call([R.PY, str(R.ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm234-read", "--purpose",
        "Small at 20%, second seed (SM234-MIXB): previous answer, 723 users", "--claim", "gpu", "--expected-minutes", "100", "--launched-by",
        "detached run_seed_score.py", "--", R.PY, "-B", "-X", "utf8", str(Path(__file__).resolve()), "clock"], cwd=R.ROOT, stdin=subprocess.DEVNULL,
        stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
R.log("SEED SCORE DONE" if rc == 0 else f"SEED SCORE STOP: clock ticket exit {rc}")

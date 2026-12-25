"""SM245 answer-time heads: one queue ticket per model (work <key>), then decide on CPU. Detached; finished parts are skipped."""
import json, os, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; G = H / "gpu"; ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); PY = str(ROOT / ".venv/Scripts/python.exe"); T = Path("C:/Users/jonat/workspace/wt/sm245-run"); SM = T / "artifacts/small-model"; SIN = SM / "sm117"
KEYS = {"sm242io": "w64", "sm243io": "w64-c1-d2p1u1"}; HEAD = [PY, "-X", "utf8", str(T / "scripts/sm117_head.py")]; SC = [PY, "-X", "utf8", str(T / "scripts/small_model_heldout.py")]
env = {k: v for k, v in os.environ.items() if not k.startswith(("SM", "HELDOUT", "EXPERTIUM", "RWKV"))}; env.update(SM117_RUN="sm245", PYTORCH_JIT="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")


def log(m):
    with open(G / "heads.log", "a", encoding="utf-8") as f: f.write(f"[sm245 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def users(p): return len({r["user_id"] for r in map(json.loads, open(p, encoding="utf-8")) if "error" not in r}) if p.exists() else 0


def run(key, cmd, **extra):
    with open(G / f"{key}.out", "a", encoding="utf-8") as f: subprocess.run(cmd, cwd=T, env=dict(env, **extra), check=True, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)


def work(key):
    out, rows, master = SM / f"sm245-{key}-head", G / f"{key}-rows.jsonl", H / f"masters/{key}.pth"
    if not (out / "train.json").exists() or json.loads((out / "train.json").read_text()).get("status") != "complete":
        log(f"{key} head training"); run(key, [*HEAD, "train", "--model", key, "--out", str(out), "--buffer-rows", "1000000"])
    t = json.loads((out / "train.json").read_text()); log(f"{key} trained, skipped users {len(t['skipped'])}")
    gc = G / f"grade-check-{key}.json"
    if not gc.exists():
        for tag, p in (("rel", master), ("trunk", out / "master.pth")):
            run(key, [*SC, "--pool", "732", "--users-file", str(SIN / "grade-users.json"), "--model", f"{key}-{tag}=expertium:{KEYS[key]}:{p.as_posix()}", "--only", f"{key}-{tag}/w8+s8", "--inputs", "e2s-query", "--time-limit", "2400",
                      "--split-existing", "--deleted-cards", "neighbour", "--dump", str(H / f"work/grade-{key}"), "--out", str(G / f"grade-rows-{key}.jsonl")])
        run(key, [*HEAD, "gradecompare", "--model", key, "--rows", str(G / f"grade-rows-{key}.jsonl"), "--dump", str(H / f"work/grade-{key}"), "--rel-tag", f"{key}-rel", "--new-tag", f"{key}-trunk", "--users-file", str(SIN / "grade-users.json"), "--out", str(gc)])
    for cap in ("0.8", "0.92"):
        if users(rows) < 723: run(key, [*HEAD, "score", "--model", key, "--head-dir", str(out), "--out", str(rows)], HELDOUT_GPU_MEMORY_FRACTION=cap)
    log(f"{key} scored users {users(rows)}")


if sys.argv[1:2] == ["work"]:
    (H / "work").mkdir(exist_ok=True); work(sys.argv[2]); sys.exit(0)
log("start")
for key in sys.argv[1:] or KEYS:
    with open(G / "queue.out", "a") as f:
        rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm245", "--purpose", f"Answer-time head for the new {'Small' if key == 'sm242io' else 'Tiny'} ({key}, SM245)", "--claim", "gpu", "--expected-minutes", "65", "--launched-by", "detached heads.py", "--",
            PY, "-B", "-X", "utf8", str(Path(__file__).resolve()), "work", key], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    if rc: log(f"HEADS STOP {key}: exit {rc}"); continue
    d = subprocess.run([*HEAD, "decide", "--model", key, "--rows", str(G / f"{key}-rows.jsonl"), "--grade-check", str(G / f"grade-check-{key}.json"), "--train-json", str(SM / f"sm245-{key}-head/train.json")], cwd=T, env=env, capture_output=True, text=True)
    (G / f"decide-{key}.out").write_text(d.stdout + d.stderr, encoding="utf-8"); log(f"{key} HEAD READY, decide exit {d.returncode}: {d.stdout.strip().splitlines()[-1][:300] if d.stdout.strip() else ''}")
log("HEADS DONE")

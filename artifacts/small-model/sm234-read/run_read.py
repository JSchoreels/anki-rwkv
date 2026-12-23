"""Score the four unscored grade-weight arms (see design.md). Detached; resumable (finished users are skipped)."""
import json, os, subprocess, sys, time
from pathlib import Path

W = Path("C:/Users/jonat/workspace/wt")
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv")
PY = str(ROOT / ".venv/Scripts/python.exe")
S = Path(__file__).resolve().parent
G = S / "gpu"
DUMP = S.parents[2] / "work/sm234-read-dump"
R2 = W / "sm195-run"
RS = W / "sm226-run/artifacts/small-model"
END = "expertium/E89-F65e-F77a/master.pth"
USERS = W / "sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
SMALL, TINY = "w64", "w64-c1-d2p1u1"
CAP_MIN, TARGET = 180, 723
MODELS = {"stock": (SMALL, RS / "sm234-stock-p2" / END), "mix": (SMALL, RS / "sm234-mix-p2" / END),
          "mid": (SMALL, RS / "sm234-mid-p2" / END), "light": (TINY, RS / "sm235-light-p2" / END),
          "io-lo": (SMALL, W / "sm179-run/artifacts/small-model/sm205-io-lo-p2" / END)}
ROWS = G / "rows-732.jsonl"


def log(m):
    line = f"[sm234-read {time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(G / "launch.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load(path):
    out = {}
    if Path(path).exists():
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            if "benchmark" in r:
                out.setdefault(r["label"], {})[r["user_id"]] = r
    return out


def used():
    p = G / "gpu-minutes.jsonl"
    return sum(json.loads(l)["minutes"] for l in open(p)) if p.exists() else 0


def score(tag, label, users, rows, minutes, cap, dump=True):
    if (S / "STOP").exists() or used() + minutes > CAP_MIN:
        log("STOP: stop file or GPU budget"); sys.exit(1)
    arch, pth = MODELS[tag]
    env = {k: v for k, v in os.environ.items() if k not in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START",
           "SM11_INPUTS", "SM189_ZERO_GATE", "SM189_WRITERS", "SM189_SOURCE", "RWKV_NO_JIT", "SM179_TIME_DATA")}
    env.update(SM179_INPUTS="session", PYTORCH_JIT="0", HELDOUT_GPU_MEMORY_FRACTION=str(cap), T0=str(G / ".t0"))
    cmd = [PY, "-X", "utf8", str(R2 / "scripts/small_model_heldout.py"), "--pool", "732", "--users-file", str(users),
           "--model", f"{tag}=expertium:{arch}:{pth.as_posix()}", "--only", f"{tag}/{label}", "--inputs", "e2s-query",
           "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows", "--prior-buckets",
           "0,1,3,5,9,16,32,128,300,1000", "--time-limit", "9000", "--out", str(rows)]
    if dump:
        cmd += ["--dump", str(DUMP)]
    child = "import os,subprocess,sys,time;open(os.environ['T0'],'w').write(str(time.time()));sys.exit(subprocess.call(sys.argv[1:]))"
    q = [PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm234-read", "--purpose",
         f"Grade-weight read-out (SM233/SM234/SM235): scoring {tag} at {label} on the 732 set", "--claim", "gpu",
         "--expected-minutes", str(minutes), "--launched-by", "detached run_read.py", "--", PY, "-c", child] + cmd
    (G / ".t0").unlink(missing_ok=True)
    with open(G / "score.out", "a", encoding="utf-8") as f:
        rc = subprocess.call(q, cwd=R2, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    if (G / ".t0").exists():
        m = (time.time() - float((G / ".t0").read_text())) / 60
        with open(G / "gpu-minutes.jsonl", "a") as f:
            f.write(json.dumps({"what": f"{tag} {label}", "minutes": round(m, 2)}) + "\n")
    log(f"exit {rc}: {tag} {label}")
    if rc:
        sys.exit(rc)


def main():
    DUMP.mkdir(parents=True, exist_ok=True)
    for t in ("stock", "mix", "mid", "light"):
        r = json.load(open(MODELS[t][1].parent / "result.json"))
        assert r["status"] == "complete", t
    log("start")
    # smoke: the scorer must reproduce saved SM205 rows on three short users
    if not (G / "smoke-ok").exists():
        ref = load(W / "sm205/artifacts/small-model/sm205/gpu/sm205-rows-732.jsonl")[f"io-lo/{REF}@e2s-query"]
        ids = sorted(ref, key=lambda u: ref[u]["reviews"])[100:103]
        (G / "smoke-users.json").write_text(json.dumps({"users": ids}))
        (G / "smoke-rows.jsonl").unlink(missing_ok=True)
        score("io-lo", REF, G / "smoke-users.json", G / "smoke-rows.jsonl", 3, 0.8, dump=False)
        new = load(G / "smoke-rows.jsonl")[f"io-lo/{REF}@e2s-query"]
        d = [abs(new[u]["instant_log_loss"] - ref[u]["instant_log_loss"]) for u in ids]
        log(f"smoke: {len(new)} users, max difference {max(d):.2e}")
        assert len(new) == 3 and max(d) < 1e-6, d
        (G / "smoke-ok").touch()
    for label, minutes, tags in ((REF, 14, ("stock", "mix", "mid", "light")), (F6, 18, ("stock", "mix", "mid"))):
        for t in tags:
            key = f"{t}/{label}@e2s-query"
            for cap in (0.8, 0.92, 0.92):
                n = len(load(ROWS).get(key, {}))
                if n >= TARGET:
                    break
                score(t, label, USERS, ROWS, minutes if n == 0 else 3, cap)
            log(f"{key}: {len(load(ROWS).get(key, {}))} of {TARGET} users")
    log(f"READ DONE, {used():.1f} GPU minutes")


if __name__ == "__main__":
    main()

"""After heads.py: package the answer-time heads into the fork worktree and compare each with the head it replaces. usage: head_into_fork.py <key> ..."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; W = Path("C:/Users/jonat/workspace/wt"); T = W / "sm245-run"; FORK = W / "fork-sm245"; RC = Path("C:/Users/jonat/workspace/rc-sm245")
OLD = {"sm242io": W / "sm119/artifacts/small-model/sm119/gpu/sm119-sm113-rows.jsonl", "sm243io": W / "sm138/artifacts/small-model/sm138/gpu/sm138-sm130io-rows.jsonl"}
env = {k: v for k, v in os.environ.items() if not k.startswith(("SM", "RWKV"))}; env.update(CUDA_VISIBLE_DEVICES="", RWKV_DELETED_CARDS="neighbour", PYTORCH_JIT="0", RWKV_NO_JIT="1", SM117_RUN="sm245", RWKV_TESTVECTOR_DATA="C:/Users/jonat/workspace/rc-sm219/work/synth")
rows = lambda p: {r["user_id"]: r for r in map(json.loads, open(p, encoding="utf-8")) if "error" not in r}; ok = True
BUNDLE = "--bundle" in sys.argv          # package even if the limit is missed: for a model that ships loadable by key, not as a default
for key in [a for a in sys.argv[1:] if a[0] != "-"]:
    a, b = rows(H / f"gpu/{key}-rows.jsonl"), rows(OLD[key]); us = sorted(u for u in set(a) & set(b) if a[u]["review_th_sha256"] == b[u]["review_th_sha256"])
    g = lambda r: (r["time"]["model"]["cond"]["ll"], r["time"]["model"]["cond"]["n"]); x, y = np.array([g(a[u]) for u in us], float), np.array([g(b[u]) for u in us], float); assert (x[:, 1] == y[:, 1]).all()
    idx = np.random.default_rng(0).integers(0, len(us), (10000, len(us))); d = 100 * (x[idx, 0].sum(1) / y[idx, 0].sum(1) - 1); v = 100 * (x[:, 0].sum() / y[:, 0].sum() - 1)
    gate = json.loads((T / f"artifacts/small-model/sm245/{key}-gate.json").read_text())["gate"]; good = gate["pass"] and v <= .1; ok &= good
    print(f"{key}: answer-time LogLoss given the grade {x[:, 0].sum() / x[:, 1].sum():.4f} vs {y[:, 0].sum() / y[:, 1].sum():.4f} for the head it replaces, {v:+.3f}% [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], {len(us)} users; gate {gate}; {'OK' if good else 'NOT OK'}")
    if good or (BUNDLE and gate["pass"]):
        subprocess.run([sys.executable, "-X", "utf8", str(T / "artifacts/small-model/sm245/time_heads_package.py"), key, "--fork", str(FORK), "--head-dir", str(T / f"artifacts/small-model/sm245-{key}-head"), "--master", str(H / f"masters/{key}.pth"),
                        "--vectors", str(RC / f"models/{key}/testvectors")], cwd=T, env=env, check=True, stdout=open(H / f"gpu/package-{key}.out", "w"), stderr=subprocess.STDOUT); print(f"{key}: head written into the fork worktree")
sys.exit(0 if ok else 1)

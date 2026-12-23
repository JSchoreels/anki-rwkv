"""SM234-MIXB: SM234-MIX with training seed 2025, through scripts/factory_live_train.py's own input checks.
check = CPU input checks only; work = both passes (called inside the queue ticket); no argument = queue it.
Resumable: an unfinished pass continues from its last snapshot; a finished pass is verified, not repeated."""
import hashlib, importlib.util, json, math, os, random, subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv")
PY = str(ROOT / ".venv/Scripts/python.exe")
KEY, SEED = "SM234-MIXB", 2025
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("live", ROOT / "scripts/factory_live_train.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
T.ARMS[KEY] = 0.2


def log(m):
    with open(S / "gpu/seed.log", "a", encoding="utf-8") as f:
        f.write(f"[sm234-seed {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def prepared():
    p, d, ex = T.prepare(KEY)
    ref_p = json.load(open(T.output("SM234-MIX", 1) / "protocol.json")); ref_d = json.load(open(T.output("SM234-MIX", 1) / "decay.json"))
    a, b = json.loads(json.dumps(p)), json.loads(json.dumps(ref_p))
    a["full_run"].pop("control_dir", None); b["full_run"].pop("control_dir", None)
    assert a == b and d["options"] == ref_d["options"], "differs from SM234-MIX before the seed change"
    d["options"]["training_seed"] = SEED
    return p, d, ex


def verify(n, opts, offset):
    case = T.output(KEY, n) / T.CASE
    r = T.load(case / "result.json")
    assert r["status"] == "complete" and r["options"] == opts and r["updates"] == 22006 and r["progress_users"] == 8000
    assert r["update_offset_end"] == offset + 22006 and r["instant_recall_kappa"] == .2 and r["review_presentations"] == T.REVIEWS
    assert r["training_instant_labels"] == 503568522 and r["provenance"]["git_commit"] == T.COOL_REV and not r["provenance"]["git_dirty"]
    seeds = 0
    with open(T.output("SM234-MIX", n) / T.CASE / "updates.jsonl") as o, open(case / "updates.jsonl") as w:
        for i, (x, y) in enumerate(zip(o, w, strict=True)):
            u, v = json.loads(x), json.loads(y)
            assert all(u[k] == v[k] for k in ("user_id", "offset", "reviews", "curve_labels", "instant_labels", "lr"))
            assert math.isfinite(v["loss"]) and math.isfinite(v["gradient_norm"])
            seeds += u["seed"] != v["seed"]
    assert i + 1 == 22006 == seeds, "order or seed"
    return dict(master=T.sha(case / "master.pth"), optimizer=T.sha(case / "optimizer.pth"), offset=r["update_offset_end"],
                minutes=r["training_seconds"] / 60, reviews_per_second=r["reviews_per_second"])


def work():
    p, d, ex = prepared(); full = p["full_run"]; done = []
    for n in (1, 2):
        out = T.output(KEY, n)
        if n == 2:
            random.Random(2).shuffle(p["rows"]); prev = T.output(KEY, 1) / T.CASE
            full.update(init_master=str(prev / "master.pth"), init_optimizer=str(prev / "optimizer.pth"),
                        optimizer_state="continued from pass 1 (Muon state of p1's end)", update_offset=done[0]["offset"],
                        lr_resume=dict(total_reviews=2 * T.REVIEWS, reviews_offset=T.REVIEWS))
            d.update(source_case=str(prev), source_update_offset_end=full["update_offset"], start_master_sha256=done[0]["master"])
        full["control_dir"] = (out / "control").relative_to(T.COOL).as_posix()
        assert ex.check_protocol(p, require_public=True)
        T.source(T.COOL, T.COOL_REV)
        if out.exists():
            # the trainer rewrites protocol.json on a resume; a resumed pass then needs a manual update-order check
            assert T.load(out / "decay.json") == d, "existing folder differs"
        else:
            out.mkdir(); T.freeze(out / "protocol.json", p); T.freeze(out / "decay.json", d)
        res = out / T.CASE / "result.json"
        if not (res.exists() and T.load(res).get("status") == "complete"):
            log(f"pass {n} start")
            with open(S / "gpu/seed-train.out", "a", encoding="utf-8") as f:
                subprocess.run([*T.PY, str(T.COOL / "scripts/expertium_decay.py"), "run", "--out", str(out)], env=T.environment(T.COOL),
                               cwd=T.COOL, check=True, stdout=f, stderr=subprocess.STDOUT)
        r = verify(n, d["options"], full["update_offset"]); done.append(r)
        log(f"pass {n} complete: {r['minutes']:.1f} min, {r['reviews_per_second']:.0f} reviews/s")
    log("SEED DONE")


if sys.argv[1:] == ["check"]:
    p, d, _ = prepared(); print("ok", len(p["rows"]), d["options"]["training_seed"], d["options"]["instant_recall_kappa"])
elif sys.argv[1:] == ["work"]:
    try: work()
    except BaseException as e: log(f"SEED STOP: {type(e).__name__}: {str(e)[:300]}"); raise
else:
    rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm234", "--purpose",
        "Small with 20% grade weight, second seed (SM234-MIXB)", "--claim", "gpu", "--claim", "training-source", "--expected-minutes", "680",
        "--launched-by", "detached run_seed.py", "--", PY, "-B", "-X", "utf8", str(S / "run_seed.py"), "work"], cwd=ROOT,
        stdin=subprocess.DEVNULL, stdout=open(S / "gpu/seed-queue.out", "a"), stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    if rc: log(f"SEED STOP: ticket exit {rc}")

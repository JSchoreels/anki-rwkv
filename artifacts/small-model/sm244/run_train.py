"""SM244-NEARBY: the control in control.json plus the nearby-cards input, through scripts/factory_live_train.py's input checks.
check = CPU input checks; work = both passes (inside the queue ticket); no argument = queue it. Resumable from snapshots."""
import importlib.util, json, math, os, random, subprocess, sys, time
from pathlib import Path
S = Path(__file__).resolve().parent
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv")
PY = str(ROOT / ".venv/Scripts/python.exe")
KEY = "SM244-NEARBY"; C = json.load(open(S / "control.json")); CTL, K = C["control"], C["grade_weight"]; NEW = Path("C:/Users/jonat/workspace/wt/sm244-run")
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("live", ROOT / "scripts/factory_live_train.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
_small, _out = T.small, T.output
T.small = lambda k: k == KEY or _small(k)
_env = T.environment


def mine(n): return NEW / f"artifacts/small-model/sm244-nearby-p{n}"
def environment(tree): return dict(_env(T.COOL), PYTHONPATH=str(NEW), SM179_INPUTS="nearby")
def revision(): return subprocess.check_output(["git", "-C", str(NEW), "rev-parse", "HEAD"], text=True).strip()


assert revision() == C["trainer"] and (CTL, K) in (("SM242-MIX", .2), ("SM238-NONE", 1.0))
T.ARMS[KEY] = 1.0            # the packet's own hash checks run at the control's weight; K is set after them
T.SESSION_KEEP[KEY] = ()


def log(m):
    with open(S / "gpu/train.log", "a", encoding="utf-8") as f:
        f.write(f"[sm244 {time.strftime('%m-%d %H:%M:%S')}] {m}\n")


def prepared():
    T.output = lambda k, n: _out(k + "-unused", n) if k == KEY else _out(k, n)   # allow a resume past the "no output yet" check
    try: p, d, ex = T.prepare(KEY)
    finally: T.output = _out
    a, b = json.loads(json.dumps(p)), json.load(open(_out("SM238-NONE", 1) / "protocol.json"))
    for x in (a, b): x["full_run"].pop("control_dir", None)
    assert a == b and d["options"] == json.load(open(_out("SM238-NONE", 1) / "decay.json"))["options"], "differs from the control before K"
    d["options"]["instant_recall_kappa"] = K
    d["options"]["architecture"] = dict(base="w64", zero_features=[22])      # the six columns are read; the control masks them
    return p, d, ex


def verify(n, opts, offset):
    case = mine(n) / T.CASE; r = T.load(case / "result.json"); c = T.load(_out(CTL, n) / T.CASE / "result.json")
    assert r["status"] == "complete" and r["options"] == opts and r["updates"] == 22006 and r["progress_users"] == 8000
    assert r["update_offset_end"] == offset + 22006 and r["instant_recall_kappa"] == K and r["review_presentations"] == T.REVIEWS
    assert r["training_instant_labels"] == c["training_instant_labels"] == 503568522
    assert r["provenance"]["git_commit"] == C["trainer"] and not r["provenance"]["git_dirty"]
    with open(_out(CTL, n) / T.CASE / "updates.jsonl") as o, open(case / "updates.jsonl") as w:
        for i, (x, y) in enumerate(zip(o, w, strict=True)):
            u, v = json.loads(x), json.loads(y)
            assert all(u[k] == v[k] for k in ("user_id", "offset", "reviews", "seed", "curve_labels", "instant_labels", "lr"))
            assert math.isfinite(v["loss"]) and math.isfinite(v["gradient_norm"])
    assert i + 1 == 22006
    return dict(master=T.sha(case / "master.pth"), offset=r["update_offset_end"], minutes=r["training_seconds"] / 60, rps=r["reviews_per_second"])


def work():
    p, d, ex = prepared(); full = p["full_run"]; done = []
    for n in (1, 2):
        out = mine(n)
        if n == 2:
            random.Random(2).shuffle(p["rows"]); prev = mine(1) / T.CASE
            full.update(init_master=str(prev / "master.pth"), init_optimizer=str(prev / "optimizer.pth"),
                        optimizer_state="continued from pass 1 (Muon state of p1's end)", update_offset=done[0]["offset"],
                        lr_resume=dict(total_reviews=2 * T.REVIEWS, reviews_offset=T.REVIEWS))
            d.update(source_case=str(prev), source_update_offset_end=full["update_offset"], start_master_sha256=done[0]["master"])
        full["control_dir"] = (out / "control").relative_to(NEW).as_posix()
        assert ex.check_protocol(p, require_public=True)
        T.source(NEW, C["trainer"])
        if out.exists(): assert T.load(out / "decay.json") == d, "existing folder differs"
        else: out.mkdir(parents=True); T.freeze(out / "protocol.json", p); T.freeze(out / "decay.json", d)
        res = out / T.CASE / "result.json"
        if not (res.exists() and T.load(res).get("status") == "complete"):
            log(f"pass {n} start")
            with open(S / "gpu/train.out", "a", encoding="utf-8") as f:
                subprocess.run([*T.PY, str(NEW / "scripts/expertium_decay.py"), "run", "--out", str(out)], env=environment(NEW),
                               cwd=NEW, check=True, stdout=f, stderr=subprocess.STDOUT)
        r = verify(n, d["options"], full["update_offset"]); done.append(r)
        log(f"pass {n} complete: {r['minutes']:.1f} min, {r['rps']:.0f} reviews/s, master {r['master']}")
    log("TRAIN DONE")


if sys.argv[1:] == ["check"]:
    p, d, _ = prepared(); print("ok", len(p["rows"]), d["options"]["training_seed"], d["options"]["instant_recall_kappa"], d["options"]["architecture"])
elif sys.argv[1:] == ["work"]:
    try: work()
    except BaseException as e: log(f"TRAIN STOP: {type(e).__name__}: {str(e)[:300]}"); raise
else:
    rc = subprocess.call([PY, str(ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm244", "--purpose",
        "Small with nearby cards (SM244-NEARBY)", "--claim", "gpu", "--claim", "training-source", "--expected-minutes", "690",
        "--launched-by", "detached run_train.py", "--", PY, "-B", "-X", "utf8", str(S / "run_train.py"), "work"], cwd=ROOT,
        stdin=subprocess.DEVNULL, stdout=open(S / "gpu/queue.out", "a"), stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    if rc: log(f"TRAIN STOP: ticket exit {rc}")

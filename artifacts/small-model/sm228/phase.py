"""Tiny update timing. CPU prefix parity and one isolated timed child, invoked by the launcher."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from itertools import islice

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
MAIN = Path("C:/Users/jonat/workspace/anki-rwkv")
PIN = MAIN.parent / "wt/sm226-run"
SOURCE = PIN / "artifacts/small-model/sm226-mix-p1"
CASE = Path("expertium/E89-F65e-F77a")
OUT = HERE / "gpu"
RUN = OUT / "sample"
BASE = "75299740cff05894ef42d7ad990666691efdd2da"
TIME = "93a7e8242690022d75943f67943901f81c556b0e"
DATA = MAIN / "artifacts/training-data/dq08-v2"
TRAINER = "2e4568b550095b2153acca40e93c4fca1db9eaba2b8228e9a57e47df490f5268"
PINNED = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args], text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source():
    return hashlib.sha256((TREE / "scripts/gpu_r01_training.py").read_text().encode()).hexdigest()


def history():
    with (SOURCE / CASE / "updates.jsonl").open() as stream:
        return [json.loads(line) for line in islice(stream, 25)]


def prepare(root):
    assert __debug__ and not (OUT / "STOP").exists() and not (MAIN / "artifacts/factory-page/codex/PAUSE").exists()
    assert git(PIN, "rev-parse", "HEAD") == PINNED and not git(PIN, "status", "--porcelain")
    assert source() == TRAINER
    sys.path.insert(0, str(MAIN / "scripts"))
    import training_exclusion as exclusion
    for rev, digest in [(BASE, "dfa43152911a3415338bede77cfbeebfb1e557ca6fb922031a61489d39751416"),
                        (TIME, "3f335eda065fb1b4e98a879aea2f98ba55b08f044eef1673902479937b922782")]:
        assert exclusion.verify_view(DATA / rev, rev + "+dq08-v2")["sha256"] == digest
    sys.path.pop(0)
    p, d = read(SOURCE / "protocol.json"), read(SOURCE / "decay.json")
    f = p["full_run"]
    assert not f["evaluate"] and p["dataset_revision"] == BASE + "+dq08-v2"
    assert Path(p["dataset_path"]).resolve() == (DATA / BASE).resolve()
    assert f["lr_resume"] == dict(total_reviews=1159171972, reviews_offset=0, segment=True)
    assert f["optimizer_state"] == "fresh" and f["update_offset"] == 905198
    assert sha(Path(f["init_master"])) == d["sm226"]["start_master_sha256"] == "9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91"
    opts = d["options"]
    assert opts == read(SOURCE / CASE / "result.json")["options"]
    assert opts["training_seed"] == 2026 and opts["instant_recall_kappa"] == 0.2
    assert not any(opts.get(k) for k in ("worker_frames", "sample_cache", "preprocessing_cache", "distillation"))
    assert not os.environ.get("GPU_R01_SHARED_DATA_PATH")
    os.environ.update(GPU_BATCH1_DATA_PATH=str(DATA / BASE), SM179_TIME_DATA=str(DATA / TIME),
                      SM179_INPUTS="session", RWKV_DELETED_CARDS="neighbour")
    os.chdir(root)
    sys.path.insert(0, str(root))
    p["evaluation_rows"] = []
    p["rows"] = p["rows"][:7]
    assert sum(r["train_range"][1] for r in p["rows"]) == 690115
    f["control_dir"] = (RUN / "control").relative_to(TREE).as_posix()
    return p, d


def check(root):
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p, d = prepare(root)
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from scripts import gpu_batch1 as loader
    from scripts.gpu_r01_staging import training_batches
    from scripts.expertium_options import CatchUp
    from rwkv import extra_inputs
    torch.set_num_threads(1)
    assert Path(loader.__file__).resolve().is_relative_to(root)
    assert loader.DATA.resolve() == (DATA / BASE).resolve()
    assert extra_inputs.MODE == "session" and Path(os.environ[extra_inputs.TIME_ENV]) == DATA / TIME
    opts = d["options"]
    schedule = CatchUp(opts, p["full_run"], p["rows"])
    saved = history()
    labels, tensors = hashlib.sha256(), hashlib.sha256()
    def feed(h, b):
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    total = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        batches = training_batches(p["rows"], 32768, 2026, pool, opts, None, 2)
        for i, ((row, item), prior) in enumerate(zip(batches, saved, strict=True)):
            key = [row["user_id"], item.offset, item.reviews, item.seed]
            assert key == [prior[k] for k in ("user_id", "offset", "reviews", "seed")]
            assert schedule.learning_rate(i, 905198, total) == prior["lr"]
            total += item.reviews
            feed(labels, json.dumps(key).encode())
            for x in loader.batch_tensors(item.batch):
                feed(tensors, str((x.dtype, tuple(x.shape))).encode())
                feed(tensors, x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            y = item.batch.labels
            for m, k in [((1-y[:,:,6])*y[:,:,4], "curve_labels"), (y[:,:,6]*y[:,:,4], "instant_labels")]:
                assert int(m.sum()) == prior[k] and torch.equal(m, m.bool().to(m.dtype))
                feed(labels, m.byte().contiguous().numpy().tobytes())
    assert total == 690115 and len(saved) == 25
    return dict(training_masks=labels.hexdigest(), batches=tensors.hexdigest(), reviews=total,
                protocol=sha(SOURCE / "protocol.json"), decay=sha(SOURCE / "decay.json"),
                trainer=source(), prefix=hashlib.sha256(json.dumps(saved,sort_keys=True).encode()).hexdigest())

def timed():
    receipt = read(OUT / "isolated.json")
    assert sha(OUT / "original.json") == sha(OUT / "isolated.json") == "65163a4b6f5a4755284bc4c8829346bde6774d7448fa7c686bd43452b1f9c9f5"
    assert git(TREE, "rev-parse", "HEAD") == git(TREE, "rev-parse", "origin/codex/sm228")
    assert not git(TREE, "status", "--porcelain")
    assert sha(SOURCE / "protocol.json") == receipt["protocol"] and sha(SOURCE / "decay.json") == receipt["decay"]
    assert hashlib.sha256(json.dumps(history(),sort_keys=True).encode()).hexdigest() == receipt["prefix"]
    p, d = prepare(TREE)
    RUN.mkdir(exist_ok=False)
    for name, value in [("protocol", p), ("decay", d)]:
        (RUN / (name + ".json")).write_text(json.dumps(value))
    from scripts import expertium_decay
    assert Path(expertium_decay.__file__).resolve().is_relative_to(TREE)
    rc = expertium_decay.run(RUN)
    if rc:
        return rc
    report = read(RUN / CASE / "result.json")
    reference = read(SOURCE / CASE / "result.json")
    assert report["status"] == "complete" and report["review_presentations"] == 690115
    assert report["initial_parameter_sha256"] == reference["initial_parameter_sha256"]
    assert report["options"] == reference["options"] and report["training_instant_labels"] == 642510
    assert report["provenance"]["git_commit"] == git(TREE, "rev-parse", "HEAD")
    assert not report["provenance"]["git_dirty"]
    phases = report["phase_ms"]
    rows = [json.loads(v) for v in (RUN / CASE / "updates.jsonl").read_text().splitlines()]
    fields = ("step","user_id","offset","reviews","seed","lr","loss","gradient_norm","instant_labels","curve_labels")
    for i, (row, old, times) in enumerate(zip(rows, history(), phases, strict=True)):
        for field in fields:
            if row[field] != old[field]:
                raise ValueError(f"Mismatch in update {i+1}, field {field}")
        assert len(times) == 7 and all(math.isfinite(x) and x >= 0 for x in times)
        assert abs(sum(times) - row["gpu_ms"]) < 0.01
    assert len(rows) == 25
    (OUT / "passed.json").write_text(json.dumps(dict(updates=25, matched=True, trainer=source())))
    print("All 25 saved updates match. Event intervals reconcile.")
    return 0


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] in (["original"], ["isolated"]):
        result = check(PIN if sys.argv[1]=="original" else TREE)
        with (OUT / (sys.argv[1] + ".json")).open("x") as stream:
            json.dump(result, stream)
        print(sys.argv[1], "verified", result["reviews"], "presentations, 25 updates")
    elif sys.argv[1:] == ["timed"]:
        raise SystemExit(timed())
    else:
        raise SystemExit("use original or isolated for CPU preflight")

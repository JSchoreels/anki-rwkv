"""Review the two proposed Tiny masks without changing a registered launcher."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile


DRAFTS = {
    "factory_live_train": ("f07f68d9db24d3f13aefeaac5f7ff32116e1abebe886a4b4ad723a61185cda69",
                           "43543cf878a072445c454f55b81e567aed9678e52c17614a39a00d58cea9d8fa"),
    "check_factory_session": ("1420ae12bb664a3b103f488fb6d25118769b3e82f7ca8d8437693bcad7db7603",
                              "7a56468ac9b41e547c6b69d45065ad4cc7ab651e1de6fa1e474f7d5c14d6587e"),
}
PLAN = "0a77c0955db5490f4e5f6d0032030f458e39719c9c13c74dae9ddaa6823837eb"
OPTIONS = "b7663cb0aa2da12a23e59026dcfc96c2aeb2fb38268380a293afcdf4627440d1"
BASE = "w64-c1-d2p1u1"
MASKS = {"SM239-GAP": [22, 25, 26, 27, 28, 29], "SM239-BOTH": [22, 25, 26, 27]}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def isolated_modules(root, scratch, diff):
    assert sha(diff) == "1e9356e0ca3eb88ac09f2c7d0a33aba92ac0e7c8515d5af9e883954bf94565ed"
    for name, (original, draft) in DRAFTS.items():
        assert name not in sys.modules
        path = root / "scripts" / (name + ".py")
        assert sha(path.read_bytes()) == original
        section = diff.decode().split("--- a/scripts/" + path.name + "\n", 1)[1].split("--- a/", 1)[0]
        additions = [line[1:] for line in section.splitlines() if line.startswith("+ ")]
        assert len(additions) == 2
        modified = path.read_text(encoding="utf-8").replace("\n}", "\n" + "\n".join(additions) + "\n}", 1)
        assert sha(modified.encode()) == draft
        with (scratch / path.name).open("xb") as f:
            f.write(modified.encode())
    sys.path.insert(0, str(scratch))
    try:
        live, expected = [importlib.import_module(name) for name in DRAFTS]
    finally:
        sys.path.pop(0)
    assert expected.live is live
    for module in (live, expected):
        path = Path(module.__file__).resolve()
        assert path.parent == scratch and sha(path.read_bytes()) == DRAFTS[module.__name__][1]
    return live, expected


def check(diff, workspace):
    """Call only prepare(), never the stock all-arm check or run(). One disposable process."""
    if not __debug__ or not sys.dont_write_bytecode or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Require CPU isolation and assertions")
    root = Path.cwd().resolve()
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    with tempfile.TemporaryDirectory(dir=workspace) as temp:
        scratch = Path(temp).resolve()
        live, expected = isolated_modules(root, scratch, diff)
        assert live.ROOT == root and live.COOL_REV == "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
        assert set(expected.EXPECTED) == set(live.SESSION_KEEP)
        assert live.CONTROLS[BASE] == ("sm226-stock", 185825, PLAN, OPTIONS,
                                      "a731ba65c6addc09f3e6fac08f80c6c9cfa6e91763f2919d4cc645a2ee68e25d")
        outputs = {live.output(k, n).resolve() for k in MASKS for n in (1, 2)}
        assert len(outputs) == 4 and all(not p.exists() for p in outputs)
        assert outputs == {(live.MODELS / f"{k.lower()}-p{n}").absolute()
                           for k in MASKS for n in (1, 2)}
        assert all(p.parent == live.MODELS.resolve() for p in outputs)

        def forbid(*args, **kwargs):
            raise RuntimeError("Unexpected execution or write")

        live.freeze = live.run = live.extra = expected.verify = forbid
        proofs = []
        for key, mask in MASKS.items():
            assert expected.EXPECTED[key] == mask
            protocol, decay, exclusion = live.prepare(key)
            assert Path(exclusion.__file__).resolve() == root / "scripts/training_exclusion.py"
            assert digest(protocol) == PLAN and decay["study"] == key
            assert Path(protocol["dataset_path"]) == live.BASE
            assert protocol["dataset_revision"] == live.BASE.name + "+dq08-v2"
            full = protocol["full_run"]
            assert not protocol["evaluation_rows"] and not full["evaluate"]
            assert full["optimizer_state"] == "fresh" and not full.get("init_optimizer")
            assert full["lr_resume"] == dict(total_reviews=1159171972, reviews_offset=0, segment=True)
            assert sha(Path(full["init_master"]).read_bytes()) == (
                "9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91")
            opts = decay["options"]
            assert digest(dict(opts, architecture=BASE)) == OPTIONS
            assert opts["architecture"] == dict(base=BASE, zero_features=mask)
            assert opts["training_seed"] == 2026 and opts["instant_recall_kappa"] == 1
            assert opts["curve_loss_weight"] == 0 and not opts.get("distillation")
            proofs.append(digest([key, PLAN, opts]))
        assert len(set(proofs)) == 2 and all(not p.exists() for p in outputs)
        assert not any(name in sys.modules for name in ("torch", "cupy", "expertium"))
        for name, (original, draft) in DRAFTS.items():
            assert sha((root / "scripts" / (name + ".py")).read_bytes()) == original
            assert sha((scratch / (name + ".py")).read_bytes()) == draft
        return dict(arms=len(proofs), absent_outputs=len(outputs), plan=PLAN, options=OPTIONS,
                    evidence=digest(proofs))

#!/usr/bin/env python
"""SM212: interp() upper-clamp check for outside PR #4 (clamp label_elapsed_seconds to point_space[-1], right_idx to num_points-1).

  check_sm212.py interp [--mode eager|script]   old (git HEAD) vs patched interp() on the four classes, CPU only
  check_sm212.py data [--root DIR] [--users all|lt5000|732]  max interval and count above the top knot, aggregate numbers only

eager = PYTORCH_JIT=0 (the script_method decorator is inert); script = TorchScript path (only the two SrsRWKV classes are
scripted; the two *_rnn classes are plain nn.Module in the repo).  Old sources are read with `git show HEAD:<path>` from the
branch's parent commit (origin/main) into a temp dir, so the comparison needs no outside code.
"""
import argparse, importlib.util, json, math, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLASSES = {
    "rwkv.SrsRWKV": ("rwkv/model/srs_model.py", "SrsRWKV", "rwkv"),
    "rwkv.SrsRWKVRnn": ("rwkv/model/srs_model_rnn.py", "SrsRWKVRnn", "rwkv"),
    "expertium.SrsRWKV": ("expertium/model/srs_model.py", "SrsRWKV", "expertium"),
    "expertium.SrsRWKVRnn": ("expertium/model/srs_model_rnn.py", "SrsRWKVRnn", "expertium"),
}


def load(path, cls, tag, source=None):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


def build(cls_obj, family):
    import torch
    if family == "rwkv":
        from rwkv.architecture import DEFAULT_ANKI_RWKV_CONFIG as cfg
    else:
        from expertium.architecture import DEFAULT_ANKI_RWKV_CONFIG as cfg
    torch.manual_seed(0)
    return cls_obj(cfg)


def run_interp(mode):
    if mode == "eager":
        os.environ["PYTORCH_JIT"] = "0"
    sys.path.insert(0, str(ROOT))
    import torch
    import numpy as np
    tmp = Path(tempfile.mkdtemp(prefix="sm212_old_"))
    report = {}
    for name, (rel, cls, fam) in CLASSES.items():
        old_src = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout
        old_path = tmp / (name.replace(".", "_") + "_old.py")
        old_path.write_bytes(old_src)
        old = build(load(str(old_path), cls, "old_" + name), fam)
        new = build(load(str(ROOT / rel), cls, "new_" + name), fam)
        n = old.num_points
        ps = (0.5 + (torch.exp(torch.linspace(0, old.point_spread, n)) - 1) * (np.e ** (old.max_e - old.point_spread)))
        top = ps[-1].item()
        knots = ps.clone()
        below = torch.nextafter(ps, torch.zeros_like(ps))
        above = torch.nextafter(ps, torch.full_like(ps, float("inf")))
        mids = (ps[1:] + ps[:-1]) / 2
        extra = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 59.0, 60.5, 3600.0, 86400.0, 86400.5, 1e6, 1e7, 3.15e8])
        rnd = torch.exp(torch.rand(20000) * math.log(top))
        frac = torch.rand(2000) * 100
        grid = torch.cat([knots, below, above, mids, extra, rnd, frac, torch.tensor([top])])
        inrange = grid[grid <= top].unsqueeze(-1).contiguous()
        g = torch.Generator().manual_seed(1)
        res = {}
        for tag, logits_scale in (("randn", 1.0), ("randn_x5", 5.0)):
            logits = torch.randn(inrange.shape[0], n, generator=g) * logits_scale
            o, p = old.interp(logits, inrange), new.interp(logits, inrange)
            res[f"in_range_bit_identical_{tag}"] = bool(torch.equal(o, p))
            res[f"in_range_points_{tag}"] = int(inrange.shape[0])
        # float64 labels (pandas float columns), same grid
        logits = torch.randn(inrange.shape[0], n, generator=g)
        try:
            res["in_range_bit_identical_float64_labels"] = bool(torch.equal(old.interp(logits, inrange.double()), new.interp(logits, inrange.double())))
        except Exception as e:
            res["in_range_bit_identical_float64_labels"] = f"error {type(e).__name__}: {str(e)[:80]}"
        # above the top knot, +inf, NaN: old vs new
        logits1 = torch.randn(1, n, generator=g)
        at_top = new.interp(logits1, torch.tensor([[top]]))
        res["top_knot_value_new"] = float(at_top)
        res["top_knot_old_equals_new"] = bool(torch.equal(old.interp(logits1, torch.tensor([[top]])), at_top))
        for label, v in (("top_times_1.0001", top * 1.0001), ("1e10", 1e10), ("+inf", float("inf")), ("nan", float("nan"))):
            x = torch.tensor([[v]], dtype=torch.float32)
            row = {}
            for which, m in (("old", old), ("new", new)):
                try:
                    out = m.interp(logits1, x)
                    row[which] = f"returns {float(out)!r}"
                    if which == "new" and label != "nan":
                        row["new_equals_top_knot"] = bool(torch.equal(out, at_top))
                except Exception as e:
                    row[which] = f"raises {type(e).__name__}: {str(e).splitlines()[0][:90]}"
            res[f"above_{label}"] = row
        res["num_points"] = n
        res["top_knot_seconds"] = top
        res["top_knot_years"] = top / 31557600.0
        report[name] = res
    print(json.dumps({"mode": mode, "torch": torch.__version__, "report": report}, indent=1))


def run_data(root, users):
    import numpy as np
    import pyarrow.parquet as pq
    top = float(np.float32(0.5 + (math.exp(18.5) - 1) * math.exp(21 - 18.5)))
    import torch
    ps = 0.5 + (torch.exp(torch.linspace(0, 18.5, 128)) - 1) * (np.e ** (21 - 18.5))
    top = ps[-1].item()
    root = Path(root)
    if users == "732":
        run = json.loads((root.parents[1] / "artifacts/full-run/run-8k-20261013/run.json").read_text())
        ids = [u for u in run["validation_users"] if u < 5000]
    else:
        ids = sorted(int(p.name.split("=")[1]) for p in (root / "revlogs").iterdir())
        if users == "lt5000":
            ids = [u for u in ids if u < 5000]
    best, over, total, nusers = 0.0, 0, 0, 0
    best_user_rank = None
    for u in ids:
        t = pq.read_table(root / "revlogs" / f"user_id={u}", columns=["card_id", "elapsed_seconds"]).to_pandas()
        # label_elapsed_seconds = elapsed_seconds of the next review of the same card; so every non-first review of a card is a label
        v = t.loc[t["card_id"].duplicated(), "elapsed_seconds"].to_numpy(dtype="float64")
        v = v[v >= 0]
        nusers += 1
        total += len(v)
        if len(v):
            mx = float(v.max())
            best = max(best, mx)
            over += int((v > top).sum())
    print(json.dumps({"pool": users, "users": nusers, "labelled_reviews": total, "top_knot_seconds": top, "top_knot_years": top / 31557600.0,
                      "max_interval_seconds": best, "max_interval_years": best / 31557600.0, "reviews_above_top_knot": over}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("interp"); a.add_argument("--mode", choices=["eager", "script"], default="eager")
    b = sub.add_parser("data"); b.add_argument("--root", default=str(ROOT.parent.parent / "anki-rwkv/data/anki-revlogs-10k-original-20261011"))
    b.add_argument("--users", choices=["all", "lt5000", "732"], default="732")
    args = ap.parse_args()
    run_interp(args.mode) if args.cmd == "interp" else run_data(args.root, args.users)

"""SM210: SM197's extra pass (scripts/sm195_train.py of the run tree, unedited) with an opt-in curve loss weight and an
opt-in early stop (SM209's sm209_train.py plus --stop-after-users).

  python sm210_train.py [--curve-weight W] [--stop-after-users N] <every sm195_train.py argument>

The run tree's trainer is imported from SM210_RUN_TREE (default C:/Users/jonat/workspace/wt/sm195-run, 7b7a86c7) and
called unchanged.
- --curve-weight W (default 1): when W != 1.0, the curve_loss_weight attribute of both the FP32 master and the BF16
  compute copy (the model whose get_loss is called) is set to W after the trainer builds them. That attribute
  (expertium/model/variant_model.py, SM57) scales every curve term of the stock two-head loss; the instant term is
  unchanged. W = 1.0 sets nothing, so the path is the stock trainer's bit for bit (CPU proof K2a).
- --stop-after-users N (default 0 = off): the G1 control check. The trainer runs unchanged (same users, order,
  schedule over the full 5,500 users) and is stopped right after it prints its logged line at N users; nothing is
  saved except partial.json (status "partial", the logged lines). Used only for G1 (the first 1,000 users of the
  SM195 th-ctl rerun), never for an arm.
After a full run, result.json gains "curve_loss_weight" and "sm210_wrapper_sha256".
"""
import builtins
import hashlib
import json
import os
import sys
from pathlib import Path

RUN_TREE = Path(os.environ.get("SM210_RUN_TREE", "C:/Users/jonat/workspace/wt/sm195-run"))
if str(RUN_TREE) not in sys.path:
    sys.path.insert(0, str(RUN_TREE))   # also seen by the trainer's spawned data workers (spawn copies sys.path)


class _Stop(Exception):
    pass


def split_argv(argv):
    opts, rest, i = {"--curve-weight": 1.0, "--stop-after-users": 0}, [], 0
    while i < len(argv):
        key = argv[i].split("=", 1)[0]
        if key in opts:
            if "=" in argv[i]:
                val, i = argv[i].split("=", 1)[1], i + 1
            else:
                val, i = argv[i + 1], i + 2
            opts[key] = type(opts[key])(float(val)) if key == "--curve-weight" else int(val)
            continue
        rest.append(argv[i])
        i += 1
    return float(opts["--curve-weight"]), int(opts["--stop-after-users"]), rest


def main():
    weight, stop_after, rest = split_argv(sys.argv[1:])
    from scripts import sm195_train as T
    if Path(T.__file__).resolve().parents[1] != RUN_TREE.resolve():
        raise SystemExit(f"sm195_train imported from {T.__file__}, not from {RUN_TREE}")
    stock_build = T.build

    def build(base, arm, device, arch):
        master, model, writers = stock_build(base, arm, device, arch)
        if weight != 1.0:
            for m in (master, model):
                if not hasattr(m, "curve_loss_weight"):
                    raise SystemExit("curve_loss_weight needs the Expertium variant loss")
                m.curve_loss_weight = weight
        return master, model, writers

    T.build = build
    lines = []
    if stop_after > 0:
        def logged_print(*a, **k):
            builtins.print(*a, **k)
            if a and isinstance(a[0], str) and a[0].startswith('{"phase"'):
                line = json.loads(a[0])
                lines.append(line)
                if line["users"] >= stop_after:
                    raise _Stop()
        T.print = logged_print   # module global: shadows the builtin inside sm195_train only
    sys.argv = [T.__file__] + rest
    out = Path(rest[rest.index("--out") + 1])
    try:
        T.main()
    except _Stop:
        out.mkdir(parents=True, exist_ok=True)
        part = {"status": "partial", "stop_after_users": stop_after, "users": lines[-1]["users"], "lines": lines,
                "curve_loss_weight": weight, "argv": rest,
                "sm210_wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        (out / "partial.json").write_text(json.dumps(part, indent=1))
        print(json.dumps({"sm210_partial_stop": lines[-1]["users"], "curve_loss_weight": weight}), flush=True)
        return
    res_path = out / "result.json"
    if res_path.exists():
        r = json.loads(res_path.read_text())
        r["curve_loss_weight"] = weight
        r["sm210_wrapper_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        res_path.write_text(json.dumps(r, indent=1))
    print(json.dumps({"sm210_curve_loss_weight": weight}), flush=True)


if __name__ == "__main__":
    main()

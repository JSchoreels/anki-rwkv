"""SM209: SM197's extra pass (scripts/sm195_train.py of the run tree, unedited) with an opt-in curve loss weight.

  python sm209_train.py --curve-weight W <every sm195_train.py argument>

The run tree's trainer is imported from SM209_RUN_TREE (default C:/Users/jonat/workspace/wt/sm195-run, 7b7a86c7) and
called unchanged. The one difference: when W != 1.0, the curve_loss_weight attribute of both the FP32 master and the
BF16 compute copy (the model whose get_loss is called) is set to W after the trainer builds them. That attribute
(expertium/model/variant_model.py, SM57) scales every curve term of the stock two-head loss (curve BCE, raw-curve BCE
and the curve head's three regularisers); the instant term is unchanged. W = 1.0 sets nothing, so the path is the
stock trainer's bit for bit (CPU proof K1). After the trainer ends, result.json gains "curve_loss_weight" and
"sm209_wrapper_sha256".
"""
import hashlib
import json
import os
import sys
from pathlib import Path

RUN_TREE = Path(os.environ.get("SM209_RUN_TREE", "C:/Users/jonat/workspace/wt/sm195-run"))
if str(RUN_TREE) not in sys.path:
    sys.path.insert(0, str(RUN_TREE))   # also seen by the trainer's spawned data workers (spawn copies sys.path)


def split_argv(argv):
    weight, rest, i = 1.0, [], 0
    while i < len(argv):
        if argv[i] == "--curve-weight":
            weight = float(argv[i + 1])
            i += 2
            continue
        if argv[i].startswith("--curve-weight="):
            weight = float(argv[i].split("=", 1)[1])
            i += 1
            continue
        rest.append(argv[i])
        i += 1
    return weight, rest


def main():
    weight, rest = split_argv(sys.argv[1:])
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
    sys.argv = [T.__file__] + rest
    T.main()
    out = Path(rest[rest.index("--out") + 1])
    res_path = out / "result.json"
    if res_path.exists():
        r = json.loads(res_path.read_text())
        r["curve_loss_weight"] = weight
        r["sm209_wrapper_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        res_path.write_text(json.dumps(r, indent=1))
    print(json.dumps({"sm209_curve_loss_weight": weight}), flush=True)


if __name__ == "__main__":
    main()

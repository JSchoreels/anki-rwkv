"""Run the 3709e917 scorer (archived copy in ./tree) with the Big model's curve as shipped by the fork.

CURVE_MODE=raw  : the ahead residual is zeroed, so p_curve = sigmoid(logit(raw)) = the fork's predict_curve (base only).
CURVE_MODE=full : unchanged scorer (base + ahead residual, what our factory scores).
All other arguments go to scripts/small_model_heldout.py unchanged."""
import os
import runpy
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent / "tree"
sys.path.insert(0, str(TREE))
os.environ.setdefault("PYTORCH_JIT", "0")

import torch  # noqa: E402
from scripts import compress_quant as cq  # noqa: E402

mode = os.environ.get("CURVE_MODE", "full")
_orig = cq.install_state_quant_model


def _install(*a, **k):
    out = _orig(*a, **k)
    if mode == "raw":
        from rwkv.model import srs_model

        def interp_zero(self, out_ahead_logits, label_elapsed_seconds):
            return torch.zeros(label_elapsed_seconds.shape[:-1], dtype=out_ahead_logits.dtype,
                               device=out_ahead_logits.device)
        srs_model.SrsRWKV.interp = interp_zero
        print("[run_curve] ahead residual zeroed (fork base-only curve)", flush=True)
    return out


cq.install_state_quant_model = _install
from scripts import experiment_provenance as _ep  # noqa: E402
_ep.process_provenance = lambda *a, **k: {"git_commit": "3709e917-archive+curve-" + mode, "git_dirty": False}
sys.argv = [str(TREE / "scripts" / "small_model_heldout.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")

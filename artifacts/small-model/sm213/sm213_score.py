"""Big app curve scoring (SM213): the SM187 scorer tree (wt/sm213-run, detached at 05c20ad5 = 3709e917 + the decisive
label DB), unedited, run through runpy with three curves scored in ONE pass of a Big two-head model:

  published   p_curve as the scorer reports it (base mixture + ahead residual): row fields `benchmark.ahead`,
              `curve_log_loss` (all curve labels) -- bit for bit the rows SM187 wrote for the same model and label
  app today   the base mixture alone (what the fork scheduled on before 2026-12-09): `benchmark.ahead_raw`,
              `curve_raw_log_loss` (the scorer's own field)
  app fixed   the residual curve with the monotone rule from 1 day (release/package/big/reference/app_curve.py, the
              rule the fork's predict_curve now implements): `benchmark.ahead_app`, `curve_app_log_loss`

The forward pass, the labels, the benchmark subset and the metric code are the scorer's; this file only adds two
curves computed from the same forward pass (mixture weights from the stats, ahead logits captured in interp()) and
calls the scorer's own metrics on them. Deterministic: nothing else changes (one lane, the scorer's defaults).
Rows <= 1 day: the app-fixed curve IS the published p_curve (same tensor), so differences come from the rule only.

usage (from any directory; all other arguments go to scripts/small_model_heldout.py):
  SM213_TREE=C:/Users/jonat/workspace/wt/sm213-run python sm213_score.py --pool 732 --users-file ... \
      --model TAG=fork::PTH --only TAG/w8+s8hx8 --inputs e2s-query --deleted-cards neighbour --nonfinite-rows --out ...
SM213_SELFTEST=1: also compare the torch path with app_curve.py on numpy (float64) for every user (CPU smoke)."""
import os
import runpy
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = Path(os.environ.get("SM213_TREE", r"C:/Users/jonat/workspace/wt/sm213-run"))
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(HERE.parents[2] / "release" / "package" / "big" / "reference"))
os.environ.setdefault("PYTORCH_JIT", "0")
os.chdir(TREE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import app_curve as ac  # noqa: E402
from scripts import compress_quant as cq  # noqa: E402
from scripts import heldout_fast_metrics as hfm  # noqa: E402

_local = threading.local()
_orig_install = cq.install_state_quant_model
SELFTEST = os.environ.get("SM213_SELFTEST") == "1"
CHUNK = int(os.environ.get("SM213_CHUNK", "8192"))   # rows per chunk of the grid evaluation ([rows, 68, 128] floats)
SELFTEST_MAX = [0.0]


def _install(*a, **k):
    out = _orig_install(*a, **k)
    from rwkv.model import srs_model
    cls = srs_model.SrsRWKV
    if not getattr(cls, "_sm213_patched", False):
        orig_interp = cls.interp

        def interp(self, out_ahead_logits, label_elapsed_seconds):
            _local.ahead = out_ahead_logits
            return orig_interp(self, out_ahead_logits, label_elapsed_seconds)
        cls.interp = interp
        cls._sm213_patched = True
        print("[sm213] interp() captures the ahead logits; three curves per pass (published, app today, app fixed)",
              flush=True)
    return out


cq.install_state_quant_model = _install


def app_curves(model, stats):
    """(p_raw, p_app, app_logit) [B, T] from the forward pass behind `stats` (float32, the model's own formulas)."""
    w = stats.w                                   # [B, T, 128] mixture weights
    les = stats.label_elapsed_seconds             # [B, T, 1]
    ahead = _local.ahead                          # [B, T, 128]
    raw = model.forgetting_curve(w, les)          # the forward's curve_probs_raw, same ops
    base_logit = torch.log(raw / (1 - raw))       # curve_logits_raw
    residual = model.interp(ahead, les)           # ahead_logit_residual
    full_logit = base_logit + residual            # curve_logits (p_curve = sigmoid of it)
    shape = base_logit.shape
    t = torch.clamp(les.reshape(-1), min=1.0)
    above = t > ac.DAY_SECONDS
    app_logit = full_logit.reshape(-1).clone()
    rows = torch.nonzero(above).reshape(-1)
    grid = torch.as_tensor(ac.app_grid()[0], dtype=w.dtype, device=w.device)
    w2, a2, b2, r2 = w.reshape(-1, w.shape[-1]), ahead.reshape(-1, ahead.shape[-1]), base_logit.reshape(-1), \
        residual.reshape(-1)
    for start in range(0, len(rows), CHUNK):
        r = rows[start:start + CHUNK]
        raw_grid = model.forgetting_curve(w2[r][:, None, :], grid[None, :, None])     # [n, 68]
        base_grid = torch.log(raw_grid / (1 - raw_grid))
        app_logit[r] = ac.app_logit(t[r], b2[r], r2[r], a2[r], base_grid)
        if SELFTEST:
            wn, an, tn = (x.double().cpu().numpy() for x in (w2[r], a2[r], t[r]))
            lt = ac.base_logit_mixture(wn, tn)
            ref = ac.app_logit(tn, lt, ac.residual_logit(an, tn), an,
                               ac.base_logit_mixture(wn, ac.app_grid()[0].astype(np.float64), shared=True))
            SELFTEST_MAX[0] = max(SELFTEST_MAX[0], float(np.abs(ref - app_logit[r].double().cpu().numpy()).max()))
    app_logit = app_logit.reshape(shape)
    return torch.sigmoid(base_logit), torch.sigmoid(app_logit), app_logit, full_logit


def evaluate_with_arrays(model, batches):
    """hfm.evaluate_with_arrays (the scorer's, same totals and predictions) plus the two app curves."""
    model.eval()
    totals = {"curve_labels": 0, "instant_labels": 0, "curve_log_loss": 0.0,
              "curve_raw_log_loss": 0.0, "instant_log_loss": 0.0,
              "instant_rating_cross_entropy": 0.0}
    if len(batches) != 1:
        raise ValueError("evaluate_with_arrays takes one batch")
    with torch.no_grad():
        batch = batches[0]["batch"]
        stats = model.get_loss(batch)
        if stats is None or not torch.isfinite(stats.average_loss):
            raise RuntimeError("Non-finite evaluation loss")
        mask = stats.is_query.bool() & stats.has_label.bool()
        losses = F.binary_cross_entropy(stats.p_imm.clamp(1e-5, 1 - 1e-5), batch.labels[:, :, 2], reduction="none")
        totals["curve_labels"] += stats.ahead_n
        totals["instant_labels"] += stats.imm_n
        totals["curve_log_loss"] += stats.ahead_avg.item() * stats.ahead_n
        totals["curve_raw_log_loss"] += stats.ahead_raw_avg.item() * stats.ahead_n
        totals["instant_rating_cross_entropy"] += stats.imm_avg.item() * stats.imm_n
        totals["instant_log_loss"] += losses[mask].sum().item()
        predictions = hfm.collect_arrays(stats)
        # SM213: the two app curves (the full curve's rows <= 1 day are kept as the scorer's own p_curve tensor)
        p_raw, p_app, app_logit, full_logit = app_curves(model, stats)
        t = torch.clamp(stats.label_elapsed_seconds.squeeze(-1), min=1.0)
        p_app = torch.where(t > ac.DAY_SECONDS, p_app, stats.p_curve)
        ahead_mask = ((1 - stats.is_query.int()) * stats.has_label.int()).float()
        y = batch.labels[:, :, 2]
        app_loss = F.binary_cross_entropy_with_logits(app_logit, y, reduction="none")
        totals["curve_app_log_loss"] = float((app_loss * ahead_mask).sum().item())
        full_check = F.binary_cross_entropy_with_logits(full_logit, y, reduction="none")
        totals["sm213_curve_check"] = float((full_check * ahead_mask).sum().item())
        totals["curve_app_changed_labels"] = int(((app_logit != full_logit).float() * ahead_mask).sum().item())
        predictions.variants = {"raw": hfm.collect_arrays(stats._replace(p_curve=p_raw)),
                                "app": hfm.collect_arrays(stats._replace(p_curve=p_app))}
    assert totals["curve_labels"] > 0 and totals["instant_labels"] > 0
    for key in ["curve_log_loss", "curve_raw_log_loss", "curve_app_log_loss", "sm213_curve_check"]:
        totals[key] /= totals["curve_labels"]
    for key in ["instant_log_loss", "instant_rating_cross_entropy"]:
        totals[key] /= totals["instant_labels"]
    if SELFTEST:
        totals["sm213_selftest_max_abs_logit_diff"] = SELFTEST_MAX[0]
        SELFTEST_MAX[0] = 0.0
    return totals, predictions


_orig_metrics = hfm.metrics_arrays


def metrics_arrays(user, labels, predictions):
    """hfm.metrics_arrays, plus `ahead_raw` / `ahead_app` (and their coverage) from the two app curves."""
    result = _orig_metrics(user, labels, predictions)
    for name, variant in getattr(predictions, "variants", {}).items():
        extra = _orig_metrics(user, labels, variant)
        if "ahead" in extra:
            result[f"ahead_{name}"] = extra["ahead"]
        result[f"ahead_{name}_coverage"] = extra.get("ahead_coverage")
    return result


hfm.evaluate_with_arrays = evaluate_with_arrays
hfm.metrics_arrays = metrics_arrays
from scripts import experiment_provenance as _ep  # noqa: E402
_orig_prov = _ep.process_provenance


def _prov(*a, **k):
    out = dict(_orig_prov(*a, **k))
    out["sm213_wrapper"] = "artifacts/small-model/sm213/sm213_score.py (branch big-app-curve)"
    return out


_ep.process_provenance = _prov
sys.argv = [str(TREE / "scripts" / "small_model_heldout.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")

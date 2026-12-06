#!/usr/bin/env python
"""A teacher with session inputs (SM207): replay-tool checks run inside the export tree (wt/sm187-run), called by
sm207_check.py with the environment it sets (design.md "Proofs", E2 / E4).

  cd <tree>; SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM11_INPUTS=e2s-query \
      python sm207_replay_check.py batches --tree <tree> --users 4745,2308 --out F
      The replay tool's batch of each user (scripts/sm11_replay_export.py: load_frame + prepare_pass, the full history,
      seed 2025 + user) against the scorer's batch that scored Big with session inputs (SM187)
      (scripts/small_model_heldout.py LeakBatches, --inputs e2s-query --deleted-cards neighbour, run with
      RWKV_DELETED_CARDS unset: scripts/sm31_inputs.samples + prepare, seed 2025 + user): every PreparedBatch tensor
      equal bit for bit. Also: the input width (92 + 6 session columns + the id / day codes), the session columns
      (inputs 24-29) non-zero, and how many rows the deleted-card transform changed.
  cd <tree>; (SM179_INPUTS unset) python sm207_replay_check.py noload --tree <tree> --teacher <pth> --out F
      Without session inputs the replay tool's loader cannot load the session teacher (98 input columns), so a cache
      whose manifest names that teacher's sha256 can only have been exported with session inputs.
"""
import json
import os
import sys
from pathlib import Path


def tensors(batch):
    import torch
    out = {"num_data": batch.num_data, "start": batch.start, "labels": batch.labels,
           "label_review_th": batch.label_review_th, "sub_gather_lens": batch.sub_gather_lens}
    for name in ("sub_gather", "time_shift_selects", "skips"):
        for i, sub in enumerate(getattr(batch, name)):
            for j, t in enumerate(sub):
                out[f"{name}[{i}][{j}]"] = t
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in out.items()}


def equal(a, b):
    import torch
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype
                and bool(torch.equal(a.nan_to_num(123.0), b.nan_to_num(123.0)))
                and bool(torch.equal(torch.isnan(a), torch.isnan(b))) if a.is_floating_point() else
                torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and bool(torch.equal(a, b)))
    return a == b


def batches(tree, users, out):
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    from scripts import sm11_replay_export as ex   # first: it installs the state-quant model before rwkv imports
    from rwkv import extra_inputs
    from rwkv.prepare_batch import prepare
    from rwkv import data_processing as dp
    from scripts import sm31_inputs
    run = json.loads(Path("C:/Users/jonat/workspace/wt/sm55/artifacts/small-model/sm55-final8k-run.json").read_text())
    data = Path(run["dataset_path"])
    # The scorer's batches first: the replay tool installs its add_queries patch for the rest of the process at its
    # first load_frame / prepare_pass, and the scorer's own query_patch would then stack on top of it.
    scorer = {}
    mode = os.environ.pop("RWKV_DELETED_CARDS")                   # the scorer ran with RWKV_DELETED_CARDS unset
    try:
        for user in users:
            scorer[user] = (prepare(sm31_inputs.samples(data, user, "e2s-query", "neighbour"), seed=2025 + user),
                            dp.get_rwkv_data(data, user))
    finally:
        os.environ["RWKV_DELETED_CARDS"] = mode
    if dp.add_queries.__module__ != "rwkv.data_processing":
        raise RuntimeError("add_queries is still patched after the scorer's batches")
    rows = []
    for user in users:
        frame = ex.load_frame(data, user)                         # RWKV_DELETED_CARDS=neighbour inside get_rwkv_data
        a, own = ex.prepare_pass(frame, user, 0, len(frame))
        b, keep = scorer[user]
        ta, tb = tensors(a), tensors(b)
        bad = sorted(k for k in set(ta) | set(tb) if k not in ta or k not in tb or not equal(ta[k], tb[k]))
        start = ta["start"].reshape(-1, ta["start"].shape[-1])
        cols = list(dp.CARD_FEATURE_COLUMNS)
        session_idx = [cols.index(c) for c in extra_inputs.COLUMNS]
        shared = [c for c in keep.columns if c in frame.columns and c not in extra_inputs.COLUMNS]
        changed = (int(sum((frame[c].astype("float64").fillna(-9e9).to_numpy() != keep[c].astype("float64").fillna(-9e9).to_numpy()).sum()
                           for c in shared if keep[c].dtype.kind in "biuf")) if len(frame) == len(keep) else None)
        rows.append({"user_id": user, "reviews": len(frame), "fields": len(ta), "differing_fields": bad,
                     "start_width": int(start.shape[-1]), "card_feature_columns": len(cols),
                     "session_columns": extra_inputs.COLUMNS, "session_column_indices": session_idx,
                     "session_nonzero_rows": [int((start[:, i] != 0).sum()) for i in session_idx],
                     "frame_cells_changed_by_deleted_card_transform": changed,
                     "own_review_th_rows": int(own.numel())})
    res = {"tree": str(tree), "inputs": extra_inputs.MODE, "rows": rows,
           "ok": all(not r["differing_fields"] and r["card_feature_columns"] == 30 and r["session_column_indices"] == list(range(24, 30))
                     and all(n > 0 for n in r["session_nonzero_rows"]) for r in rows) and extra_inputs.MODE == "session"}
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"ok": res["ok"], "users": users}))
    return 0 if res["ok"] else 1


def noload(tree, teacher, out):
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    import torch
    from scripts import compress_quant as cq
    cq.install_state_quant_model()   # as scripts/sm11_replay_export.py does at import
    from rwkv import extra_inputs
    base = {k: v.float() for k, v in torch.load(teacher, map_location="cpu", weights_only=True).items()}
    width = [int(v.shape[1]) for k, v in base.items() if k.startswith("features2card.0.weight")]
    try:
        cq.set_state_bits(cq.load_model(state=base, reference_wkv=True), 0)
        loaded, error = True, None
    except RuntimeError as e:
        loaded, error = False, str(e)[:300]
    res = {"inputs": extra_inputs.MODE or "(unset)", "teacher": teacher, "first_linear_input_width": width,
           "loaded_without_session_inputs": loaded, "error": error,
           "ok": not loaded and extra_inputs.MODE == "" and width == [98]}
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"ok": res["ok"]}))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    argv = sys.argv[1:]
    get = lambda k: argv[argv.index(k) + 1]  # noqa: E731
    if argv[:1] == ["batches"]:
        sys.exit(batches(Path(get("--tree")), [int(u) for u in get("--users").split(",")], get("--out")))
    if argv[:1] == ["noload"]:
        sys.exit(noload(Path(get("--tree")), get("--teacher"), get("--out")))
    raise SystemExit(__doc__)

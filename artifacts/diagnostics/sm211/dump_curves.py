"""Dump the shipped Big two-head (SM91s2) curve-head outputs (mixture weights w [128], ahead logits [128]) on the
labelled update rows of a few 732-set users (show-time inputs, leak-free), CPU fp32, for the float32 kink study.
usage: dump_curves.py OUT.npz N_USERS MAX_REVIEWS"""
import os
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent / "tree"
sys.path.insert(0, str(TREE))
os.environ["PYTORCH_JIT"] = "0"
os.environ.setdefault("RWKV_NO_JIT", "1")
for k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM179_INPUTS"):
    os.environ.pop(k, None)

import json  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scripts import compress_quant as cq  # noqa: E402

cq.install_state_quant_model()
from scripts import compress_common as cc  # noqa: E402

torch.set_num_threads(2)
REL = r"C:/Users/jonat/workspace/wt/sm91s2/artifacts/small-model/sm91s2-big-showtime/expertium/big-showtime/master.pth"
USERS = r"C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json"
out, n_users, max_reviews = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

from rwkv.model import srs_model  # noqa: E402
captured = []
_orig = srs_model.SrsRWKV.head_and_out


def head_and_out(self, x):
    res = _orig(self, x)
    captured.append((res[0].detach(), res[1].detach()))
    return res


srs_model.SrsRWKV.head_and_out = head_and_out
model = cq.load_model(state={k: v.float() for k, v in torch.load(REL, map_location="cpu", weights_only=True).items()},
                      reference_wkv=True)
run = cc.run_info()
counts = run["review_counts"]
wanted = json.loads(Path(USERS).read_text())["users"]
users = [u for u in sorted(wanted) if counts[str(u)] <= max_reviews]
rng = np.random.default_rng(5)
users = list(rng.choice(users, size=min(n_users, len(users)), replace=False))
from rwkv.prepare_batch import prepare  # noqa: E402
from scripts import sm31_inputs  # noqa: E402

W, A, T, U, Y = [], [], [], [], []
for user in users:
    user = int(user)
    samples = sm31_inputs.samples(cc.data_path(run), user, "e2s-query", "neighbour")
    batch = prepare(samples, seed=2025 + user)
    captured.clear()
    with torch.inference_mode():
        model.get_loss(batch)
    ahead, w = captured[-1]
    lab = batch.labels.float()
    les, _, y, rating, has_label, eq, is_query = lab.unbind(-1)
    keep = ((has_label > 0) & (is_query == 0)).reshape(-1)
    W.append(w.reshape(-1, 128)[keep].numpy().astype(np.float32))
    A.append(ahead.reshape(-1, 128)[keep].numpy().astype(np.float32))
    T.append(les.reshape(-1)[keep].numpy().astype(np.float32))
    U.append(np.full(int(keep.sum()), user))
    Y.append(y.reshape(-1)[keep].numpy().astype(np.float32))
    np.savez_compressed(out, w=np.concatenate(W), ahead=np.concatenate(A), t=np.concatenate(T), user=np.concatenate(U), y=np.concatenate(Y))
    print(user, counts[str(user)], int(keep.sum()), flush=True)
print("saved", out, sum(len(x) for x in W))

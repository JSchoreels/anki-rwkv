"""Count active and disabled weights in completed Small gap and history. No inference."""
from hashlib import sha256
from io import BytesIO
import json
import os

RECEIPT = "8ee80493069732b5b33907dfc39758ab8789d4c70eeeb5ca851d339cf0a5abda"
MASTERS = (
    "cd7e3f522a42897ee9069af1a94b628789e54cc7734a5df55f36f977b1c17e5b",
    "f36747ba887932252713ec4f5d5c87f06a9538dbd4e822d19d6852fbab2a36db",
)
# Independent export inventory (002941), including parameter roles and encoding eligibility.
SCHEMA = "2f8d000ba50379e5c424f75f34d82aa0a253669c1bfaf2515a185a8de4c2ea8e"
COLUMNS = (22, 24, 25, 26, 27, 28, 29)


def verify_receipt(raw):
    if sha256(raw).hexdigest() != RECEIPT:
        raise ValueError("Completion record changed")
    record = json.loads(raw)
    evidence = record["evidence"]
    if (record["ticket"] != "003023-sm238"
            or evidence["source"] != "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
            or tuple(row["master"] for row in evidence["passes"]) != MASTERS):
        raise ValueError("Unknown source or pass order")


def check(receipt, masters):
    verify_receipt(receipt)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    if tuple(sha256(raw).hexdigest() for raw in masters) != MASTERS:
        raise ValueError("Combined Small digest mismatch")

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    counts = []
    for raw in masters:
        state = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
        entries = {}
        for name, value in state.items():
            if (type(value) is not torch.Tensor or value.device.type != "cpu"
                    or value.layout != torch.strided or value.dtype != torch.float32
                    or not torch.isfinite(value).all().item()):
                raise ValueError("Invalid master tensor")
            eligible = name.endswith(".weight") and value.ndim == 2
            entries[name] = [list(value.shape), str(value.dtype), "parameter", eligible]
        inventory = json.dumps(dict(entries=entries, buffers={}), sort_keys=True).encode()
        if (len(entries) != 420 or sum(t.numel() for t in state.values()) != 332279
                or sha256(inventory).hexdigest() != SCHEMA):
            raise ValueError("Small inventory mismatch")
        weight = state["features2card.0.weight"]
        counts.append([torch.count_nonzero(weight[:, col]).item() for col in COLUMNS])
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected device use")
    return dict(columns=list(COLUMNS), nonzero=counts, schema=SCHEMA, masters=list(MASTERS),
                preset_blocks_export=any(row[0] for row in counts),
                investigate_session=any(row[1:] != [128, 0, 0, 0, 128, 128] for row in counts))

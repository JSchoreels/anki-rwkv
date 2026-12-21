"""Verify the frozen no-session Tiny control on CPU after training."""
from hashlib import sha256
from io import BytesIO
import json
import os

PINS = {
    "SM239-NONE": (
        "003027-sm239",
        "02e7a211278da335b557d9aff0356fc4e1362e28c805bc85493e1158939cf998",
        (
            "cba454fed7cdb32b16307656d6eb03796504e0d702c53f67d43384534f86effd",
            "53c4ad44cb2796ecefc1d0a37cfea6193c4392ea4878840eac45e6239ac1c697",
        ),
    )
}
EXPECTED = {"SM239-NONE": [0]*6, "SM239-HISTORY": [0, 0, 0, 0, 128, 128]}
SCHEMA = "c10cd94cbbc642b6526e598c303e771e90e1a879788478cfbd78784c54c7f634"
COLUMNS = (22, 24, 25, 26, 27, 28, 29)


def verify_receipt(arm, raw):
    if arm not in EXPECTED or arm not in PINS:
        raise ValueError("No verified terminal receipt for this arm")
    ticket, digest, masters = PINS[arm]
    if sha256(raw).hexdigest() != digest or len(masters) != 2 or masters[0] == masters[1]:
        raise ValueError("Untrusted receipt or pass pins")
    record = json.loads(raw)
    evidence = record["evidence"]
    if (record["ticket"] != ticket or not ticket.endswith("-sm239")
            or evidence["source"] != "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
            or tuple(row["master"] for row in evidence["passes"]) != masters):
        raise ValueError("Unknown source or pass order")
    return masters


def validate_counts(arm, counts):
    if len(counts) != 2 or any(len(row) != 7 or not 0 <= row[0] <= 128
                               or row[1:] != EXPECTED[arm] for row in counts):
        raise ValueError("Tiny session support needs review")


def check(arm, receipt, masters):
    pins = verify_receipt(arm, receipt)
    if type(masters) is not tuple or len(masters) != 2 or any(type(m) is not bytes for m in masters):
        raise ValueError("Require two immutable buffers")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    if tuple(sha256(raw).hexdigest() for raw in masters) != pins:
        raise ValueError("Tiny digest mismatch")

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
        if (len(entries) != 210 or sum(t.numel() for t in state.values()) != 185825
                or sha256(inventory).hexdigest() != SCHEMA):
            raise ValueError("Tiny inventory mismatch")
        weight = state["features2card.0.weight"]
        counts.append([torch.count_nonzero(weight[:, col]).item() for col in COLUMNS])
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected device use")
    validate_counts(arm, counts)
    return dict(arm=arm, columns=list(COLUMNS), nonzero=counts, schema=SCHEMA, masters=list(pins),
                preset_blocks_export=any(row[0] for row in counts))

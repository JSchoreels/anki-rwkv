"""92-input masters of SM242-MIX (Small) and SM243-MIX (Tiny) for the app: the six session columns (24-29) were masked in training,
so they are removed; the preset column (22) was masked too, and stays masked by the architecture. Checks: every other tensor unchanged,
and the removed columns were exactly the masked ones. Prints sha256."""
import hashlib, sys
from pathlib import Path
import torch
H = Path(__file__).resolve().parent; RS = Path("C:/Users/jonat/workspace/wt/sm226-run/artifacts/small-model")
PIN = {"sm242io": ("sm242-mix-p2", "b510d5442f98b67df23734f5240b56bf94114696f2a063ab6e8c5c7948496ed3"), "sm243io": ("sm243-mix-p2", "1fae86c58fd2fb691fb4798ee4afe4b3f4a401261840b5cbd5d0aeb4aefc03d4")}
import json; (H / "masters/sources.json").write_text(json.dumps({k: v[1] for k, v in PIN.items()}))
for key, (folder, want) in PIN.items():
    src = RS / folder / "expertium/E89-F65e-F77a/master.pth"; assert hashlib.sha256(src.read_bytes()).hexdigest() == want
    w = torch.load(src, map_location="cpu", weights_only=True); x = w["features2card.0.weight"]; assert x.shape[1] == 98
    n = {k: v.clone() for k, v in w.items()}; n["features2card.0.weight"] = torch.cat([x[:, :24], x[:, 30:]], 1).clone()
    out = H / "masters" / f"{key}.pth"; torch.save(n, out); r = torch.load(out, map_location="cpu", weights_only=True)
    assert all(torch.equal(r[k], w[k]) for k in w if k != "features2card.0.weight") and r["features2card.0.weight"].shape[1] == 92 and torch.equal(r["features2card.0.weight"][:, 24:], x[:, 30:])
    print(key, tuple(r["features2card.0.weight"].shape), "removed columns max", float(x[:, 24:30].abs().max()), hashlib.sha256(out.read_bytes()).hexdigest())
a = torch.load("C:/Users/jonat/workspace/wt/sm113/artifacts/small-model/sm113-inst-e35st-st-dec2ep32k-t99-p2/expertium/E89-F65e-F77a/master.pth", map_location="cpu", weights_only=True)
b = torch.load(H / "masters/sm242io.pth", map_location="cpu", weights_only=True); print("same tensors and shapes as SM113:", {k: tuple(v.shape) for k, v in a.items()} == {k: tuple(v.shape) for k, v in b.items()}, "SM113 col 22 max", float(a["features2card.0.weight"][:, 22].abs().max()))

"""Exact training-code float32 expression (torch: 1e-5 + (1-2e-5) * torch.sum(w * 0.9 ** (t / s), -1), then
log(m / (1 - m))) on a dense time grid, vs the expm1 form, vs float64. Counts upward steps in the base logit."""
import sys
import numpy as np
import torch
torch.set_num_threads(2)
d = np.load(sys.argv[1]); W = torch.from_numpy(d["w"]).float()
n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else len(W)
W_all = W[torch.from_numpy(np.random.default_rng(1).permutation(len(W))[:n_rows])]
s = torch.exp(torch.linspace(0, 18.5, 128)); s = 0.1 + (s - 1) * (np.e ** (22 - 18.5))
grids = {"knots": torch.clamp(0.5 + (torch.exp(torch.linspace(0, 18.5, 128)) - 1) * (np.e ** (21 - 18.5)), min=1.0),
         "dense 1 s-1 d (2000 log pts)": torch.from_numpy(np.geomspace(1, 86400, 2000)).float(),
         "dense 1 s-100 y (4000 log pts)": torch.from_numpy(np.geomspace(1, 36500 * 86400, 4000)).float()}
ln09 = float(np.log(0.9))
for gname, t in grids.items():
    Wall = W
    W = W_all if gname == "knots" else W_all[:int(sys.argv[3])]
    tot = {"cur32": [0, 0, 0.0], "expm1_32": [0, 0, 0.0], "f64": [0, 0, 0.0]}
    where = []
    for i in range(0, len(W), 500):
        w = W[i:i + 500]
        tt = torch.max(torch.tensor(1.0), t)
        m = 1e-5 + (1 - 2 * 1e-5) * torch.sum(w[:, None, :] * 0.9 ** (tt[None, :, None] / s), dim=-1)
        z = {"cur32": torch.log(m / (1 - m))}
        e = tt[None, :, None] / s * ln09
        om = 1e-5 + (1 - 2 * 1e-5) * torch.sum(w[:, None, :] * -torch.expm1(e), dim=-1)
        z["expm1_32"] = torch.log(m) - torch.log(om)
        w64, e64 = w.double(), e.double()
        m64 = 1e-5 + (1 - 2e-5) * torch.sum(w64[:, None, :] * torch.exp(e64), -1)
        om64 = 1e-5 + (1 - 2e-5) * torch.sum(w64[:, None, :] * -torch.expm1(e64), -1)
        z["f64"] = torch.log(m64) - torch.log(om64)
        for k, v in z.items():
            dz = v.diff(dim=1)
            up = dz > 0
            tot[k][0] += int(up.any(dim=1).sum()); tot[k][1] += int(up.sum()); tot[k][2] = max(tot[k][2], float(dz.max()))
            if k == "cur32" and up.any():
                r, c = torch.nonzero(up, as_tuple=True)
                where.append(torch.stack([tt[c + 1].double(), m64[r, c + 1], dz[r, c].double()], 1))
    print(f"[{gname}] {len(W):,} rows")
    for k, (rows, steps, mx) in tot.items():
        print(f"   {k:9s}: rows with an upward step {rows:,} ({rows / len(W):.2%}), steps {steps:,}, largest rise {mx:.4f} logits")
    if where:
        wh = torch.cat(where).numpy()
        print(f"   cur32 kinks: time median {np.median(wh[:, 0]):.0f} s (max {wh[:, 0].max():.0f} s), base recall there "
              f"min {wh[:, 1].min():.6f} median {np.median(wh[:, 1]):.6f}; rise in probability at most "
              f"{(wh[:, 2] * (1 - wh[:, 1]) * wh[:, 1]).max():.1e}")

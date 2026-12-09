import sys, numpy as np, torch
d = np.load(sys.argv[1]); W = torch.from_numpy(d["w"]).double()
s = torch.exp(torch.linspace(0, 18.5, 128, dtype=torch.float64)); s = 0.1 + (s - 1) * (np.e ** 3.5)
for t in (1.0, 10.0, 60.0, 600.0):
    om = 1e-5 + (1 - 2e-5) * (W * -torch.expm1(t / s * np.log(0.9))).sum(-1)
    q = np.percentile(om.numpy(), [0, 0.1, 1, 50])
    print(f"t={t:>5.0f}s: 1-m min {q[0]:.2e}, 0.1% {q[1]:.2e}, 1% {q[2]:.2e}, median {q[3]:.2e}; rows with 1-m < 1e-4: {(om < 1e-4).sum().item()}")
print("weight on the 10 shortest-scale curves: min", float(W[:, :10].sum(-1).min()), "median", float(W[:, :10].sum(-1).median()))
# synthetic stress: all mass on long scales -> does cur32 kink?
w = torch.zeros(1000, 128); idx = torch.randint(60, 128, (1000,)); w[torch.arange(1000), idx] = 1.0
t = torch.from_numpy(np.geomspace(1, 86400 * 30, 3000)).float(); sf = s.float()
m = 1e-5 + (1 - 2e-5) * torch.sum(w[:, None, :] * 0.9 ** (t[None, :, None] / sf), -1)
z = torch.log(m / (1 - m)); dz = z.diff(dim=1)
e = t[None, :, None] / sf * float(np.log(0.9)); om = 1e-5 + (1 - 2e-5) * torch.sum(w[:, None, :] * -torch.expm1(e), -1)
z2 = torch.log(m) - torch.log(om); dz2 = z2.diff(dim=1)
print(f"synthetic one-curve mixtures on long scales (1,000 rows x 3,000 times): cur32 upward steps {(dz > 0).sum().item()} "
      f"(rows {(dz > 0).any(1).sum().item()}, max {dz.max().item():.4f}); expm1 {(dz2 > 0).sum().item()}; "
      f"flat steps cur32 {(dz == 0).sum().item()} expm1 {(dz2 == 0).sum().item()}")

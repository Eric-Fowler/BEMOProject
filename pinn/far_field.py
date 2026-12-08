"""Far field: each atom's charge and dipole from random features of its surroundings, fitted exactly by least squares."""
import numpy as np
import torch
import torch.nn as nn

from pinn.sheet import measured_steps


class RandomFeatureHead(nn.Module):
    """(q, a) = [1, f, tanh(f W + b)] @ C with W, b fixed and random; C from solve_far_field."""

    def __init__(self, n_in, k, seed=0, scale=1.5):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("W", torch.randn(n_in, k, generator=g) * (scale / n_in ** 0.5))
        self.register_buffer("b", torch.randn(k, generator=g))
        self.C = nn.Parameter(torch.zeros(1 + n_in + k, 2), requires_grad=False)

    def features(self, f):
        return torch.cat([torch.ones_like(f[..., :1]), f, torch.tanh(f @ self.W + self.b)], -1)

    def forward(self, f):
        return self.features(f) @ self.C


class EnsembleHead(nn.Module):
    """The mean of several RandomFeatureHeads, each solved on its own; the far field is linear in (q, a)."""

    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)

    def forward(self, f):
        return torch.stack([h(f) for h in self.heads]).mean(0)


def fit_far_field(model, data, seed=0, **kw):
    """Solve every head of model.atom_net, each with its own row sample."""
    net = model.atom_net
    for i, head in enumerate(net.heads if isinstance(net, EnsembleHead) else [net]):
        solve_far_field(model, head, data, seed=seed + i, **kw)


@torch.no_grad()
def solve_far_field(model, head, data, ridge=1e-7, dmin=2.5, rows=8000, seed=0, steps=1.0):
    """Solve head.C by least squares on the training wrinkles. Two kinds of equation per wrinkle:
      - phi at up to `rows` random label points at least dmin (A) from every atom, where the near field is ~0;
      - weighted by `steps`, the measured potential steps across the sheet (sheet.measured_steps). The points above are
        mostly vacuum and do not pin these steps, which are what the paper reports.
    Each wrinkle counts equally. ridge is relative to the mean diagonal of the normal equations."""
    from pinn.model import green
    tr, dev = data.tr, data.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    L, c0 = float(data.L), np.array([float(data.x_mean), float(data.y_mean)])
    grid, slot = tr["grid"][:, 0] > 0, tr["a"][:, -1].long()
    n_par = len(head.C)
    N, b = torch.zeros(2 * n_par, 2 * n_par, dtype=torch.float64, device=dev), torch.zeros(2 * n_par, dtype=torch.float64, device=dev)
    n_wrinkles = n_steps = 0
    for s in slot.unique():
        here = grid & (slot == s)
        idx = torch.nonzero(here & (tr["d_atom"][:, 0] >= dmin)).squeeze(1)
        if len(idx) == 0:
            continue
        if len(idx) > rows:
            idx = idx[torch.randperm(len(idx), generator=g)[:rows].to(dev)]
        m = model.mask0[s] > 0
        a, k, v = model.atoms0[s][m], model.k[s], model.v_nb[s][m]
        F = head.features(model.atom_feat[s][m])                   # (atoms, n_par)

        def design(X, Y):                                          # (n, 2 n_par): phi - phi0 = design @ c; X, Y (n, 1)
            G, Gx, Gz = green(k, X - a[None, :, 0], Y - a[None, :, 1], model.r_core)
            Gq = G + k * a[None, :, 1]
            Gp = Gx * v[None, :, 0] + (Gz - k) * v[None, :, 1]
            return torch.cat([(Gq - Gq.mean(1, keepdim=True)) @ F, Gp @ F], 1).double()     # minus the mean: neutral q

        A = design(tr["x"][idx], tr["y"][idx])
        N += A.T @ A / len(idx); b += A.T @ (tr["phi"][idx, 0] - model.phi0).double() / len(idx); n_wrinkles += 1
        if steps:
            near = torch.nonzero(here & (tr["d_atom"][:, 0] < 5.5)).squeeze(1)
            pts = np.c_[tr["x"][near, 0].double().cpu().numpy(), tr["y"][near, 0].double().cpu().numpy()] * L + c0
            _, inner, outer, step, _ = measured_steps(a.double().cpu().numpy() * L + c0, float(2 * torch.pi / k) * L, pts,
                                                      tr["phi"][near, 0].double().cpu().numpy())
            if len(step):
                xy = lambda q: (torch.tensor((q[:, [j]] - c0[j]) / L, dtype=torch.float32, device=dev) for j in (0, 1))  # noqa: E731
                A = design(*xy(inner)) - design(*xy(outer))        # phi0 cancels
                N += steps * A.T @ A / len(step); n_steps += len(step)
                b += steps * A.T @ torch.tensor(step, dtype=torch.float64, device=dev) / len(step)
    N += ridge * torch.diagonal(N).mean() * torch.eye(len(N), dtype=torch.float64, device=dev)
    head.C.copy_(torch.linalg.solve(N, b).float().reshape(2, n_par).T)
    print(f"far field: seed {seed}, {n_par} features solved on {n_wrinkles} wrinkles and {n_steps} steps", flush=True)

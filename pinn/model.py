"""BEMO, the paper's model: phi = exact far field (charge and dipole on every atom) + near-field network within 4 A."""
import numpy as np
import torch
import torch.nn as nn

from pinn.far_field import EnsembleHead, RandomFeatureHead
from pinn.sheet import atom_curvature

SIGMAS_A = (0.5, 1.0, 2.0)            # widths of the atom densities the near-field network sees
ENV_SIGMAS_A = (1.0, 2.0, 4.0, 8.0)   # widths of the neighbour densities of each atom (far field)
NEIGHBOUR_A = 1.5                     # width of the neighbour vector v_i
CURVATURE_A = (1.0, 2.0, 4.0)         # arc smoothing of each atom's curvature (far field)
R_CORE_A = 0.5                        # G is held constant closer than this to an atom (no labels there)
NY_SAMPLES, Y_NEAREST, SOFT_A = 8, 12, 0.1     # y_stats: samples along y, atoms searched, softness of the minima


def green(k, dx, dz, r_core):
    """G = -ln(cosh(k dz) - cos(k dx)) and its derivatives Gx, Gz at offsets (dx, dz) from the atoms."""
    u, w = k * dx, k * dz
    D = (torch.cosh(w) - torch.cos(u)).clamp(min=(k * r_core) ** 2 / 2)
    return -torch.log(D), -k * torch.sin(u) / D, -k * torch.sinh(w) / D


def atom_distances(r, atoms, atoms3, sigmas, logn3):
    """(N, 1 + len(sigmas)) for points r (N, 2):
      d        soft distance to the nearest merged atom point (atoms, (N, M, 2))
      s_sigma  -2 sigma^2 log sum_j exp(-d_j^2 / 2 sigma^2) / Ly over every 3D atom projected on (x, z) (atoms3): a soft
               squared distance that also sees how the atoms of a column are spread by thermal motion"""
    d2 = ((atoms - r[:, None, :]) ** 2).sum(-1)
    w = torch.softmax(-d2 / (2 * sigmas[0] ** 2), dim=1)
    out = [(w * d2).sum(1, keepdim=True).sqrt()]
    d3 = ((atoms3 - r[:, None, :]) ** 2).sum(-1)
    for s in sigmas:
        out.append(-2 * s ** 2 * torch.logsumexp(-d3 / (2 * s ** 2) + logn3, dim=1, keepdim=True))
    return torch.cat(out, dim=1)


def y_stats(r, atoms3, y3, ly, soft):
    """(N, 3): mean, soft min and soft max over NY_SAMPLES y positions of the soft distance to the nearest 3D atom.
    atoms3 (N, M3, 2) the atoms' (x, z); y3 (N, M3) their y; ly (N,) the y period."""
    d2 = ((atoms3 - r[:, None, :]) ** 2).sum(-1)
    _, j = torch.topk(-d2.detach(), Y_NEAREST, dim=1)
    rho2, yj = torch.gather(d2, 1, j), torch.gather(y3, 1, j)                          # (N, K)
    yq = (torch.arange(NY_SAMPLES, device=r.device) + 0.5) / NY_SAMPLES * ly[:, None]   # (N, NY)
    dy = yq[:, :, None] - yj[:, None, :]
    dy = dy - ly[:, None, None] * torch.round(dy / ly[:, None, None])
    dist = torch.sqrt(rho2[:, None, :] + dy ** 2 + 1e-12)                               # (N, NY, K)
    near = -soft * torch.logsumexp(-dist / soft, dim=2)                                 # (N, NY)
    return torch.stack([near.mean(1), -soft * torch.logsumexp(-near / soft, 1) + soft * np.log(NY_SAMPLES),
                        soft * torch.logsumexp(near / soft, 1) - soft * np.log(NY_SAMPLES)], 1)


class BEMO(nn.Module):
    """phi(r) = sum_i [q_i G(r - r_i) + p_i . grad G(r - r_i)] + w(d) network(r) + phi0, sum over the wrinkle's atoms i.
    G is a line charge along y repeated every Lx, so the sum solves Laplace's equation away from the atoms.
    w(d) = (1 - (d / r_c)^2)^2 switches the network off at distance r_c; phi0 is 0 V, the vacuum below the sheet.
    Lengths and potentials are normalised (training.Data). The model holds the atoms of every wrinkle of the run; the last
    column of alpha says which wrinkle a point belongs to.

    data: training.Data. width, n_hidden_layers: the near-field network; r_c (A): where it is switched off.
    far_lstsq: random features per far-field fit; far_lstsq_ens: fits averaged, with seeds far_lstsq_seed, + 1, ..."""

    def __init__(self, data, width=16, n_hidden_layers=3, r_c=4.0, far_lstsq=1200, far_lstsq_ens=5, far_lstsq_seed=0):
        super().__init__()
        L = data.L.item()
        self.phi0, self.r_c, self.r_core = (-data.phi_mean / data.phi_std).item(), r_c / L, R_CORE_A / L
        self.sigmas, self.soft = tuple(s / L for s in SIGMAS_A), SOFT_A / L
        for name in ("atoms", "atoms0", "mask0", "atoms3", "logn3", "y3", "ly3"):
            self.register_buffer(name, getattr(data, name))
        self.register_buffer("k", 2 * torch.pi / data.lx)            # (W,)
        feat, v = self._atom_features(data, L)
        self.register_buffer("atom_feat", feat)                      # (W, M0, 8) inputs of the far-field fit
        self.register_buffer("v_nb", v)                              # (W, M0, 2) dipole directions
        n_in = 2 + (data.tr["a"].shape[1] - 1) + 1 + len(SIGMAS_A) + 3         # x, z, alpha, atom_distances, y_stats
        self.hidden = nn.ModuleList(nn.Linear(n_in if i == 0 else width, width) for i in range(n_hidden_layers))
        self.phi_out = nn.Linear(width, 1)
        heads = [RandomFeatureHead(feat.shape[-1], far_lstsq, seed=far_lstsq_seed + i) for i in range(far_lstsq_ens)]
        self.atom_net = heads[0] if len(heads) == 1 else EnsembleHead(heads)
        self.to(data.device)

    def _atom_features(self, data, L):
        """Per atom: log density of its neighbours at ENV_SIGMAS_A, |v| and the sheet's curvature at CURVATURE_A, all
        standardised over the real atoms; and v, the Gaussian-weighted vector to its neighbours."""
        atoms, atoms0, mask = data.atoms, data.atoms0, data.mask0 > 0
        d2 = ((atoms[:, None, :, :] - atoms0[:, :, None, :]) ** 2).sum(-1)       # (W, M0, M) incl. images
        self_pair, s_nb = d2 < 1e-12, NEIGHBOUR_A / L
        dens = [torch.logsumexp(torch.where(self_pair, -torch.inf, -d2 / (2 * (s / L) ** 2)), dim=2) for s in ENV_SIGMAS_A]
        wnb = torch.where(self_pair, 0.0, torch.exp(-d2 / (2 * s_nb ** 2)))
        v = (wnb[..., None] * (atoms[:, None, :, :] - atoms0[:, :, None, :])).sum(2) / s_nb
        curv = np.zeros((*mask.shape, len(CURVATURE_A)), np.float32)
        centre = np.array([data.x_mean.item(), data.y_mean.item()])
        for w, m in enumerate(mask.cpu().numpy()):
            xz = atoms0[w].cpu().numpy()[m] * L + centre
            for j, smooth in enumerate(CURVATURE_A):
                curv[w, m, j] = atom_curvature(xz, data.lx[w].item() * L, smooth)
        f = torch.cat([torch.stack(dens + [v.norm(dim=-1)], -1), torch.tensor(curv, device=data.device)], -1)
        return (f - f[mask].mean(0)) / f[mask].std(0).clamp(min=1e-6), v

    def atom_terms(self):
        """Charge q (W, M0), neutral per wrinkle, and dipole p (W, M0, 2) of every atom."""
        qa = self.atom_net(self.atom_feat) * self.mask0[..., None]
        q = qa[..., 0]
        q = (q - (q.sum(1, keepdim=True) / self.mask0.sum(1, keepdim=True))) * self.mask0
        return q, qa[..., 1:2] * self.v_nb

    def far_field(self, r, slot):
        q, p = (t[slot] for t in self.atom_terms())
        k, a = self.k[slot][:, None], self.atoms0[slot]
        G, Gx, Gz = green(k, r[:, None, 0] - a[..., 0], r[:, None, 1] - a[..., 1], self.r_core)
        below = (k * (p[..., 1] - q * a[..., 1])).sum(1)             # limit for z -> -inf (sum q = 0)
        return ((q * G + p[..., 0] * Gx + p[..., 1] * Gz).sum(1) - below)[:, None]

    def near_field(self, r, alpha, slot):
        """w(d) * network; exactly 0 beyond r_c."""
        near = atom_distances(r, self.atoms[slot], self.atoms3[slot], self.sigmas, self.logn3[slot])
        h = torch.cat([r, alpha, near, y_stats(r, self.atoms3[slot], self.y3[slot], self.ly3[slot], self.soft)], 1)
        for layer in self.hidden:
            h = torch.tanh(layer(h))
        return (1 - (near[:, :1] / self.r_c) ** 2).clamp(min=0) ** 2 * self.phi_out(h)

    def forward(self, x, y, alpha):
        """phi (N, 1) at x, y (N, 1) (y: the simulation's z); alpha (N, 4): height, width, area, wrinkle slot."""
        r, slot = torch.cat([x, y], dim=1), alpha[:, -1].long()
        return self.far_field(r, slot) + self.near_field(r, alpha[:, :-1], slot) + self.phi0


def field(model, x, y, alpha):
    """E = -grad phi: (Ex, Ey), each (N, 1)."""
    x, y = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
    phi = model(x, y, alpha)
    gx, gy = torch.autograd.grad(phi, (x, y), grad_outputs=torch.ones_like(phi))
    return -gx, -gy

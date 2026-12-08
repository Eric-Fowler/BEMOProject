#!/usr/bin/env python3
"""DFT labels (fields3d.npz) -> training table: one row per point of the y-averaged cross-section, plus a JSON per cell.

    python dataset/export_pinn.py data/dft/tall_b/labels_diffuse --out data/pinn/fidelity/tall_diffuse.csv.gz

  x, z                  A; x from the apex (highest atom), z from the lowest atom
  wrinkle               integer id, one per DFT cell
  height, width, area   shape of the cross-section (make_alpha)
  pot, Ex, Ey           potential (V, 0 in the vacuum below the sheet) and E = -grad pot (V/A); Ey is the z component
  g                     1 on atom rows (no physical label: inside the PAW sphere), 0 on grid rows
  d_atom                A to the nearest atom; grid rows closer than --min-d-atom are dropped
  rho_net               net charge density (e/A^3); vxc_eV, veff_eV: xc and Kohn-Sham potentials, if the labels have them
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import gzip

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`
from dft import synthetic_validation as sv  # noqa: E402  (circle_kappa, step)

EPS0 = 5.526349e-3  # e / (V * A)
E2_BANDS = (0.0, 0.7, 1.0, 1.5, 2.5, 4.0, np.inf)  # d_atom bands (A) for the field-energy share in the JSON


# ---------------------------------------------------------------- geometry
def project_atoms(pos, L, merge=0.1):
    """(x mod Lx, z) of every atom, merging y-images closer than `merge` A (periodic in x)."""
    xz = np.c_[np.mod(pos[:, 0], L[0]), pos[:, 2]]
    keep = []
    for p in xz:
        if not any(np.hypot(_dx(p[0] - q[0], L[0]), p[1] - q[1]) < merge for q in keep):
            keep.append(p)
    return np.array(keep)


def _dx(d, Lx):
    return d - Lx * np.round(d / Lx)


def order_along_sheet(xz, Lx):
    """Greedy nearest-neighbour walk along the cross-section (periodic x), x unwrapped as it goes, from the smallest x.
    cell_geometry centres the apex at Lx/2 first, so the walk starts at the edge farthest from the apex.
    Returns (ordered points, largest step). A clean walk has steps <= ~1.5 A; collapsed walls are >= 3 A apart."""
    left = list(range(len(xz))); cur = int(np.argmin(xz[:, 0])); left.remove(cur)
    out = [xz[cur].copy()]; big = 0.0
    while left:
        d = np.hypot(_dx(xz[left, 0] - xz[cur, 0], Lx), xz[left, 1] - xz[cur, 1])
        j = int(np.argmin(d)); big = max(big, float(d[j])); nxt = left.pop(j)
        out.append([out[-1][0] + _dx(xz[nxt, 0] - xz[cur, 0], Lx), xz[nxt, 1]]); cur = nxt
    return np.array(out), big


def make_alpha(x, y):
    """alpha = [height, width, area] of the cross-section, measured from its ordered points. Width 0 for a flat sheet."""
    height = y.max() - y.min()
    upper = y > y.min() + 0.5 * height          # bulb only, ignore the feet
    width = x[upper].max() - x[upper].min() if upper.any() else 0.0
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return np.array([height, width, area])


# ---------------------------------------------------------------- fields
def cross_section(f):
    """y-averaged phi (V), E (V/A), rho_net (e/A^3) on the full fine (x, z) grid of one fields3d.npz."""
    L = np.asarray(f["cell"], float); V = f["v"].astype(np.float64).mean(axis=1)       # (nx, nz), eV
    nx, nz = V.shape; dx, dz = L[0] / nx, L[2] / nz
    x = np.arange(nx) * dx; z = np.arange(nz) * dz                                     # GPAW grid points at i*h
    lo = (z > 1.0) & (z < 2.5)                    # lower vacuum, clear of the dipole layer (PW smooths it over +-0.5 A at z=0)
    phi = -(V - V[:, lo].mean())
    # E = -grad phi: spectral in x (periodic), 4th-order differences in z (2nd order at the two edge planes). Plain
    # central differences were ~2 % off in every d_atom band (scratchpad audit 2026-11-19, bat_loll_01 / bat_mdarch_03).
    kx = 2j * np.pi * np.fft.fftfreq(nx, dx)
    Ex = -np.real(np.fft.ifft(kx[:, None] * np.fft.fft(phi, axis=0), axis=0))
    Ez = -np.gradient(phi, dz, axis=1)
    Ez[:, 2:-2] = -(-phi[:, 4:] + 8 * phi[:, 3:-1] - 8 * phi[:, 1:-3] + phi[:, :-4]) / (12 * dz)
    lap = np.full_like(phi, np.nan)
    lap[:, 1:-1] = (np.roll(phi, -1, 0) - 2 * phi + np.roll(phi, 1, 0))[:, 1:-1] / dx**2 \
        + (phi[:, 2:] - 2 * phi[:, 1:-1] + phi[:, :-2]) / dz**2
    lap[:, :2] = lap[:, -2:] = np.nan                                                  # cell-boundary planes (dipole layer)
    out = dict(phi=phi, Ex=Ex, Ez=Ez, rho=-EPS0 * lap)
    if "rho_ae" in f:
        out["nae"] = f["rho_ae"].astype(np.float64).mean(axis=1)                        # e/A^3, electrons positive
    for k_in, k_out in (("v_xc", "vxc"), ("v_eff", "veff")):
        if k_in in f:
            a = f[k_in].astype(np.float64).mean(axis=1)
            out[k_out] = np.where(out["nae"] >= 1e-4, a, np.nan) if "nae" in out else a  # PBE is noise where n ~ 0
    return x, z, L, out


def cell_geometry(f):
    """Shared per-cell geometry: apex, frame shifts, projected atoms, alpha (canonical walk), apex curvature and dV3."""
    L = np.asarray(f["cell"], float); pos = f["positions"]
    dv, kappa, top = sv.apex_metrics(f)
    x_apex, z_base = float(pos[top, 0]), float(pos[:, 2].min())
    atoms = project_atoms(pos, L)                                                        # original frame, x in [0, Lx)
    centred = np.c_[np.mod(atoms[:, 0] - x_apex + L[0] / 2, L[0]), atoms[:, 1]]          # apex at Lx/2 for the walk
    walk, big = order_along_sheet(centred, L[0])
    alpha = make_alpha(walk[:, 0], walk[:, 1])
    return dict(L=L, atoms=atoms, alpha=alpha, walk_max_step=big, alpha_ok=bool(big < 2.0 and alpha[1] < 0.8 * L[0]),
                kappa=kappa, dV3=dv, top=top, x_apex=x_apex, z_base=z_base)


def periodic_interp(x, z, L, arr, pts):
    """Bilinear interpolation of arr(x, z) at pts (periodic in x)."""
    xs = np.r_[x, L[0]]; a = np.concatenate([arr, arr[:1]], axis=0)
    return RegularGridInterpolator((xs, z), a, bounds_error=False, fill_value=np.nan)(np.c_[np.mod(pts[:, 0], L[0]), pts[:, 1]])


# ---------------------------------------------------------------- one cell
def export_cell(d: Path, wid: int, spacing: float, zpad: float, r_min: float, min_d_atom: float = 0.7,
                top_spacing: float = 0.0):
    f = np.load(d / "fields3d.npz"); r = json.loads((d / "result.json").read_text())
    x, z, L, F = cross_section(f)
    G = cell_geometry(f); atoms, alpha = G["atoms"], G["alpha"]

    # checks on the full interior grid (5 A margin at the z boundaries: PW smears the dipole-layer jump there)
    dxdz = (L[0] / len(x)) * (L[2] / len(z)); ok = np.isfinite(F["rho"]) & ((z > 5.0) & (z < L[2] - 5.0))[None, :]
    rho = np.where(ok, F["rho"], 0.0)
    z_ref = float(atoms[:, 1].mean())                       # dipole about the sheet: a residual q_net is not a dipole error
    p_check = float(L[1] * (rho * (z - z_ref)[None, :]).sum() * dxdz)                   # e*A, same sign as GPAW dipole
    q_net = float(L[1] * rho.sum() * dxdz)
    X, Z = np.meshgrid(x, z, indexing="ij")
    tree = cKDTree(atoms, boxsize=[L[0], 1e6])
    dist = tree.query(np.c_[X.ravel(), Z.ravel()])[0].reshape(X.shape)
    frac_far = float(np.abs(rho[dist > r_min]).sum() / np.abs(rho).sum())
    shell = ok & (dist >= 1.0) & (dist < 2.5)                                           # outside PAW spheres, no nuclei
    nae_ratio = nae_corr = float("nan")
    if "nae" in F and shell.any():
        a_, b_ = rho[shell], -F["nae"][shell]
        nae_ratio, nae_corr = float(a_.sum() / b_.sum()), float(np.corrcoef(a_, b_)[0, 1])

    # sampled grid rows: whole x period, z window around the sheet
    sx = max(1, int(round(spacing / (L[0] / len(x))))); sz = max(1, int(round(spacing / (L[2] / len(z)))))
    zwin = (z >= max(atoms[:, 1].min() - zpad, 1.0)) & (z <= min(atoms[:, 1].max() + zpad, L[2] - 1.0))
    iz = np.where(zwin)[0][::sz]; ix = np.arange(0, len(x), sx)
    I, K = np.meshgrid(ix, iz, indexing="ij"); I, K = I.ravel(), K.ravel()
    if top_spacing:          # opt-in: sparse rows from the top of the window up to 5 A below the cell top (the upper vacuum)
        tx = max(1, int(round(top_spacing / (L[0] / len(x))))); tz = max(1, int(round(top_spacing / (L[2] / len(z)))))
        jz = np.where((z > z[iz].max()) & (z <= L[2] - 5.0))[0][::tz]
        if len(jz):
            I2, K2 = np.meshgrid(np.arange(0, len(x), tx), jz, indexing="ij")
            I, K = np.r_[I, I2.ravel()], np.r_[K, K2.ravel()]
    far = dist[I, K] >= min_d_atom; I, K = I[far], K[far]                             # drop grid rows inside the PAW spheres
    e2, dk = F["Ex"][I, K] ** 2 + F["Ez"][I, K] ** 2, dist[I, K]
    e2_bands = [float(e2[(dk >= lo_) & (dk < hi_)].sum()) for lo_, hi_ in zip(E2_BANDS[:-1], E2_BANDS[1:])]
    grid = dict(x=x[I], z=z[K], pot=F["phi"][I, K], Ex=F["Ex"][I, K], Ey=F["Ez"][I, K], rho_net=F["rho"][I, K],
                d_atom=dist[I, K], g=np.zeros(len(I)))
    at = dict(x=atoms[:, 0], z=atoms[:, 1], g=np.ones(len(atoms)), d_atom=np.zeros(len(atoms)))
    for k_out, k_in in (("pot", "phi"), ("Ex", "Ex"), ("Ey", "Ez"), ("rho_net", "rho")):
        at[k_out] = periodic_interp(x, z, L, F[k_in], atoms)
    for k in ("vxc", "veff"):
        if k in F:
            grid[k + "_eV"] = F[k][I, K]; at[k + "_eV"] = periodic_interp(x, z, L, F[k], atoms)
    n = len(I) + len(atoms)
    df = {k: np.concatenate([grid[k], at[k]]) for k in grid}
    df["x"] = np.mod(df["x"] - G["x_apex"] + L[0] / 2, L[0]) - L[0] / 2      # common frame: apex at x = 0,
    df["z"] = df["z"] - G["z_base"]                                          # lowest atom at z = 0
    df["wrinkle"] = np.full(n, wid)
    df["height"], df["width"], df["area"] = (np.full(n, v) for v in alpha)

    meta = dict(wrinkle=wid, name=d.name, label_dir=str(d), structure=r.get("structure"), natoms=int(r["natoms"]),
                cell=[float(v) for v in L], kpts_y=r["settings"].get("kpts_y"), kpts_gamma=r["settings"].get("kpts_gamma"),
                x_apex_A=G["x_apex"], z_base_A=G["z_base"],
                alpha_height_width_area=[float(v) for v in alpha], alpha_walk_max_step_A=round(G["walk_max_step"], 3),
                alpha_ok=G["alpha_ok"], kappa_apex=G["kappa"], dV3_eV=G["dV3"],
                dipole_gpaw_eA=float(r["dipole_eA"][2]), dipole_from_rho_net_eA=p_check, net_charge_e=q_net,
                rho_net_vs_nae_ratio=round(nae_ratio, 4), rho_net_vs_nae_corr=round(nae_corr, 5),
                rho_frac_beyond_rmin=round(frac_far, 4), rows=n, atom_rows=len(atoms), e2_by_band=e2_bands,
                has_vxc_veff=bool("vxc" in F))
    return df, meta


def find_cells(paths, pattern):
    for p in map(Path, paths):
        cands = [p] if (p / "fields3d.npz").exists() else sorted(q for q in p.iterdir() if (q / "fields3d.npz").exists())
        for q in cands:
            if fnmatch.fnmatch(q.name, pattern) and (q / "result.json").exists():
                yield q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+", help="label dirs (containing <cell>/fields3d.npz) or single cell dirs")
    ap.add_argument("--out", default="data/dft/pinn/pinn_dataset.csv.gz", help="CSV (.csv or .csv.gz); a .json sidecar is written next to it")
    ap.add_argument("--spacing", type=float, default=0.3, help="grid-row spacing in A (DFT grid is 0.1 A)")
    ap.add_argument("--zpad", type=float, default=6.0, help="A of vacuum kept above/below the atoms")
    ap.add_argument("--r-min", type=float, default=2.5, help="the PINN's empty-space radius (A), for the charge check only")
    ap.add_argument("--min-d-atom", type=float, default=0.7,
                    help="drop grid rows closer than this (A) to an atom: inside the PAW spheres (r ~0.6 A for C) the smooth potential is not "
                         "physical and |E| reaches ~140 V/A (96%% of the summed E^2). 0 keeps every row")
    ap.add_argument("--top-spacing", type=float, default=0.0,
                    help="opt-in (2026-11-21): also rows at this spacing (A) from the top of the --zpad window up to 5 A below the "
                         "cell top, so the upper vacuum plateau (the cell dipole p_z) is in the data: with zpad 6 the potential "
                         "6 A above the apex is still ~50 %% of its x-variation away from the plateau (decay length Lx / 2 pi ~ 10 A). "
                         "0 = off")
    ap.add_argument("--pattern", default="*", help="glob on cell dir names")
    a = ap.parse_args()

    cells = list(find_cells(a.labels, a.pattern))
    if not cells:
        sys.exit("no cells with fields3d.npz + result.json found")
    frames, metas = [], []
    for wid, d in enumerate(cells, start=1):
        df, m = export_cell(d, wid, a.spacing, a.zpad, a.r_min, a.min_d_atom, a.top_spacing)
        frames.append(df); metas.append(m)
        print(f"{wid:3d} {d.name:<18} rows {m['rows']:6d}  alpha {np.round(m['alpha_height_width_area'], 1)}"
              f"{'' if m['alpha_ok'] else '  ALPHA WALK BROKE (step %.1f A)' % m['alpha_walk_max_step_A']}"
              f"  p_z gpaw {m['dipole_gpaw_eA']:+.4f} vs rho_net {m['dipole_from_rho_net_eA']:+.4f}"
              f"  |rho| beyond {a.r_min} A: {100 * m['rho_frac_beyond_rmin']:.1f}%")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["x", "z", "wrinkle", "height", "width", "area", "pot", "Ex", "Ey", "g", "rho_net", "d_atom"]
    cols += [c for c in frames[0] if c not in cols and all(c in fr for fr in frames)]   # vxc/veff only if every cell has them
    table = np.column_stack([np.concatenate([fr[c] for fr in frames]) for c in cols])
    with (gzip.open(out, "wt") if out.suffix == ".gz" else open(out, "w")) as fh:
        np.savetxt(fh, table, delimiter=",", header=",".join(cols), comments="", fmt="%.6g")
    side = out.with_name(out.name.split(".")[0] + ".json")
    e2 = np.sum([m["e2_by_band"] for m in metas], axis=0)
    bands = [f"[{lo_:g},{hi_:g})" for lo_, hi_ in zip(E2_BANDS[:-1], E2_BANDS[1:])]
    g_frac = float(table[:, cols.index("g")].mean())
    nan_note = "; NaN where the density < 1e-4 e/A^3"
    side.write_text(json.dumps(dict(
        source="dataset/export_pinn.py", args=vars(a),
        units=dict(x="A from the apex (highest atom), wrapped to [-Lx/2, Lx/2)", z="A above the lowest atom",
                   pot="V (phi = -V_GPAW/e, 0 in the lower vacuum)", Ex="V/A", Ey="V/A (z component)",
                   g="1 = atom position (pot/E interpolated inside the PAW sphere: exclude from the field loss), 0 = grid point",
                   rho_net="e/A^3 (electrons negative)", d_atom="A",
                   vxc_eV="eV (electron energy" + nan_note + ")", veff_eV="eV (electron energy" + nan_note + ")"),
        g_positive_fraction=round(g_frac, 5),
        e2_share_by_d_atom={b: round(float(v / e2.sum()), 5) for b, v in zip(bands, e2)},
        cells=metas), indent=1))
    dp = np.array([m["dipole_from_rho_net_eA"] - m["dipole_gpaw_eA"] for m in metas])
    ratio = np.array([m["rho_net_vs_nae_ratio"] for m in metas], float)
    print(f"wrote {out} ({len(table)} rows, {len(metas)} wrinkles, g=1 fraction {g_frac:.4f}) and {side}")
    print(f"vacuum-step dipole vs GPAW: max |diff| {np.abs(dp).max():.4f} e*A; rho_net / -n_ae in the 1-2.5 A shell "
          f"{np.nanmin(ratio):.3f}-{np.nanmax(ratio):.3f}; alpha ok for {sum(m['alpha_ok'] for m in metas)}/{len(metas)} cells")
    print("share of sum E^2 by d_atom band (A): " + ", ".join(f"{b} {100 * v / e2.sum():.1f}%" for b, v in zip(bands, e2)))


if __name__ == "__main__":
    main()

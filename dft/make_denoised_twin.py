#!/usr/bin/env python3
"""The same MD wrinkle without its thermal roughness: every atom moved onto the smooth cross-section curve.

    python dft/make_denoised_twin.py <cell>.extxyz ... --out data/dft/denoise/cells
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.neighborlist import neighbor_list
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wrinkle_detection import shape_features as sf  # noqa: E402


def denoise(atoms, n_modes=16, n=40000):
    """(twin, info): atoms moved onto the n_modes Fourier curve in x-z (nearest curve point, periodic in x)."""
    pos = atoms.positions.copy(); lx = atoms.cell[0, 0]
    f = sf.features(pos, atoms.cell, n_modes)
    curve = sf.reconstruct(f, lx, n=n, n_modes=n_modes)                      # PINN frame: x from apex, z above lowest atom
    top = int(pos[:, 2].argmax()); x0, z0 = pos[top, 0], pos[:, 2].min()
    xz = np.c_[np.mod(pos[:, 0] - x0 + lx / 2, lx) - lx / 2, pos[:, 2] - z0]
    tiled = np.vstack([curve - [lx, 0], curve, curve + [lx, 0]])
    tree = cKDTree(tiled)
    # the curve's frame can sit ~1 A off ours (near-tied apex atoms): register it with the shift that fits best
    shifts = [(sx, sz) for sx in np.arange(-2, 2.01, 0.05) for sz in np.arange(-0.5, 0.51, 0.05)]
    sx, sz = min(shifts, key=lambda s: (tree.query(xz + s)[0] ** 2).mean())
    xz = xz + [sx, sz]; x0, z0 = x0 - sx, z0 - sz
    d, j = tree.query(xz)
    new = pos.copy(); new[:, 0] = tiled[j, 0] + x0; new[:, 2] = tiled[j, 1] + z0
    twin = atoms.copy(); twin.positions = new; twin.wrap()
    bonds = lambda a: neighbor_list("d", a, 1.9)                              # noqa: E731
    b0, b1 = bonds(atoms), bonds(twin)
    info = dict(natoms=len(atoms), rms_disp_A=float(np.sqrt((d ** 2).mean())), max_disp_A=float(d.max()),
                fit_err_A=f["shape_fit_err_A"], walk_max_step_A=f["shape_walk_max_step_A"],
                bond_std_before=float(b0.std()), bond_std_after=float(b1.std()),
                bond_min_after=float(b1.min()), bond_max_after=float(b1.max()),
                coord3_before=int((np.bincount(neighbor_list("i", atoms, 1.9), minlength=len(atoms)) == 3).sum()),
                coord3_after=int((np.bincount(neighbor_list("i", twin, 1.9), minlength=len(twin)) == 3).sum()))
    return twin, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--n-modes", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = []
    for c in a.cells:
        at = read(c); twin, info = denoise(at, a.n_modes)
        name = Path(c).stem; write(out / f"{name}_dn.extxyz", twin)
        rows.append(dict(cell=name, **info))
        print(f"{name:<18} rms {info['rms_disp_A']:.3f} max {info['max_disp_A']:.2f} A | bond std {info['bond_std_before']:.3f}"
              f" -> {info['bond_std_after']:.3f} (min {info['bond_min_after']:.2f}, max {info['bond_max_after']:.2f}) |"
              f" 3-coord {info['coord3_before']} -> {info['coord3_after']}/{info['natoms']} | fit err {info['fit_err_A']:.2f}")
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "twins.csv", index=False)


if __name__ == "__main__":
    main()

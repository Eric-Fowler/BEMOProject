"""The 3D atoms of a wrinkle in the training table's frame: from the bundle, or data/dft/tall/<md_run>/cells for tall MD cells."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from pinn.train_val_test_split import BUNDLE

ROOT = Path(__file__).resolve().parents[1]


def cell_atoms(row):
    """ase Atoms of a manifest row, or None."""
    from ase.io import read
    if isinstance(row.geometry, str) and row.geometry:
        return read(BUNDLE / row.geometry)
    f = ROOT / "data" / "dft" / "tall" / str(row.md_run) / "cells" / f"{row.cell}.extxyz"
    return read(f) if f.exists() else None


@lru_cache(maxsize=1)
def _manifest():
    import pandas as pd
    m = pd.read_csv(BUNDLE / "manifest.csv")
    m = m[m.pinn_wrinkle.notna()]
    return m.set_index(m.pinn_wrinkle.astype(int))


def frame_3d(atoms, lx):
    """3D positions in the PINN table frame: x from the apex (highest atom), wrapped to [-Lx/2, Lx/2); z above the
    lowest atom; y as is."""
    p = atoms.get_positions().copy()
    top = np.argmax(p[:, 2])
    p[:, 0] = np.mod(p[:, 0] - p[top, 0] + lx / 2, lx) - lx / 2
    p[:, 2] -= p[:, 2].min()
    return p


def projected_atoms(wrinkle, points, lx):
    """(xyz (A, 3): every 3D atom in the table frame (x, y, z; projected on (x, z) = columns 0, 2), unmerged; Ly; largest distance of a 3D atom
    to its nearest table point (A): the frame check) for PINN wrinkle `wrinkle` with table atom points `points`
    (P, 2). None if the wrinkle has no 3D geometry."""
    atoms = cell_atoms(_manifest().loc[wrinkle % 10000])      # twins of other label recipes share the dzp geometry
    if atoms is None:
        return None
    p3 = frame_3d(atoms, lx)
    dx = p3[:, None, 0] - points[None, :, 0]; dx -= lx * np.round(dx / lx)
    far = float(np.hypot(dx, p3[:, None, 2] - points[None, :, 1]).min(1).max())
    return p3, float(atoms.cell.lengths()[1]), far

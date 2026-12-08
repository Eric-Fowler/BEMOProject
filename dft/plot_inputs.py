#!/usr/bin/env python3
"""Plot DFT input structures (side, top, 3D) and an overview at one scale. Red dashes: the cell.

    python dft/plot_inputs.py data/dft/regions --out data/dft/figures/inputs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from ase.io import read
from ase.neighborlist import neighbor_list

COL = {"C": "#3a3a3a", "H": "#00a6c8", "Mo": "#7b3fa0", "S": "#e0b000"}


def bond_segments(at, i0, i1):
    """Bond segments projected on axes (i0,i1) using minimum-image vectors (so bonds crossing y are drawn on both sides)."""
    ii, jj, DD = neighbor_list("ijD", at, 2.6 if "Mo" in at.get_chemical_symbols() else 1.8)
    q = at.positions
    return [[(q[i, i0], q[i, i1]), (q[i, i0] + D[i0], q[i, i1] + D[i1])] for i, j, D in zip(ii, jj, DD)]


def draw(ax, at, i0, i1, s=14, periodic_y=False):
    q = at.positions; sy = np.array(at.get_chemical_symbols()); ly = at.cell[1, 1]
    ax.add_collection(LineCollection(bond_segments(at, i0, i1), colors="#999", linewidths=.5, zorder=1))
    for sp in ("C", "H", "Mo", "S"):
        m = sy == sp
        ax.scatter(q[m, i0], q[m, i1], s=s if sp == "C" else 1.6 * s, c=COL[sp], lw=0, zorder=2)
    if periodic_y:  # faint copies one period away
        for sh in (-ly, ly):
            ax.scatter(q[:, 0], q[:, 1] + sh, s=s * .6, c="#bbb", lw=0, zorder=0)
    c = at.cell.lengths()
    ax.add_patch(plt.Rectangle((0, 0), c[i0] if i0 == 0 else c[0], c[i1] if i1 == 2 else c[1], fill=False, ec="r", lw=.8, ls="--"))
    ax.set_aspect("equal")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("regions_dir"); p.add_argument("--out", default="data/dft/figures/inputs")
    p.add_argument("--pattern", default="*cap_W*.extxyz", help="glob of structures; default capped rungs")
    a = p.parse_args()
    files = sorted(Path(a.regions_dir).glob(a.pattern), key=lambda f: ((f.stem.split("_W")[0], int(f.stem.split("_W")[1].split("_")[0]), f.stem) if "_W" in f.stem else (f.stem, 0, f.stem)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ats = {f.stem: read(f) for f in files}

    for name, at in ats.items():
        sy = np.array(at.get_chemical_symbols()); c = at.cell.lengths(); q = at.positions
        fig = plt.figure(figsize=(16, 5.2), constrained_layout=True)
        ax = fig.add_subplot(1, 3, 1); draw(ax, at, 0, 2); ax.set_xlabel("x (Å)"); ax.set_ylabel("z (Å)"); ax.set_title("side view x–z")
        ax = fig.add_subplot(1, 3, 2); draw(ax, at, 0, 1, periodic_y=True)
        ax.axhline(0, c="r", lw=.8, ls="--"); ax.axhline(c[1], c="r", lw=.8, ls="--")
        ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)  periodic"); ax.set_title("top view x–y (gray = periodic images)")
        ax = fig.add_subplot(1, 3, 3, projection="3d")
        for seg in bond_segments(at, 0, 1):
            pass
        ii, jj, DD = neighbor_list("ijD", at, 2.6 if "Mo" in at.get_chemical_symbols() else 1.8)
        for i, D in zip(ii, DD):
            ax.plot([q[i, 0], q[i, 0] + D[0]], [q[i, 1], q[i, 1] + D[1]], [q[i, 2], q[i, 2] + D[2]], c="#999", lw=.4)
        for sp in ("C", "H", "Mo", "S"):
            m = sy == sp; ax.scatter(q[m, 0], q[m, 1], q[m, 2], s=8 if sp == "C" else 18, c=COL[sp], depthshade=False)
        ax.set_box_aspect(np.array(c, dtype=float).copy()); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.view_init(elev=16, azim=-62); ax.set_title("3D")
        cell_txt = at.cell.lengths()
        fig.suptitle(f"{name}: {len(at)} atoms = {(sy=='C').sum()} C + {(sy=='H').sum()} H;  cell {cell_txt[0]:.1f} × {cell_txt[1]:.2f} × {cell_txt[2]:.1f} Å;  pbc = {tuple('T' if b else 'F' for b in at.pbc)};  "
                     f"{int(at.arrays['core'].sum()) if 'core' in at.arrays else 0} core C", fontsize=11)
        fig.savefig(out / f"{name}.png", dpi=100); fig.savefig(out / f"{name}.svg"); plt.close(fig)

    n = len(ats); cols = 4; rows = int(np.ceil(n / cols))
    xmax = max(at.cell[0, 0] for at in ats.values()); zmax = max(at.cell[2, 2] for at in ats.values())
    fig, axs = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.2 * rows), constrained_layout=True, squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (name, at) in zip(axs.ravel(), ats.items()):
        ax.axis("on"); draw(ax, at, 0, 2, s=8); ax.set_xlim(-1, xmax + 1); ax.set_ylim(-1, zmax + 1)
        sy = np.array(at.get_chemical_symbols())
        ax.set_title(f"{name}\n{len(at)} atoms ({(sy=='C').sum()} C + {(sy=='H').sum()} H)", fontsize=9); ax.set_xlabel("x (Å)"); ax.set_ylabel("z (Å)")
    fig.suptitle("All DFT inputs, same scale (side view). Cells are periodic in y (width as listed in each structure figure).", fontsize=12)
    fig.savefig(out / "overview.png", dpi=100); fig.savefig(out / "overview.svg")
    print(f"wrote {n} structure figures + overview to {out}/"); print("\n".join(ats))


if __name__ == "__main__":
    main()

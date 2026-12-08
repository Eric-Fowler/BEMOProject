#!/usr/bin/env python3
"""Cut one MD wrinkle into a DFT cell: a thin strip, periodic in x (flat arms joined) and y, vacuum in z.

    python dft/make_periodic_wrinkle.py TRAJ --wrinkle-x 848 --half-width 60 --ny 1 --out data/dft/regions
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list

A_PBE = 2.466                      # PBE graphene lattice constant (A)
Y_CELL = np.sqrt(3) * A_PBE        # rectangular-cell height, 4.271 A
NAO = {"C": 13}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trajectory"); p.add_argument("--wrinkle-x", type=float, required=True)
    p.add_argument("--half-width", type=float, nargs="+", default=[60], help="sheet half-length(s) W in A of reference x")
    p.add_argument("--ny", type=int, nargs="+", default=[1], help="graphene rectangular cells along y (1 cell = 4.27 A)")
    p.add_argument("--target-lx", type=float, default=0.0, help="choose the half-width per wrinkle so the cell period is ~this many A (paper: ~60)")
    p.add_argument("--lz", type=float, default=0.0, help="fixed cell height in z (A) with the flat-arm plane at --arm-z: identical z-grids across a dataset (0 = auto)")
    p.add_argument("--arm-z", type=float, default=10.0)
    p.add_argument("--vacuum", type=float, default=8.0); p.add_argument("--frame", type=int, default=-1)
    p.add_argument("--out", default="data/dft/regions"); p.add_argument("--tag", default="pw2")
    a = p.parse_args()
    cur = read(a.trajectory, index=a.frame, format="lammps-dump-text"); ref = read(a.trajectory, index=0, format="lammps-dump-text")
    P, R = cur.positions, ref.positions; ly = float(cur.cell[1, 1])
    ycell_md = ly / round(ly / 4.3)    # graphene rect cells across the MD box: 5 in the 22 A boxes, 9 in the 38 A ones
    ids = np.arange(1, len(cur) + 1); isC = cur.numbers == 1
    near = isC & (np.abs(P[:, 0] - a.wrinkle_x) < 40); crest = int(np.where(near)[0][P[near, 2].argmax()]); xr0 = R[crest, 0]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); summary = []
    print(f"crest id {ids[crest]}: x={P[crest,0]:.1f} z={P[crest,2]:.1f}, reference x={xr0:.1f}")
    print(f"{'W':>4} {'ny':>3} {'atoms':>6} {'~nao':>6} {'cell x y z (A)':>24} {'bonds 3-coord':>14} {'bond min/max':>13} {'k (paper 1x1x10 per 4.27A)':>26}")
    widths = a.half_width
    if a.target_lx > 0:
        best = None
        for Wc in np.arange(20, 160, 1.0):
            selc = isC & (np.abs(R[:, 0] - xr0) <= Wc) & (np.mod(R[:, 1] + 0.73, ly) < ycell_md)
            ext = np.ptp(P[selc, 0]) + 1.4
            if best is None or abs(ext - a.target_lx) < best[0]:
                best = (abs(ext - a.target_lx), Wc)
        widths = [best[1]]
    for W in widths:
        for ny in a.ny:
            ref_y = np.mod(R[:, 1] + 0.73, ly)                          # row boundary shifted into a gap of the lattice
            sel = isC & (np.abs(R[:, 0] - xr0) <= W) & (ref_y < ny * ycell_md)
            idx = np.where(sel)[0]
            disp_y = (P[idx, 1] - R[idx, 1] + 0.5 * ly) % ly - 0.5 * ly  # thermal displacement, minimum image
            y = (ref_y[idx] + disp_y) * (ny * Y_CELL) / (ny * ycell_md)   # rescale to the PBE lattice
            x = P[idx, 0].copy(); z = P[idx, 2].copy()
            # close the cell in x: remove the height mismatch with a linear ramp, then scan the closing gap so that the
            # bonds across the periodic seam come out at the lattice length (every C 3-coordinated, bonds ~1.42 A)
            xL, xR = x.min(), x.max()
            zL = np.median(z[x < xL + 2.5]); zR = np.median(z[x > xR - 2.5]); dz = zR - zL
            def seam_score(delta):
                Lx_ = (xR - xL) + delta
                t = Atoms("C" * len(idx), positions=np.c_[x - xL, np.mod(y, ny * Y_CELL), z - dz * (x - xL) / Lx_], cell=[Lx_, ny * Y_CELL, 60.0], pbc=[True, True, False])
                ii, jj, dd = neighbor_list("ijd", t, 1.9)
                c = np.bincount(ii, minlength=len(t))
                return (c != 3).sum() * 10.0 + np.sum((dd - 1.42) ** 2) / max(1, len(dd)) * 100
            deltas = np.arange(0.9, 1.7, 0.01); scores = [seam_score(dl) for dl in deltas]
            delta = float(deltas[int(np.argmin(scores))]); Lx = (xR - xL) + delta
            z = z - dz * (x - xL) / Lx
            x = x - xL
            if a.lz > 0:
                z = z - np.median(z[z <= np.percentile(z, 20)]) + a.arm_z; Lz = a.lz
                assert z.max() + 6.0 < Lz and z.min() > 2.0, f"structure does not fit in Lz={a.lz}: z range {z.min():.1f}-{z.max():.1f}"
            else:
                Lz = (z.max() - z.min()) + 2 * a.vacuum; z = z - z.min() + a.vacuum
            at = Atoms("C" * len(idx), positions=np.c_[x, np.mod(y, ny * Y_CELL), z], cell=[Lx, ny * Y_CELL, Lz], pbc=[True, True, False])
            at.set_array("lammps_id", ids[idx]); at.set_array("core", (np.abs(R[idx, 0] - xr0) <= 5).astype(int))
            i, j, d = neighbor_list("ijd", at, 1.9)
            cnt = np.bincount(i, minlength=len(at)); ok = (cnt == 3).sum()
            nk = max(1, round(10 / ny))
            name = f"{a.tag}_W{int(W):03d}_ny{ny}"
            write(out / f"{name}.extxyz", at, format="extxyz")
            print(f"{W:4g} {ny:3d} {len(at):6d} {13*len(at):6d} {Lx:7.1f}{ny*Y_CELL:7.2f}{Lz:7.1f} {ok:>7d}/{len(at):<6d} {d.min():5.2f}/{d.max():5.2f}   (1,{nk},1)   [Δz closed: {dz:+.2f} A, end spacing {delta:.2f}]")
            summary.append(dict(name=name, W=W, ny=ny, natoms=len(at), cell=[float(Lx), float(ny * Y_CELL), float(Lz)], bonds_3coord=int(ok), bond_min=float(d.min()), bond_max=float(d.max()), closed_dz=float(dz)))
    (out / f"{a.tag}_periodic.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

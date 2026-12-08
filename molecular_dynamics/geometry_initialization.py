#!/usr/bin/env python3
"""Build the starting structure: a flat graphene sheet, compressed along x, on one MoS2 layer (periodic in x and y).

    python molecular_dynamics/geometry_initialization.py --strain 0.10      # -> data/geometries/gnwr_130nm_s10p15.{data,xyz}
"""

import argparse
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


A_GRAPHENE = 2.46
A_MOS2 = 3.16
MOS2_THICKNESS = 3.19

NY_GRAPHENE = 5
NY_MOS2 = 4

# 412 * 3.16 A = 1301.92 A = 130.192 nm
NX_MOS2 = 412

GRAPHENE_MOS2_GAP = 3.40
BOTTOM_S_Z = 4.00
BOX_Z = 150.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument(
        "--strain",
        type=float,
        default=0.10,
        help="target graphene compression in x, e.g. 0.10 = 10%%",
    )

    parser.add_argument(
        "--z-perturb",
        type=float,
        default=0.05,
        help="amplitude in Angstrom of tiny smooth initial z perturbation",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=202518224,
    )

    parser.add_argument("--nx-mos2", type=int, default=NX_MOS2, help="MoS2 cells along x (412 = 130.2 nm)")
    parser.add_argument("--ny-mos2", type=int, default=NY_MOS2, help="MoS2 rectangular cells along y (5.47 A each)")
    parser.add_argument("--ny-graphene", type=int, default=NY_GRAPHENE, help="graphene rectangular cells along y (4.26 A each)")
    parser.add_argument("--name", help="file stem in data/geometries/ (default gnwr_130nm_s<compression>)")

    parser.add_argument("--outdir", default="data/geometries",
                        help="output folder, relative to the current directory (default data/geometries, run from the repo root)")
    args = parser.parse_args()
    OUTDIR = Path(args.outdir)

    lx = args.nx_mos2 * A_MOS2
    ly = args.ny_mos2 * math.sqrt(3.0) * A_MOS2

    # Choose an integer number of graphene cells that gives at least
    # the requested compression when fitted into the MoS2 box.
    nx_g = math.ceil(
        lx / (A_GRAPHENE * (1.0 - args.strain))
    )

    lx_g0 = nx_g * A_GRAPHENE
    ly_g0 = args.ny_graphene * math.sqrt(3.0) * A_GRAPHENE

    sx = lx / lx_g0
    sy = ly / ly_g0

    eps_x = 1.0 - sx
    eps_y = 1.0 - sy

    symbols = []
    positions = []

    # --------------------------------------------------------------
    # MoS2
    # --------------------------------------------------------------

    z_mo = BOTTOM_S_Z + 0.5 * MOS2_THICKNESS
    z_s_lo = z_mo - 0.5 * MOS2_THICKNESS
    z_s_hi = z_mo + 0.5 * MOS2_THICKNESS

    mos2_basis = [
        ("Mo", 0.0, 0.0, z_mo),
        ("Mo", 0.5, 0.5, z_mo),

        ("S", 0.5, 1.0 / 6.0, z_s_hi),
        ("S", 0.0, 2.0 / 3.0, z_s_hi),

        ("S", 0.5, 1.0 / 6.0, z_s_lo),
        ("S", 0.0, 2.0 / 3.0, z_s_lo),
    ]

    mos2_ycell = math.sqrt(3.0) * A_MOS2

    for ix in range(args.nx_mos2):
        for iy in range(args.ny_mos2):
            for symbol, fx, fy, z in mos2_basis:
                symbols.append(symbol)
                positions.append(
                    (
                        (ix + fx) * A_MOS2,
                        (iy + fy) * mos2_ycell,
                        z,
                    )
                )

    # --------------------------------------------------------------
    # Graphene
    # --------------------------------------------------------------

    z_graphene = z_s_hi + GRAPHENE_MOS2_GAP

    graphene_basis = [
        (0.0, 0.0),
        (0.0, 2.0 / 3.0),
        (0.5, 1.0 / 6.0),
        (0.5, 1.0 / 2.0),
    ]

    graphene_ycell = math.sqrt(3.0) * A_GRAPHENE

    rng = np.random.default_rng(args.seed)

    # Tiny smooth perturbation rather than atom-by-atom white noise.
    # This breaks perfect translational symmetry while remaining
    # negligible compared with actual wrinkle heights.
    phases = rng.uniform(0.0, 2.0 * math.pi, 3)

    def initial_dz(x):
        f = (
            math.sin(2.0 * math.pi * x / lx + phases[0])
            + 0.5 * math.sin(4.0 * math.pi * x / lx + phases[1])
            + 0.25 * math.sin(8.0 * math.pi * x / lx + phases[2])
        )
        return args.z_perturb * f / 1.75

    for ix in range(nx_g):
        for iy in range(args.ny_graphene):
            for fx, fy in graphene_basis:

                x0 = (ix + fx) * A_GRAPHENE
                y0 = (iy + fy) * graphene_ycell

                x = x0 * sx
                y = y0 * sy

                symbols.append("C")
                positions.append(
                    (
                        x,
                        y,
                        z_graphene + initial_dz(x),
                    )
                )

    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=(lx, ly, BOX_Z),
        pbc=(True, True, False),
    )

    OUTDIR.mkdir(parents=True, exist_ok=True)

    tag = f"{100 * eps_x:.2f}".replace(".", "p")

    stem = args.name or f"gnwr_130nm_s{tag}"
    datafile = OUTDIR / f"{stem}.data"
    xyzfile = OUTDIR / f"{stem}.xyz"

    write(
        datafile,
        atoms,
        format="lammps-data",
        atom_style="atomic",
        specorder=["C", "Mo", "S"],
        masses=True,
    )

    write(xyzfile, atoms, format="extxyz")

    excess = lx_g0 - lx

    print()
    print("Large graphene/MoS2 wrinkle system")
    print("----------------------------------")
    print(f"Box:               {lx / 10:.4f} x {ly / 10:.4f} nm")
    print(f"Graphene nx:       {nx_g}")
    print(f"MoS2 nx:           {args.nx_mos2}")
    print()
    print(f"x compression:     {100 * eps_x:.3f}%")
    print(f"y compression:     {100 * eps_y:.3f}%")
    print(f"Excess graphene:   {excess / 10:.3f} nm")
    print(f"z perturbation:    {args.z_perturb:.3f} A (seed {args.seed})")
    print()
    print(f"C atoms:           {symbols.count('C')}")
    print(f"Mo atoms:          {symbols.count('Mo')}")
    print(f"S atoms:           {symbols.count('S')}")
    print(f"Total atoms:       {len(atoms)}")
    print()
    print(f"LAMMPS data:       {datafile}")
    print(f"Visualization:     {xyzfile}")
    print()


if __name__ == "__main__":
    main()
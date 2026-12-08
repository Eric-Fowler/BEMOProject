#!/usr/bin/env python3
"""Dipole and polarizability from the energy in a uniform field: E(F) = E0 - p F - alpha F^2 / 2.

    OMP_NUM_THREADS=1 mpiexec -n 8 python -I dft/run_field_response.py STRUCT.extxyz --out DIR [--fields -0.1 ... 0.1] [--axis z]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read
from gpaw import GPAW, FermiDirac, Mixer
from gpaw.external import ConstantElectricField
from gpaw.mpi import world


def main():
    p = argparse.ArgumentParser()
    p.add_argument("structure"); p.add_argument("--out", required=True)
    p.add_argument("--fields", type=float, nargs="+", default=[0.0, 0.025, -0.025, 0.05, -0.05, 0.1, -0.1])
    p.add_argument("--axis", choices=["x", "z"], default="z")
    p.add_argument("--h", type=float, default=0.2)
    p.add_argument("--kpts-y", type=int, default=1)
    p.add_argument("--save-density", action="store_true", help="save the y-averaged pseudo density (xz) at every field, for asymmetry maps")
    a = p.parse_args()
    out = Path(a.out)
    if world.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    world.barrier()
    atoms0 = read(a.structure); direction = [1, 0, 0] if a.axis == "x" else [0, 0, 1]
    rows = []
    for F in a.fields:
        atoms = atoms0.copy()
        atoms.calc = GPAW(mode="lcao", basis="dzp", xc="PBE", h=a.h, kpts=(1, a.kpts_y, 1), occupations=FermiDirac(0.05),
                          mixer=Mixer(0.05, 5, 50), maxiter=200, convergence={"energy": 1e-6, "density": 1e-6},
                          parallel={"sl_auto": True}, txt=str(out / f"gpaw_F{F:+.3f}.txt"),
                          external=ConstantElectricField(F, direction=direction))
        t0 = time.perf_counter()
        e = atoms.get_potential_energy(force_consistent=True)
        d = atoms.calc.get_dipole_moment()
        if a.save_density:
            rho = atoms.calc.get_pseudo_density()            # collective; e/A^3 on the coarse grid
            if world.rank == 0:
                np.savez_compressed(out / f"density_F{F:+.3f}.npz", rho_xz=rho.mean(axis=1).astype(np.float32), cell=np.diag(atoms.cell),
                                    positions=atoms.positions, symbols=np.array(atoms.get_chemical_symbols()), F=F)
            del rho
        rows.append(dict(F=F, energy_free_eV=float(e), dipole_eA=[float(v) for v in d], iters=int(atoms.calc.get_number_of_iterations()),
                         t_s=time.perf_counter() - t0))
        if world.rank == 0:
            print(f"F={F:+.3f} V/A  E={e:.6f} eV  dipole={np.round(d, 3)}  ({rows[-1]['t_s']:.0f}s)", flush=True)
            (out / "scan.json").write_text(json.dumps(rows, indent=2))
    if world.rank == 0:
        F = np.array([r["F"] for r in rows]); E = np.array([r["energy_free_eV"] for r in rows])
        c2, c1, c0 = np.polyfit(F, E, 2)
        resid = E - np.polyval([c2, c1, c0], F)
        res = dict(axis=a.axis, p_eA=float(-c1), alpha_eA2_per_V=float(-2 * c2), E0_eV=float(c0), fit_rms_resid_eV=float(np.sqrt((resid ** 2).mean())),
                   n_fields=len(F), field_range_V_per_A=[float(F.min()), float(F.max())])
        (out / "fit.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

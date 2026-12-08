#!/usr/bin/env python3
"""DFT relaxation (PBE + D3, LCAO) that logs the dipole and forces at every step.

    OMP_NUM_THREADS=1 mpiexec -n 8 python -I dft/relax_dft.py CELL.extxyz --out DIR --kpts-y 10 --fmax 0.05 --steps 25
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ase.calculators.calculator import all_changes
from ase.calculators.mixing import SumCalculator
from ase.io import read, write
from ase.optimize import LBFGS
from dftd3.ase import DFTD3
from gpaw import GPAW, FermiDirac, Mixer
from gpaw.mpi import world


class SyncedSum(SumCalculator):
    """Make every MPI rank see rank 0's energy/forces (BLAS roundoff differs by rank), so the optimiser takes identical steps."""

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        for k, v in self.results.items():
            if isinstance(v, np.ndarray): world.broadcast(v, 0)
        e = np.array([self.results["energy"]]); world.broadcast(e, 0); self.results["energy"] = float(e[0])


class SyncedLBFGS(LBFGS):
    def step(self, forces=None):
        super().step(forces)
        pos = np.ascontiguousarray(self.atoms.get_positions()); world.broadcast(pos, 0); self.atoms.set_positions(pos)


def main():
    p = argparse.ArgumentParser(); p.add_argument("structure"); p.add_argument("--out", required=True); p.add_argument("--kpts-y", type=int, default=10); p.add_argument("--kpts-gamma", action="store_true", help="Gamma-centred k grid (n a multiple of 3 contains the Dirac point)")
    p.add_argument("--fmax", type=float, default=0.05); p.add_argument("--steps", type=int, default=25); a = p.parse_args()
    out = Path(a.out)
    if world.rank == 0: out.mkdir(parents=True, exist_ok=True)
    world.barrier(); at = read(a.structure)
    gp = GPAW(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=({"size": (1, a.kpts_y, 1), "gamma": True} if a.kpts_gamma else (1, a.kpts_y, 1)), occupations=FermiDirac(0.05), mixer=Mixer(0.05, 5, 50), maxiter=200,
              convergence={"energy": 1e-5, "density": 1e-5}, parallel={"sl_auto": True}, poissonsolver={"dipolelayer": "xy"}, txt=str(out / "gpaw.txt"))
    at.calc = SyncedSum([gp, DFTD3(method="PBE", damping="d3bj")])
    log = out / "relax.log"; rows = []
    def record():
        f = at.get_forces(); fm = np.linalg.norm(f, axis=1); pz = float(gp.get_dipole_moment()[2]); e = at.get_potential_energy()
        rows.append(dict(step=len(rows), E=float(e), fmax=float(fm.max()), rms=float(np.sqrt((fm ** 2).mean())), pz=pz))
        if world.rank == 0:
            with open(log, "a") as fh: fh.write(f"{rows[-1]['step']:3d} E={e:.5f} fmax={fm.max():.3f} rms={rows[-1]['rms']:.3f} p_z={pz:+.4f}\n")
        write(out / "traj.extxyz", at.copy(), format="extxyz", append=len(rows) > 1)  # ase.io.write is collective (broadcasts from rank 0): every rank must call it
    opt = SyncedLBFGS(at, logfile=None); opt.attach(record, interval=1)
    opt.run(fmax=a.fmax, steps=a.steps)
    write(out / "relaxed.extxyz", at.copy(), format="extxyz")
    if world.rank == 0:
        (out / "summary.json").write_text(json.dumps(rows, indent=1)); print(rows[0], rows[-1])


if __name__ == "__main__":
    main()

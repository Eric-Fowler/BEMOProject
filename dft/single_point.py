#!/usr/bin/env python3
"""GPAW single point on one cell: energy, forces, charges and (--save-3d) the potential. dft/run_batch.sh labels a folder.

    OMP_NUM_THREADS=1 mpiexec -n 8 python -I dft/single_point.py CELL.extxyz --out DIR
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read
from gpaw import FermiDirac, Mixer
from gpaw.calculator import GPAW      # the original calculator: gpaw.GPAW is a rewrite without attach, wfs, hamiltonian in 26.7
from gpaw.mpi import world


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** (3 if sys.platform == "darwin" else 2)  # bytes on macOS, else kB


def smooth_potential_parts(calc) -> dict:
    """Fine-grid smooth potentials (eV, electron potential energy, same grid and zero-padding as
    get_electrostatic_potential). Call right AFTER get_electrostatic_potential(), which refreshes them.

    GPAW (real-space/LCAO) builds the smooth Kohn-Sham potential as vt = vbar + v_xc[n~] + v_H~, where v_H~ is the
    Hartree potential of the pseudo density + compensation charges (incl. the dipole-layer correction) and vbar is the
    PAW 'zero potential' (non-zero only inside the augmentation spheres). Returns
      v_eff = vt                     the smooth KS potential the electrons feel (eV)
      v_xc  = vt - v_H~ - vbar       the xc potential of the pseudo density incl. pseudo core (eV)
    Like v, both are only physical outside the PAW spheres (~0.6 A around C). Collective: every rank must call;
    the arrays are returned on world rank 0 only. Returns {} in PW mode (potentials live in reciprocal space there).
    """
    from ase.units import Ha
    ham = calc.hamiltonian
    if getattr(ham, "vt_sg", None) is None or getattr(ham, "vbar_g", None) is None:
        return {}
    gd = ham.finegd

    def full(a):
        g = gd.collect(a)                             # full array on domain rank 0 only (np.nan elsewhere)
        return gd.zero_pad(g) * Ha if gd.comm.rank == 0 else None

    vt, vh, vbar = full(ham.vt_sg[0]), full(ham.vHt_g), full(ham.vbar_g)
    if world.rank != 0:
        return {}
    return dict(v_eff=vt, v_xc=vt - vh - vbar)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("structure")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["lcao", "pw"], default="lcao")
    p.add_argument("--basis", default="dzp", help="LCAO basis (sz, szp, dzp)")
    p.add_argument("--pw-cutoff", type=float, default=400.0, help="eV, only for --mode pw")
    p.add_argument("--h", type=float, default=0.2, help="grid spacing (A)")
    p.add_argument("--xc", default="PBE")
    p.add_argument("--d3", choices=["d3bj", "d3zero", "none"], default="d3bj")
    p.add_argument("--smear", type=float, default=0.05, help="Fermi-Dirac width (eV)")
    p.add_argument("--kpts-y", type=int, default=1)
    p.add_argument("--kpts-x", type=int, default=1, help="k points along x (wide periodic cells; the Dirac point only folds onto kx=0 if Lx is a multiple of 3 armchair periods)")
    p.add_argument("--kpts-gamma", action="store_true", help="Gamma-centred k grid along y (n multiple of 3 contains the graphene Dirac point for a zigzag-period axis)")
    p.add_argument("--maxiter", type=int, default=200)
    p.add_argument("--parallel-kpt", type=int, default=0, metavar="N",
                   help="number of k-point groups (GPAW parallel kpt); 0 = GPAW's choice. 1 = domain-only, used for PW "
                        "after the 2026-11-18 pilot runs split over 4 k groups were killed for memory at 64 GB")
    p.add_argument("--no-charges", action="store_true", help="skip Hirshfeld charges")
    p.add_argument("--save-fields", action="store_true",
                   help="save y-averaged electrostatic potential and pseudo density (xz plane)")
    p.add_argument("--dipole-correction", action="store_true",
                   help="GPAW dipole layer for slabs periodic in x,y: the two vacuum sides get different potential levels (step = p_z/(eps0*A))")
    p.add_argument("--save-3d", action="store_true",
                   help="save the full 3D electrostatic potential and all-electron density (fine grid, float32) + vacuum-step dipole check")
    p.add_argument("--save-gpw", action="store_true", help="write state.gpw (converged wavefunctions) right after the SCF so forces can be redone")
    p.add_argument("--bench", type=int, default=0, metavar="N",
                   help="timing mode: stop after N SCF iterations, no forces/D3/charges")
    args = p.parse_args()

    out = Path(args.out)
    if world.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    world.barrier()

    atoms = read(args.structure)
    core = atoms.arrays.get("core", np.zeros(len(atoms), int))
    ids = atoms.arrays.get("lammps_id", np.arange(len(atoms)))

    kwargs = dict(
        xc=args.xc, h=args.h, txt=str(out / "gpaw.txt"),
        kpts=({"size": (args.kpts_x, args.kpts_y, 1), "gamma": True} if args.kpts_gamma else (args.kpts_x, args.kpts_y, 1)), occupations=FermiDirac(args.smear),
        mixer=Mixer(0.05, 5, 50), maxiter=args.bench or args.maxiter,
        convergence={"energy": 1e-5, "density": 1e-5},
        parallel={"sl_auto": True},
    )
    if args.dipole_correction:
        kwargs.update(poissonsolver={"dipolelayer": "xy"})
    if args.mode == "lcao":
        kwargs.update(mode="lcao", basis=args.basis)
    else:
        from gpaw import PW
        kwargs.update(mode=PW(args.pw_cutoff))
        kwargs.pop("parallel")
    if args.parallel_kpt:
        kwargs.setdefault("parallel", {})["kpt"] = args.parallel_kpt
    calc = GPAW(**kwargs)
    atoms.calc = calc

    t0 = time.perf_counter()
    stamps = []
    calc.attach(lambda: stamps.append(time.perf_counter() - t0), 1)
    if args.bench:
        from gpaw import KohnShamConvergenceError
        try:
            atoms.get_potential_energy()
        except KohnShamConvergenceError:
            pass  # expected: we only want iteration timings
        if world.rank == 0:
            it = np.diff(stamps)
            (out / "result.json").write_text(json.dumps(dict(
                natoms=len(atoms), mpi_size=world.size, settings=vars(args),
                nao=int(calc.wfs.setups.nao) if args.mode == "lcao" else None,
                grid=[int(n) for n in calc.wfs.gd.N_c],
                t_first_iter_s=stamps[0], t_iter_median_s=float(np.median(it)),
                t_iter_s=[float(v) for v in it],
                peak_rss_sum_GB=peak_rss_gb() * world.size), indent=2))
            print(f"np={world.size} first={stamps[0]:.1f}s median/iter={np.median(it):.2f}s")
        return
    e_gpaw = atoms.get_potential_energy()
    t_scf = time.perf_counter() - t0
    # ---- cheap results first: written before forces so a memory kill in the forces stage loses nothing ----
    e_d3, f_d3, t_d3 = 0.0, np.zeros((len(atoms), 3)), 0.0
    if args.d3 != "none":
        from dftd3.ase import DFTD3
        t1 = time.perf_counter()
        a2 = atoms.copy()
        a2.calc = DFTD3(method=args.xc, damping=args.d3)
        e_d3, f_d3 = a2.get_potential_energy(), a2.get_forces()
        t_d3 = time.perf_counter() - t1
    dip = [float(v) for v in calc.get_dipole_moment()]
    if args.save_fields:
        # Collective calls: every rank must take part; only rank 0 writes.
        v = calc.get_electrostatic_potential()       # eV, fine grid (nx, ny, nz)
        rho = calc.get_pseudo_density()              # e/A^3, coarse grid
        if world.rank == 0:
            np.savez_compressed(out / "fields.npz",
                                v_xz=v.mean(axis=1).astype(np.float32),
                                rho_xz=rho.mean(axis=1).astype(np.float32),
                                cell=np.diag(atoms.cell), positions=atoms.positions,
                                symbols=np.array(atoms.get_chemical_symbols()))
        del v, rho
    vac = {}
    if args.save_3d:
        v3 = calc.get_electrostatic_potential()                              # eV, fine grid (nx, ny, nz)
        rho3 = calc.get_all_electron_density(gridrefinement=2)               # e/A^3 on the same fine grid
        nz = v3.shape[2]; zc = np.arange(nz) * atoms.cell[2, 2] / nz
        # vacuum windows 1-3 A from each cell face: PW smooths the dipole-correction layer over +-0.5 A at z = 0 / Lz, which
        # biased the old (< 1.5 A) windows by ~13 % in PW runs (LCAO unaffected; before 2026-11-11 the windows were 0-1.5 A)
        lz = atoms.cell[2, 2]; vbar = v3.mean(axis=(0, 1))
        lo = vbar[(zc > 1.0) & (zc < 3.0)].mean(); hi = vbar[(zc > lz - 3.0) & (zc < lz - 1.0)].mean()
        area = atoms.cell[0, 0] * atoms.cell[1, 1]; EPS0 = 5.526349e-3       # e/(V*A)
        # SIGN: p_z_from_step_eA = +eps0*A*(V_hi - V_lo) = MINUS the GPAW dipole_eA[2] (checked on every existing label).
        # The physical slab dipole is -eps0*A*(V_hi - V_lo). Kept as-is so the ~300 existing result.json files stay
        # consistent; every reader (paper_compare2, synthetic_validation, dataset_summary) negates it.
        vac = dict(vacuum_lo_eV=float(lo), vacuum_hi_eV=float(hi), vacuum_step_eV=float(hi - lo), p_z_from_step_eA=float(EPS0 * area * (hi - lo)))
        extra = smooth_potential_parts(calc)          # collective; {} on ranks != 0 and in PW mode
        vac["saved_vxc_veff"] = bool(extra) if world.rank == 0 else None
        if world.rank == 0:
            np.savez_compressed(out / "fields3d.npz", v=v3.astype(np.float32), rho_ae=rho3.astype(np.float32), cell=np.diag(atoms.cell),
                                positions=atoms.positions, symbols=np.array(atoms.get_chemical_symbols()), pbc=atoms.pbc, kpts_y=args.kpts_y,
                                lammps_id=ids, core=core, **{k: a.astype(np.float32) for k, a in extra.items()})
        del v3, rho3, extra
    if world.rank == 0:
        (out / "result_partial.json").write_text(json.dumps(dict(
            stage="scf_done", natoms=len(atoms), mpi_size=world.size, settings=vars(args),
            nao=int(calc.wfs.setups.nao) if args.mode == "lcao" else None, scf_iterations=int(calc.get_number_of_iterations()),
            t_scf_s=t_scf, energy_gpaw_eV=float(e_gpaw), energy_d3_eV=float(e_d3), energy_total_eV=float(e_gpaw + e_d3),
            dipole_eA=dip, peak_rss_one_rank_GB_after_scf=peak_rss_gb(), **vac), indent=2))
    if args.save_gpw:
        calc.write(str(out / "state.gpw"), mode="all")
    world.barrier()

    t0 = time.perf_counter()
    f_gpaw = atoms.get_forces()
    t_forces = time.perf_counter() - t0

    charges = np.full(len(atoms), np.nan)
    t_chg = 0.0
    if not args.no_charges:
        from gpaw.analyse.hirshfeld import HirshfeldPartitioning
        t0 = time.perf_counter()
        charges = np.asarray(HirshfeldPartitioning(calc).get_charges())
        t_chg = time.perf_counter() - t0

    eps_f = calc.get_fermi_level()
    gap = np.nan
    try:
        homo, lumo = calc.get_homo_lumo()  # over all k points (get_eigenvalues() alone is Gamma only)
        gap = float(max(lumo - homo, 0.0))
    except Exception:
        pass

    # Gather peak memory over ranks (GB), max and sum.
    rss = peak_rss_gb()
    rss_max = world.max_scalar(rss) if hasattr(world, "max_scalar") else rss
    rss_sum = world.sum_scalar(rss) if hasattr(world, "sum_scalar") else rss

    if world.rank == 0:
        result = dict(
            structure=args.structure, natoms=len(atoms),
            symbols={s: atoms.get_chemical_symbols().count(s) for s in sorted(set(atoms.get_chemical_symbols()))},
            mpi_size=world.size, settings=vars(args),
            nao=int(calc.wfs.setups.nao) if args.mode == "lcao" else None,
            nbands=int(calc.get_number_of_bands()),
            grid=[int(n) for n in calc.wfs.gd.N_c],
            scf_iterations=int(calc.get_number_of_iterations()),
            t_scf_s=t_scf, t_iter_s=[float(v) for v in np.diff(stamps)], t_forces_s=t_forces, t_d3_s=t_d3, t_charges_s=t_chg,
            t_total_s=t_scf + t_forces + t_d3 + t_chg,
            energy_gpaw_eV=float(e_gpaw), energy_d3_eV=float(e_d3),
            energy_total_eV=float(e_gpaw + e_d3),
            fermi_level_eV=float(eps_f), gap_eV=gap,
            dipole_eA=[float(v) for v in calc.get_dipole_moment()],
            peak_rss_per_rank_GB=rss_max, peak_rss_sum_GB=rss_sum,
            max_force_eV_A=float(np.abs(f_gpaw + f_d3).max()), **vac,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        np.savez(out / "forces.npz", forces=f_gpaw + f_d3, forces_gpaw=f_gpaw, forces_d3=f_d3,
                 hirshfeld=charges, core=core, lammps_id=ids, positions=atoms.positions,
                 symbols=np.array(atoms.get_chemical_symbols()))
        print(json.dumps({k: result[k] for k in ("natoms", "mpi_size", "nao", "scf_iterations",
                                                  "t_scf_s", "t_forces_s", "energy_total_eV",
                                                  "peak_rss_sum_GB")}, indent=2))


if __name__ == "__main__":
    main()

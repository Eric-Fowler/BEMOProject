#!/usr/bin/env python3
"""Bundle the geometries, DFT labels and training table into one folder + archive to share (its README explains the files).

    python dataset/export_share.py
    python dataset/export_share.py --fields --trajectory  # also the 3D fields (~2.5 GB) and the LAMMPS run
"""
import argparse
import csv
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`
from dataset import export_pinn as ep  # noqa: E402

SIM = Path(__file__).resolve().parents[1]           # repo root
TRAIN = {"md": ("dataset/labels_kg/*", "dataset/manifest.json"), "synthetic": ("batch1/labels/*", "batch1/manifest.json"),
         "md_tall": ("tall_b/labels/*", "tall_b/manifest.json")}     # wrinkles >= 40 A from the 13 MD runs
MD_SETS = ("md", "md_tall")
VALID = {"relaxed": "relaxed_set/out/*/result_kg9", "basis_study": "validity/*"}
LABEL_FILES = ("forces.npz", "gpaw.txt")            # result.json is rewritten, not copied
MD_FILES = ("wrinkle_130nmSmaller.lammpstrj", "in.wrinkle.130nmHalf", "log.lammps")
README_TITLE = "# Graphene wrinkle DFT dataset (shared bundle)"
VAL_FRACTION, MD_GAP_A = 0.2, 25.0     # validation share of groups per origin; MD frames < 25 A apart = same wrinkle
COLUMNS = ["set", "cell", "split", "split_group", "training", "pinn_wrinkle", "origin", "geometry_state", "noise_A",
           "label_recipe", "md_run", "md_frame", "md_x_A", "md_height_A", "synthetic_family", "natoms", "cell_x_A", "cell_y_A", "cell_z_A", "mode", "basis", "pw_cutoff_eV", "kpts_y", "kpts_gamma",
           "dipole_correction", "alpha_height_A", "alpha_width_A", "alpha_area_A2", "kappa_apex_per_A", "dV3_meV",
           "dipole_z_eA", "gap_eV", "fermi_eV", "max_force_eV_A", "energy_total_eV", "has_fields3d", "has_vxc_veff",
           "geometry", "dft_dir"]


def git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", str(SIM), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def default_runs() -> Path:
    """data/dft next to this code; from a git worktree (data/ is gitignored) fall back to the main checkout's copy."""
    here = SIM / "data" / "dft"
    if here.is_dir():
        return here
    common, top = git("rev-parse", "--path-format=absolute", "--git-common-dir"), git("rev-parse", "--show-toplevel")
    return Path(common).parent / SIM.relative_to(top) / "data" / "dft" if common and top else here


def cell_name(d: Path) -> str:
    return d.parent.name if d.name.startswith("result_") else d.name     # relaxed_set/out/<cell>/result_kg9


def structure_path(d: Path, r: dict, runs: Path) -> Path | None:
    s = r.get("structure") or r.get("settings", {}).get("structure")
    if s:      # labels made before the 2026-11 restructure point into simulations/graphene_mos2_wrinkles/runs/dft
        s = re.sub(r"^(.*/)?(simulations/graphene_mos2_wrinkles/)?runs/dft/", "", s) if re.search(r"(^|/)runs/dft/", s) else s
    cands = [Path(s), runs / s, runs.parents[1] / s] if s else []        # relative paths: to data/dft or to the repo root
    cands.append(d.parent.parent / "cells" / f"{d.name}.extxyz")
    return next((p for p in cands if p.is_file()), None)


PINN_CELLS: dict = {}      # per-cell entries of the PINN table's json (filled in build): physics of cells whose fields are not on this machine


def physics(d: Path) -> dict:
    """alpha (exactly as in the PINN table), apex curvature and dV3 from the saved 3D fields; from the PINN table's json
    when the fields are not here (md_tall: the table was built where the fields are); {} if neither."""
    if not (d / "fields3d.npz").exists():
        c = PINN_CELLS.get(cell_name(d))
        if not c:
            return {}
        h, w, a = c["alpha_height_width_area"]
        return dict(alpha_height_A=round(float(h), 3), alpha_width_A=round(float(w), 3), alpha_area_A2=round(float(a), 2),
                    kappa_apex_per_A=round(float(c["kappa_apex"]), 4), dV3_meV=round(1000 * float(c["dV3_eV"]), 2),
                    has_vxc_veff=bool(c.get("has_vxc_veff")))
    f = np.load(d / "fields3d.npz"); G = ep.cell_geometry(f); h, w, a = G["alpha"]
    return dict(alpha_height_A=round(float(h), 3), alpha_width_A=round(float(w), 3), alpha_area_A2=round(float(a), 2),
                kappa_apex_per_A=round(float(G["kappa"]), 4), dV3_meV=round(1000 * float(G["dV3"]), 2),
                has_vxc_veff="v_xc" in f)


def provenance(name: str, set_name: str, manifests: dict) -> dict:
    """origin (md | synthetic), geometry_state (md_snapshot | as_built | dft_relaxed) and the build details."""
    m = manifests.get(name, {})
    if "frame" in m:
        return dict(origin="md", geometry_state="md_snapshot", md_run=m.get("md_run", ""), md_frame=m["frame"], md_x_A=m.get("x"),
                    md_height_A=m.get("height"), noise_A="")                # thermal displacements, not added noise
    spec = m.get("spec", {})                  # relaxed / basis_study cells were built by make_synthetic_wrinkle.py too
    state = {"synthetic": "as_built", "relaxed": "dft_relaxed"}.get(set_name,
                                                                    "as_built" if name.startswith("flat") else "dft_relaxed")
    return dict(origin="synthetic", geometry_state=state, synthetic_family=spec.get("family", ""),
                noise_A=spec.get("noise", 0.0))


K_CONVERGED_A = 21.5   # Gamma-centred k_y * L_y: 9 x 2.459 A = 22.1 converges dV3 < 1 % (k study, relaxed NW2); 21.5 keeps
                       # the 1 %-compressed strain_y cells (9 x 2.434 = 21.9), same grid, density 1 % lower


def label_recipe(s: dict, ly: float | None) -> str:
    """Short name of the DFT settings that made the labels, e.g. lcao-dzp_kconv or pw400_kconv (h added if not 0.2 A).

    The k grid is named by density, not count: kg6 on a 4.27 A (armchair) cell is as converged as kg9 on 2.46 A."""
    b = f"lcao-{s.get('basis')}" if s.get("mode") == "lcao" else f"pw{int(s.get('pw_cutoff', 0))}"
    kd = (s.get("kpts_y") or 0) * (ly or 0)
    k = "kconv" if s.get("kpts_gamma") and kd >= K_CONVERGED_A else f"k{'g' if s.get('kpts_gamma') else 'mp'}{s.get('kpts_y')}"
    return f"{b}_{k}" + (f"_h{s['h']}" if s.get("h", 0.2) != 0.2 else "")


def assign_splits(rows: list):
    """train / val / test / study, by group so near-duplicates never straddle train and val.

    Groups: MD frames of one physical wrinkle (same MD run, reference x within 25 A; cells of the first run, which have
    no md_run, keep their original group names) or of the flat sheet; each curved synthetic
    shape on its own (all distinct); the synthetic flats together. Validation = groups whose md5 hash falls in the
    lowest 20 %, per origin (at least one group each), so the split is stable across releases and new cells.
    relaxed -> test (closest to the physical/paper wrinkles), basis_study -> study (settings comparison, not data)."""
    md = sorted((r for r in rows if r["set"] in MD_SETS and r.get("md_height_A")), key=lambda r: (r.get("md_run") or "", r["md_x_A"]))
    cl = []
    for r in md:
        run = r.get("md_run") or ""
        if not cl or run != (cl[-1][-1].get("md_run") or "") or r["md_x_A"] - cl[-1][-1]["md_x_A"] > MD_GAP_A:
            cl.append([])
        cl[-1].append(r)
    for c in cl:
        run = c[0].get("md_run") or ""
        for r in c:
            r["split_group"] = f"md_{run + '_' if run else ''}x{round(np.mean([q['md_x_A'] for q in c]))}"
    for r in rows:
        if r["set"] in ("relaxed", "basis_study"):
            r["split"], r["split_group"] = ("test" if r["set"] == "relaxed" else "study"), r["cell"]
        elif "split_group" not in r:
            flat = r["set"] in MD_SETS or r.get("synthetic_family") == "flat"
            r["split_group"] = f"{r['set']}_flat" if flat else r["cell"]
    h = lambda g: int(hashlib.md5(g.encode()).hexdigest(), 16) % 10000 / 10000           # noqa: E731
    for st in TRAIN:
        groups = sorted({r["split_group"] for r in rows if r["set"] == st}, key=h)
        val = {g for g in groups if h(g) < VAL_FRACTION} or set(groups[:1])
        for r in rows:
            if r["set"] == st:
                r["split"] = "val" if r["split_group"] in val else "train"


def load_manifests(runs: Path) -> dict:
    out = {}
    for _, man in TRAIN.values():
        if (runs / man).exists():
            out.update({m["name"]: m for m in json.loads((runs / man).read_text())})
    return out


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def export_set(runs: Path, out: Path, set_name: str, pattern: str, training: bool, fields: bool, manifests: dict) -> list:
    rows = []
    for d in sorted(p for p in runs.glob(pattern) if (p / "result.json").is_file()):
        r = json.loads((d / "result.json").read_text()); s = r.get("settings", {}); name = cell_name(d)
        dd, geo = out / "dft" / set_name / name, structure_path(d, r, runs)
        for fn in LABEL_FILES + (("fields3d.npz",) if fields else ()):
            if (d / fn).exists():
                copy(d / fn, dd / fn)
        geo_rel = f"geometries/{set_name}/{name}.extxyz" if geo else ""
        r["structure"] = s["structure"] = geo_rel; s["out"] = f"dft/{set_name}/{name}"        # no local paths in the bundle
        dd.mkdir(parents=True, exist_ok=True); (dd / "result.json").write_text(json.dumps(r, indent=1))
        row = dict(set=set_name, cell=name, training=training, natoms=r.get("natoms"), mode=s.get("mode"),
                   basis=s.get("basis") if s.get("mode") == "lcao" else "",
                   pw_cutoff_eV=s.get("pw_cutoff") if s.get("mode") == "pw" else "",
                   kpts_y=s.get("kpts_y"), kpts_gamma=s.get("kpts_gamma"), dipole_correction=s.get("dipole_correction"),
                   dipole_z_eA=round(float(r["dipole_eA"][2]), 6), gap_eV=r.get("gap_eV"), fermi_eV=r.get("fermi_level_eV"),
                   max_force_eV_A=r.get("max_force_eV_A"), energy_total_eV=r.get("energy_total_eV"),
                   has_fields3d=bool(fields and (d / "fields3d.npz").exists()), geometry=geo_rel, dft_dir=s["out"])
        if geo:
            copy(geo, out / geo_rel)
            at = read(geo); cx, cy, cz = at.cell.lengths()
            row.update(cell_x_A=round(cx, 4), cell_y_A=round(cy, 4), cell_z_A=round(cz, 4))
        row.update(provenance(name, set_name, manifests)); row.update(physics(d)); row["label_recipe"] = label_recipe(s, row.get("cell_y_A"))
        rows.append(row)
        print(f"  {set_name:<12}{name:<22}{row['natoms']:>5} atoms  dV3 {row.get('dV3_meV', float('nan')):7.1f} meV"
              + ("" if geo else "  (geometry not found)"))
    return rows


def export_pinn_table(runs: Path, out: Path, rows: list):
    """Copy the PINN table after checking it covers exactly the training cells with the same alpha; fill pinn_wrinkle."""
    src = runs / "pinn" / "pinn_dataset.csv.gz"
    if not src.exists():
        sys.exit(f"no PINN table at {src}; make it first: python dataset/export_pinn.py {runs}/batch1/labels {runs}/dataset/labels_kg")
    j = json.loads(src.with_name("pinn_dataset.json").read_text())
    train = {r["cell"]: r for r in rows if r["training"]}
    names = {c["name"] for c in j["cells"]}
    if names != set(train):
        sys.exit(f"PINN table is stale: cells only in the table {sorted(names - set(train))}, only in runs "
                 f"{sorted(set(train) - names)}; rerun export_pinn.py")
    for c in j["cells"]:
        row = train[c["name"]]
        if not np.allclose(c["alpha_height_width_area"], [row["alpha_height_A"], row["alpha_width_A"], row["alpha_area_A2"]],
                           atol=0.01):
            sys.exit(f"PINN table is stale: alpha of {c['name']} differs ({c['alpha_height_width_area']}); rerun export_pinn.py")
        row["pinn_wrinkle"] = c["wrinkle"]
        c["label_dir"], c["structure"] = row["dft_dir"], row["geometry"]                   # bundle-relative paths
    sim = str(runs.parents[1]) + "/"
    j["args"] = json.loads(json.dumps(j.get("args", {})).replace(sim, ""))
    j["source"] = "export_pinn.py (paths rewritten by export_share.py)"
    copy(src, out / "pinn" / src.name)
    (out / "pinn" / "pinn_dataset.json").write_text(json.dumps(j, indent=1))


def export_md(runs: Path, out: Path, trajectory: bool, md_run: str) -> list:
    got = []
    for rel in ("wrinkle_catalog.json", *(m for _, m in TRAIN.values()), "batch1/specs.json"):
        if (runs / rel).exists():
            dst = out / "md" / rel.replace("/", "_"); copy(runs / rel, dst); got.append(dst.name)
    for f in sorted((runs / "md_wrinkles").glob("*.npz")):         # every identified wrinkle of the MD runs (geometry)
        dst = out / "md" / "wrinkles" / f.name; copy(f, dst); got.append(f"wrinkles/{f.name}")
    if trajectory:
        src = runs.parent / "md" / md_run
        for fn in MD_FILES:
            if (src / fn).exists():
                copy(src / fn, out / "md" / "lammps" / fn); got.append(f"lammps/{fn}")
    return got


README = README_TITLE + """

## Quick start
```bash
mkdir -p data && tar -xzf wrinkle_dft_<date>.tar.gz -C data      # from the repo root: data/ is gitignored
cd data/wrinkle_dft && sha256sum -c --quiet SHA256SUMS && python load.py   # verify + self-check
```
```python
import sys; sys.path.insert(0, "data/wrinkle_dft")
from load import manifest, pinn_table, wrinkle_features, cell
train = pinn_table("train")   # PINN table rows of the training split (also "val"); weight the losses, see caveat 5
feats = wrinkle_features()    # one row per PINN wrinkle: split, tags, alpha, apex curvature (join on `wrinkle`)
m = manifest()                # one row per DFT cell (tags, settings, results, paths)
c = cell("bat_arch_00")  # atoms, result, forces (+ fields with --fields)
```
`VERSION` says which bundle this is. **Read the caveats at the end before using numbers.**

Made {date} by `dataset/export_share.py` (repo commit {rev}).
Cells: {counts}. Optional parts included: {opts}.

## What is here
| path | contents |
|---|---|
| `manifest.csv` | one row per cell: split, tags (origin, geometry state, noise, label recipe), provenance (MD frame / synthetic family), DFT settings, PINN alpha = (height, width, area), apex curvature, dV3, dipole, gap, PINN wrinkle id, file paths |
| `geometries/<set>/<cell>.extxyz` | the exact structure each DFT run used (ASE extended XYZ; Å; periodic in x and y) |
| `dft/<set>/<cell>/result.json` | energies, Fermi level, HOMO–LUMO gap, cell dipole, settings, timings (paths bundle-relative) |
| `dft/<set>/<cell>/forces.npz` | DFT forces (eV/Å) |
| `dft/<set>/<cell>/gpaw.txt` | GPAW log (its header keeps the original user, host and paths) |
| `dft/<set>/<cell>/fields3d.npz` | (only with `--fields`) 3D fields, see below |
| `pinn/pinn_dataset.csv.gz` | PINN training table (training cells only); `pinn/pinn_dataset.json` has units, per-cell checks and the frame shifts |
| `md/` | wrinkle catalogue of the first MD run and the set manifests{traj} |
| `md/wrinkles/<run>.npz` | **every identified wrinkle of the 13 MD runs, geometry only (no DFT)**: cross-section curve + alpha per wrinkle per frame, for learning alpha; see "MD wrinkle geometries" |
| `load.py`, `VERSION` | loader (numpy + pandas, ase for geometries), version stamp |
| `SHA256SUMS` | `sha256sum -c SHA256SUMS` verifies the copy |

Sets: `md` = periodic cells cut from frames of the LAMMPS wrinkling run (thermal snapshots, not relaxed);
`synthetic` = generated arches/loops/lollipops/flat sheets (unrelaxed); `md_tall` = periodic cells of wrinkles 40–76 Å
tall from the 13 MD runs (`md_run` names the run: box A/B/D, strain s10/s12/s15, replica r0/r1; one frame per
10 ps per physical wrinkle); all three are training labels (`training = True`).
`relaxed` = DFT-relaxed paper-style NW1–3 and arches (NW3 not converged); `basis_study` = relaxed NW2 and a flat sheet
recomputed with other grid, vacuum and basis settings. These two are for validation only.

## Tags and splits (columns of `manifest.csv`)
| column | values |
|---|---|
| `origin` | `md` (periodic cell cut from a frame of the LAMMPS run) or `synthetic` (`make_synthetic_wrinkle.py`; `synthetic_family` arch / lollipop / flat) |
| `geometry_state` | `md_snapshot` (AIREBO thermal snapshot, DFT forces ~1–10 eV/Å), `as_built` (synthetic, unrelaxed), `dft_relaxed`; `max_force_eV_A` measures how far from a DFT minimum |
| `noise_A` | Gaussian displacement added to synthetic cells (0–0.06 Å, thermal-like augmentation; this is why some flat cells have forces up to 12 eV/Å) |
| `label_recipe` | DFT settings that made the labels, e.g. `lcao-dzp_kconv` (`kconv` = Gamma-centred k_y·L_y ≥ 21.5 Å, converged; `kpts_y` differs between 2.46 Å and 4.27 Å cells but the density does not). **Never mix recipes in one training set** |
| `split`, `split_group` | `train` / `val` (training cells), `test` (DFT-relaxed paper cells), `study` (basis/grid comparison; not data) |

Labels are valid for unrelaxed geometries (DFT of exactly that geometry); relaxation matters only when comparing with
physical or paper wrinkles, hence `test`. The split is by group so near-duplicates never straddle train and val: MD
frames of the same physical wrinkle (reference x within 25 Å) are one group, as are the flat sheets; each curved
synthetic shape is its own group. Validation = groups whose md5 hash is in the lowest 20 % per origin, so a cell keeps
its split across releases.

## MD wrinkle geometries (`md/wrinkles/<run>.npz`, `load.md_wrinkles()`)
Every wrinkle that `find_wrinkles.py` identified in every 0.5 ps frame of the 13 MD runs, cut out exactly as the
DFT cells are (centred, 60 Å period, one 4.27 Å strip) and reduced to its ordered x–z cross-section in the PINN frame
(apex at x = 0, lowest atom at z = 0, last point = first + (Lx, 0)). Arrays per run: `curve` (P, 2) Å with `offset`
(wrinkle i = `curve[offset[i]:offset[i+1]]`); `frame`, `time_ps`, `track` (one physical wrinkle over time; tracks are
per run), `alpha` (height, width, area; same function as the PINN table), detector values `x_md`, `height_md`,
`neck_md`, `isolation_md`, `lift_md` (how far the graphene has left the substrate: height above the local Mo plane minus
the flat C–Mo gap; ≤ 5 Å means graphene lying on a buckled MoS2 bulge, not a wrinkle) and `mo_rise_md` (Mo plane under
the apex minus its median); flags `bonds_ok` (every C has 3 neighbours), `closed_dz` (base-height mismatch between the
cut's ends, tilted away), `kept` (the 60 Å cut holds ≥ 70 % of the detector height; false mostly for low, broad bumps
wider than the cut), `walk_ok` (the curve is one clean walk along the sheet, largest step `walk_max_step` < 2 Å, and
alpha width < 0.8 × period: the PINN table's `alpha_ok`; false for broken walks and for low ripples whose width is
ill-defined); scalars `run`, `strain`, `box_x`, `box_y`. Use `walk_ok & kept & bonds_ok & (lift_md > 5)` (23,976 of 30,748) unless
you need the rest. Folds lying on the substrate (~2 %) are not included (their cut cannot be walked). Consecutive frames of
one track are strongly correlated: split by (run, track), never by frame.

## Shape (Fourier) features
Not shipped: compute them from the exact geometries with `wrinkle_detection/shape_features.py` in the repo (same transform as
`wrinkle_detection/compare_wrinkle_fits.py`; choose the number of modes yourself; 16 modes reproduce every training cell to
≤ 0.2 Å).

## DFT settings (training cells)
GPAW 25.7, LCAO dzp basis, PBE + D3(BJ), grid h = 0.2 Å (fields on the h/2 fine grid), Fermi–Dirac 0.05 eV,
Gamma-centred k points along y only (`kpts_y`, 9 or 6), dipole correction along z. Vacuum: `md` cells Lz = 60 Å,
`synthetic` cells Lz = 80 Å, `md_tall` cells Lz = 100 Å (the same settings reproduce a
workstation label to 1e-10 eV). `md_tall` ships without 3D fields even with `--fields` (~110 MB each).

## Conventions
- Lengths Å, energies eV, potentials V (PINN `pot`) or eV (`v` in fields3d, electron potential energy).
- Electric potential φ = −v. In the PINN table φ is 0 in the lower vacuum (1.0–2.5 Å above the cell bottom).
- PINN table frame (same for every cell): x from the apex (highest atom), wrapped to [−Lx/2, Lx/2); z above the lowest
  atom. Geometries and fields3d keep the original DFT cell coordinates; the shifts are `x_apex_A`, `z_base_A` in the JSON.
- `dipole_z_eA` (manifest) = GPAW cell dipole along z, e·Å, GPAW sign. In `result.json`, `p_z_from_step_eA` = −dipole (legacy).
- **Polarization / cell dipole from the PINN table:** `load.dipole_from_pot(df)` = ε₀·Lx·Ly·(φ_top − φ_bottom) per
  wrinkle; it reproduces `dipole_z_eA` to 1e-4 e·Å, and the same formula applies to a model's predicted φ. Do **not**
  integrate z·rho_net over the table rows (atom interiors and far vacuum are left out). 3D fields are only needed for
  y-resolved structure, `rho_ae`, or re-sampling the table.
- `dV3_meV` = v(apex + 3 Å, outside) − v(apex − 3 Å, inside), y-averaged column through the highest atom.
- `kappa_apex_per_A` = 1/R of a circle fitted to atoms within 5 Å of the apex; 0 when those atoms are collinear or
  R ≥ 60 Å. Noisy or rippled flat cells can get a small spurious value: identify flats by family or height, not κ.
- alpha = (height, width, area) of the cross-section, computed by `make_alpha` in `dataset/export_pinn.py` on the
  atoms walked from the cell edge farthest from the apex.

## fields3d.npz (with `--fields`)
`v` electrostatic potential (Hartree of pseudo density + PAW compensation charges; eV, electron energy), `rho_ae`
all-electron density (e/Å³), `cell`, `positions`, `symbols`, `pbc`; some cells also `v_xc`, `v_eff` (eV). Fine grid,
point i at i·h/2, periodic in x and y. Potentials are physical only outside the PAW spheres (~0.6 Å around C).

## Caveats (read before using the numbers)
1. **Basis set.** All training labels in this bundle use LCAO dzp. A basis study on relaxed NW2 (2026-11-11) showed plane waves
   (converged: 400 vs 500 eV within 0.5 %) give a curvature-induced potential step dV3 about 3.2× larger than dzp
   (277 vs 86 meV), because dzp orbitals are too short-ranged to hold the charge pushed into the vacuum on the convex
   side. Shapes and signs are right; magnitudes of the curvature-induced vacuum potential are too small by ~3×.
   The paper's model is therefore trained on the same cells relabelled with a diffuse basis (`data/pinn/fidelity/*_diffuse.csv.gz`).
2. MD cells are thermal snapshots (DFT force RMS ~1.5 eV/Å); the labels are valid DFT for that geometry.
   `md_tall` cells are larger (170–350 atoms) and taller than anything in `md`/`synthetic` (< 40 Å): a model trained
   on the old cells extrapolates there.
3. Cell dipoles are small (|p_z| < 0.07 e·Å) and sensitive to geometry; prefer the local field/potential.
   `vacuum_*` and `p_z_from_step_eA` of PW runs made before 2026-11-11 are ~13 % off (old vacuum window); use `dipole_eA`.
4. Flat or near-flat cells (`d014_W030_ny1`, `bat_flat_*`, borderline `d015_W027_ny1`) have an ill-defined alpha width
   (0 up to ~Lx for sub-Å ripples): drop or clamp them when normalising alpha.
5. PINN table: rows with `g = 1` are atom positions inside PAW spheres; leave them out of the field loss. Only ~0.4 %
   of rows have `g = 1` (weight that loss). Nearly all of sum(E²) sits within 2.5 Å of atoms (`e2_share_by_d_atom` in the
   JSON), so an unweighted field MSE barely sees the vacuum field.
"""


def sha256sums(out: Path):
    lines = []
    for p in sorted(q for q in out.rglob("*") if q.is_file() and q.name != "SHA256SUMS"):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {p.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def is_bundle(d: Path) -> bool:
    rd = d / "README.md"
    return (d / "manifest.csv").is_file() and rd.is_file() and rd.read_text().startswith(README_TITLE)


def build(a, runs: Path, out: Path):
    manifests = load_manifests(runs); rows = []
    pj = runs / "pinn" / "pinn_dataset.json"
    if pj.exists():
        PINN_CELLS.update({c["name"]: c for c in json.loads(pj.read_text())["cells"]})
    for st, (pat, _) in TRAIN.items():
        got = export_set(runs, out, st, pat, True, a.fields, manifests)
        if not got:
            sys.exit(f"training set '{st}' ({pat}) has no cells under {runs}")
        rows += got
    if a.validation:
        for st, pat in VALID.items():
            rows += export_set(runs, out, st, pat, False, a.fields, manifests)
    assign_splits(rows)
    export_pinn_table(runs, out, rows)
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    md = export_md(runs, out, a.trajectory, a.md_run)
    counts = ", ".join(f"{st} {sum(r['set'] == st for r in rows)}" for st in dict.fromkeys(r["set"] for r in rows))
    opts = ", ".join(k for k, v in (("3D fields", a.fields), ("LAMMPS trajectory", a.trajectory),
                                     ("validation sets", a.validation)) if v) or "none"
    (out / "README.md").write_text(README.format(
        date=datetime.date.today().isoformat(), rev=git("rev-parse", "--short", "HEAD") or "unknown", counts=counts,
        opts=opts, traj=" and the LAMMPS trajectory, input and log (`md/lammps/`)" if a.trajectory else
        " (rerun with `--trajectory` to include the LAMMPS trajectory)"))
    shutil.copy2(Path(__file__).with_name("share_load.py"), out / "load.py")
    (out / "VERSION").write_text(f"wrinkle_dft {datetime.date.today().isoformat()} "
                                 f"(commit {git('rev-parse', '--short', 'HEAD') or 'unknown'}; {counts})\n")
    sha256sums(out)
    return rows, counts, md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=f"data/share/wrinkle_dft_{datetime.date.today().isoformat()}",
                    help="bundle folder: new, empty, or an earlier bundle (rebuilt in place); default %(default)s")
    ap.add_argument("--runs", default=None, help="data/dft data root (default: in this checkout, or the main checkout's)")
    ap.add_argument("--fields", action="store_true", help="include fields3d.npz per cell (~25 MB each)")
    ap.add_argument("--trajectory", action="store_true", help="include the LAMMPS trajectory and inputs (~210 MB)")
    ap.add_argument("--md-run", default="20260917_170915", help="data/md/<this> holds the LAMMPS run")
    ap.add_argument("--validation", action=argparse.BooleanOptionalAction, default=True,
                    help="include the relaxed and basis_study cells (default: yes)")
    ap.add_argument("--archive", action=argparse.BooleanOptionalAction, default=True,
                    help="also write <out>.tar.gz (replaced if present; unpacks to wrinkle_dft/)")
    a = ap.parse_args()
    runs = (Path(a.runs).expanduser() if a.runs else default_runs()).resolve()
    out = Path(a.out).expanduser().resolve()
    if not runs.is_dir():
        sys.exit(f"no data root at {runs}; pass --runs .../data/dft")
    if out == runs or runs in out.parents or out in runs.parents:
        sys.exit("refusing to write inside (or over) the data root")
    if out.exists() and any(out.iterdir()) and not is_bundle(out):
        sys.exit(f"{out} is not empty and is not an earlier bundle; pick a new folder")

    tmp, old = out.with_name(out.name + ".building"), out.with_name(out.name + ".old")
    for p in (tmp, old):
        shutil.rmtree(p, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        rows, counts, md = build(a, runs, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if out.exists():
        out.rename(old)
    tmp.rename(out)
    shutil.rmtree(old, ignore_errors=True)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {out}: {len(rows)} cells ({counts}), md files {len(md)}, {size:.0f} MB")
    if a.archive:
        tgz = out.with_name(out.name + ".tar.gz"); part = tgz.with_name(tgz.name + ".part")
        with tarfile.open(part, "w:gz") as t:
            t.add(out, arcname="wrinkle_dft")
        part.replace(tgz)
        print(f"wrote {tgz} ({tgz.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

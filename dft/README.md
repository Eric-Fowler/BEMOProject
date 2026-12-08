# DFT on wrinkles (GPAW)

Cuts one-wrinkle periodic cells out of MD frames (or builds synthetic ones) and computes their electrostatic potential.
Run from the repo root in the `gpaw` env ([envs/README.md](../envs/README.md)).

## Small data set

`dft/small_dataset.sh <catalog.json>` runs this whole stage on one small MD run, as in [reproduce.ipynb](../reproduce.ipynb): cells, DFT, training table.

## Label wrinkles

```bash
# 0. The paper's diffuse carbon basis: generate it once, set the path in every new shell
mkdir -p data/dft/basis && (cd data/dft/basis && gpaw-basis -t dzp -E 0.01 -n diffuse C)
export GPAW_SETUP_PATH=$(ls -d $CONDA_PREFIX/share/gpaw-data/gpaw-setups-*):$PWD/data/dft/basis
# 1. Cells. Tall MD wrinkles (the paper's test frames), once per MD run:
R=B_s10_z0p3_r0; M=data/md/paper/$R
python dft/sample_dataset.py $M/catalog.json --per-wrinkle-gap 10 --min-height 40 --max-height 1e9 --lz 100 \
    --md-run $R --prefix t --out data/dft/tall/$R/cells
#    or synthetic wrinkles (families: lollipop, arch, flat; --spec <list.json> builds many):
python dft/make_synthetic_wrinkle.py --family lollipop --H 28 --Rh 4.8 --gap 3.5 --name syn_H28_R4.8 --out data/dft/synthetic/cells
# 2. Look at them before spending compute
python dft/plot_inputs.py data/dft/synthetic/cells --out data/dft/figures/inputs
# 3. Label every cell (resumable)
BASIS=diffuse.dzp dft/run_batch.sh data/dft/tall/$R/cells data/dft/tall_b/labels_diffuse     # 8 MPI ranks per cell
# 4. Labels -> training table
python dataset/export_pinn.py data/dft/tall_b/labels_diffuse --out data/pinn/fidelity/tall_diffuse.csv.gz
```
The paper's 232 tall frames are a subset of step 1, at least 20 MD frames apart per wrinkle. Its 76 other frames
are synthetic wrinkles and frames of an earlier MD run.
The catalogs come from [wrinkle_detection](../wrinkle_detection/README.md).

## Settings

- PBE + D3(BJ), h = 0.2 Å, Fermi-Dirac 0.05 eV, dipole correction, spin-unpolarized. Cells are one graphene row deep,
  periodic in x and y, with no edges.
- **k grid:** always Gamma-centred along the wrinkle axis: 9 points for 2.46 Å cells, 6 for 4.27 Å. Monkhorst-Pack grids
  miss the Dirac point.
- **Basis:** use the diffuse one for anything that depends on the potential step across the sheet; standard dzp is far too small there.
- Launch with plain `python` under `mpiexec`; the `gpaw python` wrapper swallows options.
- `dft/mem_guard.sh 50 &` kills DFT ranks above 50 GB in total.

## Labels

Each cell folder holds `result.json`, `forces.npz`, `gpaw.txt` and `fields3d.npz`:

- `v`: electrostatic potential (eV, electron energy; φ = -v). `rho_ae`: all-electron density. `v_xc`, `v_eff`: LCAO labels
  since 2026-11-10. Grid point i sits at i·h.
- The potentials are physical only outside the PAW spheres (~0.6 Å around C). The training table drops points within 0.7 Å.
- `p_z_from_step_eA` has the opposite sign to `dipole_eA[2]`. The y dipole is meaningless (periodic).

The table's columns, units and checks are described at the top of `dataset/export_pinn.py`.

## Other scripts

Only `synthetic_validation.py` is used by the paper's pipeline; the rest are exploratory.

| script | use |
| --- | --- |
| `relax_dft.py` | PBE + D3 relaxation |
| `run_field_response.py` | energy and density against an applied field |
| `make_denoised_twin.py` | an MD cell without its thermal roughness |
| `plot_sample_review.py` | coverage and gallery of a sampled set |
| `synthetic_validation.py` | apex step against curvature; its helpers are used by `dataset/` |

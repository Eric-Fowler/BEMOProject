# data/ (not in git)

Everything in this folder except this file is ignored by git: the scripts fill it. Paths are relative to the repository root.

## Small data set (reproduce.ipynb)

| folder | contents |
| --- | --- |
| `md/small/` | the small MD run and its wrinkle catalog |
| `small/` | DFT cells, results and training table; `small/bundle/` is what the model reads (`BEMO_DATA=data/small/bundle`) |

## The paper's data set

Training (`train_paper.toml`) and the figures read:

| path | contents |
| --- | --- |
| `wrinkle_dft/` | list of DFT cells (`manifest.csv`), their atoms (`geometries/`), a base table (`pinn/`) and its loader (`load.py`) |
| `pinn/fidelity/{small76,pilot,tall}_diffuse.{csv.gz,json}` | the DFT potentials the model is trained on |
| `dft/tall/<md_run>/cells/*.extxyz` | 3D atoms of the MD wrinkles |
| `md/paper/D_s15_z0p3_r0/all.lammpstrj` | MD overview figure only |

## Everything the scripts write

Runs started with `run_pipeline/run.py` leave a `run.json` (command, settings, exit code) next to their output.

| folder | written by | contents |
| --- | --- | --- |
| `geometries/` | `molecular_dynamics/geometry_initialization.py` | starting structures (`.data` for LAMMPS, `.xyz`) |
| `md/<run>/`, `md/paper/<run>/` | `molecular_dynamics/run_lammps.sh`, `run_paper_md.py` | trajectories, logs, restarts; `catalog.json` from `find_wrinkles.py` |
| `wrinkles/` | `wrinkle_detection/*` | profile fits, fit comparisons, bond profiles |
| `all_wrinkle_extxyz/` | (input) | one `.extxyz` per MD wrinkle, for `wrinkle_detection/alpha_generator.py` (exploratory) |
| `dft/<set>/` | `dft/*` | DFT cells (`cells/`) and results (`labels/<cell>/`) |
| `wrinkle_dft/` | `dataset/export_share.py` | cells, results and base table in one folder, with their loader |
| `pinn/fidelity/` | `dataset/export_pinn.py` | the paper's training tables |
| `pinn/<date>_<time>_<name>/` | `pinn/training.py` | one training run: weights (`stage2.pt`), settings, metrics, figures, and scores from `pinn/eval_polarization.py` |
| `pinn/figures/` | `paper/*` | the paper's figures |

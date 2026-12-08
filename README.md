# BEMO: electrostatic potential of graphene nanowrinkles

Code for *Developing an Affordable Predictor for Electrostatic Potential in Graphene Nanowrinkles (BEMO)*.

**Smooth Operators:** Bethany Barnwell, Eric Fowler, Meixi Li, Wanchaloem "Omzin" Wunkaew

Graphene on MoS2 buckles into wrinkles, and their sharp bends polarise the sheet. BEMO takes the atoms of one wrinkle and
predicts the electrostatic potential around it, in seconds instead of more than an hour of density functional theory (DFT):

```
potential = far field + window * near field
            |                    small neural network, only within 4 Å of the atoms
            charges and dipoles on the atoms, fitted by least squares; obeys Laplace's equation away from them
```

The training data come from molecular dynamics (MD, LAMMPS), which makes the wrinkles, and DFT (GPAW), which labels them.

## Quick start

[reproduce.ipynb](reproduce.ipynb) runs the whole method on a small data set that it generates itself: MD, DFT, training, and a prediction for a frame the model has not seen. 
It is saved with its output, so you can also just read it.

1. Create the three environments in [envs/README.md](envs/README.md): `lammps`, `gpaw`, and `pinn-cpu` (or `pinn-gpu`).
   The commands replace existing environments called `lammps` or `gpaw`, so rename yours first if you have them.
2. `conda activate pinn-cpu`, then `jupyter lab reproduce.ipynb` from the root of this repository, and run every cell.

It takes about 30 minutes on 8 cores, almost all of it DFT, and 8 GB of memory. A GPU is not needed. Tested on Linux and on an
Apple Silicon Mac (M3 Pro, 18 GB), where it takes about an hour on 5 cores: MD 2 min, DFT 52 min, training 5 min. For macOS and Windows setup, see [envs/README.md](envs/README.md).

## The paper's results

The paper uses the same steps at full size:

| step | folder | what it does | paper |
| --- | --- | --- | --- |
| 1 | [molecular_dynamics/](molecular_dynamics/README.md) | compress graphene on MoS2 until it wrinkles | 13 runs of 160 ps, hours each |
| 2 | [wrinkle_detection/](wrinkle_detection/README.md) | find every wrinkle in every MD frame | |
| 3 | [dft/](dft/README.md) | cut one-wrinkle cells, or build synthetic ones, and compute their potential | 308 frames, about 75 min each on 8 cores |
| 4 | [dataset/](dataset/) | DFT results to training tables (`export_pinn.py`), and one folder with all cells (`export_share.py`) | |
| 5 | [pinn/](pinn/) | train and score the model | 5 folds, 12-15 min each on an RTX 4090 |
| 6 | [paper/](paper/) | Table 1 and the figures | |

The paper's data set is not included, so this section records how its numbers were made; to run the method, use the notebook. With the
data in the folders listed in [data/README.md](data/README.md), steps 5 and 6 are, from the root of this repository:

```bash
for k in 0 1 2 3 4; do                                                # the five cross-validation folds
  python run_pipeline/run.py train --config run_pipeline/configs/train_paper.toml --out data/pinn/bemo_cv$k -- --cv-fold $k
  python pinn/eval_polarization.py data/pinn/*_bemo_cv$k --arc-steps
done
python paper/table1.py bemo
F=data/pinn/figures; R=$(ls -d data/pinn/*_bemo_cv0)                  # 10077: the frame shown in the paper, held out in fold 0
python paper/held_out_maps.py $R 10077 $F/held_out_maps
python paper/near_far_split.py $R 10077 $F/near_far_split
python paper/measurement_sites.py 10077 $F/measurement_sites
python paper/md_overview.py $F/MD_full_geometry
```

Table 1: RMS error on the 232 held-out MD frames.

| measured at | curvature law P = f/R | BEMO |
| --- | --- | --- |
| 1. potential step at the apex | 11 mV | **8 mV** |
| 2. potential step at every atom | 21 mV | **9 mV** |
| 3. potential away from the sheet | - | **19 mV** |

Rows 1 and 2 pool all frames; row 3 is the mean of the frames' RMS errors.

The folds are over DFT frames: each frame is held out once, but other frames of the same wrinkle can be in training. In the
code, a "wrinkle" id means one such frame.

## From paper to code

| in the paper | code |
| --- | --- |
| far field: atom features, charges, dipoles | `BEMO._atom_features`, `BEMO.far_field` in [pinn/model.py](pinn/model.py) |
| far field: random features and least squares (the average of 5 fits with different random weights) | [pinn/far_field.py](pinn/far_field.py) |
| near field: point features, network, window | `atom_distances`, `y_stats`, `BEMO.near_field` in [pinn/model.py](pinn/model.py) |
| near-field training and its loss | `train` in [pinn/training.py](pinn/training.py) |
| cross-validation folds | `load_split` in [pinn/train_val_test_split.py](pinn/train_val_test_split.py) |
| potential steps across the sheet, curvature | [pinn/sheet.py](pinn/sheet.py) |
| errors on held-out frames | [pinn/eval_polarization.py](pinn/eval_polarization.py) |
| Table 1 and its P = f/R baseline | [paper/table1.py](paper/table1.py) |
| figures | one script each in [paper/](paper/) |

Units are Å, V and V/Å. x is measured from the wrinkle's apex and z from its lowest atom; the paper calls the code's z axis y.

## Not needed for the paper

Some scripts in `wrinkle_detection/` and `dft/` are exploratory. The README in each folder says which ones.

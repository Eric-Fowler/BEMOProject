# Wrinkle detection and shape

Run from the repo root: `find_wrinkles.py` in the `lammps` env, the other scripts in `analysis` ([envs/README.md](../envs/README.md)).

## Used by the paper

```bash
R=B_s10_z0p3_r0; M=data/md/paper/$R
python wrinkle_detection/find_wrinkles.py $M/all.lammpstrj --out $M/catalog.json       # every wrinkle in every frame
python wrinkle_detection/export_md_wrinkles.py $M/catalog.json --run $R --out data/dft/md_wrinkles/$R.npz   # cross-sections
```
A wrinkle is graphene lifted more than 5 Å off the substrate, measured from the local Mo plane, so graphene lying on a
buckled MoS2 bulge is not counted.

`shape_features.py` orders the atoms along the sheet (used for the model's curvature inputs) and gives a Fourier
description of the cross-section. It imports the curve helpers of `compare_wrinkle_fits.py`.

## Exploratory

Height-threshold detection (method: `height_threshold/wrinkle_detection_methodology.tex`). Reads
`data/md/wrinkle_130nm.lammpstrj`, writes to `data/wrinkles/detection/`; run in this order:
```bash
python wrinkle_detection/height_threshold/data_preprocessing.py       # last frame -> carbon / molybdenum CSVs
python wrinkle_detection/height_threshold/plot_height_difference.py   # carbon height above the nearest Mo row
python wrinkle_detection/height_threshold/detect_wrinkles.py          # threshold -> wrinkle regions
python wrinkle_detection/height_threshold/plot_xz.py
python wrinkle_detection/height_threshold/wrinkle_pipeline.py         # every frame -> labels CSV + video
```

Profile fits of one wrinkle:
```bash
A=data/wrinkles/analysis
python wrinkle_detection/wrinkle_profile.py <traj> --no-gui --output $A/profile           # smooth x(t), z(t)
python wrinkle_detection/compare_wrinkle_fits.py <traj> --output $A/fit_comparison        # polynomial / Fourier / spline / wavelet + viewer.html
python wrinkle_detection/piecewise_wrinkle.py $A/fit_comparison/comparison.json --output $A/piecewise_wrinkle
python wrinkle_detection/bond_profile.py $A/fit_comparison/comparison.json --output $A/bond_profile
```
The Fourier fit describes the curve against arc length t (0 to 1), not time: it removes the straight line between the
endpoints, keeps the lowest modes of an FFT of the rest, and adds the line back.

Also: `geometry.py` (interactive trajectory and region viewer) and `alpha_generator.py` (curvature description of the cross-sections,
meant for a geometry-only model).

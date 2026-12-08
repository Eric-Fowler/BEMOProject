#!/usr/bin/env bash
# A small training set from one MD run: cut several frames of its wrinkle into DFT cells, compute their potential with the
# paper's settings, and collect them in the folder the model reads. Resumable.
# usage (repo root, gpaw env): [RANKS=8] bash dft/small_dataset.sh CATALOG      CATALOG: from find_wrinkles.py; output: data/small/
set -euo pipefail
export MPLBACKEND=Agg          # Jupyter sets a backend that the gpaw env does not have
OUT=data/small; mkdir -p "$OUT/basis"
[ -f "$OUT/basis/C.diffuse.dzp.basis" ] || (cd "$OUT/basis" && gpaw-basis -t dzp -E 0.01 -n diffuse C > basis.log)
export GPAW_SETUP_PATH="$(ls -d "$CONDA_PREFIX"/share/gpaw-data/gpaw-setups-*):$PWD/$OUT/basis"
[ -f "$OUT/manifest.json" ] || python dft/sample_dataset.py "$1" --per-wrinkle-gap 1 --min-height 8 --max-height 20 --lx 35 --lz 40 --prefix w --out "$OUT/cells"
BASIS=diffuse.dzp bash dft/run_batch.sh "$OUT/cells" "$OUT/labels"
python dataset/export_pinn.py "$OUT/labels" --out "$OUT/pinn/pinn_dataset.csv.gz"
python dataset/small_bundle.py "$OUT"

#!/bin/bash
# Label every cell in a directory (resumable) on a Gamma-centred k grid: nk=9 for 2.459 A periodic y (zigzag axis), nk=6 for 4.271 A (armchair axis).
# usage: [BASIS=diffuse.dzp] [RANKS=8] dft/run_batch.sh CELLS_DIR LABELS_DIR [pattern]     (defaults: dzp, 8 MPI ranks)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; G="${CONDA_PREFIX:?activate the gpaw conda env first}/bin"; export OMP_NUM_THREADS=1
export GPAW_MPI_BACKEND=cgpaw      # GPAW 26.7 needs this to use MPI under plain python
C="$1"; L="$2"; P="${3:-*}"; mkdir -p "$L"
BIND="--map-by slot:PE=1 --bind-to core"; [ "$(uname)" = Darwin ] && BIND=""      # macOS cannot bind processes to cores
for f in $(ls "$C"/$P.extxyz | sort); do
  n=$(basename "$f" .extxyz); D="$L/$n"; [ -f "$D/result.json" ] && continue
  ly=$("$G/python" -I -c "from ase.io import read; print(round(read('$f').cell[1,1],1))")
  nk=9; [ "$ly" = "4.3" ] && nk=6
  t0=$(date +%s)
  "$G/mpiexec" -n "${RANKS:-8}" $BIND "$G/python" -I "$HERE/single_point.py" "$f" --out "$D" --basis "${BASIS:-dzp}" --kpts-y $nk --kpts-gamma --dipole-correction --save-3d --no-charges > "$D.log" 2>&1
  echo "$n nk=$nk exit=$? $(( $(date +%s)-t0 )) s $(date +%T)" >> "$L/progress.log"
done
echo ALLDONE >> "$L/progress.log"

#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <inputFile>"
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"     # repo root: the inputs use repo-relative paths

# Resolve input file path whether invoked from $ROOT or another directory
if [ -f "$1" ]; then
    INPUT="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
elif [ -f "$ROOT/$1" ]; then
    INPUT="$(cd "$ROOT/$(dirname "$1")" && pwd)/$(basename "$1")"
else
    INPUT="$1"
fi

cd "$ROOT"

if [ ! -f "$INPUT" ]; then
    echo "Error: Input file '$1' not found" >&2
    exit 1
fi

THREADS="${THREADS:-16}"

# Create a new timestamped directory for this run
TIMESTAMP="$(date +'%Y%m%d_%H%M%S')"
if [ -z "${RUN_DIR:-}" ]; then              # run_pipeline/run.py md sets RUN_DIR; otherwise a new timestamped folder
    RUN_DIR="data/md/${TIMESTAMP}"
    if [ -d "$RUN_DIR" ]; then
        RUN_DIR="data/md/${TIMESTAMP}_$$"
    fi
fi
mkdir -p "$RUN_DIR"

INPUT_NAME="$(basename "$INPUT")"
NAME="${INPUT_NAME%.*}"
if [ "$NAME" = "in" ] || [ -z "$NAME" ]; then
    NAME="$INPUT_NAME"
fi
LOG_FILE="${RUN_DIR}/${NAME}.log"

# Prepare input file in RUN_DIR redirecting any output paths (data/md/...) into RUN_DIR
RUN_INPUT="${RUN_DIR}/${INPUT_NAME}"
sed "s|data/md/|${RUN_DIR}/|g" "$INPUT" > "$RUN_INPUT"

echo "Run dir: $RUN_DIR"
echo "Input:   $INPUT"
echo "Threads: $THREADS"
echo "Log:     $LOG_FILE"

env \
    OMP_NUM_THREADS="$THREADS" \
    OMP_PLACES=cores \
    OMP_PROC_BIND=spread \
    lmp \
        -sf omp \
        -pk omp "$THREADS" \
        -log "${RUN_DIR}/log.lammps" \
        -in "$RUN_INPUT" \
    | tee "$LOG_FILE"
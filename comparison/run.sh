#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Python reads its hash seed only at interpreter startup.
export PYTHONHASHSEED=42
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
exec python -Bu run.py --student-id 2025320572 --output results "$@"

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# MKL uses the GNU OpenMP runtime in this build; avoid mixing two OpenMP
# runtimes when the project is built with -fopenmp.
export MKL_THREADING_LAYER=GNU
export OMP_DYNAMIC=FALSE

exec "$ROOT/build/bench-eigen" "$@"

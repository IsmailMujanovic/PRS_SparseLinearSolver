#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export MKL_THREADING_LAYER=GNU
export OMP_DYNAMIC=FALSE

exec "$ROOT/build/bench-eigen" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results
for variant in s0 a0 a1 p1 v1 v2; do
    binary="build/bench-simd-${variant}"
    if [[ ! -f "$binary" ]]; then
        echo "missing $binary" >&2
        exit 1
    fi
    {
        echo "binary: $binary"
        echo "ymm occurrences: $(objdump -d "$binary" | grep -c ymm || true)"
        echo "vpgather occurrences: $(objdump -d "$binary" | grep -c vpgather || true)"
        echo "vfmadd occurrences: $(objdump -d "$binary" | grep -c vfmadd || true)"
        echo "vdivpd occurrences: $(objdump -d "$binary" | grep -c vdivpd || true)"
    } > "results/instr-${variant}.txt"
done
echo "wrote results/instr-*.txt"

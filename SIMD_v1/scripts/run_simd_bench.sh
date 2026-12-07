#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

VARIANTS=(s0 a0 a1 p1 v1 v2)
PASSES="${PASSES:-3}"
REPEAT="${REPEAT:-11}"
THREADS="${THREADS:-1,2,6}"
CASES="${CASES:-lap60,lap80,lap100,random2000,tridiag20000}"

mkdir -p build results/raw results/final

{
    echo "date: $(date -Is)"
    echo "kernel: $(uname -a)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
    echo "cores: $(nproc)"
    echo "compiler: $(g++ --version | head -1)"
    echo "openmp threads default: ${OMP_NUM_THREADS:-unset}"
} > results/environment.txt

g++ -march=native -Q --help=target 2>/dev/null |
    grep -E '^  -m(avx|avx2|fma|sse4_2|march=)' >> results/environment.txt || true

make variants

make build/test-kernels-s0 build/test-kernels-p1 build/test-kernels-v1 build/test-kernels-v2
./build/test-kernels-s0
./build/test-kernels-p1
./build/test-kernels-v1
./build/test-kernels-v2

export OMP_PROC_BIND=close
export OMP_DYNAMIC=false

rm -f results/raw/*.csv
for pass in $(seq 1 "$PASSES"); do
    echo "===== pass $pass ====="
    for variant in "${VARIANTS[@]}"; do
        echo "  case run: $variant"
        ./build/bench-simd-"$variant" \
            --variant "$variant" \
            --repeat "$REPEAT" \
            --threads "$THREADS" \
            --cases "$CASES" \
            --csv "results/raw/${variant}-pass${pass}.csv" \
            >> "results/raw/stdout-${variant}.log"
    done
done

for variant in "${VARIANTS[@]}"; do
    echo "  micro: $variant"
    ./build/bench-simd-"$variant" --variant "$variant" --micro \
        --csv "results/raw/micro-${variant}.csv" >> "results/raw/stdout-micro-${variant}.log"
done

for variant in a1 p1 v1; do
    if [[ -f "build/vec-${variant}.txt" ]]; then
        cp "build/vec-${variant}.txt" "results/vec-${variant}.txt"
    fi
done

for variant in "${VARIANTS[@]}"; do
    {
        echo "binary: build/bench-simd-$variant"
        echo "ymm occurrences: $(objdump -d build/bench-simd-$variant | grep -c ymm || true)"
        echo "vpgather occurrences: $(objdump -d build/bench-simd-$variant | grep -c vpgather || true)"
        echo "vfmadd occurrences: $(objdump -d build/bench-simd-$variant | grep -c vfmadd || true)"
        echo "vdivpd occurrences: $(objdump -d build/bench-simd-$variant | grep -c vdivpd || true)"
    } > "results/instr-${variant}.txt"
done

python3 scripts/aggregate.py results/raw results/final/simd_results.csv | tee results/final/summary.md

echo "done"

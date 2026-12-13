#!/usr/bin/env bash
set -euo pipefail

CXX="${CXX:-g++}"
OUT_DIR="${OUT_DIR:-build/prefetch}"
REPEAT="${REPEAT:-20}"
WARMUP="${WARMUP:-2}"
GRIDS="${GRIDS:-60 80 100 120 160}"
THREADS="${THREADS:-1 6 12}"
CSV="${CSV:-${OUT_DIR}/prefetch-results.csv}"
INCLUDE_SERIAL="${INCLUDE_SERIAL:-1}"

cd "$(dirname "$0")/.."
mkdir -p "$OUT_DIR"

COMMON=(-std=c++17 -O3 -DNDEBUG -march=native -fopenmp -Iinclude)
SERIAL_COMMON=(-std=c++17 -O3 -DNDEBUG -march=native -Iinclude)
SOURCES=(
    benchmark/bench_phases.cpp
    src/matrix.cpp
    src/amd.cpp
    src/md.cpp
    src/permute.cpp
    src/symbolic.cpp
    src/numeric.cpp
)

build_variant() {
    local name="$1"
    shift
    echo "Building ${name}"
    "$CXX" "${COMMON[@]}" "$@" "${SOURCES[@]}" -o "${OUT_DIR}/bench-${name}"
}

build_variant base -DPRS_ENABLE_PREFETCH=0
build_variant pf-s01-d4 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=4 \
    -DPRS_PREFETCH_SITES=0x01 -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s01-d8 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=8 \
    -DPRS_PREFETCH_SITES=0x01 -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s01-d16 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=16 \
    -DPRS_PREFETCH_SITES=0x01 -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s01-d32 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=32 \
    -DPRS_PREFETCH_SITES=0x01 -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s01-d8-read -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=8 \
    -DPRS_PREFETCH_SITES=0x01 -DPRS_PREFETCH_WRITE_HINT=0
build_variant pf-s03-d8 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=8 \
    -DPRS_PREFETCH_SITES=0x03 -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s03-d16 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=16 \
    -DPRS_PREFETCH_SITES=0x03 -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s07-d8 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=8 \
    -DPRS_PREFETCH_SITES=0x07 -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s0F-d8 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=8 \
    -DPRS_PREFETCH_SITES=0x0F -DPRS_PREFETCH_WRITE_HINT=1
build_variant pf-s1F-d8 -DPRS_ENABLE_PREFETCH=1 -DPRS_PREFETCH_DISTANCE=8 \
    -DPRS_PREFETCH_SITES=0x1F -DPRS_PREFETCH_WRITE_HINT=1

if [[ "$INCLUDE_SERIAL" == "1" ]]; then
    echo "Building serial (OpenMP disabled)"
    "$CXX" "${SERIAL_COMMON[@]}" -DPRS_ENABLE_PREFETCH=0 "${SOURCES[@]}" \
        -o "${OUT_DIR}/bench-serial"
fi

rm -f "$CSV"
VARIANTS=(base pf-s01-d4 pf-s01-d8 pf-s01-d16 pf-s01-d32 pf-s01-d8-read
          pf-s03-d8 pf-s03-d16 pf-s07-d8 pf-s0F-d8 pf-s1F-d8)

for grid in $GRIDS; do
    for thread in $THREADS; do
        if [[ "$INCLUDE_SERIAL" == "1" && "$thread" == "1" ]]; then
            echo "Running serial, grid=${grid}, threads=1"
            "${OUT_DIR}/bench-serial" --grid "$grid" --repeat "$REPEAT" \
                --warmup "$WARMUP" --threads 1 --label serial --mode numeric \
                --csv "$CSV" > /dev/null
        fi
        for variant in "${VARIANTS[@]}"; do
            echo "Running ${variant}, grid=${grid}, threads=${thread}"
            "${OUT_DIR}/bench-${variant}" --grid "$grid" --repeat "$REPEAT" \
                --warmup "$WARMUP" --threads "$thread" --label "$variant" \
                --mode numeric --csv "$CSV" > /dev/null
        done
    done
done

echo "Results: ${CSV}"

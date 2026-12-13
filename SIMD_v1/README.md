# SIMD_v1 — SIMD comparison build

This directory is the experimental copy of `OpenMP_v1` (commit `fa240df`) used for the SIMD study. The original implementation is not modified by this study.

The study compares:

* `s0` — strict scalar baseline (`-O2`, vectorization disabled);
* `a0` — scalar with `znver2`/FMA enabled but no vectorization;
* `a1` — compiler auto-vectorization (`-O3 -march=native -ftree-vectorize`);
* `p1` — `#pragma omp simd reduction` kernels;
* `v1` — handwritten AVX2 intrinsics, including the `cmod` scatter kernel;
* `v2` — AVX2 reductions/`cdiv` with scalar `cmod` (isolates the `cmod` contribution).

The full report with methodology, results and analysis is in
[`../docs/simd-comparison.md`](../docs/simd-comparison.md).
A short version with only the key tables and conclusions is in
[`../docs/simd-comparison-simple.md`](../docs/simd-comparison-simple.md).

## Results at a glance

* Compiler auto-vectorization (`a1`) gives **6–19%** on `lap80`/`lap100`/`random2000`; it cannot vectorize the `cmod` scatter loop.
* `#pragma omp simd reduction` (`p1`) adds little beyond `a1`; the compiler already vectorizes the simple reduction loops.
* Handwritten AVX2 (`v1`) gives **1.18–1.46×** over the scalar baseline on `lap80`/`lap100`/`random2000`, mainly by vectorizing `cmod` with paired 128-bit loads/stores.
* The existing `single` + `for` OpenMP structure is the larger problem: six threads are slower than one on every case. See the report for details and recommendations.

## Build and run

```bash
make variants          # six bench-simd-* binaries
make test              # scalar/pragma/AVX2 kernel unit tests
make build/program     # correctness program (prints ALL OK)
```

Full benchmark:

```bash
PASSES=3 REPEAT=11 THREADS=1,2,6 bash scripts/run_simd_bench.sh
```

Individual run:

```bash
./build/bench-simd-v1 --variant v1 --cases lap100 --threads 1 --repeat 15
./build/bench-simd-v1 --variant v1 --micro
```

Aggregated results are written to `results/final/simd_results.csv` and
`results/final/summary.md`.

## Notes

* Builds are intended for Linux/GCC (WSL2 Ubuntu 24.04, GCC 13.3 was used).
* AVX2/FMA are required for `v1`/`v2`; the target machine must support them.
* The benchmark uses AMD ordering (the production path in `main.cpp`).
* `numericFactorization` timing includes the row-list/`diagPos` setup, which is
  measured separately in the report.

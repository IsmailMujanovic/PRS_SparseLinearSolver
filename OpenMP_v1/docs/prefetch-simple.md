# Prefetch Experiment: Summary

## Goal

Test whether explicit software prefetching improves the parallel sparse
Cholesky solver in `OpenMP_v1`.

## Setup

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 3600, 6 cores / 12 threads |
| Compiler | GCC 8.1.0, Windows x64 |
| Flags | `-std=c++17 -O3 -DNDEBUG -march=native -fopenmp` |
| Matrices | Complex 2D Laplacian, `n = 3,600 ... 57,600` |
| Baseline | Same source with `PRS_ENABLE_PREFETCH=0` |
| Prefetch | `__builtin_prefetch` in `cmod`, scatter, gather, solve |
| Distances | 4, 8, 16, 32 elements |
| Hints | `prefetchw` and `prefetcht0` |
| Timing | Wall clock; 12-20 runs + 2 warm-ups at 1 thread |

## Result 1: No gain at one thread

Numeric factorization time in milliseconds. `s03-d8` is the best prefetch
variant (prefetch the next `cmod` destination plus the next `L` column).

| Grid | n | Serial | OpenMP base | Prefetch s03-d8 | Prefetch vs serial |
|---|---:|---:|---:|---:|---:|
| 60 | 3,600 | 6.78 | 7.30 | 7.45 | +9.9 % |
| 80 | 6,400 | 16.47 | 17.12 | 18.39 | +11.7 % |
| 100 | 10,000 | 31.65 | 32.95 | 33.77 | +6.7 % |
| 120 | 14,400 | 58.85 | 59.49 | 60.25 | +2.4 % |
| 160 | 25,600 | 140.82 | 143.15 | 143.82 | +2.1 % |
| 200 | 40,000 | 292.97 | 295.79 | 295.38 | +0.8 % |
| 240 | 57,600 | 478.79 | 478.06 | 480.56 | +0.4 % |

- No prefetch variant beat the serial build.
- At large sizes the differences are within run-to-run noise.
- At small sizes prefetch adds a visible 5-12 % overhead.

## Result 2: The real bottleneck is the OpenMP structure

Numeric factorization time in milliseconds, minimum of 9 runs.

| Grid | 1 thread | 6 threads | 6t / 1t | 12 threads | 12t / 1t |
|---|---:|---:|---:|---:|---:|
| 60 | 6.99 | 395.63 | 56.6x slower | 663.35 | 94.9x slower |
| 80 | 17.42 | 653.21 | 37.5x slower | 1,083.07 | 62.2x slower |
| 100 | 34.97 | 938.60 | 26.8x slower | 1,736.23 | 49.6x slower |
| 120 | 65.11 | 1,300.82 | 20.0x slower | 2,999.79 | 46.1x slower |
| 160 | 157.62 | 2,638.96 | 16.7x slower | 4,617.35 | 29.3x slower |

Reason:

- The dominant `cmod` work is inside `#pragma omp single`.
- Only one thread computes; all other threads wait.
- Every column has two barriers: one after `single`, one after the tiny gather
  `omp for`.
- Prefetching cannot compensate for serialized work and barrier overhead.

## Result 3: Correctness is unchanged

All variants produced identical results:

| Check | Result |
|---|---|
| Factor hash | Identical for every variant and matrix |
| Solution hash | Identical for every variant and matrix |
| `nnz(L)` | Identical |
| Relative residual | `5.8e-16` to `1.1e-15` |
| Stock `program` tests | Baseline prints `ALL OK`; prefetch path is validated by the identical benchmark hashes |

Prefetch is a semantic no-op, so this is expected.

## Conclusion

- **Prefetch does not help** this sparse Cholesky kernel on the tested
  hardware.
- **The OpenMP numeric phase is the problem**: it is much slower than serial
  at 6 and 12 threads because `cmod` is serialized and every column pays two
  barriers.
- **Recommendation:** keep `PRS_ENABLE_PREFETCH=0` by default. Fix the
  numeric parallelization before spending more time on prefetch.

## How to run

Full sweep:

```powershell
.\benchmark\run-prefetch.ps1 -Grids 60,80,100,120,160 -Threads 1,6,12 `
    -Repeat 20 -Warmup 2 -IncludeSerial
```

Single comparison:

```powershell
$env:PATH = "C:\Program Files\CodeBlocks\MinGW\bin;" + $env:PATH
$env:OMP_DYNAMIC = "FALSE"

.\build\prefetch\bench-serial.exe --grid 120 --repeat 20 --warmup 2 `
    --threads 1 --label serial --mode numeric --csv build/prefetch/results.csv

.\build\prefetch\bench-pf-s03-d8.exe --grid 120 --repeat 20 --warmup 2 `
    --threads 1 --label pf-s03-d8 --mode numeric --csv build/prefetch/results.csv
```

## Files

| File | Role |
|---|---|
| `include/prefetch.hpp` | Prefetch wrappers and compile-time controls |
| `src/numeric.cpp` | Prefetch sites in the numeric kernel |
| `benchmark/bench_phases.cpp` | Standalone phase benchmark |
| `benchmark/run-prefetch.ps1` | Windows build/run sweep |
| `benchmark/run-prefetch.sh` | POSIX build/run sweep |
| `docs/prefetch.md` | Detailed report |
| `docs/prefetch-simple.md` | This summary |

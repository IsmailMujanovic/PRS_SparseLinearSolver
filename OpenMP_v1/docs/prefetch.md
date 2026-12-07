# Software Prefetching in the OpenMP Sparse Cholesky Solver

> Short summary: [prefetch-simple.md](prefetch-simple.md)

Experiment date: 2026-12-07

## 1. Executive summary

A custom software-prefetch layer was added to the parallel sparse Cholesky
implementation in `OpenMP_v1`. The prefetch sites are the sparse numeric
factorization (`cmod`, scatter, gather), the triangular solve, and the
`rowlist` setup. The implementation is controlled at compile time by
`PRS_ENABLE_PREFETCH`, so the baseline is built from the same sources with the
prefetch path compiled out.

The result is negative:

- On a single thread, no prefetch configuration beat the serial build. The
  best large-matrix variants were within measurement noise (0.4-0.8 % slower);
  most other configurations were 2-12 % slower than the serial build.
- The existing OpenMP numeric factorization is much slower than the serial
  build when more than one thread is used. On the measured machine, 6 threads
  were 17-57x slower and 12 threads were 29-95x slower than one thread. The
  dominant reason is structural: `cmod` is executed inside
  `#pragma omp single`, and every column adds two barriers for a gather loop
  that is too small to parallelize efficiently. Prefetching cannot compensate
  for that.
- All variants produced bit-identical factor and solution hashes, so the
  prefetch code is correct. It simply does not improve performance on these
  workloads.

Recommendation: keep `PRS_ENABLE_PREFETCH` disabled by default. Fix the numeric
parallelization before doing more prefetch work.

## 2. Environment

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 3600, 6 cores / 12 hardware threads, 3.6 GHz |
| Operating system | Windows, 64-bit |
| Compiler | GCC 8.1.0, x86_64-w64-mingw32, POSIX threads |
| Compiler path | `C:\Program Files\CodeBlocks\MinGW\bin\g++.exe` |
| OpenMP flags | `-fopenmp`, `OMP_DYNAMIC=FALSE` |
| Optimization flags | `-std=c++17 -O3 -DNDEBUG -march=native -Iinclude` |
| Timing | `std::chrono::steady_clock`, wall clock |
| Repetitions | 20 measured runs after 2 warm-ups for 1-thread tests; 9 after 1 warm-up for the multi-thread scaling test; 12 after 2 warm-ups for the largest grids |
| Threads | `omp_set_num_threads` through the benchmark's `--threads` option |

The serial comparison builds use the same flags without `-fopenmp`. In that
build the OpenMP pragmas are ignored and `omp_set_num_threads` is not called.

## 3. Baseline implementation and its bottleneck

`OpenMP_v1/src/numeric.cpp` uses one parallel region around the column loop:

```cpp
#pragma omp parallel if (n >= 64)
{
    for (std::size_t j = 0; j < n; j++) {
#pragma omp single
        {
            // scatter column j of PAPt into w
            // cmod: apply every earlier column that touches row j
        }

        if (invalidPivot) break;

#pragma omp for schedule(static)
        for (std::size_t idx = ...; ...) {
            // gather: divide w by the pivot and store L
        }
    }
}
```

The cmod loop is the dominant numerical work, and it runs on one thread inside
`#pragma omp single`. The gather loop is parallel, but a column of `L` has only
tens of nonzeros for the 2D Laplacian cases, so the parallel loop and its
implicit barrier cost more than the work. Every column also pays the implicit
barrier at the end of the `single` region. That gives two barriers per column,
or `2n` barriers in total.

This is visible even at one thread. The serial build is consistently faster
than the OpenMP build with one thread by 1.1-7.6 % on the tested grids, because
the OpenMP build pays for the `single` and `for` constructs without gaining any
parallelism.

The effect becomes dramatic with more threads. The table below uses the
minimum numeric time from the multi-thread sweep (`build/prefetch/sweep.csv`)
to reduce the effect of Windows scheduling noise.

| grid | n | 1-thread base | 6-thread base | 6t / 1t | 12-thread base | 12t / 1t |
|---|---:|---:|---:|---:|---:|---:|
| grid-60 | 3,600 | 6.99 ms | 395.63 ms | 56.6x | 663.35 ms | 94.9x |
| grid-80 | 6,400 | 17.42 ms | 653.21 ms | 37.5x | 1,083.07 ms | 62.2x |
| grid-100 | 10,000 | 34.97 ms | 938.60 ms | 26.8x | 1,736.23 ms | 49.6x |
| grid-120 | 14,400 | 65.11 ms | 1,300.82 ms | 20.0x | 2,999.79 ms | 46.1x |
| grid-160 | 25,600 | 157.62 ms | 2,638.96 ms | 16.7x | 4,617.35 ms | 29.3x |

The ratio falls with problem size only because the serial numeric time grows
faster than the roughly fixed per-column synchronization cost. The parallel
numeric phase remains one to two orders of magnitude slower than the serial
numeric phase at every tested size.

A representative prefetch variant (`pf-s03-d8`) has the same multi-thread
behavior: 378 ms at 6 threads and 657 ms at 12 threads for `grid-60`, 1,305 ms
and 2,976 ms for `grid-120`, and 2,648 ms and 5,331 ms for `grid-160`. The
differences from the base are run-to-run noise; the synchronization cost
dominates either way.

## 4. Prefetch design

### 4.1 Control layer

`OpenMP_v1/include/prefetch.hpp` provides:

- `PRS_PREFETCH_READ(addr)` and `PRS_PREFETCH_WRITE(addr)`;
- GCC/Clang `__builtin_prefetch`, MSVC `_mm_prefetch`, and no-op fallbacks;
- `PRS_ENABLE_PREFETCH` as a master compile-time switch;
- `PRS_PREFETCH_DISTANCE` as a lookahead in elements;
- `PRS_PREFETCH_SITES` as a bitmask;
- `PRS_PREFETCH_WRITE_HINT` to choose `prefetchw` (1) or `prefetcht0` (0) for
  read-modify-write destinations.

| Bit | Site |
|---|---|
| `0x01` | `cmod` inner loop: prefetch the `w[row]` destination |
| `0x02` | `cmod` outer loop: prefetch the `L` column of the next `rowlist` entry |
| `0x04` | scatter `PAPt -> w`: prefetch the `w[row]` destination |
| `0x08` | gather `w -> L`: prefetch the `w[row]` source |
| `0x10` | `solve`: prefetch `y[row]` in forward/backward substitution |
| `0x20` | `rowlist` construction: prefetch the next `rowlist` header |

When `PRS_ENABLE_PREFETCH` is 0, all prefetch macros expand to `(void)0`; the
baseline binary has no runtime branch and no extra instructions from this
layer.

### 4.2 Prefetch sites in `numeric.cpp`

The primary site is the inner `cmod` loop:

```cpp
for (auto idx = cmodBegin; idx < cmodMainEnd; idx++) {
    PRS_PREFETCH_WRITE(&w[symbolic.row_indices[idx + PRS_PREFETCH_DISTANCE]]);
    w[symbolic.row_indices[idx]] -= L.lower.values[idx] * conjLjk;
}
for (auto idx = cmodMainEnd; idx < cmodEnd; idx++) {
    w[symbolic.row_indices[idx]] -= L.lower.values[idx] * conjLjk;
}
```

The loop is split into a prefetching main body and a short tail. The main body
never reads `row_indices[idx + distance]` past the end of the current column,
so there is no out-of-bounds access. The same main/tail pattern is used for
the scatter, gather and solve sites.

Only indirect accesses are prefetched. `symbolic.row_indices` and
`L.lower.values` are streamed sequentially, and the hardware prefetcher
already handles those streams. Prefetching them with software hints would add
instructions without addressing the dependent `w[row]` access.

The `cmod` outer site prefetches the first cache lines of the next column in
`rowlist[j]`, because the outer loop jumps between `L` columns instead of
streaming one contiguous array.

## 5. Benchmark methodology

### 5.1 Driver

`OpenMP_v1/benchmark/bench_phases.cpp` is a standalone phase benchmark. It does
not require SuperLU and it does not run `validateHPD`.

In `--mode numeric` it computes `AMD`, `permute` and `symbolicFactorization`
once, then repeats only `numericFactorization` and `solve` on the cached
structures. This isolates the prefetch target. Ordering, permutation and
symbolic times are still reported for context but are not part of the A/B
comparison.

For every run the driver records:

- median and minimum wall time for every phase;
- `nnz(A)`, `nnz(L)`, relative residual and forward error;
- an FNV-1a hash of `L.diag`, `L.values` and the solution vector.

The hash is important here: software prefetch must not change any arithmetic,
so baseline and prefetch must produce bit-identical factors and solutions.

### 5.2 Matrices

The main suite is the complex 2D Laplacian with `k x k` grids:

| grid | n | nnz(A) | nnz(L) |
|---|---:|---:|---:|
| grid-60 | 3,600 | 17,760 | 55,420 |
| grid-80 | 6,400 | 31,680 | 114,011 |
| grid-100 | 10,000 | 49,600 | 194,944 |
| grid-120 | 14,400 | 71,520 | 308,144 |
| grid-160 | 25,600 | 127,360 | 612,200 |
| grid-200 | 40,000 | 199,200 | 1,059,680 |
| grid-240 | 57,600 | 287,040 | 1,587,246 |

The large grids were added to make `w` and `L` exceed L2 and, at the largest
size, to make the factor larger than the per-CCX L3 slice. A random HPD matrix
with `n = 3000`, density `0.02` was also measured partially; the random-5000
run was stopped before completion, so it is not used for conclusions.

### 5.3 Variants

| Label | Meaning |
|---|---|
| `serial` | Baseline built without OpenMP; one thread, no runtime overhead |
| `base` | OpenMP baseline, `PRS_ENABLE_PREFETCH=0` |
| `pf-s01-d4/8/16/32` | `cmod` inner only, distances 4, 8, 16, 32 |
| `pf-s01-d8-read` | `cmod` inner, distance 8, read hint instead of `prefetchw` |
| `pf-s03-d8/16` | `cmod` inner + outer `L` prefetch, distance 8 or 16 |
| `pf-s07-d8` | `cmod` inner + outer + scatter |
| `pf-s0F-d8` | `cmod` inner + outer + scatter + gather |
| `pf-s1F-d8` | all sites, including solve |

## 6. Results

### 6.1 Serial baseline phase times

Single-thread serial build, median of 20 measured runs after 2 warm-ups. The
ordering is AMD; `permute` and `symbolic` are reported for context. Times are
milliseconds.

| grid | n | nnz(A) | nnz(L) | ordering | permute | symbolic | numeric | solve |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grid-60 | 3,600 | 17,760 | 55,420 | 6.251 | 1.022 | 1.093 | 6.784 | 0.480 |
| grid-80 | 6,400 | 31,680 | 114,011 | 12.706 | 1.927 | 1.740 | 16.470 | 1.015 |
| grid-100 | 10,000 | 49,600 | 194,944 | 16.548 | 2.753 | 2.735 | 31.654 | 1.789 |
| grid-120 | 14,400 | 71,520 | 308,144 | 23.516 | 4.190 | 4.875 | 58.849 | 3.555 |
| grid-160 | 25,600 | 127,360 | 612,200 | 43.399 | 7.174 | 9.398 | 140.823 | 6.740 |

Ordering and symbolic are a small fraction of the numeric time on these
matrices. That is why the experiment focuses on the numeric kernel.

### 6.2 Prefetch comparison at one thread

Numbers are numeric median times in milliseconds; the percentage is relative
to the serial build. The OpenMP baseline (`base`) is included to show the
OpenMP construct overhead separately from prefetch overhead.

| grid | serial | base (OpenMP, 1t) | s01-d8 | s03-d8 | s0F-d8 | s1F-d8 |
|---|---:|---:|---:|---:|---:|---:|
| grid-60 | 6.784 | 7.301 (+7.6 %) | 7.440 (+9.7 %) | 7.453 (+9.9 %) | 7.446 (+9.7 %) | 7.342 (+8.2 %) |
| grid-80 | 16.470 | 17.118 (+3.9 %) | 17.950 (+9.0 %) | 18.390 (+11.7 %) | 17.305 (+5.1 %) | 17.629 (+7.0 %) |
| grid-100 | 31.654 | 32.947 (+4.1 %) | 33.996 (+7.4 %) | 33.774 (+6.7 %) | 34.006 (+7.4 %) | 33.465 (+5.7 %) |
| grid-120 | 58.849 | 59.493 (+1.1 %) | 61.347 (+4.2 %) | 60.250 (+2.4 %) | 61.128 (+3.9 %) | 60.115 (+2.2 %) |
| grid-160 | 140.823 | 143.145 (+1.6 %) | 146.528 (+4.1 %) | 143.823 (+2.1 %) | 145.366 (+3.2 %) | 145.196 (+3.1 %) |

No prefetch configuration is faster than the serial build. The best variants
at the largest sizes are within the run-to-run variation, and the smaller
matrices pay a visible 5-12 % instruction overhead.

### 6.3 Largest matrices

Numeric medians, 12 measured runs after 2 warm-ups, one thread. Percentages are
relative to the OpenMP baseline `base`. The factor is larger than a per-CCX L3
slice at `grid-240`, so this is the most favorable case for prefetching.

| grid | n | nnz(L) | serial | base | s01-d8 | s03-d8 | s03-d16 | s0F-d8 | s1F-d8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| grid-200 | 40,000 | 1,059,680 | 292.97 | 295.79 (+1.0 %) | 304.36 (+3.9 %) | 295.38 (+0.8 %) | 298.07 (+1.7 %) | 295.60 (+0.9 %) | 299.62 (+2.3 %) |
| grid-240 | 57,600 | 1,587,246 | 478.79 | 478.06 (-0.2 %) | 487.92 (+1.9 %) | 480.56 (+0.4 %) | 479.75 (+0.2 %) | 480.33 (+0.3 %) | 484.15 (+1.1 %) |

Percentages are relative to the serial build. The OpenMP baseline is also
included. The best prefetch result is 0.8 % slower than serial at `grid-200`
and 0.4 % slower at `grid-240`, which is well inside the noise. The distance
sweep (`4`, `8`, `16`, `32`) and the read-vs-write hint sweep also produced no
consistent winner.

### 6.4 Distance and site sweep

On `grid-200`, the inner-only variants at distances 4, 8, 16 and 32 were
301.27 ms, 304.36 ms, 301.39 ms and 301.75 ms, respectively, against 295.79 ms
for the baseline. On `grid-240` they were 487.52 ms, 487.92 ms, 486.97 ms and
488.91 ms against 478.06 ms. There is no distance that recovers the cost.

Adding sites does not help either. Scatter, gather and solve prefetching add
work to short loops and either stay within noise or make the result worse. The
`cmod` outer `L` prefetch reduces the overhead relative to inner-only in some
runs, but it does not produce a speedup.

### 6.5 Correctness

For every matrix and every variant:

- `nnz(L)` is identical;
- the factor hash is identical;
- the solution hash is identical;
- the relative residual is at machine precision.

| grid | distinct factor hashes | distinct solution hashes | relative residual |
|---|---:|---:|---:|
| grid-60 | 1 | 1 | 5.83e-16 |
| grid-80 | 1 | 1 | 8.31e-16 |
| grid-100 | 1 | 1 | 7.96e-16 |
| grid-120 | 1 | 1 | 7.58e-16 |
| grid-160 | 1 | 1 | 9.48e-16 |
| grid-200 | 1 | 1 | 8.74e-16 |
| grid-240 | 1 | 1 | 1.12e-15 |

This confirms that the prefetch layer is semantically a no-op. The comparison
is therefore a pure performance comparison, not a correctness trade-off.

## 7. Analysis

### 7.1 Why prefetching does not help the numeric kernel

The 2D Laplacian with AMD ordering produces columns of `L` whose row indices
are sorted and strongly clustered. Within one `cmod` inner loop, the writes to
`w[row_indices[idx]]` are therefore largely local and often sequential enough
for the hardware prefetcher. The explicit `prefetchw` hint duplicates work the
hardware already does and adds an extra dependent index load and a prefetch
instruction per iteration.

The other arrays are streamed:

- `symbolic.row_indices[idx]` is contiguous;
- `L.lower.values[idx]` is contiguous;
- the gather reads values that `cmod` has just written, so they are already in
  cache;
- the solve works on a small `y` vector.

The prefetch sites that target these arrays are redundant. The only genuinely
irregular access is the `w[row]` read-modify-write, and that is exactly where
the hardware/software prefetch did not produce a measurable gain.

The numeric phase is also not purely latency-bound. It allocates and fills
`rowlist`, allocates the `L` value array, and performs complex arithmetic. The
allocation and initialization work is unaffected by prefetching, so even a
perfect prefetch of the `w` writes would leave a substantial fixed cost.

### 7.2 Why the multi-thread result is so much worse than serial

The numeric phase serializes the dominant cmod work. The other threads wait at
the barrier after `single`, then execute a gather loop that is too short to
amortize an `omp for`. With two barriers per column, the fixed synchronization
cost grows with the number of threads, while the useful parallel work does not.
At 12 threads the barrier/wake-up cost dominates completely.

The `single` body is also not pinned to one thread. If different threads take
the `single` region on different columns, `w` and the active parts of `L` can
migrate between cores, adding cache-coherence and cache-miss costs on top of
the barrier cost. Pinning the serial cmod to the master thread would remove
one source of overhead, but it would not create parallelism.

The practical conclusion is independent of prefetch: this first OpenMP version
should not be used with more than one thread in its current form. The serial
build is faster on every measured size.

## 8. Limitations

1. **One machine, one compiler.** The results are from an AMD Ryzen 5 3600 on
   Windows with GCC 8.1. Other CPUs, compilers and operating systems can have
   different prefetch costs and different OpenMP barrier costs.
2. **No hardware counters.** AMD uProf was not available on this machine and
   no PMU-based `perf` run was made. The conclusion is based on wall-clock
   timings and hash/residual checks, not on L1/L2 miss counters or the
   ineffective-software-prefetch counter.
3. **Benchmark scope.** `validateHPD` is excluded because it performs an
   `O(n^3)` dense Cholesky check that would dominate the run. Ordering,
   permutation and symbolic factorization are also outside the timed numeric
   loop in `--mode numeric`. The report is about the numeric kernel, not the
   whole program.
4. **Numeric phase includes setup.** `numericFactorization` builds `rowlist`
   and allocates the factor on every call. That work is part of the measured
   numeric time and is not affected by prefetching.
5. **Measurement noise.** One-thread medians vary by several percent between
   runs, especially on the smaller grids. The large-grid comparisons use
   minima and longer repeat counts, but sub-percent differences should not be
   treated as real.
6. **Random matrices are incomplete.** The random-3000 case showed the same
   pattern (base 12.57 s, inner-only prefetch +0.7 %, inner+outer +6.8 %), but
   the random-5000 run was stopped before completion. No broad conclusion about
   random sparse matrices is drawn from it.

## 9. Recommendations

1. **Keep the prefetch path disabled by default.** The code and the compile-time
   switches are useful for future experiments, but the default build should
   remain `PRS_ENABLE_PREFETCH=0`.
2. **Fix the numeric parallelization before optimizing memory access.** The
   current `single` + per-column `omp for` design is one to two orders of
   magnitude slower than serial at 6-12 threads. Priorities:
   - stop parallelizing the tiny gather loop;
   - avoid two barriers per column;
   - keep the serial cmod on a fixed thread if it remains serial;
   - consider a right-looking update or a task-based elimination-tree
     formulation that exposes real parallel work.
3. **Revisit prefetching only after parallelization.** A parallel numeric
   kernel with genuine memory pressure, measured with hardware counters on
   more than one architecture, is the right setting for another prefetch
   experiment. The current infrastructure can be reused.
4. **Use `bench_phases` for future phase work.** It provides stable phase
   timing, residual checks and factor hashes without SuperLU or the dense
   validation pass.

## 10. Reproduction

### 10.1 Build the baseline and prefetch binaries

```powershell
$cxx = "C:\Program Files\CodeBlocks\MinGW\bin\g++.exe"
$common = @("-std=c++17", "-O3", "-DNDEBUG", "-march=native", "-fopenmp", "-Iinclude")
$src = @(
    "benchmark/bench_phases.cpp",
    "src/matrix.cpp", "src/amd.cpp", "src/md.cpp",
    "src/permute.cpp", "src/symbolic.cpp", "src/numeric.cpp"
)

& $cxx @common "-DPRS_ENABLE_PREFETCH=0" @src -o build/prefetch/bench-base.exe
& $cxx @common "-DPRS_ENABLE_PREFETCH=1" `
    "-DPRS_PREFETCH_DISTANCE=8" "-DPRS_PREFETCH_SITES=0x03" `
    "-DPRS_PREFETCH_WRITE_HINT=1" @src -o build/prefetch/bench-pf-s03-d8.exe
```

For the serial baseline, omit `-fopenmp`.

### 10.2 Run a single comparison

```powershell
$env:PATH = "C:\Program Files\CodeBlocks\MinGW\bin;" + $env:PATH
$env:OMP_DYNAMIC = "FALSE"

.\build\prefetch\bench-base.exe --grid 120 --repeat 20 --warmup 2 `
    --threads 1 --label base --mode numeric --csv build/prefetch/results.csv

.\build\prefetch\bench-pf-s03-d8.exe --grid 120 --repeat 20 --warmup 2 `
    --threads 1 --label pf-s03-d8 --mode numeric --csv build/prefetch/results.csv
```

### 10.3 Full sweep scripts

- Windows: `benchmark/run-prefetch.ps1`
- POSIX: `benchmark/run-prefetch.sh`

The scripts build the baseline, the serial baseline and the prefetch variants,
then run the grid/thread sweep and append the results to
`build/prefetch/prefetch-results.csv`.

Example:

```powershell
.\benchmark\run-prefetch.ps1 -Grids 60,80,100,120,160 -Threads 1,6,12 `
    -Repeat 20 -Warmup 2 -IncludeSerial
```

### 10.4 CSV columns

`bench_phases` writes one row per matrix:

```text
label,mode,matrix,n,nnz_a,nnz_l,threads,repeat,
ordering_ms,permute_ms,symbolic_ms,numeric_ms,numeric_min_ms,
solve_ms,solve_min_ms,total_ms,rel_residual,forward_error,
factor_hash,solution_hash
```

## 11. Files added or changed

| File | Change |
|---|---|
| `OpenMP_v1/include/prefetch.hpp` | New: prefetch wrappers, bitmask sites, compile-time controls |
| `OpenMP_v1/src/numeric.cpp` | Modified: guarded prefetch in `cmod`, scatter, gather, solve and `rowlist` setup |
| `OpenMP_v1/benchmark/bench_phases.cpp` | New: standalone phase benchmark with residual and factor-hash checks |
| `OpenMP_v1/benchmark/run-prefetch.ps1` | New: Windows build/run sweep |
| `OpenMP_v1/benchmark/run-prefetch.sh` | New: POSIX build/run sweep |
| `OpenMP_v1/CMakeLists.txt` | Modified: prefetch options and `bench_phases` target |
| `OpenMP_v1/Makefile` | Modified: prefetch options and `bench_phases` target |
| `OpenMP_v1/docs/prefetch.md` | New: this report |

## 12. Bottom line

The custom software prefetch is implemented correctly and is easy to toggle,
but it does not improve this sparse Cholesky kernel on the measured hardware.
The larger finding is that the current OpenMP numeric factorization is
dramatically slower than the serial build at multi-thread settings because the
dominant `cmod` work is serialized and every column pays two barriers. The next
performance effort should go into the parallel algorithm and synchronization
structure, not into prefetch hints.

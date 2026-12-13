# SIMD comparison: compiler auto-vectorization vs explicit SIMD reduction

> Short version with only the key results: [`simd-comparison-simple.md`](simd-comparison-simple.md)

**Project:** sparse complex Cholesky solver (`PAP^H = L L^H`), OpenMP numeric phase  
**Implementation:** [`SIMD_v1/`](../SIMD_v1/) — based on `OpenMP_v1/` at commit `fa240df`; the original directory is not modified by this study. (Later unrelated prefetch work that appeared in `OpenMP_v1` during this run is not part of the comparison.)  
**Data:** [`SIMD_v1/results/final/simd_results.csv`](../SIMD_v1/results/final/simd_results.csv), [`summary.md`](../SIMD_v1/results/final/summary.md)  
**Date:** 2026-12-07

## 0. Verdict

For this solver, **hand-written AVX2 wins**, but the win does not come from the reduction pragma:

* Compiler auto-vectorization (`-O3 -march=native -ftree-vectorize`) improves the numeric phase by **6–19%** on `lap80`, `lap100` and `random2000`; it is neutral on `lap60` and the tridiagonal case.
* `#pragma omp simd reduction` adds little or nothing on top of auto-vectorization: **0–11%** versus the scalar build, and sometimes it is slower than plain auto-vectorization.
* Explicit AVX2 intrinsics improve the numeric phase by **18-46%** (1-thread) on `lap80`/`lap100`/`random2000`, and beat the auto-vectorized build by **10-23%** on those cases.
* The decisive kernel is `cmod`, the sparse complex axpy. AVX2 has no scatter instruction, so the useful recipe is **packed complex arithmetic + paired 128-bit loads/stores**, not hardware gather. The GCC vectorizer refuses this loop; explicit code does not.
* The remaining time is dominated by **row-list setup (18–27% on the 2D Laplacian cases)** and by the **OpenMP barrier structure**. The existing parallelization is counterproductive: on `lap100`, six threads are **1.9× slower** than one thread. SIMD cannot compensate for that.

Accuracy is unchanged: all variants stay at roughly `1e-16` relative factor/solve residual, and `SIMD_v1/build/program` prints `ALL OK`.

## 1. What was compared

The target is the numeric phase of the parallel solver in `OpenMP_v1`:

1. `numericFactorization` — left-looking sparse Cholesky:
   * scatter column `j` of `PAP^H` into the dense work vector `w`;
   * `pivot` — reduction `sum_k |L(j,k)|^2`;
   * `cmod` — for every `k` with `L(j,k) != 0`, update `w[r] -= L(r,k) * conj(L(j,k))`;
   * `cdiv` — gather `w[r]`, divide by `diag[j]`, store into `L`, clear `w`.
2. `solve` — forward/backward triangular substitution.

`cmod` is an **indirect scatter**: `w[row[idx]] -= value * multiplier`. It has no loop-carried dependence for a valid symbolic pattern, but the compiler cannot prove that, and AVX2 has no scatter instruction. That single kernel determines most of the outcome.

The comparison keeps the existing OpenMP structure and tests whether SIMD gains survive at 1, 2 and 6 threads. It does not attempt to repair the parallelization; that is discussed as a separate recommendation.

### Kernel shapes

| Kernel | Work | Vectorization difficulty |
|---|---|---|
| `pivot` | sum of squared magnitudes over a row list | reduction; gather from scattered `L` positions |
| `cmod` | complex axpy into `w` at scattered row indices | scatter, no AVX2 scatter |
| `cdiv` | gather `w`, scalar multiply, contiguous store to `L` | gather + contiguous store; vectorizable |
| `forward` | complex axpy into `y` at scattered rows | scatter |
| `backsub` | complex dot product over a CSC column | reduction; gather from `y` |

## 2. Experimental setup

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 3600, 6 cores / 12 threads, Zen 2 |
| ISA | AVX2, FMA3; **no AVX-512** |
| Environment | WSL2, Ubuntu 24.04, Linux `6.18.58.1-microsoft-standard-WSL2` |
| Compiler | GCC 13.3.0 (`-march=native` resolves to `znver2`) |
| OpenMP | libgomp, GCC 13.3 |
| Timing | wall clock, `steady_clock`, median of 11 repetitions after 2 warm-ups, 3 interleaved passes |
| Threads | 1, 2, 6 (12-thread runs were unstable under WSL2/SMT and are omitted from the final tables) |
| Ordering | AMD ordering, computed once per case and excluded from the numeric timer |
| BLAS | none; all kernels are the project's own code |

### Matrix cases

| Case | `n` | `nnz(A)` | `nnz(L)` | Numeric flops (estimate) |
|---|---:|---:|---:|---:|
| `lap60` | 3,600 | 17,760 | 55,420 | 7.0 M |
| `lap80` | 6,400 | 31,680 | 114,011 | 20.2 M |
| `lap100` | 10,000 | 49,600 | 194,944 | 41.5 M |
| `random2000` | 2,000 | 41,786 | 964,951 | 3,390 M |
| `tridiag20000` | 20,000 | 59,998 | 39,999 | 0.18 M |

`random2000` is deliberately dense in its factor (`nnz(L)/nnz(A) ≈ 23`); it stresses `cmod`. The Laplacian cases are the representative structured workloads; the tridiagonal case isolates setup/barrier overhead.

### Build variants

All variants use the same refactored source. Only the build flags and `PRS_SIMD_MODE` differ.

| ID | Flags (plus `-std=c++17 -fopenmp -Iinclude`) | Source SIMD |
|---|---|---|
| **S0** | `-O2 -fno-tree-vectorize -fno-tree-slp-vectorize` | none, scalar baseline |
| **A0** | `-O3 -march=native -fno-tree-vectorize -fno-tree-slp-vectorize` | none; isolates FMA/scalar optimization from vectorization |
| **A1** | `-O3 -march=native -ftree-vectorize -fno-math-errno` | compiler auto-vectorization only |
| **P1** | A1 + `-DPRS_SIMD_MODE=1` | `#pragma omp simd reduction` |
| **V1** | A1 + `-mavx2 -mfma -DPRS_SIMD_MODE=2` | AVX2 intrinsics, including AVX2 `cmod` |
| **V2** | A1 + `-mavx2 -mfma -DPRS_SIMD_MODE=3` | AVX2 reductions/cdiv, **scalar** `cmod` |

`-ffast-math` is not used: it would break the `std::isfinite` pivot check and is unnecessary for `#pragma omp simd reduction`, which explicitly permits reassociation.

## 3. Implementation

The shared refactor in `SIMD_v1` makes the comparison meaningful: every variant uses the same algorithm, the same summation grouping, and the same `cdiv` split. Only the kernel bodies change.

* `numeric.cpp` builds a flat `diagPos` array once per factorization and calls `prs_simd::pivotNorm`, `cmodColumn`, `cdivRange`, `forwardSubColumn` and `backSubDot`.
* `cdiv` is split into a vectorizable `L[idx] = w[r] * inv_d` loop and a scalar `w[r] = 0` loop. The fused original loop cannot vectorize because of the scatter-clear.
* The pivot reduction is separated from `cmod`; both touch disjoint parts of `w` (rows `> j` versus `w[j]`), so this is mathematically the same update.
* `backSubDot` is a local real/imag reduction followed by one subtraction from `y[j]`, instead of repeated `y[j] -=` updates.
* The OpenMP structure is preserved: `single` around scatter + `cmod` + pivot, then `omp for` over `cdiv` chunks. For P1 the `cdiv` chunk body carries `#pragma omp simd`; for V1/V2 the chunk body is the AVX2 loop.

### AVX2 `cmod`

Two `std::complex<double>` are packed into one `__m256d` (`[re0, im0, re1, im1]`):

1. load two complex values contiguous from `L` (`_mm256_loadu_pd`);
2. load the two `w` values as two 128-bit pairs and insert them into a `__m256d`;
3. complex multiply by the constant `conj(L(j,k))` using `_mm256_movedup_pd`, `_mm256_permute_pd`, FMA and `_mm256_blend_pd`;
4. subtract and store the two updated complex values as two 128-bit stores.

This is a manual gather/scatter. No `vpgather` is emitted anywhere: on Zen 2, two 128-bit loads plus an insert are faster than a hardware gather, and AVX2 has no scatter instruction. That is why the vectorized `cmod` remains limited by its scatter stores.

### P1 reduction

P1 uses the same loop shape but with separate `double` accumulators:

```cpp
#pragma omp simd reduction(+ : sum)
for (std::size_t t = 0; t < count; ++t) {
    const std::size_t pos = positions[t];
    const double re = data[2 * pos];
    const double im = data[2 * pos + 1];
    sum += re * re + im * im;
}
```

GCC 13 vectorizes this with 256-bit vectors. The `cmod` scalar loop remains scalar in P1.

## 4. Results

### 4.1 Numeric phase, 1 thread (primary comparison)

Milliseconds, median of 3 passes × 11 repetitions. Speedup in parentheses is against S0 at the same thread count.

| Case | S0 | A0 | A1 (auto) | P1 (pragma) | V1 (AVX2) | V2 (AVX2 no cmod) |
|---|---:|---:|---:|---:|---:|---:|
| `lap60` | 4.185 | 4.090 (1.02×) | 4.275 (0.98×) | 4.194 (1.00×) | **3.897 (1.07×)** | 4.285 (0.98×) |
| `lap80` | 9.800 | 9.585 (1.02×) | 9.169 (1.07×) | 9.826 (1.00×) | **8.147 (1.20×)** | 9.254 (1.06×) |
| `lap100` | 17.716 | 17.002 (1.04×) | 16.635 (1.06×) | 17.199 (1.03×) | **14.981 (1.18×)** | 16.240 (1.09×) |
| `random2000` | 773.356 | 742.923 (1.04×) | 650.146 (1.19×) | 695.913 (1.11×) | **528.612 (1.46×)** | 649.707 (1.19×) |
| `tridiag20000` | 10.085 | 10.133 (1.00×) | 9.947 (1.01×) | 10.019 (1.01×) | **9.923 (1.02×)** | 10.063 (1.00×) |

Key observations:

* **A1 vs S0:** auto-vectorization gives 6–19% on `lap80`/`lap100`/`random2000` and is neutral on `lap60`/tridiagonal. This is real, but it is not enough to change the bottleneck.
* **P1 vs A1:** the pragma adds essentially nothing. On `lap60`/`lap80`/`lap100` it is 1.00–1.03× of A1, and on `random2000` it is slower (1.11× vs 1.19×). GCC already vectorizes the simple reduction loops in A1. The pragma changes codegen and inlining, and its measurable benefit is limited to the microbenchmarks.
* **V1 vs A1:** explicit AVX2 is 10–23% faster on the compute-dominated cases. The gain comes from `cmod`, which A1 cannot vectorize.
* **V1 vs V2:** turning on the AVX2 `cmod` alone accounts for roughly 8–23% of numeric time (`lap60` 10%, `lap80` 14%, `lap100` 8%, `random2000` 23%, tridiagonal 1%). This isolates the value of the hand-written scatter kernel.
* **V2 vs A1:** almost identical (`1.06–1.09×` on `lap80`/`lap100`, `0.98×` on `lap60`, `1.19×` on random). The AVX2 reductions and `cdiv` are not the source of the large win.

### 4.2 Solve phase, 1 thread

Milliseconds.

| Case | S0 | A1 | P1 | V1 | V2 |
|---|---:|---:|---:|---:|---:|
| `lap60` | 0.185 | 0.149 | 0.239 | **0.163** | 0.157 |
| `lap80` | 0.390 | 0.319 | 0.349 | 0.327 | **0.324** |
| `lap100` | 0.662 | 0.540 | 0.600 | **0.533** | 0.547 |
| `random2000` | 3.867 | 3.375 | **3.128** | 3.268 | 3.317 |
| `tridiag20000` | 0.399 | 0.408 | 0.680 | 0.408 | 0.404 |

The backward-substitution reduction is the only vectorized kernel by construction; the forward substitution is a scatter and stays scalar. Solve is ~1.18–1.24× faster on `lap100`/`random2000`. On the tridiagonal case, the loops are too short and the pragma/setup overhead dominates; P1 is visibly worse there.

### 4.3 Thread scaling

Numeric milliseconds. Speedup in parentheses is against the same variant at 1 thread.

| Case | Variant | 1 thread | 2 threads | 6 threads |
|---|---|---:|---:|---:|
| `lap80` | S0 | 9.800 | 10.584 (0.93×) | 19.929 (0.49×) |
| `lap80` | V1 | 8.147 | 9.393 (0.87×) | 18.314 (0.44×) |
| `lap100` | S0 | 17.716 | 19.271 (0.92×) | 33.696 (0.53×) |
| `lap100` | V1 | 14.981 | 16.201 (0.92×) | 31.855 (0.47×) |
| `random2000` | S0 | 773.356 | 809.780 (0.95×) | 930.783 (0.83×) |
| `random2000` | V1 | 528.612 | 555.859 (0.95×) | 655.490 (0.81×) |
| `tridiag20000` | S0 | 10.085 | 12.611 (0.80×) | 29.058 (0.35×) |
| `tridiag20000` | V1 | 9.923 | 12.314 (0.81×) | 28.952 (0.34×) |

The numeric phase gets **slower** with more threads on this machine. This is not a SIMD effect; it is the existing OpenMP design:

* `cmod` and the pivot are inside `#pragma omp single`, so the dominant work is serial.
* `cdiv` is inside `#pragma omp for`, so every column incurs two barriers (one after `single`, one after `for`).
* At `n = 10,000` that is two barriers per column, i.e. ~20,000 barrier encounters. The parallel work in `cdiv` is only `nnz(L)` element operations, far too little to amortize the barriers.

Consequently, the absolute 6-thread numbers are dominated by synchronization. The same-thread comparison still shows the SIMD effect on the arithmetic-heavy cases (V1 vs S0 at 6 threads is 1.06–1.42× on `lap80`/`lap100`/`random2000`; `lap60` and tridiagonal are dominated by barrier noise), but the practical recommendation is to fix the parallelization before tuning SIMD further.

### 4.4 Kernel microbenchmarks

Selected length 1024, ns per element (lower is better). The full table, including 64/256/4096, is in [`SIMD_v1/results/final/summary.md`](../SIMD_v1/results/final/summary.md).

| Kernel | S0 | A1 | P1 | V1 | V2 | Best vs S0 |
|---|---:|---:|---:|---:|---:|---:|
| `cmod` | 1.379 | 1.251 | 1.228 | **0.945** | 1.249 | V1, 1.46× |
| `cdiv` | 1.576 | 1.446 | 1.562 | **1.353** | **1.352** | V1/V2, 1.16× |
| `pivot` | 1.076 | 1.008 | 0.920 | **0.905** | 0.915 | V1, 1.19× |
| `backsub` | 0.939 | 0.864 | **0.803** | 0.815 | 0.821 | P1, 1.17× |
| `forward` | 1.729 | **1.212** | 1.276 | 1.222 | 1.274 | A1, 1.43× |

At length 4096, the pivot reduction is memory-bound for every variant (4.4–4.65 ns/element) because the random positions no longer fit in cache. This is an important limit: **SIMD does not help a reduction when the gather latency dominates.** The `cmod` kernel, which is contiguous on the `L` side and scattered only on `w`, continues to benefit.

`forward` is a scatter loop and is not explicitly vectorized in our code, but GCC's SLP/loop vectorizer finds enough in the complex multiply to improve the A1 binary by ~1.4×. This is an example of auto-vectorization working where the loop is simple enough; it is also a reminder that the `-fopt-info` “loop vectorized” message is not a reliable performance predictor by itself.

### 4.5 Setup overhead

`numericFactorization` builds `rowlist` and the flat `diagPos` array on every call. This is serial and not SIMD-accelerated.

| Case | Setup ms | Share of S0 numeric (1 thread) |
|---|---:|---:|
| `lap60` | 1.144 | 27.3% |
| `lap80` | 1.791 | 18.3% |
| `lap100` | 3.728 | 21.0% |
| `random2000` | 9.745 | 1.3% |
| `tridiag20000` | 0.521 | 5.2% |

This limits the achievable end-to-end SIMD speedup on the structured cases. If all arithmetic became free, setup alone would cap the speedup at about 3.7× on `lap60`, 5.5× on `lap80` and 4.8× on `lap100`. With a realistic ~1.5× speedup on the arithmetic part, the setup share limits the total to roughly 1.3–1.4×. The measured V1 speedups (1.07–1.20×) are consistent with that ceiling once the remaining scalar kernels and the OpenMP barriers are included. The dense-factor `random2000` case has almost no setup share, which is why it shows the largest SIMD gain (1.46×).

### 4.6 Accuracy

Across all cases and variants, the maximum observed relative factor residual is `9.8e-16` and the maximum relative solve residual is `4.5e-16`. SIMD reductions change the summation order, but only in the last bits:

| Case | S0 factor/solve | V1 factor/solve |
|---|---|---|
| `lap100` | 4.05e-16 / 4.51e-16 | 4.07e-16 / 4.23e-16 |
| `random2000` | 9.84e-16 / 9.40e-16 | 9.80e-16 / 8.96e-16 |
| `tridiag20000` | 1.58e-16 / 1.33e-16 | 1.58e-16 / 1.40e-16 |

`SIMD_v1/build/program` (which performs the dense `|PAP^H - LL^H|` and known-solution checks) prints `ALL OK`; for the `n = 5000` random case it reports `|PAP^H - LL^H| = 2.84e-14` and `|x - xKnown| = 4.09e-11`.

### 4.7 What the compiler actually emitted

Instruction counts from `objdump -d` over the benchmark binaries:

| Variant | Lines containing `ymm` | `vfmadd` | `vpgather` | `vdivpd` |
|---|---:|---:|---:|---:|
| S0 | 0 | 0 | 0 | 0 |
| A0 | 2 | 39 | 0 | 0 |
| A1 | 185 | 48 | 0 | 1 |
| P1 | 218 | 50 | 0 | 1 |
| V1 | 265 | 54 | 0 | 1 |
| V2 | 239 | 52 | 0 | 1 |

`-fopt-info-vec-all` reports 150 optimized loops for A1, 171 for P1 and 150 for V1 (intrinsics are not counted as compiler vectorization). The important negative result is visible in all three reports:

```text
simd_kernels.hpp:58: missed: couldn't vectorize loop
simd_kernels.hpp:77: missed: couldn't vectorize loop   # forward substitution (scatter)
```

The `cmod` scalar loop is rejected by the vectorizer. That is the loop that explicit AVX2 successfully handles.

There are **zero `vpgather` instructions** in any binary. When GCC vectorizes gather loops it uses scalar loads and inserts; V1/V2 do the same deliberately because Zen 2 gather throughput is poor. The explicit advantage is not a magic gather instruction; it is the paired 128-bit load/store layout and packed complex math.

## 5. Discussion

### 5.1 Compiler auto-vectorization

GCC 13 does a good job on the loops it can prove safe:

* the `pivot` reduction (separate real/imag accumulators, `size_t` positions);
* the `backsub` dot product (local accumulators, strided `y` access);
* the `cdiv` gather/scale/store loop;
* the forward-substitution complex multiply, partially via SLP.

It cannot vectorize `cmod`, because of the scatter and the aliasing between `w` and `L` that the compiler cannot disprove. This is the dominant arithmetic kernel on the dense-factor case and remains a large share on the Laplacian cases. Auto-vectorization therefore yields a modest 6–19% end-to-end improvement. A0 (native/FMA, no vectorization) is only 1.00–1.04× over S0, so most of A1's gain is genuine vectorization rather than just `-march=native` codegen.

### 5.2 `#pragma omp simd reduction`

The pragma is the cleanest way to tell the compiler that reassociation is allowed, and the microbenchmarks show it works: pivot is 1.17×, backsub 1.17× faster than scalar. But:

* GCC already vectorizes those simple scalar reduction loops in A1, even without the pragma.
* The reduction kernels are a small fraction of numeric time compared with `cmod` and setup.
* The pragma can inhibit other optimizations and increases code size; on `lap60`/`lap80`/`lap100` it is not better than A1, and on the tridiagonal solve it is clearly worse (`0.680` vs `0.408` ms).

The lesson: **`simd reduction` is not a substitute for vectorizing the hot kernel.** It is useful for portability and for code clarity, but it does not move the needle in this solver.

### 5.3 Explicit AVX2

The explicit path wins because it attacks the actual bottleneck. The winning `cmod` kernel:

* processes two complex numbers per `__m256d`;
* loads `L` contiguously (natural for CSC);
* loads `w` as two 128-bit pairs and inserts;
* uses packed complex multiply with `vfmaddsub`-style FMA (compiled to `vfmadd`/`vfmsub`);
* stores two updated complex values as two 128-bit stores.

That is still a gather/scatter pattern, but the 128-bit paired accesses reduce the load/store count and let the packed FP units do useful work. On Zen 2 it is 1.46× faster than the scalar `cmod` in isolation.

The comparison V1 vs V2 isolates the credit: the AVX2 reductions and `cdiv` alone (V2) give roughly 1.06–1.09× on `lap80`/`lap100`, 0.98× on `lap60`, and 1.19× on `random2000`; adding the AVX2 `cmod` takes V1 to 1.20× / 1.18× / 1.46×. In other words, **most of the explicit SIMD gain is the scatter kernel, not the reductions.**

### 5.4 Why the numeric phase is still not fast

Two non-SIMD costs dominate:

1. **Setup (18–27% of the Laplacian numeric time).** `rowlist` is a `std::vector<std::vector<Entry>>` rebuilt on every factorization, plus the new flat `diagPos` copy. Allocation and pointer chasing dominate the first part of the phase. This is the same issue noted in the existing benchmark notes; SIMD cannot fix it.
2. **OpenMP barriers.** The `single` + `for` alternation imposes two barriers per column while the dominant `cmod` is serial. At 6 threads, `lap100` is 1.9× slower than at 1 thread. This is not an SIMD problem, but it makes the “parallel implementation” label misleading: the current parallelization is a pessimization for the numeric phase.

### 5.5 Limitations

* WSL2 shares the host CPU and frequency scaling; 1-thread medians are the most reliable numbers. Differences below ~5% should be treated as noise.
* 12-thread runs were excluded because barrier/SMT effects made the timings unstable (exploratory runs showed >2× additional slowdown and very large variance).
* The factor-residual check uses a probe vector and sparse matvec, not a dense `n × n` comparison for the largest cases; the dense check is covered by `SIMD_v1/build/program` for `n ≤ 5000`.
* The machine has no AVX-512, so AVX-512 gather/scatter is untested. On a CPU with `vscatterdpd`, a different `cmod` design could win by a larger margin.
* The microbenchmarks use synthetic sorted row lists. They capture the kernel cost but not every cache effect of a real elimination tree.
* The AVX2 kernels view `std::complex<double>` storage as pairs of doubles and assume the standard x86-64 two-double layout; `static_assert` checks the size, but the code is intended for GCC/Clang on x86-64, not for arbitrary ABIs.

## 6. Conclusions

1. **Explicit AVX2 is the best SIMD strategy for this solver.** It is 1.18–1.46× faster than the strict scalar baseline on `lap80`/`lap100`/`random2000`, and 10–23% faster than compiler auto-vectorization.
2. **Compiler auto-vectorization is useful but insufficient.** It vectorizes `pivot`, `backsub` and `cdiv`, giving 6–19% on `lap80`/`lap100`/`random2000` (neutral on `lap60` and tridiagonal), but it rejects `cmod`, the kernel that matters most.
3. **`#pragma omp simd reduction` alone is not the answer.** Its microkernel gains are real but small, and end-to-end it is roughly neutral versus auto-vectorization. The compiler already handles those loops.
4. **The main win is a hand-written scatter kernel.** AVX2 has no scatter; paired 128-bit loads/stores plus packed complex arithmetic are enough to beat scalar `cmod` by ~1.4–1.5×.
5. **Fix the parallel structure before adding more SIMD.** The current `single` + `for` design makes 6 threads slower than 1. Parallelizing `cmod` safely (row ownership/coloring, task DAG, or a supernodal panel) is a larger win than further ISA tuning.
6. **Remove or amortize the setup cost.** The `rowlist`/`diagPos` construction is 18–27% of the structured-case numeric time; a reusable workspace or a flat array representation would raise the ceiling for every SIMD variant.
7. **Accuracy is unaffected.** All variants remain at rounding-level residuals and pass the program's `ALL OK` checks.

### Recommended next steps

1. Fix `numericFactorization` parallelization: the `cmod` loop must be parallel or the algorithm must move to a supernodal/task formulation. Removing the two barriers per column is mandatory.
2. Replace `std::vector<std::vector<Entry>>` with a flat CSR-like row structure and reuse it across factorizations; this directly recovers 18–27% on Laplacian cases.
3. Keep the explicit AVX2 `cmod` kernel; it is the only SIMD change with a clear end-to-end payoff.
4. Use `#pragma omp simd reduction` only where it simplifies the code (backsub/pivot); do not expect it to outperform the compiler materially.
5. Re-evaluate on a machine with AVX-512 (`vscatterdpd`) or a supernodal kernel before investing in more AVX2 gather/scatter tuning.

## 7. Reproduction

```bash
cd SIMD_v1

# correctness of the SIMD kernels (scalar, pragma, AVX2, AVX2-no-cmod)
make test

# build all six benchmark variants
make variants

# full study: 3 interleaved passes, 11 repetitions, 1/2/6 threads
PASSES=3 REPEAT=11 THREADS=1,2,6 bash scripts/run_simd_bench.sh

# individual spot check
./build/bench-simd-v1 --variant v1 --cases lap100 --threads 1 --repeat 15

# full solver correctness (takes ~2 minutes because validation is dense)
make build/program && ./build/program
```

Raw data is written to `SIMD_v1/results/raw/`; aggregated data is in `SIMD_v1/results/final/`; vectorization reports and instruction counts are in `SIMD_v1/results/`.

## Appendix A — Full kernel microbenchmark table (ns/element)

### cmod

| Length | S0 | A0 | A1 | P1 | V1 | V2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.378 | 1.193 | 1.089 | 0.947 | 0.799 | 1.037 |
| 256 | 1.388 | 1.184 | 1.113 | 1.072 | 0.879 | 1.073 |
| 1024 | 1.379 | 1.854 | 1.251 | 1.228 | 0.945 | 1.249 |
| 4096 | 1.326 | 1.431 | 1.313 | 1.254 | 0.936 | 1.261 |

### cdiv

| Length | S0 | A0 | A1 | P1 | V1 | V2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.284 | 1.408 | 0.980 | 1.147 | 0.771 | 1.013 |
| 256 | 1.321 | 1.480 | 1.025 | 1.220 | 0.834 | 1.049 |
| 1024 | 1.576 | 1.608 | 1.446 | 1.562 | 1.353 | 1.352 |
| 4096 | 1.614 | 1.649 | 1.492 | 1.650 | 1.329 | 1.445 |

### pivot

| Length | S0 | A0 | A1 | P1 | V1 | V2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.739 | 0.761 | 0.658 | 0.488 | 0.540 | 0.547 |
| 256 | 0.870 | 0.866 | 0.794 | 0.724 | 0.659 | 0.653 |
| 1024 | 1.076 | 1.117 | 1.008 | 0.920 | 0.905 | 0.915 |
| 4096 | 4.416 | 4.407 | 4.604 | 4.494 | 4.651 | 4.610 |

### backsub

| Length | S0 | A0 | A1 | P1 | V1 | V2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.835 | 0.818 | 0.803 | 0.644 | 0.692 | 0.718 |
| 256 | 0.823 | 0.853 | 0.854 | 0.711 | 0.702 | 0.772 |
| 1024 | 0.939 | 0.958 | 0.864 | 0.803 | 0.815 | 0.821 |
| 4096 | 0.973 | 0.978 | 0.911 | 0.850 | 0.881 | 0.858 |

### forward

| Length | S0 | A0 | A1 | P1 | V1 | V2 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.695 | 1.438 | 1.022 | 1.204 | 1.244 | 1.145 |
| 256 | 1.726 | 1.499 | 1.066 | 1.195 | 1.182 | 1.216 |
| 1024 | 1.729 | 1.735 | 1.212 | 1.276 | 1.222 | 1.274 |
| 4096 | 1.716 | 1.740 | 1.219 | 1.375 | 1.270 | 1.272 |

## Appendix B — Raw artifacts

| File | Description |
|---|---|
| `SIMD_v1/results/final/simd_results.csv` | aggregated medians for all cases/threads/variants and microbenchmarks |
| `SIMD_v1/results/final/summary.md` | generated Markdown tables used above |
| `SIMD_v1/results/raw/*-pass*.csv` | per-pass raw measurements (generated by the run script; ignored by git) |
| `SIMD_v1/results/vec-a1.txt`, `vec-p1.txt`, `vec-v1.txt` | GCC `-fopt-info-vec-all` reports (generated by the run script; ignored by git) |
| `SIMD_v1/results/instr-*.txt` | `objdump` instruction counts |
| `SIMD_v1/results/environment.txt` | machine/compiler/ISA snapshot |

## Appendix C — CSV data dictionary

`SIMD_v1/results/final/simd_results.csv` has one row per aggregated measurement:

| Column | Meaning |
|---|---|
| `kind` | `case` (solver run) or `micro` (kernel microbenchmark) |
| `case` | matrix case name for `kind=case` |
| `kernel` | `cmod`, `cdiv`, `pivot`, `backsub` or `forward` for `kind=micro` |
| `variant` | `s0`, `a0`, `a1`, `p1`, `v1`, `v2` |
| `threads` | OpenMP thread count for solver runs |
| `n` | matrix dimension |
| `length` | synthetic kernel length for microbenchmarks |
| `nnzA`, `nnzL` | nonzeros in `A` and `L` (including the diagonal) |
| `numeric_ms` | `numericFactorization` median wall time |
| `numeric_iqr_ms` | interquartile range across repetitions |
| `solve_ms` | `solve` median wall time |
| `flops` | estimated numeric flops |
| `gflops` | `flops / numeric_ms` |
| `factor_residual` | relative `||PAP^H z - L L^H z||∞` |
| `solve_residual` | relative `||b - A x||∞` |
| `ns_per_element` | microbenchmark cost per touched element |
| `checksum` | microbenchmark sink to prevent dead-code elimination |
| `setup_ms` | median row-list + `diagPos` setup time inside `numericFactorization` |



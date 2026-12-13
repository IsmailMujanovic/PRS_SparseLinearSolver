# SIMD comparison — short version

**Question:** Is compiler auto-vectorization or explicit SIMD reduction better for the OpenMP sparse Cholesky solver?

**Answer:** Explicit AVX2 wins. Most of the win comes from vectorizing the `cmod` scatter kernel, not from `#pragma omp simd reduction`.

Full details: [`simd-comparison.md`](simd-comparison.md)  
Code: [`SIMD_v1/`](../SIMD_v1/)

## Setup

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 3600 (Zen 2, AVX2/FMA, no AVX-512) |
| Compiler | GCC 13.3, WSL2 Ubuntu 24.04 |
| Measurement | median of 3 passes × 11 repetitions |
| Ordering | AMD, excluded from the numeric timer |

| Variant | Build | Meaning |
|---|---|---|
| **S0** | `-O2`, vectorization off | scalar baseline |
| **A1** | `-O3 -march=native -ftree-vectorize` | compiler auto-vectorization |
| **P1** | A1 + `#pragma omp simd reduction` | explicit SIMD reduction |
| **V1** | A1 + AVX2 intrinsics, vectorized `cmod` | full explicit SIMD |
| **V2** | A1 + AVX2 reductions/`cdiv`, scalar `cmod` | isolates the `cmod` contribution |

`A0` (native/FMA without vectorization) is omitted here; it is only 1.00–1.04× faster than S0.

## Results

### Numeric phase, 1 thread

Milliseconds; speedup vs S0 in parentheses.

| Case | S0 | A1 auto | P1 pragma | V1 AVX2 | V2 AVX2, no `cmod` |
|---|---:|---:|---:|---:|---:|
| `lap60` | 4.185 | 4.275 (0.98×) | 4.194 (1.00×) | **3.897 (1.07×)** | 4.285 (0.98×) |
| `lap80` | 9.800 | 9.169 (1.07×) | 9.826 (1.00×) | **8.147 (1.20×)** | 9.254 (1.06×) |
| `lap100` | 17.716 | 16.635 (1.06×) | 17.199 (1.03×) | **14.981 (1.18×)** | 16.240 (1.09×) |
| `random2000` | 773.356 | 650.146 (1.19×) | 695.913 (1.11×) | **528.612 (1.46×)** | 649.707 (1.19×) |
| `tridiag20000` | 10.085 | 9.947 (1.01×) | 10.019 (1.01×) | **9.923 (1.02×)** | 10.063 (1.00×) |

* Auto-vectorization helps: **6–19%** on `lap80`/`lap100`/`random2000`.
* The pragma is roughly neutral: **0–11%** over scalar, and no better than auto-vectorization.
* AVX2 gives **1.18–1.46×** on `lap80`/`lap100`/`random2000` and is **10–23%** faster than auto-vectorization there.
* Removing the AVX2 `cmod` (`V2`) removes most of the gain, especially on `random2000` (1.19× vs 1.46×).

### Key kernels

Nanoseconds per element, length 1024. Lower is better.

| Kernel | S0 | A1 | P1 | V1 | Best |
|---|---:|---:|---:|---:|---|
| `cmod` | 1.379 | 1.251 | 1.228 | **0.945** | V1, 1.46× |
| `cdiv` | 1.576 | 1.446 | 1.562 | **1.353** | V1, 1.16× |
| `pivot` | 1.076 | 1.008 | **0.920** | 0.905 | V1, 1.19× |
| `backsub` | 0.939 | 0.864 | **0.803** | 0.815 | P1, 1.17× |

`cmod` is the only kernel where explicit code clearly beats the compiler by a large margin.

### Thread scaling

Numeric milliseconds. The existing OpenMP structure makes the numeric phase **slower** with more threads.

| Case | Variant | 1 thread | 2 threads | 6 threads |
|---|---|---:|---:|---:|
| `lap100` | S0 | 17.716 | 19.271 | 33.696 |
| `lap100` | V1 | 14.981 | 16.201 | 31.855 |
| `random2000` | S0 | 773.356 | 809.780 | 930.783 |
| `random2000` | V1 | 528.612 | 555.859 | 655.490 |

### Accuracy

Maximum relative factor residual: `9.8e-16`. Maximum relative solve residual: `4.5e-16`.  
`SIMD_v1/build/program` prints `ALL OK`.

## Why

1. **`cmod` decides the result.** It updates `w[row[idx]]` at scattered rows. AVX2 has no scatter, and GCC refuses to vectorize the loop.
2. **Explicit AVX2 handles it with packed math.** Two complex values per vector, two 128-bit `w` loads and two 128-bit stores. No hardware gather; on Zen 2 the paired loads/stores are faster.
3. **The reduction pragma is too small a lever.** GCC already vectorizes `pivot`/`backsub`/`cdiv` in A1; those kernels are a small share of numeric time.
4. **Setup and barriers cap the result.** Row-list setup is 18–27% of the Laplacian numeric time. `single` + `for` imposes two barriers per column while `cmod` is serial.

## Verdict

Use **V1-style AVX2 for `cmod`**. Keep compiler auto-vectorization for the simple loops. Do not expect `#pragma omp simd reduction` to provide a large end-to-end gain.

The next two changes matter more than more SIMD tuning:

1. Fix the OpenMP `cmod` parallelization and remove the per-column barriers.
2. Remove or amortize the `rowlist`/`diagPos` setup cost.

## Reproduce

```bash
cd SIMD_v1
make test
make variants
PASSES=3 REPEAT=11 THREADS=1,2,6 bash scripts/run_simd_bench.sh
```

# Eigen benchmark

This benchmark compares the project solver with two Eigen CPU implementations:

- **Eigen serial:** `Eigen::SimplicialLLT` with AMD ordering (`<Eigen/Sparse>`, `<Eigen/SparseCholesky>`).
- **Eigen parallel:** `Eigen::PardisoLLT` with Intel MKL (`<Eigen/PardisoSupport>`).

The project solver is compiled from the tree that contains the benchmark target:

- the root `Makefile` builds the serial `src/` solver;
- `OpenMP_v1/Makefile` builds the OpenMP tree.

Both binaries use the same `benchmark/bench_eigen.cpp` and `benchmark/eigen_adapter.cpp`, so matrix generation, phase boundaries, repetitions, and accuracy checks are identical.

## Prerequisites

Eigen 3.4.0 is header-only. Clone it once:

```bash
git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git third_party/eigen
```

For the parallel Eigen reference, install MKL. On Ubuntu:

```bash
sudo apt update
sudo apt install intel-mkl
```

The build looks for `mkl_pardiso.h` in `/usr/include/mkl` and for
`libmkl_intel_lp64`, `libmkl_gnu_thread`, and `libmkl_core`. Override
`MKL_INCLUDE` and `MKL_LIBS` if MKL is installed elsewhere. If MKL is not
found, the benchmark still builds and runs only the serial Eigen reference.

## Build and run

Root serial solver:

```bash
make bench-eigen EIGEN_INCLUDE=third_party/eigen
./benchmark/run-eigen.sh --repeat 3 --threads 1,6,12 --detailed
```

OpenMP tree:

```bash
cd OpenMP_v1
make bench-eigen EIGEN_INCLUDE=../third_party/eigen
./benchmark/run-eigen.sh --repeat 3 --threads 1,6,12 --detailed
```

`--threads` accepts a comma-separated list. It controls the OpenMP thread count
for the project solver and the MKL thread count for Pardiso. `1` is always
included in the report when it is present in the list. Use
`--only ours|eigen-simplicial|eigen-pardiso` to isolate one solver, and
`--no-default` to skip the built-in small cases when measuring one matrix.

Typical full run:

```bash
./benchmark/run-eigen.sh \
  --repeat 3 \
  --large \
  --grid 50 --grid 60 --grid 80 --grid 100 --grid 120 \
  --random 5000:0.02:2 \
  --threads 1,6,12 \
  --detailed \
  --csv build/benchmark-eigen.csv
```

## Output

The simple table prints, for each matrix and thread count:

- project `ours` time;
- Eigen `SimplicialLLT` time;
- Eigen `PardisoLLT` time when MKL is available;
- ratios `ours / Eigen LLT` and `ours / Pardiso`.

The detailed output adds:

- all solver/thread runs with `nnz(L)`, fill ratio, residual, and info;
- thread-scaling table for the project solver and Pardiso;
- ordering-quality table (project AMD and Eigen AMD through both symbolic codes);
- diagnosis and same-ordering numeric comparison.

The CSV is written in long form:

```text
matrix,n,nnz_a,threads,solver,phase,ms,nnz_factor,factor_mib,flops,relative_residual,forward_error,info
```

Pardiso's `analysis` row contains ordering and symbolic factorization together,
because MKL Pardiso does not expose them separately.

## Notes

- `SimplicialLLT` is serial. Comparing it with a multi-threaded project run is
  not an apples-to-apples parallel comparison; use Pardiso for the parallel
  reference.
- Pardiso uses Metis ordering and a supernodal BLAS3 kernel, so its numeric
  phase is algorithmically different from the project's simplicial Cholesky.
- The benchmark forces `MKL_THREADING_LAYER=GNU` in the launcher to avoid
  mixing GNU OpenMP and Intel OpenMP runtimes.
- Eigen and MKL are external dependencies and are not vendored in the
  repository. `third_party/` is ignored by Git.

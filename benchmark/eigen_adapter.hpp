#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "matrix.hpp"

enum class EigenSolver {
    SimplicialLLT,
    PardisoLLT
};

struct EigenPhaseTimes {
    double ordering = 0.0;
    double analysis = 0.0;
    double permute = 0.0;
    double symbolic = 0.0;
    double numeric = 0.0;
    double solve = 0.0;
    double total = 0.0;
};

struct EigenOptions {
    EigenSolver solver = EigenSolver::SimplicialLLT;
    int threads = 1;
    // Optional ordering for SimplicialLLT, in the project's convention:
    // permutation[new_index] = old_index.
    const std::vector<std::size_t>* permutation = nullptr;
};

struct EigenResult {
    std::vector<Complex> solution;
    EigenPhaseTimes times;
    std::size_t nnz_factor = 0;
    double factor_values_bytes = 0.0;
    double flops = 0.0;
    double mflops_reported = 0.0;
    int info = 0;
    bool ok = false;
    std::string message;
};

struct EigenOrderingResult {
    // permutation[new_index] = old_index
    std::vector<std::size_t> permutation;
    double seconds = 0.0;
};

EigenOrderingResult eigenAmdOrdering(const Matrix& A);

// Symbolic work under a supplied permutation, used for ordering cross-checks.
EigenResult eigenFillUnderOrdering(const Matrix& A, const std::vector<std::size_t>& permutation);

EigenResult runEigen(const Matrix& A, const std::vector<Complex>& b, const EigenOptions& options);

#include "eigen_adapter.hpp"

#include <Eigen/OrderingMethods>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#ifdef PRS_HAVE_MKL
#include <Eigen/PardisoSupport>
#include <mkl_service.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

using EigenSparse = Eigen::SparseMatrix<Complex, Eigen::ColMajor, int>;
using EigenPermutation = Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>;
using EigenVector = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;

double elapsed(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

EigenSparse toEigenLower(const Matrix& A) {
    std::vector<Eigen::Triplet<Complex, int>> triplets;
    triplets.reserve(A.values.size() / 2 + A.n);

    for (std::size_t column = 0; column < A.n; column++) {
        for (std::size_t index = A.col_ptr[column]; index < A.col_ptr[column + 1]; index++) {
            const std::size_t row = A.row_indices[index];
            if (row < column) {
                continue;
            }
            triplets.emplace_back(static_cast<int>(row), static_cast<int>(column), A.values[index]);
        }
    }

    EigenSparse matrix(static_cast<int>(A.n), static_cast<int>(A.n));
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    matrix.makeCompressed();
    return matrix;
}

EigenVector toEigenVector(const std::vector<Complex>& values) {
    EigenVector vector(static_cast<Eigen::Index>(values.size()));
    for (std::size_t i = 0; i < values.size(); i++) {
        vector[static_cast<Eigen::Index>(i)] = values[i];
    }
    return vector;
}

std::vector<Complex> toStdVector(const EigenVector& values) {
    std::vector<Complex> result(static_cast<std::size_t>(values.size()));
    for (Eigen::Index i = 0; i < values.size(); i++) {
        result[static_cast<std::size_t>(i)] = values[i];
    }
    return result;
}

EigenPermutation makePermutation(const std::vector<std::size_t>& permutation, std::size_t n) {
    if (permutation.size() != n) {
        throw std::runtime_error("invalid permutation size");
    }
    EigenPermutation result(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; i++) {
        result.indices()[static_cast<Eigen::Index>(i)] = static_cast<int>(permutation[i]);
    }
    return result;
}

std::vector<std::size_t> toStdPermutation(const EigenPermutation& permutation) {
    std::vector<std::size_t> result(static_cast<std::size_t>(permutation.size()));
    for (Eigen::Index i = 0; i < permutation.size(); i++) {
        result[static_cast<std::size_t>(i)] = static_cast<std::size_t>(permutation.indices()[i]);
    }
    return result;
}

// Same flop model as the project solver benchmark: complex multiply-add is
// counted as four real multiplications and four real additions.
double estimateFlops(std::size_t n, const int* col_ptr, const int* row_indices) {
    std::vector<std::vector<std::pair<int, int>>> row_lists(n);
    std::size_t off_diagonal = 0;

    for (int column = 0; column < static_cast<int>(n); column++) {
        for (int index = col_ptr[column]; index < col_ptr[column + 1]; index++) {
            const int row = row_indices[index];
            if (row == column) {
                continue;
            }
            row_lists[static_cast<std::size_t>(row)].push_back({column, index});
            off_diagonal++;
        }
    }

    std::size_t complex_multiply_adds = 0;
    for (int column = 0; column < static_cast<int>(n); column++) {
        for (const auto& entry : row_lists[static_cast<std::size_t>(column)]) {
            complex_multiply_adds += static_cast<std::size_t>(col_ptr[entry.first + 1] - entry.second - 1);
        }
    }

    return 8.0 * static_cast<double>(complex_multiply_adds) + 3.0 * static_cast<double>(off_diagonal) +
           6.0 * static_cast<double>(n);
}

// Uses the same internal path as Eigen's SimplicialLLT::compute(), but lets the
// benchmark time the symbolic and numeric phases separately.
class ProbeSimplicialLLT
    : public Eigen::SimplicialLLT<EigenSparse, Eigen::Lower, Eigen::NaturalOrdering<int>> {
public:
    using Base = Eigen::SimplicialLLT<EigenSparse, Eigen::Lower, Eigen::NaturalOrdering<int>>;
    using CholMatrixType = EigenSparse;
    using Base::m_matrix;
    using Base::m_P;
    using Base::m_Pinv;

    // Eigen stores m_Pinv in the project's new->old convention and m_P as
    // its inverse (old->new). twistedBy() uses m_P.
    void setProjectPermutation(const EigenPermutation& permutation) {
        m_Pinv = permutation;
        m_P = permutation.inverse();
    }

    void analyzePreordered(const CholMatrixType& matrix) {
        this->analyzePattern_preordered(matrix, false);
    }

    void factorizePreordered(const CholMatrixType& matrix) {
        this->template factorize_preordered<false>(matrix);
    }

    std::size_t factorNonzeros() const {
        return static_cast<std::size_t>(m_matrix.nonZeros());
    }

    const CholMatrixType& factorMatrix() const {
        return m_matrix;
    }

    bool succeeded() const {
        return this->m_info == Eigen::Success;
    }
};

EigenResult finishSimplicialResult(const ProbeSimplicialLLT& solver, const EigenVector& solution,
                                   const EigenPhaseTimes& times) {
    EigenResult result;
    result.solution = toStdVector(solution);
    result.times = times;
    result.nnz_factor = solver.factorNonzeros();
    result.factor_values_bytes = static_cast<double>(result.nnz_factor) * sizeof(Complex);
    result.flops = estimateFlops(static_cast<std::size_t>(solver.factorMatrix().rows()),
                                 solver.factorMatrix().outerIndexPtr(),
                                 solver.factorMatrix().innerIndexPtr());
    result.info = solver.succeeded() ? 0 : 1;
    result.ok = solver.succeeded();
    if (!result.ok) {
        result.message = "Eigen SimplicialLLT reported a numerical issue";
    }
    return result;
}

EigenResult runSimplicial(const EigenSparse& matrix, const EigenVector& rhs, const EigenOptions& options) {
    const std::size_t n = static_cast<std::size_t>(matrix.rows());

    EigenPermutation projectPermutation;
    double ordering_seconds = 0.0;

    if (options.permutation != nullptr) {
        projectPermutation = makePermutation(*options.permutation, n);
    } else {
        auto start = std::chrono::steady_clock::now();
        Eigen::AMDOrdering<int> ordering;
        ordering(matrix.selfadjointView<Eigen::Lower>(), projectPermutation);
        ordering_seconds = elapsed(start);
    }

    const EigenPermutation twist = projectPermutation.inverse();
    EigenSparse permuted(static_cast<int>(n), static_cast<int>(n));
    auto permute_start = std::chrono::steady_clock::now();
    permuted.selfadjointView<Eigen::Upper>() =
        matrix.selfadjointView<Eigen::Lower>().twistedBy(twist);
    const double permute_seconds = elapsed(permute_start);

    ProbeSimplicialLLT solver;
    solver.setProjectPermutation(projectPermutation);

    auto symbolic_start = std::chrono::steady_clock::now();
    solver.analyzePreordered(permuted);
    const double symbolic_seconds = elapsed(symbolic_start);

    auto numeric_start = std::chrono::steady_clock::now();
    solver.factorizePreordered(permuted);
    const double numeric_seconds = elapsed(numeric_start);

    auto solve_start = std::chrono::steady_clock::now();
    const EigenVector solution = solver.solve(rhs);
    const double solve_seconds = elapsed(solve_start);

    EigenPhaseTimes times;
    times.ordering = ordering_seconds;
    times.permute = permute_seconds;
    times.symbolic = permute_seconds + symbolic_seconds;
    times.numeric = numeric_seconds;
    times.solve = solve_seconds;
    times.total = times.ordering + times.symbolic + times.numeric + times.solve;

    return finishSimplicialResult(solver, solution, times);
}

#ifdef PRS_HAVE_MKL
EigenResult runPardiso(const EigenSparse& matrix, const EigenVector& rhs, const EigenOptions& options) {
    if (options.permutation != nullptr) {
        throw std::runtime_error("PardisoLLT does not accept the project permutation in this adapter");
    }
    const int previousThreads =
        options.threads > 0 ? mkl_set_num_threads_local(options.threads) : 0;
    mkl_set_dynamic(0);

    Eigen::PardisoLLT<EigenSparse, Eigen::Lower> solver;

    auto analysis_start = std::chrono::steady_clock::now();
    solver.analyzePattern(matrix);
    const double analysis_seconds = elapsed(analysis_start);

    auto numeric_start = std::chrono::steady_clock::now();
    solver.factorize(matrix);
    const double numeric_seconds = elapsed(numeric_start);

    auto solve_start = std::chrono::steady_clock::now();
    const EigenVector solution = solver.solve(rhs);
    const double solve_seconds = elapsed(solve_start);

    EigenPhaseTimes times;
    times.analysis = analysis_seconds;
    times.numeric = numeric_seconds;
    times.solve = solve_seconds;
    times.total = times.analysis + times.numeric + times.solve;

    EigenResult result;
    result.solution = toStdVector(solution);
    result.times = times;
    result.mflops_reported = static_cast<double>(solver.pardisoParameterArray()[18]);
    result.flops = result.mflops_reported * 1e6;
    const int nnz = static_cast<int>(solver.pardisoParameterArray()[17]);
    if (nnz > 0) {
        result.nnz_factor = static_cast<std::size_t>(nnz);
        result.factor_values_bytes = static_cast<double>(result.nnz_factor) * sizeof(Complex);
    }
    result.info = (solver.info() == Eigen::Success) ? 0 : 1;
    result.ok = result.info == 0;
    if (!result.ok) {
        result.message = "Eigen PardisoLLT reported a numerical issue";
    }
    if (options.threads > 0) {
        mkl_set_num_threads_local(previousThreads);
    }
    return result;
}
#endif

} // namespace

EigenOrderingResult eigenAmdOrdering(const Matrix& A) {
    EigenSparse matrix = toEigenLower(A);
    EigenPermutation permutation;

    auto start = std::chrono::steady_clock::now();
    Eigen::AMDOrdering<int> ordering;
    ordering(matrix.selfadjointView<Eigen::Lower>(), permutation);
    const double seconds = elapsed(start);

    EigenOrderingResult result;
    result.permutation = toStdPermutation(permutation);
    result.seconds = seconds;
    return result;
}

EigenResult eigenFillUnderOrdering(const Matrix& A, const std::vector<std::size_t>& permutation) {
    EigenSparse matrix = toEigenLower(A);
    const std::size_t n = static_cast<std::size_t>(matrix.rows());
    EigenPermutation projectPermutation = makePermutation(permutation, n);
    const EigenPermutation twist = projectPermutation.inverse();

    EigenSparse permuted(static_cast<int>(n), static_cast<int>(n));
    auto permute_start = std::chrono::steady_clock::now();
    permuted.selfadjointView<Eigen::Upper>() =
        matrix.selfadjointView<Eigen::Lower>().twistedBy(twist);
    const double permute_seconds = elapsed(permute_start);

    ProbeSimplicialLLT solver;
    solver.setProjectPermutation(projectPermutation);
    auto symbolic_start = std::chrono::steady_clock::now();
    solver.analyzePreordered(permuted);
    const double symbolic_seconds = elapsed(symbolic_start);

    EigenResult result;
    result.times.permute = permute_seconds;
    result.times.symbolic = permute_seconds + symbolic_seconds;
    result.times.total = result.times.symbolic;
    result.nnz_factor = solver.factorNonzeros();
    result.factor_values_bytes = static_cast<double>(result.nnz_factor) * sizeof(Complex);
    result.ok = true;
    return result;
}

EigenResult runEigen(const Matrix& A, const std::vector<Complex>& b, const EigenOptions& options) {
    EigenSparse matrix = toEigenLower(A);
    EigenVector rhs = toEigenVector(b);

    if (options.solver == EigenSolver::SimplicialLLT) {
        return runSimplicial(matrix, rhs, options);
    }

#ifdef PRS_HAVE_MKL
    if (options.solver == EigenSolver::PardisoLLT) {
        return runPardiso(matrix, rhs, options);
    }
#endif

    throw std::runtime_error("Eigen PardisoLLT is not available because MKL was not found at build time");
}

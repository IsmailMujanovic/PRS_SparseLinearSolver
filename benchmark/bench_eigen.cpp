#include "eigen_adapter.hpp"
#include "generators.hpp"
#include "matrix.hpp"
#include "amd.hpp"
#include "numeric.hpp"
#include "permute.hpp"
#include "symbolic.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cctype>

namespace {

struct PhaseTimes {
    double ordering = 0.0;
    double symbolic = 0.0;
    double numeric = 0.0;
    double solve = 0.0;
    double total = 0.0;
};

struct OurResult {
    PhaseTimes times;
    double permute = 0.0;
    std::vector<Complex> solution;
    std::vector<std::size_t> permutation;
    std::size_t nnz_factor = 0;
    double factor_values_bytes = 0.0;
    double flops = 0.0;
};

struct Accuracy {
    double relative_residual = 0.0;
    double forward_error = 0.0;
};

struct MatrixCase {
    std::string name;
    Matrix matrix;
};

struct RandomCaseSpec {
    int n = 0;
    double density = 0.0;
    unsigned seed = 0;
};

struct Config {
    int repeat = 3;
    bool large = false;
    bool detailed = false;
    bool pardiso = true;
    bool noDefaultCases = false;
    std::string only = "all";
    std::string csv;
    std::vector<int> grids;
    std::vector<RandomCaseSpec> randomCases;
    std::vector<std::string> matrixFiles;
    std::vector<int> threads{1};
};

struct EigenRun {
    EigenResult result;
    Accuracy accuracy;
};

struct ModeRun {
    std::string label;
    int threads = 1;
    PhaseTimes times;
    std::size_t nnz_factor = 0;
    double factor_values_bytes = 0.0;
    double flops = 0.0;
    double mflops_reported = 0.0;
    Accuracy accuracy;
    int info = 0;
    bool combined_analysis = false;
};

struct FillResult {
    std::size_t nnz_factor = 0;
    double seconds = 0.0;
};

double elapsed(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) {
        return values[middle];
    }
    return 0.5 * (values[middle - 1] + values[middle]);
}

PhaseTimes medianPhases(const std::vector<PhaseTimes>& runs) {
    PhaseTimes result;
    std::vector<double> ordering;
    std::vector<double> symbolic;
    std::vector<double> numeric;
    std::vector<double> solve;
    std::vector<double> total;
    for (const auto& run : runs) {
        ordering.push_back(run.ordering);
        symbolic.push_back(run.symbolic);
        numeric.push_back(run.numeric);
        solve.push_back(run.solve);
        total.push_back(run.total);
    }
    result.ordering = median(ordering);
    result.symbolic = median(symbolic);
    result.numeric = median(numeric);
    result.solve = median(solve);
    result.total = median(total);
    return result;
}

EigenPhaseTimes medianEigenPhases(const std::vector<EigenPhaseTimes>& runs) {
    EigenPhaseTimes result;
    std::vector<double> ordering;
    std::vector<double> analysis;
    std::vector<double> permute;
    std::vector<double> symbolic;
    std::vector<double> numeric;
    std::vector<double> solve;
    std::vector<double> total;
    for (const auto& run : runs) {
        ordering.push_back(run.ordering);
        analysis.push_back(run.analysis);
        permute.push_back(run.permute);
        symbolic.push_back(run.symbolic);
        numeric.push_back(run.numeric);
        solve.push_back(run.solve);
        total.push_back(run.total);
    }
    result.ordering = median(ordering);
    result.analysis = median(analysis);
    result.permute = median(permute);
    result.symbolic = median(symbolic);
    result.numeric = median(numeric);
    result.solve = median(solve);
    result.total = median(total);
    return result;
}

std::vector<Complex> makeKnownSolution(std::size_t n) {
    std::vector<Complex> solution(n);
    for (std::size_t i = 0; i < n; i++) {
        solution[i] = Complex(static_cast<double>(i) + 1.0, 0.5 * static_cast<double>(i) - 1.0);
    }
    return solution;
}

std::vector<Complex> makeRightHandSide(const Matrix& A, const std::vector<Complex>& known) {
    std::vector<Complex> b(A.n, Complex(0.0, 0.0));
    for (std::size_t column = 0; column < A.n; column++) {
        for (std::size_t index = A.col_ptr[column]; index < A.col_ptr[column + 1]; index++) {
            b[A.row_indices[index]] += A.values[index] * known[column];
        }
    }
    return b;
}

double vectorInfinityNorm(const std::vector<Complex>& values) {
    double norm = 0.0;
    for (const auto& value : values) {
        norm = std::max(norm, std::abs(value));
    }
    return norm;
}

double matrixInfinityNorm(const Matrix& A) {
    std::vector<double> rowSums(A.n, 0.0);
    for (std::size_t column = 0; column < A.n; column++) {
        for (std::size_t index = A.col_ptr[column]; index < A.col_ptr[column + 1]; index++) {
            rowSums[A.row_indices[index]] += std::abs(A.values[index]);
        }
    }
    return *std::max_element(rowSums.begin(), rowSums.end());
}

Accuracy measureAccuracy(const Matrix& A, const std::vector<Complex>& b, const std::vector<Complex>& known,
                         const std::vector<Complex>& solution) {
    std::vector<Complex> residual = b;
    for (std::size_t column = 0; column < A.n; column++) {
        for (std::size_t index = A.col_ptr[column]; index < A.col_ptr[column + 1]; index++) {
            residual[A.row_indices[index]] -= A.values[index] * solution[column];
        }
    }

    const double denominator = matrixInfinityNorm(A) * vectorInfinityNorm(solution) + vectorInfinityNorm(b);
    Accuracy accuracy;
    accuracy.relative_residual =
        denominator > 0.0 ? vectorInfinityNorm(residual) / denominator : vectorInfinityNorm(residual);

    double forward = 0.0;
    for (std::size_t i = 0; i < A.n; i++) {
        forward = std::max(forward, std::abs(solution[i] - known[i]));
    }
    accuracy.forward_error = forward;
    return accuracy;
}

double estimateNumericFlops(const SymbolicFactorization& symbolic) {
    std::size_t n = symbolic.n;
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> rowLists(n);
    for (std::size_t column = 0; column < n; column++) {
        for (std::size_t index = symbolic.col_ptr[column]; index < symbolic.col_ptr[column + 1]; index++) {
            rowLists[symbolic.row_indices[index]].push_back({column, index});
        }
    }

    std::size_t complexMultiplyAdds = 0;
    for (std::size_t column = 0; column < n; column++) {
        for (const auto& entry : rowLists[column]) {
            complexMultiplyAdds += symbolic.col_ptr[entry.first + 1] - entry.second - 1;
        }
    }

    return 8.0 * static_cast<double>(complexMultiplyAdds) +
           3.0 * static_cast<double>(symbolic.row_indices.size()) + 6.0 * static_cast<double>(n);
}

void setOpenMpThreads(int threads) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
}

OurResult runOurOnce(const Matrix& A, const std::vector<Complex>& b) {
    OurResult result;

    auto start = std::chrono::steady_clock::now();
    auto permutation = AMD(A);
    const double ordering = elapsed(start);

    auto permutedStart = std::chrono::steady_clock::now();
    auto permuted = permute(A, permutation);
    const double permutationTime = elapsed(permutedStart);

    auto symbolicStart = std::chrono::steady_clock::now();
    auto symbolic = symbolicFactorization(permuted);
    const double symbolicTime = elapsed(symbolicStart);

    auto numericStart = std::chrono::steady_clock::now();
    auto factor = numericFactorization(permuted, symbolic);
    const double numericTime = elapsed(numericStart);

    auto solveStart = std::chrono::steady_clock::now();
    auto solution = solve(factor, permutation, b);
    const double solveTime = elapsed(solveStart);

    result.times.ordering = ordering;
    result.times.symbolic = permutationTime + symbolicTime;
    result.times.numeric = numericTime;
    result.times.solve = solveTime;
    result.times.total = ordering + result.times.symbolic + numericTime + solveTime;
    result.permute = permutationTime;
    result.permutation = std::move(permutation);
    result.solution = std::move(solution);
    result.nnz_factor = factor.lower.values.size() + A.n;
    result.factor_values_bytes = static_cast<double>(result.nnz_factor) * sizeof(Complex);
    result.flops = estimateNumericFlops(symbolic);
    return result;
}

OurResult runOurRepeated(const Matrix& A, const std::vector<Complex>& b, int repeat, int threads) {
    setOpenMpThreads(threads);
    runOurOnce(A, b);

    std::vector<PhaseTimes> runs;
    std::vector<double> permutes;
    OurResult last;
    for (int repetition = 0; repetition < repeat; repetition++) {
        last = runOurOnce(A, b);
        runs.push_back(last.times);
        permutes.push_back(last.permute);
    }
    last.times = medianPhases(runs);
    last.permute = median(permutes);
    return last;
}

EigenRun runEigenRepeated(const Matrix& A, const std::vector<Complex>& b, const std::vector<Complex>& known,
                          const EigenOptions& options, int repeat) {
    runEigen(A, b, options);

    std::vector<EigenPhaseTimes> runs;
    EigenResult last;
    for (int repetition = 0; repetition < repeat; repetition++) {
        last = runEigen(A, b, options);
        runs.push_back(last.times);
    }
    last.times = medianEigenPhases(runs);

    EigenRun result;
    result.result = std::move(last);
    result.accuracy = measureAccuracy(A, b, known, result.result.solution);
    return result;
}

FillResult fillUnderOrdering(const Matrix& A, const std::vector<std::size_t>& ordering) {
    auto start = std::chrono::steady_clock::now();
    auto permuted = permute(A, ordering);
    auto symbolic = symbolicFactorization(permuted);
    FillResult result;
    result.seconds = elapsed(start);
    result.nnz_factor = symbolic.row_indices.size() + A.n;
    return result;
}

Matrix loadCoordinateMatrix(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open matrix file: " + path);
    }
    struct Entry { std::size_t column; std::size_t row; Complex value; };
    std::vector<Entry> entries;
    std::size_t maxIndex = 0;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        std::istringstream record(line);
        long long r = 0, c = 0;
        double re = 0.0, im = 0.0;
        if (!(record >> r >> c >> re >> im)) {
            throw std::runtime_error("invalid matrix entry in " + path + ": " + line);
        }
        if (r <= 0 || c <= 0) throw std::runtime_error("matrix indices must be positive in " + path);
        const auto row = static_cast<std::size_t>(r - 1);
        const auto col = static_cast<std::size_t>(c - 1);
        maxIndex = std::max(maxIndex, std::max(row, col) + 1);
        entries.push_back({col, row, Complex(re, im)});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.column != b.column ? a.column < b.column : a.row < b.row;
    });
    Matrix matrix(maxIndex);
    for (std::size_t c = 0; c < maxIndex; c++) {
        matrix.col_ptr[c + 1] = matrix.col_ptr[c];
    }
    std::size_t i = 0;
    for (std::size_t c = 0; c < maxIndex; c++) {
        while (i < entries.size() && entries[i].column == c) {
            std::size_t j = i;
            Complex sum(0.0, 0.0);
            while (j < entries.size() && entries[j].column == c && entries[j].row == entries[i].row) {
                sum += entries[j].value;
                j++;
            }
            if (sum != Complex(0.0, 0.0)) {
                matrix.row_indices.push_back(entries[i].row);
                matrix.values.push_back(sum);
            }
            i = j;
        }
        matrix.col_ptr[c + 1] = matrix.values.size();
    }
    return matrix;
}

std::vector<MatrixCase> buildCases(const Config& config) {
    std::vector<MatrixCase> cases;
    if (!config.noDefaultCases) {
        cases.push_back({"tridiagonal-300", tridiagonalHPD(300)});
        cases.push_back({"random-60", randomHPD(60, 0.08, 1)});
        cases.push_back({"random-1000", randomHPD(1000, 0.02, 2)});
        cases.push_back({"laplacian2d-20", complexLaplacian2D(20)});
        cases.push_back({"laplacian2d-30", complexLaplacian2D(30)});
    }
    if (config.large) {
        cases.push_back({"random-900", randomHPD(900, 2.0 / 900.0, 3)});
        cases.push_back({"laplacian2d-40", complexLaplacian2D(40)});
    }
    for (int grid : config.grids) {
        if (grid < 1) {
            throw std::runtime_error("grid size must be positive");
        }
        cases.push_back({"custom-grid-" + std::to_string(grid),
                         complexLaplacian2D(static_cast<std::size_t>(grid))});
    }
    for (const auto& spec : config.randomCases) {
        if (spec.n < 1 || spec.density <= 0.0 || spec.density > 1.0) {
            throw std::runtime_error("random matrix requires n >= 1 and density in (0, 1]");
        }
        cases.push_back({"custom-random-" + std::to_string(spec.n),
                         randomHPD(static_cast<std::size_t>(spec.n), spec.density, spec.seed)});
    }
    for (const auto& path : config.matrixFiles) {
        std::string name = path;
        auto slash = name.find_last_of("/\\");
        if (slash != std::string::npos) name = name.substr(slash + 1);
        cases.push_back({name, loadCoordinateMatrix(path)});
    }
    return cases;
}

std::string formatRatio(double numerator, double denominator) {
    if (numerator == 0.0 && denominator == 0.0) {
        return "1.000";
    }
    if (denominator == 0.0) {
        return "n/a";
    }
    const double value = numerator / denominator;
    if (!std::isfinite(value)) {
        return "inf";
    }
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(3) << value;
    return stream.str();
}

std::string formatNumber(double value, int precision = 3) {
    if (!std::isfinite(value)) {
        return "inf";
    }
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(precision) << value;
    return stream.str();
}

std::string scientific(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(2) << value;
    return stream.str();
}

PhaseTimes phaseTimesFromEigen(const EigenRun& run, bool combinedAnalysis) {
    PhaseTimes times;
    if (combinedAnalysis) {
        times.ordering = 0.0;
        times.symbolic = run.result.times.analysis;
    } else {
        times.ordering = run.result.times.ordering;
        times.symbolic = run.result.times.symbolic;
    }
    times.numeric = run.result.times.numeric;
    times.solve = run.result.times.solve;
    times.total = run.result.times.total;
    return times;
}

void printSimpleTable(const std::string& name, const Matrix& A, int threads, const ModeRun& ours,
                      const ModeRun& serial, const ModeRun* pardiso) {
    std::cout << "\n" << name << "  n=" << A.n << "  nnz(A)=" << A.values.size()
              << "  threads=" << threads << "\n";
    std::cout << std::left << std::setw(24) << "Phase" << std::right << std::setw(13) << "ours (ms)"
              << std::setw(16) << "Eigen LLT (ms)";
    if (pardiso != nullptr) {
        std::cout << std::setw(19) << "Eigen Pardiso (ms)";
    }
    std::cout << std::setw(16) << "ours/LLT";
    if (pardiso != nullptr) {
        std::cout << std::setw(19) << "ours/Pardiso";
    }
    std::cout << "\n";

    auto printRow = [&](const std::string& label, double ourTime, double serialTime, double pardisoTime) {
        std::cout << std::left << std::setw(24) << label << std::right << std::setw(13)
                  << formatNumber(1000.0 * ourTime) << std::setw(16) << formatNumber(1000.0 * serialTime);
        if (pardiso != nullptr) {
            std::cout << std::setw(19) << formatNumber(1000.0 * pardisoTime);
        }
        std::cout << std::setw(16) << formatRatio(ourTime, serialTime);
        if (pardiso != nullptr) {
            std::cout << std::setw(19) << formatRatio(ourTime, pardisoTime);
        }
        std::cout << "\n";
    };

    printRow("1 Ordering", ours.times.ordering, serial.times.ordering,
             pardiso != nullptr ? pardiso->times.ordering : 0.0);
    printRow("2 Symbolic/analysis", ours.times.symbolic, serial.times.symbolic,
             pardiso != nullptr ? pardiso->times.symbolic : 0.0);
    printRow("3 Numeric factorization", ours.times.numeric, serial.times.numeric,
             pardiso != nullptr ? pardiso->times.numeric : 0.0);
    printRow("4 Triangular solution", ours.times.solve, serial.times.solve,
             pardiso != nullptr ? pardiso->times.solve : 0.0);
    printRow("Total", ours.times.total, serial.times.total,
             pardiso != nullptr ? pardiso->times.total : 0.0);

    std::cout << "  ours:    nnz(L)=" << ours.nnz_factor << ", factor="
              << formatNumber(ours.factor_values_bytes / (1024.0 * 1024.0)) << " MiB, flops="
              << formatNumber(ours.flops, 0) << ", relres=" << scientific(ours.accuracy.relative_residual)
              << "\n";
    std::cout << "  Eigen LLT: nnz(L)=" << serial.nnz_factor << ", factor="
              << formatNumber(serial.factor_values_bytes / (1024.0 * 1024.0)) << " MiB, flops="
              << formatNumber(serial.flops, 0) << ", relres="
              << scientific(serial.accuracy.relative_residual) << "\n";
    if (pardiso != nullptr) {
        std::cout << "  Pardiso:  nnz(L)=" << pardiso->nnz_factor << ", factor="
                  << formatNumber(pardiso->factor_values_bytes / (1024.0 * 1024.0)) << " MiB, Mflops="
                  << formatNumber(pardiso->mflops_reported, 1) << ", relres="
                  << scientific(pardiso->accuracy.relative_residual) << "\n";
    }
}

void printModeTable(const std::string& name, const Matrix& A, const std::vector<ModeRun>& modes) {
    std::cout << "\nAll solver runs for " << name << "  n=" << A.n << "  nnz(A)=" << A.values.size() << "\n";
    std::cout << std::left << std::setw(28) << "solver/threads" << std::right << std::setw(10) << "order"
              << std::setw(12) << "symb/anal" << std::setw(12) << "numeric" << std::setw(10) << "solve"
              << std::setw(10) << "total" << std::setw(12) << "nnz(L)" << std::setw(9) << "fill"
              << std::setw(12) << "relres" << std::setw(8) << "info" << "\n";

    for (const auto& mode : modes) {
        const double fill = static_cast<double>(mode.nnz_factor) /
                            static_cast<double>(A.values.size());
        std::cout << std::left << std::setw(28) << (mode.label + "/" + std::to_string(mode.threads))
                  << std::right << std::setw(10) << formatNumber(1000.0 * mode.times.ordering)
                  << std::setw(12) << formatNumber(1000.0 * mode.times.symbolic)
                  << std::setw(12) << formatNumber(1000.0 * mode.times.numeric)
                  << std::setw(10) << formatNumber(1000.0 * mode.times.solve)
                  << std::setw(10) << formatNumber(1000.0 * mode.times.total)
                  << std::setw(12) << mode.nnz_factor << std::setw(9) << formatNumber(fill, 2)
                  << std::setw(12) << scientific(mode.accuracy.relative_residual)
                  << std::setw(8) << mode.info << "\n";
    }
}

void printScalingTable(const std::string& name, const std::vector<ModeRun>& ours,
                       const std::vector<ModeRun>& pardiso) {
    std::cout << "\nThread scaling for " << name << " (speedup vs 1 thread)\n";
    std::cout << std::left << std::setw(10) << "threads" << std::right << std::setw(14) << "ours total"
              << std::setw(14) << "ours numeric" << std::setw(14) << "ours speedup"
              << std::setw(16) << "Pardiso total" << std::setw(16) << "Pardiso num."
              << std::setw(16) << "Pardiso speedup" << "\n";

    double ourBaseTotal = 0.0;
    double pardisoBaseTotal = 0.0;
    for (const auto& run : ours) {
        if (run.threads == 1) {
            ourBaseTotal = run.times.total;
        }
    }
    for (const auto& run : pardiso) {
        if (run.threads == 1) {
            pardisoBaseTotal = run.times.total;
        }
    }

    for (std::size_t i = 0; i < ours.size(); i++) {
        const auto& our = ours[i];
        const ModeRun* par = i < pardiso.size() ? &pardiso[i] : nullptr;
        std::cout << std::left << std::setw(10) << our.threads << std::right << std::setw(14)
                  << formatNumber(1000.0 * our.times.total) << std::setw(14)
                  << formatNumber(1000.0 * our.times.numeric) << std::setw(14)
                  << formatRatio(ourBaseTotal, our.times.total);
        if (par != nullptr) {
            std::cout << std::setw(16) << formatNumber(1000.0 * par->times.total) << std::setw(16)
                      << formatNumber(1000.0 * par->times.numeric) << std::setw(16)
                      << formatRatio(pardisoBaseTotal, par->times.total);
        }
        std::cout << "\n";
    }
}

void printOrderingTable(const MatrixCase& testCase, const OurResult& ours, const EigenOrderingResult& eigenOrdering) {
    FillResult ourOur = fillUnderOrdering(testCase.matrix, ours.permutation);
    FillResult ourEigen = fillUnderOrdering(testCase.matrix, eigenOrdering.permutation);
    EigenResult eigenOur = eigenFillUnderOrdering(testCase.matrix, ours.permutation);
    EigenResult eigenEigen = eigenFillUnderOrdering(testCase.matrix, eigenOrdering.permutation);

    std::cout << "\nOrdering quality for " << testCase.name << "\n";
    std::cout << std::left << std::setw(18) << "ordering" << std::right << std::setw(12) << "time ms"
              << std::setw(18) << "our symbolic nnzL" << std::setw(20) << "Eigen symbolic nnzL"
              << "\n";
    std::cout << std::left << std::setw(18) << "our AMD" << std::right << std::setw(12)
              << formatNumber(1000.0 * ours.times.ordering) << std::setw(18) << ourOur.nnz_factor
              << std::setw(20) << eigenOur.nnz_factor << "\n";
    std::cout << std::left << std::setw(18) << "Eigen AMD" << std::right << std::setw(12)
              << formatNumber(1000.0 * eigenOrdering.seconds) << std::setw(18) << ourEigen.nnz_factor
              << std::setw(20) << eigenEigen.nnz_factor << "\n";
}

void printDiagnosis(const MatrixCase& testCase, const OurResult& ours, const ModeRun& serial,
                    const ModeRun* pardiso, const EigenRun& sameOrder) {
    const double gaps[4] = {
        ours.times.ordering - serial.times.ordering,
        ours.times.symbolic - serial.times.symbolic,
        ours.times.numeric - serial.times.numeric,
        ours.times.solve - serial.times.solve};
    const char* labels[4] = {"ordering", "symbolic", "numeric", "triangular solve"};
    int largestGap = 0;
    for (int i = 1; i < 4; i++) {
        if (gaps[i] > gaps[largestGap]) {
            largestGap = i;
        }
    }

    const double shares[4] = {ours.times.ordering, ours.times.symbolic, ours.times.numeric, ours.times.solve};
    int largestShare = 0;
    for (int i = 1; i < 4; i++) {
        if (shares[i] > shares[largestShare]) {
            largestShare = i;
        }
    }

    std::cout << "\nDiagnosis for " << testCase.name << ":\n";
    std::cout << "  largest phase gap vs Eigen LLT: " << labels[largestGap] << " ("
              << formatNumber(1000.0 * gaps[largestGap]) << " ms)\n";
    std::cout << "  largest share of our total: " << labels[largestShare] << " ("
              << formatNumber(100.0 * shares[largestShare] / ours.times.total, 1) << "%)\n";
    std::cout << "  fill: ours=" << ours.nnz_factor << ", Eigen LLT=" << serial.nnz_factor;
    if (pardiso != nullptr) {
        std::cout << ", Pardiso=" << pardiso->nnz_factor;
    }
    std::cout << "\n";
    std::cout << "  same-ordering numeric: ours=" << formatNumber(1000.0 * ours.times.numeric)
              << " ms, Eigen LLT=" << formatNumber(1000.0 * sameOrder.result.times.numeric)
              << " ms, ours/Eigen=" << formatRatio(ours.times.numeric, sameOrder.result.times.numeric)
              << "\n";
    if (pardiso != nullptr) {
        std::cout << "  Pardiso numeric/total: " << formatNumber(1000.0 * pardiso->times.numeric)
                  << " / " << formatNumber(1000.0 * pardiso->times.total) << " ms\n";
    }
}

void writeCsvRows(std::ofstream& csv, const std::string& matrix, const Matrix& A, const ModeRun& mode) {
    auto writeRow = [&](const std::string& phase, double seconds) {
        csv << matrix << ',' << A.n << ',' << A.values.size() << ',' << mode.threads << ','
            << mode.label << ',' << phase << ',' << seconds * 1000.0 << ',' << mode.nnz_factor << ','
            << mode.factor_values_bytes / (1024.0 * 1024.0) << ',' << mode.flops << ','
            << mode.accuracy.relative_residual << ',' << mode.accuracy.forward_error << ','
            << mode.info << '\n';
    };

    writeRow("1 Ordering", mode.times.ordering);
    writeRow(mode.combined_analysis ? "2 Analysis" : "2 Symbolic", mode.times.symbolic);
    writeRow("3 Numeric", mode.times.numeric);
    writeRow("4 Solve", mode.times.solve);
    writeRow("Total", mode.times.total);
}

Config parseArguments(int argc, char** argv) {
    Config config;
    for (int i = 1; i < argc; i++) {
        std::string argument = argv[i];
        if (argument == "--repeat") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--repeat requires a value");
            }
            config.repeat = std::stoi(argv[++i]);
            if (config.repeat < 1) {
                throw std::runtime_error("--repeat must be at least 1");
            }
        } else if (argument == "--large") {
            config.large = true;
        } else if (argument == "--detailed") {
            config.detailed = true;
        } else if (argument == "--simple") {
            config.detailed = false;
        } else if (argument == "--no-pardiso") {
            config.pardiso = false;
        } else if (argument == "--no-default") {
            config.noDefaultCases = true;
        } else if (argument == "--only") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--only requires all|ours|eigen-simplicial|eigen-pardiso");
            }
            config.only = argv[++i];
            if (config.only != "all" && config.only != "ours" &&
                config.only != "eigen-simplicial" && config.only != "eigen-pardiso") {
                throw std::runtime_error("invalid --only value");
            }
        } else if (argument == "--csv") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--csv requires a path");
            }
            config.csv = argv[++i];
        } else if (argument == "--matrix-file") {
            if (i + 1 >= argc) throw std::runtime_error("--matrix-file requires a path");
            config.matrixFiles.push_back(argv[++i]);
        } else if (argument == "--grid") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--grid requires a value");
            }
            config.grids.push_back(std::stoi(argv[++i]));
        } else if (argument == "--threads") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--threads requires a comma-separated list");
            }
            std::string specification = argv[++i];
            config.threads.clear();
            std::size_t begin = 0;
            while (begin <= specification.size()) {
                const std::size_t end = specification.find(',', begin);
                const std::string token = specification.substr(
                    begin, end == std::string::npos ? std::string::npos : end - begin);
                if (token.empty()) {
                    throw std::runtime_error("invalid --threads list");
                }
                const int threads = std::stoi(token);
                if (threads < 1) {
                    throw std::runtime_error("thread count must be at least 1");
                }
                config.threads.push_back(threads);
                if (end == std::string::npos) {
                    break;
                }
                begin = end + 1;
            }
        } else if (argument == "--random") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--random requires N:DENSITY:SEED");
            }
            std::string specification = argv[++i];
            auto first = specification.find(':');
            auto second = specification.find(':', first == std::string::npos ? 0 : first + 1);
            if (first == std::string::npos || second == std::string::npos) {
                throw std::runtime_error("--random requires N:DENSITY:SEED");
            }
            RandomCaseSpec randomCase;
            randomCase.n = std::stoi(specification.substr(0, first));
            randomCase.density = std::stod(specification.substr(first + 1, second - first - 1));
            randomCase.seed = static_cast<unsigned>(std::stoul(specification.substr(second + 1)));
            config.randomCases.push_back(randomCase);
        } else if (argument == "--help") {
            std::cout << "usage: bench_eigen [--repeat N] [--large] [--detailed|--simple] "
                         "[--threads 1,2,6,12] [--no-pardiso] [--no-default] [--csv FILE] "
                         "[--only all|ours|eigen-simplicial|eigen-pardiso] "
                         "[--grid K] [--random N:DENSITY:SEED] [--matrix-file PATH]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + argument);
        }
    }
    return config;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Config config = parseArguments(argc, argv);
        auto cases = buildCases(config);

        std::ofstream csv;
        if (!config.csv.empty()) {
            csv.open(config.csv);
            if (!csv) {
                throw std::runtime_error("cannot open CSV output: " + config.csv);
            }
            csv << "matrix,n,nnz_a,threads,solver,phase,ms,nnz_factor,factor_mib,flops,"
                   "relative_residual,forward_error,info\n";
        }

        bool ok = true;
        for (const auto& testCase : cases) {
            try {
                const Matrix& A = testCase.matrix;
                auto known = makeKnownSolution(A.n);
                auto b = makeRightHandSide(A, known);

                const bool runOurs = config.only == "all" || config.only == "ours";
                const bool runSerial = config.only == "all" || config.only == "eigen-simplicial";
                const bool runPardiso =
                    (config.only == "all" || config.only == "eigen-pardiso") && config.pardiso;

                std::vector<OurResult> ourRuns;
                if (runOurs) {
                    ourRuns.reserve(config.threads.size());
                    for (int threads : config.threads) {
                        ourRuns.push_back(runOurRepeated(A, b, config.repeat, threads));
                    }
                }

                EigenRun serial;
                bool hasSerial = false;
                if (runSerial) {
                    EigenOptions serialOptions;
                    serialOptions.solver = EigenSolver::SimplicialLLT;
                    serialOptions.threads = 1;
                    serial = runEigenRepeated(A, b, known, serialOptions, config.repeat);
                    hasSerial = true;
                }

                EigenRun sameOrder;
                bool hasSameOrder = false;
                if (config.detailed && runOurs && hasSerial) {
                    EigenOptions sameOrderOptions;
                    sameOrderOptions.solver = EigenSolver::SimplicialLLT;
                    sameOrderOptions.threads = 1;
                    sameOrderOptions.permutation = &ourRuns.front().permutation;
                    sameOrder = runEigenRepeated(A, b, known, sameOrderOptions, config.repeat);
                    hasSameOrder = true;
                }

                std::vector<EigenRun> pardisoRuns;
                /* Pardiso is guarded by the compile definition because the adapter
                   intentionally fails at runtime when MKL is not available. */
#ifdef PRS_HAVE_MKL
                if (runPardiso) {
                    pardisoRuns.reserve(config.threads.size());
                    for (int threads : config.threads) {
                        EigenOptions options;
                        options.solver = EigenSolver::PardisoLLT;
                        options.threads = threads;
                        pardisoRuns.push_back(runEigenRepeated(A, b, known, options, config.repeat));
                    }
                }
#else
                (void)runPardiso;
#endif

                std::vector<ModeRun> modes;
                for (std::size_t i = 0; i < ourRuns.size(); i++) {
                    const auto& run = ourRuns[i];
                    ModeRun mode;
                    mode.label = "ours";
                    mode.threads = config.threads[i];
                    mode.times = run.times;
                    mode.nnz_factor = run.nnz_factor;
                    mode.factor_values_bytes = run.factor_values_bytes;
                    mode.flops = run.flops;
                    mode.accuracy = measureAccuracy(A, b, known, run.solution);
                    mode.info = 0;
                    modes.push_back(mode);
                }

                if (hasSerial) {
                    ModeRun mode;
                    mode.label = "eigen-simplicial";
                    mode.threads = 1;
                    mode.times = phaseTimesFromEigen(serial, false);
                    mode.nnz_factor = serial.result.nnz_factor;
                    mode.factor_values_bytes = serial.result.factor_values_bytes;
                    mode.flops = serial.result.flops;
                    mode.accuracy = serial.accuracy;
                    mode.info = serial.result.info;
                    modes.push_back(mode);
                }

                if (hasSameOrder) {
                    ModeRun mode;
                    mode.label = "eigen-simplicial-our-order";
                    mode.threads = 1;
                    mode.times = phaseTimesFromEigen(sameOrder, false);
                    mode.nnz_factor = sameOrder.result.nnz_factor;
                    mode.factor_values_bytes = sameOrder.result.factor_values_bytes;
                    mode.flops = sameOrder.result.flops;
                    mode.accuracy = sameOrder.accuracy;
                    mode.info = sameOrder.result.info;
                    modes.push_back(mode);
                }

                for (std::size_t i = 0; i < pardisoRuns.size(); i++) {
                    const auto& run = pardisoRuns[i];
                    ModeRun mode;
                    mode.label = "eigen-pardiso";
                    mode.threads = config.threads[i];
                    mode.times = phaseTimesFromEigen(run, true);
                    mode.nnz_factor = run.result.nnz_factor;
                    mode.factor_values_bytes = run.result.factor_values_bytes;
                    mode.flops = run.result.flops;
                    mode.mflops_reported = run.result.mflops_reported;
                    mode.accuracy = run.accuracy;
                    mode.info = run.result.info;
                    mode.combined_analysis = true;
                    modes.push_back(mode);
                }

                const ModeRun* serialMode = nullptr;
                const ModeRun* firstPardisoMode = nullptr;
                for (const auto& mode : modes) {
                    if (mode.label == "eigen-simplicial") {
                        serialMode = &mode;
                    } else if (mode.label == "eigen-pardiso" && firstPardisoMode == nullptr) {
                        firstPardisoMode = &mode;
                    }
                }

                if (config.detailed) {
                    printModeTable(testCase.name, A, modes);

                    if (runOurs) {
                        std::vector<ModeRun> ourModes;
                        for (std::size_t i = 0; i < ourRuns.size(); i++) {
                            ModeRun mode;
                            mode.label = "ours";
                            mode.threads = config.threads[i];
                            mode.times = ourRuns[i].times;
                            ourModes.push_back(mode);
                        }
                        std::vector<ModeRun> pardisoModes;
                        for (std::size_t i = 0; i < pardisoRuns.size(); i++) {
                            ModeRun mode;
                            mode.label = "eigen-pardiso";
                            mode.threads = config.threads[i];
                            mode.times = phaseTimesFromEigen(pardisoRuns[i], true);
                            pardisoModes.push_back(mode);
                        }
                        printScalingTable(testCase.name, ourModes, pardisoModes);

                        EigenOrderingResult eigenOrdering = eigenAmdOrdering(A);
                        printOrderingTable(testCase, ourRuns.front(), eigenOrdering);
                        if (hasSerial && hasSameOrder) {
                            printDiagnosis(testCase, ourRuns.front(), *serialMode, firstPardisoMode, sameOrder);
                        }
                    }
                } else if (runOurs && hasSerial) {
                    for (std::size_t i = 0; i < ourRuns.size(); i++) {
                        ModeRun ourMode;
                        ourMode.label = "ours";
                        ourMode.threads = config.threads[i];
                        ourMode.times = ourRuns[i].times;
                        ourMode.nnz_factor = ourRuns[i].nnz_factor;
                        ourMode.factor_values_bytes = ourRuns[i].factor_values_bytes;
                        ourMode.flops = ourRuns[i].flops;
                        ourMode.accuracy = measureAccuracy(A, b, known, ourRuns[i].solution);

                        ModeRun serialModeRun;
                        serialModeRun.label = "eigen-simplicial";
                        serialModeRun.threads = 1;
                        serialModeRun.times = phaseTimesFromEigen(serial, false);
                        serialModeRun.nnz_factor = serial.result.nnz_factor;
                        serialModeRun.factor_values_bytes = serial.result.factor_values_bytes;
                        serialModeRun.flops = serial.result.flops;
                        serialModeRun.accuracy = serial.accuracy;

                        ModeRun* pardisoMode = nullptr;
                        ModeRun pardisoStorage;
                        if (i < pardisoRuns.size()) {
                            pardisoStorage.label = "eigen-pardiso";
                            pardisoStorage.threads = config.threads[i];
                            pardisoStorage.times = phaseTimesFromEigen(pardisoRuns[i], true);
                            pardisoStorage.nnz_factor = pardisoRuns[i].result.nnz_factor;
                            pardisoStorage.factor_values_bytes = pardisoRuns[i].result.factor_values_bytes;
                            pardisoStorage.flops = pardisoRuns[i].result.flops;
                            pardisoStorage.mflops_reported = pardisoRuns[i].result.mflops_reported;
                            pardisoStorage.accuracy = pardisoRuns[i].accuracy;
                            pardisoMode = &pardisoStorage;
                        }
                        printSimpleTable(testCase.name, A, config.threads[i], ourMode, serialModeRun, pardisoMode);
                    }
                } else {
                    printModeTable(testCase.name, A, modes);
                }

                if (csv) {
                    for (const auto& mode : modes) {
                        writeCsvRows(csv, testCase.name, A, mode);
                    }
                }

                for (const auto& mode : modes) {
                    if (mode.accuracy.relative_residual > 1e-8 || mode.info != 0) {
                        ok = false;
                    }
                }
            } catch (const std::exception& error) {
                std::cout << "ERROR in " << testCase.name << ": " << error.what() << "\n";
                ok = false;
            }
            std::cout << std::flush;
        }

        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "benchmark failed: " << error.what() << "\n";
        return 1;
    }
}

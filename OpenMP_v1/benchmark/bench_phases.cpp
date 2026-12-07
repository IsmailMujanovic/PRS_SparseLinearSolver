#include "../include/amd.hpp"
#include "../include/generators.hpp"
#include "../include/matrix.hpp"
#include "../include/numeric.hpp"
#include "../include/permute.hpp"
#include "../include/prefetch.hpp"
#include "../include/symbolic.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct BenchConfig {
    int repeat = 9;
    int warmup = 1;
    int threads = 0;
    bool allPhases = false;
    bool check = true;
    std::string label = "default";
    std::string csv;
};

struct CaseSpec {
    enum class Kind {
        Grid,
        Random,
        Tridiagonal
    };

    Kind kind = Kind::Grid;
    std::size_t n = 0;
    double density = 0.0;
    unsigned seed = 0;
    std::size_t grid = 0;
};

struct PhaseTimes {
    double ordering = 0.0;
    double permutation = 0.0;
    double symbolic = 0.0;
    double numeric = 0.0;
    double solve = 0.0;
};

struct Accuracy {
    double relativeResidual = 0.0;
    double forwardError = 0.0;
};

struct CaseResult {
    PhaseTimes median;
    PhaseTimes minimum;
    std::size_t n = 0;
    std::size_t nnzA = 0;
    std::size_t nnzL = 0;
    Accuracy accuracy;
    std::uint64_t factorHash = 0;
    std::uint64_t solutionHash = 0;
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

double minimum(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    return *std::min_element(values.begin(), values.end());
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

    double denominator = matrixInfinityNorm(A) * vectorInfinityNorm(solution) + vectorInfinityNorm(b);
    Accuracy accuracy;
    accuracy.relativeResidual =
        denominator > 0.0 ? vectorInfinityNorm(residual) / denominator : vectorInfinityNorm(residual);

    double forward = 0.0;
    for (std::size_t i = 0; i < A.n; i++) {
        forward = std::max(forward, std::abs(solution[i] - known[i]));
    }
    accuracy.forwardError = forward;
    return accuracy;
}

std::uint64_t hashBytes(const void* data, std::size_t bytes,
                        std::uint64_t hash = 1469598103934665603ull) {
    const auto* bytesData = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; i++) {
        hash ^= bytesData[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

std::uint64_t hashFactor(const NumericFactor& factor) {
    std::uint64_t hash = 1469598103934665603ull;
    hash = hashBytes(factor.diag.data(), factor.diag.size() * sizeof(double), hash);
    hash = hashBytes(factor.lower.values.data(),
                     factor.lower.values.size() * sizeof(Complex), hash);
    return hash;
}

std::uint64_t hashSolution(const std::vector<Complex>& solution) {
    return hashBytes(solution.data(), solution.size() * sizeof(Complex));
}

std::string matrixName(const CaseSpec& spec) {
    std::ostringstream name;
    switch (spec.kind) {
    case CaseSpec::Kind::Grid:
        name << "grid-" << spec.grid;
        break;
    case CaseSpec::Kind::Random:
        name << "random-" << spec.n << "-" << spec.density << "-" << spec.seed;
        break;
    case CaseSpec::Kind::Tridiagonal:
        name << "tridiagonal-" << spec.n;
        break;
    }
    return name.str();
}

Matrix makeMatrix(const CaseSpec& spec) {
    switch (spec.kind) {
    case CaseSpec::Kind::Grid:
        return complexLaplacian2D(spec.grid);
    case CaseSpec::Kind::Random:
        return randomHPD(spec.n, spec.density, spec.seed);
    case CaseSpec::Kind::Tridiagonal:
        return tridiagonalHPD(spec.n);
    }
    throw std::runtime_error("Unknown matrix kind.");
}

bool parseRandomSpec(const std::string& value, CaseSpec& spec) {
    std::istringstream in(value);
    char first = 0;
    char second = 0;
    if (!(in >> spec.n >> first >> spec.density >> second >> spec.seed) ||
        first != ':' || second != ':') {
        return false;
    }
    spec.kind = CaseSpec::Kind::Random;
    return spec.n > 0 && spec.density > 0.0 && spec.density <= 1.0;
}

bool parseSize(const std::string& value, std::size_t& size) {
    std::istringstream in(value);
    return static_cast<bool>(in >> size) && size > 0;
}

bool parsePositiveInt(const std::string& value, int& number) {
    std::istringstream in(value);
    return static_cast<bool>(in >> number) && number >= 0;
}

void printUsage(const char* program) {
    std::cout
        << "Usage: " << program << " [options]\n"
        << "  --grid K                 add complex 2D Laplacian on a K x K grid (repeatable)\n"
        << "  --random N:DENSITY:SEED add random HPD matrix (repeatable)\n"
        << "  --tridiagonal N          add complex tridiagonal HPD matrix (repeatable)\n"
        << "  --repeat R               measured repetitions (default 9)\n"
        << "  --warmup W               unmeasured warm-up runs (default 1)\n"
        << "  --threads T              OpenMP threads, 0 = runtime default (default 0)\n"
        << "  --mode numeric|all       numeric-only cache test or full pipeline (default numeric)\n"
        << "  --label NAME             variant label written to output/CSV\n"
        << "  --csv FILE               append one result row per matrix to FILE\n"
        << "  --no-check               skip residual/forward error calculation\n"
        << "  --help                   show this message\n"
        << "\nDefault matrix suite: --grid 60 --grid 80 --grid 100 --grid 120\n";
}

bool parseArgs(int argc, char** argv, BenchConfig& config, std::vector<CaseSpec>& cases) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return false;
        }
        if (arg == "--grid") {
            if (++i >= argc) {
                throw std::runtime_error("--grid requires a value");
            }
            CaseSpec spec;
            spec.kind = CaseSpec::Kind::Grid;
            if (!parseSize(argv[i], spec.grid)) {
                throw std::runtime_error("invalid --grid value");
            }
            cases.push_back(spec);
        } else if (arg == "--random") {
            if (++i >= argc) {
                throw std::runtime_error("--random requires a value");
            }
            CaseSpec spec;
            if (!parseRandomSpec(argv[i], spec)) {
                throw std::runtime_error("invalid --random value, expected N:DENSITY:SEED");
            }
            cases.push_back(spec);
        } else if (arg == "--tridiagonal") {
            if (++i >= argc) {
                throw std::runtime_error("--tridiagonal requires a value");
            }
            CaseSpec spec;
            spec.kind = CaseSpec::Kind::Tridiagonal;
            if (!parseSize(argv[i], spec.n)) {
                throw std::runtime_error("invalid --tridiagonal value");
            }
            cases.push_back(spec);
        } else if (arg == "--repeat") {
            if (++i >= argc || !parsePositiveInt(argv[i], config.repeat) || config.repeat < 1) {
                throw std::runtime_error("invalid --repeat value");
            }
        } else if (arg == "--warmup") {
            if (++i >= argc || !parsePositiveInt(argv[i], config.warmup)) {
                throw std::runtime_error("invalid --warmup value");
            }
        } else if (arg == "--threads") {
            if (++i >= argc || !parsePositiveInt(argv[i], config.threads)) {
                throw std::runtime_error("invalid --threads value");
            }
        } else if (arg == "--mode") {
            if (++i >= argc) {
                throw std::runtime_error("--mode requires a value");
            }
            std::string mode = argv[i];
            if (mode == "numeric") {
                config.allPhases = false;
            } else if (mode == "all") {
                config.allPhases = true;
            } else {
                throw std::runtime_error("invalid --mode value, expected numeric or all");
            }
        } else if (arg == "--label") {
            if (++i >= argc) {
                throw std::runtime_error("--label requires a value");
            }
            config.label = argv[i];
        } else if (arg == "--csv") {
            if (++i >= argc) {
                throw std::runtime_error("--csv requires a value");
            }
            config.csv = argv[i];
        } else if (arg == "--no-check") {
            config.check = false;
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    if (cases.empty()) {
        for (std::size_t grid : {60u, 80u, 100u, 120u}) {
            CaseSpec spec;
            spec.kind = CaseSpec::Kind::Grid;
            spec.grid = grid;
            cases.push_back(spec);
        }
    }
    return true;
}

std::string prefetchDescription() {
    std::ostringstream out;
#if PRS_ENABLE_PREFETCH
    out << "on distance=" << PRS_PREFETCH_DISTANCE
        << " sites=0x" << std::hex << PRS_PREFETCH_SITES << std::dec
        << " write_hint=" << PRS_PREFETCH_WRITE_HINT;
#else
    out << "off";
#endif
    return out.str();
}

void appendCsv(const std::string& path, const std::string& row) {
    if (path.empty()) {
        return;
    }

    std::ifstream existing(path, std::ios::binary);
    bool empty = true;
    if (existing) {
        existing.seekg(0, std::ios::end);
        empty = existing.tellg() == std::streampos(0);
    }

    std::ofstream output(path, std::ios::app);
    if (!output) {
        throw std::runtime_error("cannot open CSV file: " + path);
    }
    if (empty) {
        output << "label,mode,matrix,n,nnz_a,nnz_l,threads,repeat,"
                  "ordering_ms,permute_ms,symbolic_ms,numeric_ms,numeric_min_ms,"
                  "solve_ms,solve_min_ms,total_ms,rel_residual,forward_error,"
                  "factor_hash,solution_hash\n";
    }
    output << row << '\n';
}

void printResult(const std::string& matrix, const CaseResult& result, int threads,
                 const BenchConfig& config) {
    std::cout << std::left << std::setw(18) << "matrix" << matrix << '\n'
              << std::setw(18) << "n" << result.n << '\n'
              << std::setw(18) << "nnz(A)" << result.nnzA << '\n'
              << std::setw(18) << "nnz(L)" << result.nnzL << '\n'
              << std::setw(18) << "threads" << threads << '\n'
              << std::setw(18) << "repeat" << config.repeat << '\n'
              << std::setw(18) << "mode" << (config.allPhases ? "all" : "numeric") << '\n'
              << std::setw(18) << "prefetch" << prefetchDescription() << '\n';
    std::cout << std::left << std::setw(18) << "phase" << std::setw(14) << "median_ms"
              << "min_ms\n";
    std::cout << std::setw(18) << "ordering" << std::setw(14) << std::fixed << std::setprecision(4)
              << result.median.ordering * 1000.0 << result.minimum.ordering * 1000.0 << '\n';
    std::cout << std::setw(18) << "permute" << std::setw(14) << result.median.permutation * 1000.0
              << result.minimum.permutation * 1000.0 << '\n';
    std::cout << std::setw(18) << "symbolic" << std::setw(14) << result.median.symbolic * 1000.0
              << result.minimum.symbolic * 1000.0 << '\n';
    std::cout << std::setw(18) << "numeric" << std::setw(14) << result.median.numeric * 1000.0
              << result.minimum.numeric * 1000.0 << '\n';
    std::cout << std::setw(18) << "solve" << std::setw(14) << result.median.solve * 1000.0
              << result.minimum.solve * 1000.0 << '\n';
    double totalMedian = result.median.numeric + result.median.solve;
    double totalMinimum = result.minimum.numeric + result.minimum.solve;
    if (config.allPhases) {
        totalMedian += result.median.ordering + result.median.permutation + result.median.symbolic;
        totalMinimum += result.minimum.ordering + result.minimum.permutation + result.minimum.symbolic;
    }
    std::cout << std::setw(18) << "total" << std::setw(14) << totalMedian * 1000.0
              << totalMinimum * 1000.0 << '\n';
    if (config.check) {
        std::cout << std::setw(18) << "rel_residual" << std::scientific << std::setprecision(3)
                  << result.accuracy.relativeResidual << '\n'
                  << std::setw(18) << "forward_error" << result.accuracy.forwardError << '\n';
    }
    std::cout << std::setw(18) << "factor_hash" << result.factorHash << '\n'
              << std::setw(18) << "solution_hash" << result.solutionHash << '\n';
}

CaseResult runNumericOnly(const Matrix& A, const std::vector<Complex>& b,
                          const std::vector<Complex>& known, const BenchConfig& config) {
    CaseResult result;
    result.n = A.n;
    result.nnzA = A.values.size();

    auto start = std::chrono::steady_clock::now();
    auto permutation = AMD(A);
    result.median.ordering = elapsed(start);
    result.minimum.ordering = result.median.ordering;

    start = std::chrono::steady_clock::now();
    auto permuted = permute(A, permutation);
    result.median.permutation = elapsed(start);
    result.minimum.permutation = result.median.permutation;

    start = std::chrono::steady_clock::now();
    auto symbolic = symbolicFactorization(permuted);
    result.median.symbolic = elapsed(start);
    result.minimum.symbolic = result.median.symbolic;

    std::vector<double> numericTimes;
    std::vector<double> solveTimes;
    NumericFactor factor(A.n);
    std::vector<Complex> solution;

    for (int warmup = 0; warmup < config.warmup; warmup++) {
        factor = numericFactorization(permuted, symbolic);
        solution = solve(factor, permutation, b);
    }

    for (int repetition = 0; repetition < config.repeat; repetition++) {
        start = std::chrono::steady_clock::now();
        factor = numericFactorization(permuted, symbolic);
        numericTimes.push_back(elapsed(start));

        start = std::chrono::steady_clock::now();
        solution = solve(factor, permutation, b);
        solveTimes.push_back(elapsed(start));
    }

    result.median.numeric = median(numericTimes);
    result.median.solve = median(solveTimes);
    result.minimum.numeric = minimum(numericTimes);
    result.minimum.solve = minimum(solveTimes);
    result.nnzL = factor.lower.values.size() + factor.diag.size();
    result.factorHash = hashFactor(factor);
    result.solutionHash = hashSolution(solution);
    if (config.check) {
        result.accuracy = measureAccuracy(A, b, known, solution);
    }
    return result;
}

CaseResult runAllPhases(const Matrix& A, const std::vector<Complex>& b,
                        const std::vector<Complex>& known, const BenchConfig& config) {
    CaseResult result;
    result.n = A.n;
    result.nnzA = A.values.size();

    std::vector<PhaseTimes> runs;
    std::vector<double> numericTimes;
    std::vector<double> solveTimes;
    NumericFactor factor(A.n);
    std::vector<Complex> solution;

    auto runOnce = [&]() {
        auto start = std::chrono::steady_clock::now();
        auto permutation = AMD(A);
        double ordering = elapsed(start);

        start = std::chrono::steady_clock::now();
        auto permuted = permute(A, permutation);
        double permutationTime = elapsed(start);

        start = std::chrono::steady_clock::now();
        auto symbolic = symbolicFactorization(permuted);
        double symbolicTime = elapsed(start);

        start = std::chrono::steady_clock::now();
        factor = numericFactorization(permuted, symbolic);
        double numericTime = elapsed(start);

        start = std::chrono::steady_clock::now();
        solution = solve(factor, permutation, b);
        double solveTime = elapsed(start);

        PhaseTimes times;
        times.ordering = ordering;
        times.permutation = permutationTime;
        times.symbolic = symbolicTime;
        times.numeric = numericTime;
        times.solve = solveTime;
        runs.push_back(times);
        numericTimes.push_back(numericTime);
        solveTimes.push_back(solveTime);
    };

    for (int warmup = 0; warmup < config.warmup; warmup++) {
        runOnce();
        runs.clear();
        numericTimes.clear();
        solveTimes.clear();
    }

    for (int repetition = 0; repetition < config.repeat; repetition++) {
        runOnce();
    }

    std::vector<double> ordering;
    std::vector<double> permutation;
    std::vector<double> symbolic;
    for (const auto& run : runs) {
        ordering.push_back(run.ordering);
        permutation.push_back(run.permutation);
        symbolic.push_back(run.symbolic);
    }
    result.median.ordering = median(ordering);
    result.median.permutation = median(permutation);
    result.median.symbolic = median(symbolic);
    result.median.numeric = median(numericTimes);
    result.median.solve = median(solveTimes);
    result.minimum.ordering = minimum(ordering);
    result.minimum.permutation = minimum(permutation);
    result.minimum.symbolic = minimum(symbolic);
    result.minimum.numeric = minimum(numericTimes);
    result.minimum.solve = minimum(solveTimes);

    result.nnzL = factor.lower.values.size() + factor.diag.size();
    result.factorHash = hashFactor(factor);
    result.solutionHash = hashSolution(solution);
    if (config.check) {
        result.accuracy = measureAccuracy(A, b, known, solution);
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    BenchConfig config;
    std::vector<CaseSpec> cases;
    try {
        if (!parseArgs(argc, argv, config, cases)) {
            return 0;
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }

#ifdef _OPENMP
    if (config.threads > 0) {
        omp_set_num_threads(config.threads);
    }
    int threads = omp_get_max_threads();
#else
    int threads = 1;
#endif

    std::cout << "label=" << config.label << '\n'
              << "prefetch=" << prefetchDescription() << '\n'
              << "mode=" << (config.allPhases ? "all" : "numeric") << '\n'
              << "threads=" << threads << '\n'
              << "repeat=" << config.repeat << '\n';

    try {
        for (const auto& spec : cases) {
            Matrix A = makeMatrix(spec);
            auto known = makeKnownSolution(A.n);
            auto b = makeRightHandSide(A, known);
            CaseResult result = config.allPhases ? runAllPhases(A, b, known, config)
                                                 : runNumericOnly(A, b, known, config);
            std::string name = matrixName(spec);
            printResult(name, result, threads, config);

            double total = result.median.numeric + result.median.solve;
            if (config.allPhases) {
                total += result.median.ordering + result.median.permutation + result.median.symbolic;
            }
            std::ostringstream row;
            row << config.label << ','
                << (config.allPhases ? "all" : "numeric") << ','
                << name << ','
                << A.n << ','
                << result.nnzA << ','
                << result.nnzL << ','
                << threads << ','
                << config.repeat << ','
                << std::fixed << std::setprecision(6)
                << result.median.ordering * 1000.0 << ','
                << result.median.permutation * 1000.0 << ','
                << result.median.symbolic * 1000.0 << ','
                << result.median.numeric * 1000.0 << ','
                << result.minimum.numeric * 1000.0 << ','
                << result.median.solve * 1000.0 << ','
                << result.minimum.solve * 1000.0 << ','
                << total * 1000.0 << ','
                << std::scientific << std::setprecision(6)
                << result.accuracy.relativeResidual << ','
                << result.accuracy.forwardError << ','
                << result.factorHash << ','
                << result.solutionHash;
            appendCsv(config.csv, row.str());
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}

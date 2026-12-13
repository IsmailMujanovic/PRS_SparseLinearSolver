#include "../include/amd.hpp"
#include "../include/generators.hpp"
#include "../include/matrix.hpp"
#include "../include/numeric.hpp"
#include "../include/permute.hpp"
#include "../include/simd_kernels.hpp"
#include "../include/symbolic.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Complex = std::complex<double>;
using Clock = std::chrono::steady_clock;

volatile double sink = 0.0;

struct Options {
    int repeat = 11;
    std::vector<int> threads{1, 2, 3, 6, 12};
    std::vector<std::string> cases{"lap60", "lap80", "lap100", "random2000", "tridiag20000"};
    std::string csv;
    std::string variant = "unknown";
    bool micro = false;
};

struct BenchCase {
    std::string name;
    Matrix matrix;
};

struct FactorAccuracy {
    double factorResidual = 0.0;
    double solveResidual = 0.0;
};

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) {
        return values[middle];
    }
    return 0.5 * (values[middle - 1] + values[middle]);
}

double interquartileRange(const std::vector<double>& values) {
    if (values.size() < 4) {
        return 0.0;
    }
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t q1 = sorted.size() / 4;
    const std::size_t q3 = (3 * sorted.size()) / 4;
    return sorted[q3] - sorted[q1];
}

std::vector<std::string> splitComma(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    std::string part;
    while (std::getline(stream, part, ',')) {
        if (!part.empty()) {
            parts.push_back(part);
        }
    }
    return parts;
}

std::vector<int> parseThreads(const std::string& text) {
    std::vector<int> result;
    for (const auto& part : splitComma(text)) {
        const int value = std::stoi(part);
        if (value > 0) {
            result.push_back(value);
        }
    }
    return result;
}

Matrix buildCaseMatrix(const std::string& name) {
    if (name.rfind("lap", 0) == 0) {
        return complexLaplacian2D(static_cast<std::size_t>(std::stoi(name.substr(3))));
    }
    if (name.rfind("tridiag", 0) == 0) {
        return tridiagonalHPD(static_cast<std::size_t>(std::stoi(name.substr(7))));
    }
    if (name.rfind("random", 0) == 0) {
        const auto n = static_cast<std::size_t>(std::stoi(name.substr(6)));
        return randomHPD(n, 0.01, 2024u);
    }
    throw std::runtime_error("unknown case: " + name);
}

double estimateNumericFlops(const SymbolicFactorization& symbolic) {
    const std::size_t n = symbolic.n;
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> rowLists(n);
    for (std::size_t column = 0; column < n; ++column) {
        for (std::size_t index = symbolic.col_ptr[column]; index < symbolic.col_ptr[column + 1]; ++index) {
            rowLists[symbolic.row_indices[index]].push_back({column, index});
        }
    }

    std::size_t complexMultiplyAdds = 0;
    for (std::size_t column = 0; column < n; ++column) {
        for (const auto& entry : rowLists[column]) {
            complexMultiplyAdds += symbolic.col_ptr[entry.first + 1] - entry.second - 1;
        }
    }

    return 8.0 * static_cast<double>(complexMultiplyAdds) +
           3.0 * static_cast<double>(symbolic.row_indices.size()) + 6.0 * static_cast<double>(n);
}

double infinityNorm(const std::vector<Complex>& values) {
    double result = 0.0;
    for (const auto& value : values) {
        result = std::max(result, std::abs(value));
    }
    return result;
}

double matrixInfinityNorm(const Matrix& matrix) {
    std::vector<double> rowSums(matrix.n, 0.0);
    for (std::size_t column = 0; column < matrix.n; ++column) {
        for (std::size_t index = matrix.col_ptr[column]; index < matrix.col_ptr[column + 1]; ++index) {
            rowSums[matrix.row_indices[index]] += std::abs(matrix.values[index]);
        }
    }
    return rowSums.empty() ? 0.0 : *std::max_element(rowSums.begin(), rowSums.end());
}

void applyMatrix(const Matrix& matrix, const std::vector<Complex>& x, std::vector<Complex>& out) {
    // permute() stores only the lower triangle of the Hermitian matrix.
    out.assign(matrix.n, Complex(0.0, 0.0));
    for (std::size_t column = 0; column < matrix.n; ++column) {
        for (std::size_t index = matrix.col_ptr[column]; index < matrix.col_ptr[column + 1]; ++index) {
            const std::size_t row = matrix.row_indices[index];
            out[row] += matrix.values[index] * x[column];
            if (row != column) {
                out[column] += std::conj(matrix.values[index]) * x[row];
            }
        }
    }
}

void applyL(const NumericFactor& factor, const std::vector<Complex>& x, std::vector<Complex>& out) {
    const std::size_t n = factor.diag.size();
    out.assign(n, Complex(0.0, 0.0));
    for (std::size_t column = 0; column < n; ++column) {
        out[column] += factor.diag[column] * x[column];
        for (std::size_t index = factor.lower.col_ptr[column];
             index < factor.lower.col_ptr[column + 1]; ++index) {
            out[factor.lower.row_indices[index]] += factor.lower.values[index] * x[column];
        }
    }
}

void applyLH(const NumericFactor& factor, const std::vector<Complex>& x, std::vector<Complex>& out) {
    const std::size_t n = factor.diag.size();
    out.assign(n, Complex(0.0, 0.0));
    for (std::size_t column = 0; column < n; ++column) {
        out[column] += factor.diag[column] * x[column];
        for (std::size_t index = factor.lower.col_ptr[column];
             index < factor.lower.col_ptr[column + 1]; ++index) {
            out[column] += std::conj(factor.lower.values[index]) * x[factor.lower.row_indices[index]];
        }
    }
}

FactorAccuracy measureAccuracy(const Matrix& matrix, const Matrix& permuted, const NumericFactor& factor,
                               const std::vector<std::size_t>& permutation, const std::vector<Complex>& b,
                               const std::vector<Complex>& known, const std::vector<Complex>& solution) {
    const std::size_t n = matrix.n;
    std::vector<Complex> probe(n);
    for (std::size_t i = 0; i < n; ++i) {
        probe[i] = Complex(std::sin(0.001 * static_cast<double>(i)) + 0.5,
                           std::cos(0.0017 * static_cast<double>(i)) - 0.25);
    }

    std::vector<Complex> left;
    std::vector<Complex> right;
    std::vector<Complex> product;
    applyMatrix(permuted, probe, left);
    applyLH(factor, probe, right);
    applyL(factor, right, product);

    FactorAccuracy accuracy;
    std::vector<Complex> difference(n);
    for (std::size_t i = 0; i < n; ++i) {
        difference[i] = left[i] - product[i];
    }
    accuracy.factorResidual = infinityNorm(difference);
    const double denominator = infinityNorm(left) + infinityNorm(product) + 1e-300;
    accuracy.factorResidual /= denominator;

    std::vector<Complex> residual = b;
    for (std::size_t column = 0; column < n; ++column) {
        for (std::size_t index = matrix.col_ptr[column]; index < matrix.col_ptr[column + 1]; ++index) {
            residual[matrix.row_indices[index]] -= matrix.values[index] * solution[column];
        }
    }
    const double solveDenominator =
        matrixInfinityNorm(matrix) * infinityNorm(solution) + infinityNorm(b) + 1e-300;
    accuracy.solveResidual = infinityNorm(residual) / solveDenominator;
    (void)known;
    (void)permutation;
    return accuracy;
}

std::vector<Complex> makeKnown(std::size_t n) {
    std::vector<Complex> known(n);
    for (std::size_t i = 0; i < n; ++i) {
        known[i] = Complex(static_cast<double>(i) + 1.0, 0.5 * static_cast<double>(i) - 1.0);
    }
    return known;
}

std::vector<Complex> makeRightHandSide(const Matrix& matrix, const std::vector<Complex>& known) {
    std::vector<Complex> b(matrix.n, Complex(0.0, 0.0));
    for (std::size_t column = 0; column < matrix.n; ++column) {
        for (std::size_t index = matrix.col_ptr[column]; index < matrix.col_ptr[column + 1]; ++index) {
            b[matrix.row_indices[index]] += matrix.values[index] * known[column];
        }
    }
    return b;
}

class CsvWriter {
public:
    explicit CsvWriter(const std::string& path) {
        if (!path.empty()) {
            stream_.open(path, std::ios::trunc);
            if (!stream_) {
                throw std::runtime_error("cannot open CSV output: " + path);
            }
            stream_ << "kind,case,kernel,variant,threads,n,length,nnzA,nnzL,numeric_ms,"
                       "numeric_iqr_ms,solve_ms,flops,gflops,factor_residual,solve_residual,"
                       "ns_per_element,checksum,setup_ms\n";
            stream_ << std::setprecision(12);
        }
    }

    void caseRow(const std::string& caseName, const std::string& variant, int threads, std::size_t n,
                 std::size_t nnzA, std::size_t nnzL, double numericMs, double numericIqrMs,
                 double solveMs, double flops, double factorResidual, double solveResidual,
                 double setupMs) {
        if (!stream_) {
            return;
        }
        const double gflops = numericMs > 0.0 ? flops / (numericMs * 1e6) : 0.0;
        stream_ << "case," << caseName << ",," << variant << ',' << threads << ',' << n << ",,"
                << nnzA << ',' << nnzL << ',' << numericMs << ',' << numericIqrMs << ','
                << solveMs << ',' << flops << ',' << gflops << ',' << factorResidual << ','
                << solveResidual << ",,," << setupMs << '\n';
    }

    void microRow(const std::string& kernel, const std::string& variant, std::size_t length,
                  double nsPerElement, double gflops, double checksum) {
        if (!stream_) {
            return;
        }
        stream_ << "micro," << ',' << kernel << ',' << variant << ',' << ',' << ',' << length << ','
                << ',' << ',' << ',' << ',' << ',' << ',' << gflops << ',' << ',' << ','
                << nsPerElement << ',' << checksum << ',' << '\n';
    }

private:
    std::ofstream stream_;
};

struct NumericMeasurement {
    double medianMs = 0.0;
    double iqrMs = 0.0;
    NumericFactor factor{0};
    double lastSeconds = 0.0;
};

double measureSetup(const SymbolicFactorization& symbolic, int repeat) {
    struct Entry {
        std::size_t col;
        std::size_t pos;
    };

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeat));
    std::size_t checksum = 0;
    for (int repetition = 0; repetition < repeat; ++repetition) {
        const auto start = Clock::now();
        const std::size_t n = symbolic.n;
        std::vector<std::vector<Entry>> rowlist(n);
        for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t idx = symbolic.col_ptr[k]; idx < symbolic.col_ptr[k + 1]; ++idx) {
                rowlist[symbolic.row_indices[idx]].push_back({k, idx});
            }
        }
        std::vector<std::size_t> diagPtr(n + 1, 0);
        for (std::size_t j = 0; j < n; ++j) {
            diagPtr[j + 1] = diagPtr[j] + rowlist[j].size();
        }
        std::vector<std::size_t> diagPos(diagPtr[n]);
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t t = 0; t < rowlist[j].size(); ++t) {
                diagPos[diagPtr[j] + t] = rowlist[j][t].pos;
            }
        }
        times.push_back(secondsSince(start));
        checksum += diagPos.size();
    }
    sink += static_cast<double>(checksum);
    return 1000.0 * median(times);
}

NumericMeasurement measureNumeric(const Matrix& permuted, const SymbolicFactorization& symbolic,
                                  int repeat) {
    NumericMeasurement result;
    result.factor = NumericFactor(permuted.n);

    for (int warmup = 0; warmup < 2; ++warmup) {
        result.factor = numericFactorization(permuted, symbolic);
    }

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeat));
    for (int repetition = 0; repetition < repeat; ++repetition) {
        const auto start = Clock::now();
        result.factor = numericFactorization(permuted, symbolic);
        const double elapsed = secondsSince(start);
        times.push_back(elapsed);
        result.lastSeconds = elapsed;
    }
    result.medianMs = 1000.0 * median(times);
    result.iqrMs = 1000.0 * interquartileRange(times);
    return result;
}

double measureSolve(const NumericFactor& factor, const std::vector<std::size_t>& permutation,
                    const std::vector<Complex>& b, int repeat, std::vector<Complex>& solution) {
    solution = solve(factor, permutation, b);

    std::vector<double> times;
    const int repetitions = std::max(repeat * 4, 21);
    times.reserve(static_cast<std::size_t>(repetitions));
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        solution = solve(factor, permutation, b);
        times.push_back(secondsSince(start));
    }
    return 1000.0 * median(times);
}

// ---------------------------------------------------------------------------
// Kernel microbenchmarks
// ---------------------------------------------------------------------------

struct MicroArrays {
    std::size_t count = 0;
    std::size_t window = 0;
    std::vector<Complex> values;
    std::vector<Complex> work;
    std::vector<Complex> y;
    std::vector<std::size_t> rows;
    std::vector<std::size_t> positions;
};

MicroArrays makeMicroArrays(std::size_t count, std::mt19937& gen) {
    MicroArrays arrays;
    arrays.count = count;
    arrays.window = std::max<std::size_t>(4096, count * 4);
    arrays.values.resize(std::max<std::size_t>(1u << 20, count * 8));
    arrays.work.assign(arrays.window, Complex(0.0, 0.0));
    arrays.y.resize(arrays.window);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    for (auto& v : arrays.values) {
        v = Complex(value(gen), value(gen));
    }
    for (auto& v : arrays.work) {
        v = Complex(value(gen), value(gen));
    }
    for (auto& v : arrays.y) {
        v = Complex(value(gen), value(gen));
    }

    arrays.rows.resize(count);
    std::vector<std::size_t> order(arrays.window);
    for (std::size_t i = 0; i < arrays.window; ++i) {
        order[i] = i;
    }
    std::shuffle(order.begin(), order.end(), gen);
    for (std::size_t i = 0; i < count; ++i) {
        arrays.rows[i] = order[i];
    }
    std::sort(arrays.rows.begin(), arrays.rows.end());

    arrays.positions.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        arrays.positions[i] = static_cast<std::size_t>(gen() % arrays.values.size());
    }
    return arrays;
}

template <typename Kernel>
void measureMicro(const std::string& name, const std::string& variant, CsvWriter& csv,
                  const std::vector<std::size_t>& lengths, Kernel kernel) {
    std::mt19937 gen(987654u);
    for (const std::size_t length : lengths) {
        MicroArrays arrays = makeMicroArrays(length, gen);
        const std::size_t targetElements = 4'000'000;
        const std::size_t iterations =
            std::max<std::size_t>(1, targetElements / std::max<std::size_t>(1, length));

        double bestSeconds = std::numeric_limits<double>::infinity();
        double checksum = 0.0;
        for (int trial = 0; trial < 3; ++trial) {
            const auto start = Clock::now();
            for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
                checksum += kernel(arrays, iteration);
            }
            bestSeconds = std::min(bestSeconds, secondsSince(start));
        }

        const double elements = static_cast<double>(iterations) * static_cast<double>(length);
        const double nsPerElement = bestSeconds * 1e9 / std::max(1.0, elements);
        const double gflops = elements * 8.0 / (bestSeconds * 1e9);
        sink += checksum;
        csv.microRow(name, variant, length, nsPerElement, gflops, checksum);
        std::cout << "micro " << name << " length=" << length << " ns/elem=" << std::fixed
                  << std::setprecision(3) << nsPerElement << " GFLOP/s=" << gflops << '\n';
    }
}

void runMicrobenchmarks(const std::string& variant, CsvWriter& csv) {
    const std::vector<std::size_t> lengths{64, 256, 1024, 4096};
    const Complex multiplier(0.75, -0.5);
    const double inverseDiagonal = 1.0 / 3.0;

    measureMicro("cmod", variant, csv, lengths, [&](MicroArrays& arrays, std::size_t iteration) {
        prs_simd::cmodColumn(arrays.work.data(), arrays.values.data() + (iteration % 32) * 8,
                             arrays.rows.data(), arrays.count, multiplier);
        return arrays.work[0].real();
    });

    measureMicro("cdiv", variant, csv, lengths, [&](MicroArrays& arrays, std::size_t) {
        prs_simd::cdivRange(arrays.values.data(), arrays.work.data(), arrays.rows.data(),
                            arrays.count, inverseDiagonal);
        return arrays.values[0].real();
    });

    measureMicro("pivot", variant, csv, lengths, [&](MicroArrays& arrays, std::size_t) {
        return prs_simd::pivotNorm(arrays.values.data(), arrays.positions.data(), arrays.count);
    });

    measureMicro("backsub", variant, csv, lengths, [&](MicroArrays& arrays, std::size_t) {
        const Complex result = prs_simd::backSubDot(arrays.values.data(), arrays.rows.data(),
                                                   arrays.y.data(), arrays.count);
        return result.real();
    });

    measureMicro("forward", variant, csv, lengths, [&](MicroArrays& arrays, std::size_t) {
        prs_simd::forwardSubColumn(arrays.y.data(), arrays.values.data(), arrays.rows.data(),
                                   arrays.count, multiplier);
        return arrays.y[0].real();
    });
}

// ---------------------------------------------------------------------------

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + argument);
            }
            return argv[++i];
        };
        if (argument == "--repeat") {
            options.repeat = std::stoi(next());
        } else if (argument == "--threads") {
            options.threads = parseThreads(next());
        } else if (argument == "--cases") {
            options.cases = splitComma(next());
        } else if (argument == "--csv") {
            options.csv = next();
        } else if (argument == "--variant") {
            options.variant = next();
        } else if (argument == "--micro") {
            options.micro = true;
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "usage: bench-simd [--variant NAME] [--repeat N] [--threads 1,2,6] "
                         "[--cases lap60,lap100] [--csv FILE] [--micro]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + argument);
        }
    }
    return options;
}

void runCases(const Options& options, CsvWriter& csv) {
    for (const auto& caseName : options.cases) {
        BenchCase testCase{caseName, buildCaseMatrix(caseName)};
        const Matrix& matrix = testCase.matrix;
        std::cout << "case " << caseName << " n=" << matrix.n << " nnz=" << matrix.values.size()
                  << '\n';

        const auto orderingStart = Clock::now();
        const auto permutation = AMD(matrix);
        const double orderingSeconds = secondsSince(orderingStart);
        const auto permuted = permute(matrix, permutation);
        const auto symbolic = symbolicFactorization(permuted);
        const double flops = estimateNumericFlops(symbolic);
        const std::size_t nnzFactor = symbolic.row_indices.size() + matrix.n;
        const auto known = makeKnown(matrix.n);
        const auto b = makeRightHandSide(matrix, known);
        const double setupMs = measureSetup(symbolic, options.repeat);

        std::cout << "  AMD=" << 1000.0 * orderingSeconds << " ms, nnz(L)=" << nnzFactor
                  << ", setup=" << setupMs << " ms\n";

        for (const int threads : options.threads) {
#ifdef _OPENMP
            omp_set_num_threads(threads);
            omp_set_dynamic(0);
#endif
            const auto numeric = measureNumeric(permuted, symbolic, options.repeat);
            std::vector<Complex> solution;
            const double solveMs =
                measureSolve(numeric.factor, permutation, b, options.repeat, solution);
            const auto accuracy =
                measureAccuracy(matrix, permuted, numeric.factor, permutation, b, known, solution);

            csv.caseRow(caseName, options.variant, threads, matrix.n, matrix.values.size(),
                        nnzFactor, numeric.medianMs, numeric.iqrMs, solveMs, flops,
                        accuracy.factorResidual, accuracy.solveResidual, setupMs);

            std::cout << "  threads=" << threads << " numeric=" << std::fixed << std::setprecision(3)
                      << numeric.medianMs << " ms (IQR " << numeric.iqrMs << ") solve=" << solveMs
                      << " ms GFLOP/s=" << flops / (numeric.medianMs * 1e6)
                      << " factor_res=" << std::scientific << accuracy.factorResidual
                      << " solve_res=" << accuracy.solveResidual << std::defaultfloat << '\n';
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        CsvWriter csv(options.csv);
        if (options.micro) {
            runMicrobenchmarks(options.variant, csv);
        } else {
            runCases(options, csv);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bench-simd: " << error.what() << '\n';
        return 1;
    }
}

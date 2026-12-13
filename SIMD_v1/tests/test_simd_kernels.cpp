#include "../include/simd_kernels.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

using prs_simd::Complex;

bool close(Complex a, Complex b, double tolerance = 1e-12) {
    return std::abs(a - b) <= tolerance * (1.0 + std::abs(a) + std::abs(b));
}

bool close(double a, double b, double tolerance = 1e-12) {
    return std::abs(a - b) <= tolerance * (1.0 + std::abs(a) + std::abs(b));
}

std::size_t randomIndex(std::mt19937& gen, std::size_t limit) {
    return static_cast<std::size_t>(gen() % limit);
}

}  // namespace

int main() {
    std::mt19937 gen(1234567u);
    std::uniform_real_distribution<double> value(-2.0, 2.0);

    bool ok = true;
    constexpr std::size_t valueCount = 512;
    constexpr std::size_t window = 128;

    for (std::size_t count = 0; count <= 65; ++count) {
        std::vector<Complex> values(valueCount);
        for (auto& v : values) {
            v = Complex(value(gen), value(gen));
        }

        std::vector<std::size_t> rows(count);
        for (std::size_t i = 0; i < count; ++i) {
            rows[i] = (i * 7 + count) % window;
            // Enforce uniqueness, as in a CSC column.
            while ([&] {
                       for (std::size_t j = 0; j < i; ++j) {
                           if (rows[j] == rows[i]) {
                               return true;
                           }
                       }
                       return false;
                   }()) {
                rows[i] = (rows[i] + 1) % window;
            }
        }

        std::vector<std::size_t> positions(count);
        for (std::size_t i = 0; i < count; ++i) {
            positions[i] = randomIndex(gen, valueCount);
        }

        const Complex multiplier(value(gen), value(gen));
        const double inverseDiagonal = 1.0 / (1.0 + std::abs(value(gen)));

        std::vector<Complex> scalarW(window), testedW(window);
        for (std::size_t i = 0; i < window; ++i) {
            scalarW[i] = Complex(value(gen), value(gen));
        }
        testedW = scalarW;

        prs_simd::cmodColumnScalar(scalarW.data(), values.data(), rows.data(), count, multiplier);
        prs_simd::cmodColumn(testedW.data(), values.data(), rows.data(), count, multiplier);
        for (std::size_t i = 0; i < window; ++i) {
            if (!close(scalarW[i], testedW[i])) {
                std::cerr << "cmod mismatch count=" << count << " i=" << i << "\n";
                ok = false;
            }
        }

        std::vector<Complex> scalarY(window), testedY(window);
        for (std::size_t i = 0; i < window; ++i) {
            scalarY[i] = Complex(value(gen), value(gen));
        }
        testedY = scalarY;
        const Complex yj(value(gen), value(gen));
        prs_simd::forwardSubColumnScalar(scalarY.data(), values.data(), rows.data(), count, yj);
        prs_simd::forwardSubColumn(testedY.data(), values.data(), rows.data(), count, yj);
        for (std::size_t i = 0; i < window; ++i) {
            if (!close(scalarY[i], testedY[i])) {
                std::cerr << "forward mismatch count=" << count << " i=" << i << "\n";
                ok = false;
            }
        }

        const double scalarNorm = prs_simd::pivotNormScalar(values.data(), positions.data(), count);
        const double testedNorm = prs_simd::pivotNorm(values.data(), positions.data(), count);
        if (!close(scalarNorm, testedNorm)) {
            std::cerr << "pivot norm mismatch count=" << count << " scalar=" << scalarNorm
                      << " tested=" << testedNorm << "\n";
            ok = false;
        }

        const Complex scalarDot =
            prs_simd::backSubDotScalar(values.data(), rows.data(), scalarY.data(), count);
        const Complex testedDot =
            prs_simd::backSubDot(values.data(), rows.data(), testedY.data(), count);
        if (!close(scalarDot, testedDot)) {
            std::cerr << "backsub mismatch count=" << count << " scalar=(" << scalarDot.real()
                      << "," << scalarDot.imag() << ") tested=(" << testedDot.real() << ","
                      << testedDot.imag() << ")\n";
            ok = false;
        }

        std::vector<Complex> scalarValues(count), testedValues(count);
        for (std::size_t i = 0; i < count; ++i) {
            scalarValues[i] = Complex(value(gen), value(gen));
        }
        testedValues = scalarValues;
        prs_simd::cdivRangeScalar(scalarValues.data(), scalarW.data(), rows.data(), count,
                                  inverseDiagonal);
        prs_simd::cdivRange(testedValues.data(), testedW.data(), rows.data(), count,
                            inverseDiagonal);
        for (std::size_t i = 0; i < count; ++i) {
            if (!close(scalarValues[i], testedValues[i])) {
                std::cerr << "cdiv mismatch count=" << count << " i=" << i << "\n";
                ok = false;
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (std::abs(testedW[rows[i]]) != 0.0) {
                std::cerr << "cdiv did not clear w at count=" << count << " i=" << i << "\n";
                ok = false;
            }
        }
    }

    if (ok) {
        std::cout << "SIMD kernel tests passed (mode " << PRS_SIMD_MODE << ")\n";
        return 0;
    }
    return 1;
}

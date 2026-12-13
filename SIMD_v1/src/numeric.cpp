#include "../include/numeric.hpp"
#include "../include/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

NumericFactor::NumericFactor(std::size_t n) : diag(n, 0.0), lower(n) {}


NumericFactor numericFactorization(const Matrix& PAPt, const SymbolicFactorization& symbolic) {
    auto n = PAPt.n;

    NumericFactor L(n);
    L.lower.col_ptr = symbolic.col_ptr;
    L.lower.row_indices = symbolic.row_indices;
    L.lower.values.assign(symbolic.row_indices.size(), Complex(0.0, 0.0));

    struct Entry {
        std::size_t col;
        std::size_t pos;
    };
    std::vector<std::vector<Entry>> rowlist(n);
    for (std::size_t k = 0; k < n; k++) {
        for (auto idx = symbolic.col_ptr[k]; idx < symbolic.col_ptr[k + 1]; idx++) {
            rowlist[symbolic.row_indices[idx]].push_back({k, idx});
        }
    }

    // Flat list of positions of L(j,k), k < j, in row-list order. It gives the
    // pivot reduction a contiguous position stream instead of walking the
    // vector-of-vectors structure.
    std::vector<std::size_t> diagPtr(n + 1, 0);
    for (std::size_t j = 0; j < n; j++) {
        diagPtr[j + 1] = diagPtr[j] + rowlist[j].size();
    }
    std::vector<std::size_t> diagPos(diagPtr[n]);
    for (std::size_t j = 0; j < n; j++) {
        for (std::size_t t = 0; t < rowlist[j].size(); t++) {
            diagPos[diagPtr[j] + t] = rowlist[j][t].pos;
        }
    }

    std::vector<Complex> w(n, Complex(0.0, 0.0));
    bool invalidPivot = false;
    double inverseDiagonal = 0.0;
    constexpr std::size_t cdivChunk = 8;

#pragma omp parallel if (n >= 64) shared(invalidPivot, w, L, inverseDiagonal)
    {
        for (std::size_t j = 0; j < n; j++) {
#pragma omp single
            {
                for (auto idx = PAPt.col_ptr[j]; idx < PAPt.col_ptr[j + 1]; idx++) {
                    w[PAPt.row_indices[idx]] = PAPt.values[idx];
                }

                // Pivot reduction first. cmod writes only rows greater than j,
                // so this does not change the result of the update below.
                const double pivotUpdate = prs_simd::pivotNorm(
                    L.lower.values.data(), diagPos.data() + diagPtr[j], rowlist[j].size());
                w[j] -= pivotUpdate;

                for (const auto& entry : rowlist[j]) {
                    auto conjLjk = std::conj(L.lower.values[entry.pos]);
                    const std::size_t begin = entry.pos + 1;
                    const std::size_t count = symbolic.col_ptr[entry.col + 1] - begin;
                    prs_simd::cmodColumn(w.data(), L.lower.values.data() + begin,
                                         L.lower.row_indices.data() + begin, count, conjLjk);
                }

                auto pivot = w[j].real();
                if (!std::isfinite(pivot) || pivot <= 0.0) {
                    invalidPivot = true;
                } else {
                    L.diag[j] = std::sqrt(pivot);
                    inverseDiagonal = 1.0 / L.diag[j];
                    w[j] = Complex(0.0, 0.0);
                }
            }

            if (invalidPivot) {
                break;
            }

            const std::size_t columnBegin = symbolic.col_ptr[j];
            const std::size_t columnEnd = symbolic.col_ptr[j + 1];
            const std::size_t columnCount = columnEnd - columnBegin;
            const std::size_t chunkCount = (columnCount + cdivChunk - 1) / cdivChunk;

#pragma omp for schedule(static)
            for (std::size_t chunk = 0; chunk < chunkCount; chunk++) {
                const std::size_t offset = chunk * cdivChunk;
                const std::size_t length = std::min(cdivChunk, columnCount - offset);
                prs_simd::cdivRange(L.lower.values.data() + columnBegin + offset,
                                    w.data(),
                                    L.lower.row_indices.data() + columnBegin + offset,
                                    length, inverseDiagonal);
            }
        }
    }

    if (invalidPivot) {
        throw std::runtime_error("Matrix is not positive-definite.");
    }

    return L;
}


std::vector<Complex> solve(const NumericFactor& L, const std::vector<std::size_t>& P, const std::vector<Complex>& b) {
    auto n = L.diag.size();
    const auto& lower = L.lower;

    std::vector<Complex> y(n);
    for (std::size_t i = 0; i < n; i++) {
        y[i] = b[P[i]];
    }

    for (std::size_t j = 0; j < n; j++) {
        y[j] /= L.diag[j];
        const std::size_t begin = lower.col_ptr[j];
        const std::size_t count = lower.col_ptr[j + 1] - begin;
        prs_simd::forwardSubColumn(y.data(), lower.values.data() + begin,
                                   lower.row_indices.data() + begin, count, y[j]);
    }

    for (auto j = n; j-- > 0;) {
        const std::size_t begin = lower.col_ptr[j];
        const std::size_t count = lower.col_ptr[j + 1] - begin;
        const Complex update = prs_simd::backSubDot(lower.values.data() + begin,
                                                    lower.row_indices.data() + begin,
                                                    y.data(), count);
        y[j] = (y[j] - update) / L.diag[j];
    }

    std::vector<Complex> x(n);
    for (std::size_t i = 0; i < n; i++) {
        x[P[i]] = y[i];
    }

    return x;
}

#include "../include/numeric.hpp"
#include "../include/prefetch.hpp"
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
#if PRS_PREFETCH_ENABLED(PRS_PF_ROWLIST)
            auto prefetchIdx = idx + PRS_PREFETCH_DISTANCE;
            if (prefetchIdx < symbolic.col_ptr[k + 1]) {
                PRS_PREFETCH_WRITE(&rowlist[symbolic.row_indices[prefetchIdx]]);
            }
#endif
            rowlist[symbolic.row_indices[idx]].push_back({k, idx});
        }
    }

    std::vector<Complex> w(n, Complex(0.0, 0.0));
    bool invalidPivot = false;
#pragma omp parallel if (n >= 64) shared(invalidPivot, w, L)
    {
        for (std::size_t j = 0; j < n; j++) {
#pragma omp single
            {
                auto scatterBegin = PAPt.col_ptr[j];
                auto scatterEnd = PAPt.col_ptr[j + 1];
#if PRS_PREFETCH_ENABLED(PRS_PF_SCATTER)
                auto scatterCount = scatterEnd - scatterBegin;
                auto scatterMainEnd =
                    scatterBegin + (scatterCount > PRS_PREFETCH_DISTANCE
                                        ? scatterCount - PRS_PREFETCH_DISTANCE
                                        : 0);
                for (auto idx = scatterBegin; idx < scatterMainEnd; idx++) {
                    PRS_PREFETCH_WRITE(&w[PAPt.row_indices[idx + PRS_PREFETCH_DISTANCE]]);
                    w[PAPt.row_indices[idx]] = PAPt.values[idx];
                }
                for (auto idx = scatterMainEnd; idx < scatterEnd; idx++) {
                    w[PAPt.row_indices[idx]] = PAPt.values[idx];
                }
#else
                for (auto idx = scatterBegin; idx < scatterEnd; idx++) {
                    w[PAPt.row_indices[idx]] = PAPt.values[idx];
                }
#endif

                auto& entries = rowlist[j];
                for (std::size_t e = 0; e < entries.size(); e++) {
                    const auto& entry = entries[e];
#if PRS_PREFETCH_ENABLED(PRS_PF_CMOD_OUTER)
                    if (e + 1 < entries.size()) {
                        const auto& next = entries[e + 1];
                        auto nextBegin = next.pos + 1;
                        auto nextEnd = symbolic.col_ptr[next.col + 1];
                        if (nextBegin < nextEnd) {
                            PRS_PREFETCH_READ(&L.lower.values[nextBegin]);
                            if (nextBegin + 4 < nextEnd) {
                                PRS_PREFETCH_READ(&L.lower.values[nextBegin + 4]);
                            }
                        }
                    }
#endif
                    auto conjLjk = std::conj(L.lower.values[entry.pos]);
                    w[j] -= std::norm(L.lower.values[entry.pos]);

                    auto cmodBegin = entry.pos + 1;
                    auto cmodEnd = symbolic.col_ptr[entry.col + 1];
#if PRS_PREFETCH_ENABLED(PRS_PF_CMOD_INNER)
                    auto cmodCount = cmodEnd - cmodBegin;
                    auto cmodMainEnd =
                        cmodBegin + (cmodCount > PRS_PREFETCH_DISTANCE
                                         ? cmodCount - PRS_PREFETCH_DISTANCE
                                         : 0);
                    for (auto idx = cmodBegin; idx < cmodMainEnd; idx++) {
                        PRS_PREFETCH_WRITE(&w[symbolic.row_indices[idx + PRS_PREFETCH_DISTANCE]]);
                        w[symbolic.row_indices[idx]] -= L.lower.values[idx] * conjLjk;
                    }
                    for (auto idx = cmodMainEnd; idx < cmodEnd; idx++) {
                        w[symbolic.row_indices[idx]] -= L.lower.values[idx] * conjLjk;
                    }
#else
                    for (auto idx = cmodBegin; idx < cmodEnd; idx++) {
                        w[symbolic.row_indices[idx]] -= L.lower.values[idx] * conjLjk;
                    }
#endif
                }

                auto pivot = w[j].real();
                if (!std::isfinite(pivot) || pivot <= 0.0) {
                    invalidPivot = true;
                } else {
                    L.diag[j] = std::sqrt(pivot);
                    w[j] = Complex(0.0, 0.0);
                }
            }

            if (invalidPivot) {
                break;
            }

            auto gatherBegin = symbolic.col_ptr[j];
            auto gatherEnd = symbolic.col_ptr[j + 1];
#pragma omp for schedule(static)
            for (std::size_t idx = gatherBegin; idx < gatherEnd; idx++) {
#if PRS_PREFETCH_ENABLED(PRS_PF_GATHER)
                if (idx + PRS_PREFETCH_DISTANCE < gatherEnd) {
                    PRS_PREFETCH_READ(&w[symbolic.row_indices[idx + PRS_PREFETCH_DISTANCE]]);
                }
#endif
                auto r = symbolic.row_indices[idx];
                L.lower.values[idx] = w[r] / L.diag[j];
                w[r] = Complex(0.0, 0.0);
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
        auto begin = lower.col_ptr[j];
        auto end = lower.col_ptr[j + 1];
#if PRS_PREFETCH_ENABLED(PRS_PF_SOLVE)
        auto count = end - begin;
        auto mainEnd = begin + (count > PRS_PREFETCH_DISTANCE
                                    ? count - PRS_PREFETCH_DISTANCE
                                    : 0);
        for (auto idx = begin; idx < mainEnd; idx++) {
            PRS_PREFETCH_WRITE(&y[lower.row_indices[idx + PRS_PREFETCH_DISTANCE]]);
            y[lower.row_indices[idx]] -= lower.values[idx] * y[j];
        }
        for (auto idx = mainEnd; idx < end; idx++) {
            y[lower.row_indices[idx]] -= lower.values[idx] * y[j];
        }
#else
        for (auto idx = begin; idx < end; idx++) {
            y[lower.row_indices[idx]] -= lower.values[idx] * y[j];
        }
#endif
    }

    for (auto j = n; j-- > 0;) {
        auto begin = lower.col_ptr[j];
        auto end = lower.col_ptr[j + 1];
#if PRS_PREFETCH_ENABLED(PRS_PF_SOLVE)
        auto count = end - begin;
        auto mainEnd = begin + (count > PRS_PREFETCH_DISTANCE
                                    ? count - PRS_PREFETCH_DISTANCE
                                    : 0);
        for (auto idx = begin; idx < mainEnd; idx++) {
            PRS_PREFETCH_READ(&y[lower.row_indices[idx + PRS_PREFETCH_DISTANCE]]);
            y[j] -= std::conj(lower.values[idx]) * y[lower.row_indices[idx]];
        }
        for (auto idx = mainEnd; idx < end; idx++) {
            y[j] -= std::conj(lower.values[idx]) * y[lower.row_indices[idx]];
        }
#else
        for (auto idx = begin; idx < end; idx++) {
            y[j] -= std::conj(lower.values[idx]) * y[lower.row_indices[idx]];
        }
#endif
        y[j] /= L.diag[j];
    }

    std::vector<Complex> x(n);
    for (std::size_t i = 0; i < n; i++) {
        x[P[i]] = y[i];
    }

    return x;
}

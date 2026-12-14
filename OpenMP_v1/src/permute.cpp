#include "../include/permute.hpp"
#include <algorithm>
#include <utility>

Matrix permute(const Matrix& A, const std::vector<std::size_t>& P) {
    const auto n = A.n;

    std::vector<std::size_t> invP(n);
    for (std::size_t i = 0; i < n; i++) {
        invP[P[i]] = i;
    }

    std::vector<std::size_t> counts(n, 0);
    for (std::size_t c = 0; c < n; c++) {
        for (auto idx = A.col_ptr[c]; idx < A.col_ptr[c + 1]; idx++) {
            const auto r = A.row_indices[idx];
            if (r < c) {
                continue;
            }
            const auto newR = invP[r];
            const auto newC = invP[c];
            counts[std::min(newR, newC)]++;
        }
    }

    Matrix result(n);
    for (std::size_t j = 0; j < n; j++) {
        result.col_ptr[j + 1] = result.col_ptr[j] + counts[j];
    }
    const auto nnz = result.col_ptr[n];
    result.row_indices.resize(nnz);
    result.values.resize(nnz);

    std::vector<std::size_t> cursor(result.col_ptr.begin(), result.col_ptr.begin() + n);
    for (std::size_t c = 0; c < n; c++) {
        for (auto idx = A.col_ptr[c]; idx < A.col_ptr[c + 1]; idx++) {
            const auto r = A.row_indices[idx];
            if (r < c) {
                continue;
            }
            const auto newR = invP[r];
            const auto newC = invP[c];
            const auto column = std::min(newR, newC);
            const auto row = std::max(newR, newC);
            const auto pos = cursor[column]++;
            result.row_indices[pos] = row;
            result.values[pos] = (newR >= newC) ? A.values[idx] : std::conj(A.values[idx]);
        }
    }

#pragma omp parallel for schedule(dynamic, 64) if (n >= 512)
    for (std::size_t j = 0; j < n; j++) {
        const auto begin = result.col_ptr[j];
        const auto end = result.col_ptr[j + 1];
        auto* rows = result.row_indices.data();
        auto* vals = result.values.data();
        if (end - begin <= 32) {
            for (auto i = begin + 1; i < end; i++) {
                const auto r = rows[i];
                const auto v = vals[i];
                auto k = i;
                while (k > begin && rows[k - 1] > r) {
                    rows[k] = rows[k - 1];
                    vals[k] = vals[k - 1];
                    k--;
                }
                rows[k] = r;
                vals[k] = v;
            }
        } else {
            // Sort a small temporary for large columns.
            std::vector<std::pair<std::size_t, Complex>> tmp;
            tmp.reserve(end - begin);
            for (auto i = begin; i < end; i++) {
                tmp.emplace_back(rows[i], vals[i]);
            }
            std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            for (std::size_t t = 0; t < tmp.size(); t++) {
                rows[begin + t] = tmp[t].first;
                vals[begin + t] = tmp[t].second;
            }
        }
    }

    return result;
}

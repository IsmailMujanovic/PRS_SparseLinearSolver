#include "../include/symbolic.hpp"
#include <algorithm>
#include <limits>

SymbolicFactorization symbolicFactorization(const Matrix& PAPt) {
    const auto n = PAPt.n;

    SymbolicFactorization symbolic;
    symbolic.n = n;
    symbolic.col_ptr.assign(n + 1, 0);
    symbolic.parent.assign(n, n);
    symbolic.row_indices.reserve(std::max<std::size_t>(PAPt.row_indices.size() * 2, n));

    std::vector<std::size_t> mark(n, std::numeric_limits<std::size_t>::max());
    std::vector<std::size_t> firstChild(n, n);
    std::vector<std::size_t> nextSibling(n, n);

    for (std::size_t j = 0; j < n; j++) {
        const auto start = symbolic.row_indices.size();
        auto minRow = n;

        auto add = [&](std::size_t r) {
            if (r > j && mark[r] != j) {
                mark[r] = j;
                symbolic.row_indices.push_back(r);
                minRow = std::min(minRow, r);
            }
        };

        for (auto idx = PAPt.col_ptr[j]; idx < PAPt.col_ptr[j + 1]; idx++) {
            add(PAPt.row_indices[idx]);
        }

        for (auto child = firstChild[j]; child != n; child = nextSibling[child]) {
            for (auto idx = symbolic.col_ptr[child]; idx < symbolic.col_ptr[child + 1]; idx++) {
                add(symbolic.row_indices[idx]);
            }
        }

        auto* first = symbolic.row_indices.data() + start;
        const auto length = symbolic.row_indices.size() - start;
        if (length <= 24) {
            for (std::size_t i = 1; i < length; i++) {
                const auto value = first[i];
                auto k = i;
                while (k > 0 && first[k - 1] > value) {
                    first[k] = first[k - 1];
                    k--;
                }
                first[k] = value;
            }
        } else {
            std::sort(first, first + length);
        }
        symbolic.col_ptr[j + 1] = symbolic.row_indices.size();

        if (minRow < n) {
            symbolic.parent[j] = minRow;
            nextSibling[j] = firstChild[minRow];
            firstChild[minRow] = j;
        }
    }

    return symbolic;
}

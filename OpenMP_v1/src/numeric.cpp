#include "../include/numeric.hpp"
#include "../include/prefetch.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

NumericFactor::NumericFactor(std::size_t n) : diag(n, 0.0), lower(n) {}

namespace {

struct RowRef {
    std::size_t col;
    std::size_t pos;
};

struct NumericContext {
    std::size_t n = 0;
    const Matrix* PAPt = nullptr;
    const SymbolicFactorization* symbolic = nullptr;
    NumericFactor* L = nullptr;
    const RowRef* rowRefs = nullptr;
    const std::size_t* rowPtr = nullptr;
    const std::size_t* firstChild = nullptr;
    const std::size_t* nextSibling = nullptr;
    const std::size_t* subtreeWork = nullptr;
    std::size_t threshold = 0;
    std::size_t sentinel = 0;
};

inline std::vector<Complex>& threadScratch(std::size_t n) {
    static thread_local std::vector<Complex> scratch;
    if (scratch.size() != n) {
        scratch.assign(n, Complex(0.0, 0.0));
    }
    return scratch;
}

void computeColumn(NumericContext& ctx, std::size_t j) {
    const auto& symbolic = *ctx.symbolic;
    const auto& PAPt = *ctx.PAPt;
    auto& lower = ctx.L->lower;
    auto& values = lower.values;
    const auto* rows = symbolic.row_indices.data();
    const auto* colPtr = symbolic.col_ptr.data();
    const auto* refs = ctx.rowRefs;
    auto& w = threadScratch(ctx.n);

    for (auto idx = PAPt.col_ptr[j]; idx < PAPt.col_ptr[j + 1]; idx++) {
        w[PAPt.row_indices[idx]] = PAPt.values[idx];
    }

    for (auto e = ctx.rowPtr[j]; e < ctx.rowPtr[j + 1]; e++) {
        const auto col = refs[e].col;
        const auto pos = refs[e].pos;
        const auto ljk = values[pos];
        const auto conjLjk = std::conj(ljk);
        w[j] -= std::norm(ljk);
        const auto cmodEnd = colPtr[col + 1];
        for (auto idx = pos + 1; idx < cmodEnd; idx++) {
            w[rows[idx]] -= values[idx] * conjLjk;
        }
    }

    const auto pivot = w[j].real();
    if (!std::isfinite(pivot) || pivot <= 0.0) {
        throw std::runtime_error("Matrix is not positive-definite.");
    }
    const auto diagonal = std::sqrt(pivot);
    ctx.L->diag[j] = diagonal;
    w[j] = Complex(0.0, 0.0);

    const auto invDiagonal = 1.0 / diagonal;
    for (auto idx = colPtr[j]; idx < colPtr[j + 1]; idx++) {
        const auto r = rows[idx];
        values[idx] = w[r] * invDiagonal;
        w[r] = Complex(0.0, 0.0);
    }
}

void computeSubtreeSerial(NumericContext& ctx, std::size_t root) {
    std::vector<std::size_t> stack;
    std::vector<std::size_t> nodes;
    stack.push_back(root);
    while (!stack.empty()) {
        const auto v = stack.back();
        stack.pop_back();
        nodes.push_back(v);
        for (auto c = ctx.firstChild[v]; c != ctx.sentinel; c = ctx.nextSibling[c]) {
            stack.push_back(c);
        }
    }
    for (auto v = nodes.rbegin(); v != nodes.rend(); ++v) {
        computeColumn(ctx, *v);
    }
}

void spawnTask(NumericContext* ctx, std::size_t v);

void taskBody(NumericContext* ctx, std::size_t v) {
    bool hasChildTasks = false;
    for (auto c = ctx->firstChild[v]; c != ctx->sentinel; c = ctx->nextSibling[c]) {
        if (ctx->subtreeWork[c] >= ctx->threshold) {
            spawnTask(ctx, c);
            hasChildTasks = true;
        }
    }
    for (auto c = ctx->firstChild[v]; c != ctx->sentinel; c = ctx->nextSibling[c]) {
        if (ctx->subtreeWork[c] < ctx->threshold) {
            computeSubtreeSerial(*ctx, c);
        }
    }
#pragma omp taskwait
    (void)hasChildTasks;
    computeColumn(*ctx, v);
}

void spawnTask(NumericContext* ctx, std::size_t v) {
#pragma omp task firstprivate(ctx, v)
    taskBody(ctx, v);
}

} // namespace

NumericFactor numericFactorization(const Matrix& PAPt, const SymbolicFactorization& symbolic) {
    const auto n = PAPt.n;

    NumericFactor L(n);
    L.lower.col_ptr = symbolic.col_ptr;
    L.lower.row_indices = symbolic.row_indices;
    L.lower.values.assign(symbolic.row_indices.size(), Complex(0.0, 0.0));

    const auto nnzL = symbolic.row_indices.size();

    // Build the row-oriented access list in flat CSR form (no per-row allocations).
    std::vector<std::size_t> rowPtr(n + 1, 0);
    for (auto idx = 0; idx < nnzL; idx++) {
        rowPtr[symbolic.row_indices[idx] + 1]++;
    }
    for (std::size_t i = 0; i < n; i++) {
        rowPtr[i + 1] += rowPtr[i];
    }
    std::vector<RowRef> rowRefs(nnzL);
    std::vector<std::size_t> cursor(rowPtr.begin(), rowPtr.begin() + n);
    for (std::size_t k = 0; k < n; k++) {
        for (auto idx = symbolic.col_ptr[k]; idx < symbolic.col_ptr[k + 1]; idx++) {
            const auto row = symbolic.row_indices[idx];
            rowRefs[cursor[row]++] = {k, idx};
        }
    }

    int threadCount = 1;
#ifdef _OPENMP
    threadCount = omp_get_max_threads();
#endif
    const bool useParallel = threadCount > 1 && nnzL > 200000;

    NumericContext ctx;
    ctx.n = n;
    ctx.PAPt = &PAPt;
    ctx.symbolic = &symbolic;
    ctx.L = &L;
    ctx.rowRefs = rowRefs.data();
    ctx.rowPtr = rowPtr.data();
    ctx.sentinel = n;

    if (!useParallel) {
        for (std::size_t j = 0; j < n; j++) {
            computeColumn(ctx, j);
        }
        return L;
    }

    // Actual cmod work per column, then subtree work for task granularity.
    std::vector<std::size_t> work(n, 0);
    std::size_t totalWork = 0;
    for (std::size_t j = 0; j < n; j++) {
        std::size_t w = 0;
        for (auto e = rowPtr[j]; e < rowPtr[j + 1]; e++) {
            const auto col = rowRefs[e].col;
            w += symbolic.col_ptr[col + 1] - rowRefs[e].pos - 1;
        }
        work[j] = w;
        totalWork += w;
    }
    // For very sparse matrices the critical path of the elimination tree is most of
    // the work; task overhead is larger than the available parallel gain.
    if (totalWork < 5000000) {
        for (std::size_t j = 0; j < n; j++) {
            computeColumn(ctx, j);
        }
        return L;
    }

    std::vector<std::size_t> firstChild(n, n);
    std::vector<std::size_t> nextSibling(n, n);
    for (std::size_t j = 0; j < n; j++) {
        const auto p = symbolic.parent[j];
        if (p < n) {
            nextSibling[j] = firstChild[p];
            firstChild[p] = j;
        }
    }
    std::vector<std::size_t> subtreeWork = work;
    for (std::size_t j = 0; j < n; j++) {
        const auto p = symbolic.parent[j];
        if (p < n) {
            subtreeWork[p] += subtreeWork[j];
        }
    }

    ctx.firstChild = firstChild.data();
    ctx.nextSibling = nextSibling.data();
    ctx.subtreeWork = subtreeWork.data();
    const auto targetTasks = static_cast<std::size_t>(threadCount) * 24;
    ctx.threshold = std::max<std::size_t>(512, totalWork / std::max<std::size_t>(1, targetTasks));

#pragma omp parallel
    {
#pragma omp single
        {
            for (std::size_t j = 0; j < n; j++) {
                if (symbolic.parent[j] == n) {
                    if (subtreeWork[j] >= ctx.threshold) {
                        spawnTask(&ctx, j);
                    } else {
                        computeSubtreeSerial(ctx, j);
                    }
                }
            }
#pragma omp taskwait
        }
    }

    return L;
}

std::vector<Complex> solve(const NumericFactor& L, const std::vector<std::size_t>& P, const std::vector<Complex>& b) {
    const auto n = L.diag.size();
    const auto& lower = L.lower;

    std::vector<Complex> y(n);
    for (std::size_t i = 0; i < n; i++) {
        y[i] = b[P[i]];
    }

    for (std::size_t j = 0; j < n; j++) {
        y[j] /= L.diag[j];
        for (auto idx = lower.col_ptr[j]; idx < lower.col_ptr[j + 1]; idx++) {
            y[lower.row_indices[idx]] -= lower.values[idx] * y[j];
        }
    }

    for (auto j = n; j-- > 0;) {
        for (auto idx = lower.col_ptr[j]; idx < lower.col_ptr[j + 1]; idx++) {
            y[j] -= std::conj(lower.values[idx]) * y[lower.row_indices[idx]];
        }
        y[j] /= L.diag[j];
    }

    std::vector<Complex> x(n);
    for (std::size_t i = 0; i < n; i++) {
        x[P[i]] = y[i];
    }
    return x;
}

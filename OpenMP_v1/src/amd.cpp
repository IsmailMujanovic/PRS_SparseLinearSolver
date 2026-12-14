#include "../include/matrix.hpp"
#include "../include/amd.hpp"
#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>


AMD_Graph::AMD_Graph(const Matrix& matrix)
    : n(matrix.n), eliminated(0), min_degree(0), stamp(0),
      status(matrix.n, Status::VARIABLE), nv(matrix.n, 1), degrees(matrix.n, 0),
      var_adj(matrix.n), elem_adj(matrix.n), pattern(matrix.n), pattern_weight(matrix.n, 0),
      bucket_head(matrix.n, NONE), bucket_next(matrix.n, NONE), bucket_prev(matrix.n, NONE),
      member_next(matrix.n, NONE), member_tail(matrix.n, NONE),
      mark(matrix.n, 0), elem_stamp(matrix.n, 0), elem_external(matrix.n, 0), outside_weight(matrix.n, 0) {
    // Hermitian inputs are normally stored either as the full symmetric matrix or as
    // one triangle. Keep one copy of every off-diagonal edge: use the lower triangle
    // when present, otherwise the upper triangle. This halves adjacency construction
    // and avoids sorting duplicate neighbours.
    std::size_t lowerEntries = 0;
    std::size_t upperEntries = 0;
    for (std::size_t c = 0; c < n; c++) {
        for (auto idx = matrix.col_ptr[c]; idx < matrix.col_ptr[c + 1]; idx++) {
            const auto r = matrix.row_indices[idx];
            if (r > c) {
                lowerEntries++;
            } else if (r < c) {
                upperEntries++;
            }
        }
    }
    const bool useLower = lowerEntries > 0 || upperEntries == 0;

    std::vector<std::size_t> adjacencySizes(n, 0);
    for (std::size_t c = 0; c < n; c++) {
        for (auto idx = matrix.col_ptr[c]; idx < matrix.col_ptr[c + 1]; idx++) {
            const auto r = matrix.row_indices[idx];
            if ((useLower && r > c) || (!useLower && r < c)) {
                adjacencySizes[c]++;
                adjacencySizes[r]++;
            }
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        var_adj[i].reserve(adjacencySizes[i]);
    }

    for (std::size_t c = 0; c < n; c++) {
        for (auto idx = matrix.col_ptr[c]; idx < matrix.col_ptr[c + 1]; idx++) {
            const auto r = matrix.row_indices[idx];
            if ((useLower && r > c) || (!useLower && r < c)) {
                var_adj[c].push_back(r);
                var_adj[r].push_back(c);
            }
        }
    }

#pragma omp parallel for schedule(static) if (n >= 256)
    for (std::size_t i = 0; i < n; i++) {
        auto& adjacency = var_adj[i];
        std::sort(adjacency.begin(), adjacency.end());
        adjacency.erase(std::unique(adjacency.begin(), adjacency.end()), adjacency.end());
        degrees[i] = adjacency.size();
        member_tail[i] = i;
    }
    for (std::size_t i = 0; i < n; i++) {
        bucketInsert(i);
    }
}

void AMD_Graph::bucketInsert(std::size_t vertex) {
    auto d = degrees[vertex];
    bucket_prev[vertex] = NONE;
    bucket_next[vertex] = bucket_head[d];
    if (bucket_head[d] != NONE) {
        bucket_prev[bucket_head[d]] = vertex;
    }
    bucket_head[d] = vertex;
}


void AMD_Graph::bucketRemove(std::size_t vertex) {
    auto prev = bucket_prev[vertex];
    auto next = bucket_next[vertex];
    if (prev != NONE) {
        bucket_next[prev] = next;
    } else {
        bucket_head[degrees[vertex]] = next;
    }
    if (next != NONE) {
        bucket_prev[next] = prev;
    }
    bucket_prev[vertex] = NONE;
    bucket_next[vertex] = NONE;
}


std::size_t AMD_Graph::selectPivot() {
    while (min_degree < n && bucket_head[min_degree] == NONE) {
        min_degree++;
    }
    if (min_degree >= n) {
        throw std::runtime_error("No active vertices found in the graph.");
    }

    return bucket_head[min_degree];
}


bool AMD_Graph::isDone() const {
    return eliminated >= n;
}


void AMD_Graph::mergeSupervariables(std::vector<std::size_t>& lp) {
    if (lp.size() <= 1) {
        return;
    }

    // Group candidates by an adjacency hash with a reusable sorted buffer instead
    // of allocating an unordered_map of vectors for every pivot.
    hash_buffer.clear();
    hash_buffer.reserve(lp.size());
    for (std::size_t position = 0; position < lp.size(); position++) {
        const auto i = lp[position];
        std::size_t hash = 0;
        for (auto j : var_adj[i]) {
            hash += j * 2654435761u;
        }
        for (auto e : elem_adj[i]) {
            hash += e * 2246822519u;
        }
        hash_buffer.emplace_back(hash, position);
    }
    std::sort(hash_buffer.begin(), hash_buffer.end());

    std::size_t runBegin = 0;
    while (runBegin < hash_buffer.size()) {
        std::size_t runEnd = runBegin + 1;
        while (runEnd < hash_buffer.size() && hash_buffer[runEnd].first == hash_buffer[runBegin].first) {
            runEnd++;
        }
        if (runEnd - runBegin > 1) {
            for (std::size_t a = runBegin; a + 1 < runEnd; a++) {
                auto i = lp[hash_buffer[a].second];
                if (status[i] != Status::VARIABLE) {
                    continue;
                }

                auto i_stamp = ++stamp;
                for (auto j : var_adj[i]) {
                    mark[j] = i_stamp;
                }
                for (auto e : elem_adj[i]) {
                    mark[e] = i_stamp;
                }

                for (std::size_t b = a + 1; b < runEnd; b++) {
                    auto j = lp[hash_buffer[b].second];
                    if (status[j] != Status::VARIABLE) {
                        continue;
                    }
                    if (var_adj[j].size() != var_adj[i].size() || elem_adj[j].size() != elem_adj[i].size()) {
                        continue;
                    }

                    auto same = true;
                    for (auto k : var_adj[j]) {
                        if (mark[k] != i_stamp) {
                            same = false;
                            break;
                        }
                    }
                    for (auto e : elem_adj[j]) {
                        if (mark[e] != i_stamp) {
                            same = false;
                            break;
                        }
                    }
                    if (!same) {
                        continue;
                    }

                    nv[i] += nv[j];
                    nv[j] = 0;
                    status[j] = Status::MERGED;
                    member_next[member_tail[i]] = j;
                    member_tail[i] = member_tail[j];
                    var_adj[j].clear();
                    elem_adj[j].clear();
                }
            }
        }
        runBegin = runEnd;
    }

    lp.erase(std::remove_if(lp.begin(), lp.end(), [this](std::size_t v) {
        return status[v] != Status::VARIABLE;
    }), lp.end());
}

void AMD_Graph::eliminatePivot(std::size_t pivot, std::vector<std::size_t>& order) {
    bucketRemove(pivot);

    // Lp = (A_pivot U union of L_e for e in E_pivot) \ {pivot}; the elements in E_pivot are absorbed.
    auto lp_stamp = ++stamp;
    mark[pivot] = lp_stamp;
    auto& lp = lp_buffer;
    lp.clear();
    for (auto j : var_adj[pivot]) {
        if (status[j] == Status::VARIABLE && mark[j] != lp_stamp) {
            mark[j] = lp_stamp;
            lp.push_back(j);
        }
    }
    for (auto e : elem_adj[pivot]) {
        if (status[e] != Status::ELEMENT) {
            continue;
        }
        for (auto j : pattern[e]) {
            if (status[j] == Status::VARIABLE && mark[j] != lp_stamp) {
                mark[j] = lp_stamp;
                lp.push_back(j);
            }
        }
        status[e] = Status::DEAD_ELEMENT;
        pattern[e].clear();
    }
    var_adj[pivot].clear();
    elem_adj[pivot].clear();

    status[pivot] = Status::ELEMENT;
    eliminated += nv[pivot];
    nv[pivot] = 0;
    for (auto v = pivot; v != NONE; v = member_next[v]) {
        order.push_back(v);
    }

    for (auto i : lp) {
        bucketRemove(i);
    }

    // |L_e \ Lp| for every element adjacent to Lp, stored in elem_external.
    for (auto i : lp) {
        for (auto e : elem_adj[i]) {
            if (status[e] != Status::ELEMENT) {
                continue;
            }
            if (elem_stamp[e] != lp_stamp) {
                elem_stamp[e] = lp_stamp;
                elem_external[e] = pattern_weight[e];
            }
            elem_external[e] -= nv[i];
        }
    }

    // Clean the lists of every variable in Lp, absorb elements contained in Lp (aggressive
    // absorption) and eliminate the variables that became indistinguishable from the pivot.
    auto& survivors = survivors_buffer;
    survivors.clear();
    if (survivors.capacity() < lp.size()) {
        survivors.reserve(lp.size());
    }
    for (auto i : lp) {
        std::size_t outside = 0;

        auto& elements = elem_adj[i];
        std::size_t kept = 0;
        for (auto e : elements) {
            if (status[e] != Status::ELEMENT) {
                continue;
            }
            if (elem_external[e] == 0) {
                status[e] = Status::DEAD_ELEMENT;
                pattern[e].clear();
                continue;
            }
            elements[kept++] = e;
            outside += elem_external[e];
        }
        elements.resize(kept);

        auto& neighbors = var_adj[i];
        kept = 0;
        for (auto j : neighbors) {
            if (status[j] != Status::VARIABLE || mark[j] == lp_stamp) {
                continue;
            }
            neighbors[kept++] = j;
            outside += nv[j];
        }
        neighbors.resize(kept);

        if (elements.empty() && neighbors.empty()) {
            status[i] = Status::ELIMINATED;
            eliminated += nv[i];
            nv[i] = 0;
            for (auto v = i; v != NONE; v = member_next[v]) {
                order.push_back(v);
            }
            continue;
        }

        elements.push_back(pivot);
        outside_weight[i] = outside;
        survivors.push_back(i);
    }

    mergeSupervariables(survivors);

    std::size_t pivot_weight = 0;
    for (auto i : survivors) {
        pivot_weight += nv[i];
    }

    // Approximate external degree of every variable in the new element.
    auto remaining = n - eliminated;
    for (auto i : survivors) {
        auto external = pivot_weight - nv[i];
        auto d = std::min({remaining - nv[i], degrees[i] + external, outside_weight[i] + external});
        degrees[i] = d;
        bucketInsert(i);
        min_degree = std::min(min_degree, d);
    }

    if (survivors.empty()) {
        status[pivot] = Status::DEAD_ELEMENT;
    } else {
        pattern[pivot].assign(survivors.begin(), survivors.end());
        pattern_weight[pivot] = pivot_weight;
    }
}


std::vector<std::size_t> AMD(const Matrix& matrix) {
    AMD_Graph graph = AMD_Graph(matrix);

    std::vector<std::size_t> permutation;
    permutation.reserve(matrix.n);
    while (!graph.isDone()) {
        auto pivot = graph.selectPivot();
        graph.eliminatePivot(pivot, permutation);
    }

    return permutation;
}

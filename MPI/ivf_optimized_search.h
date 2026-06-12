#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include <omp.h>

#include "ivf_config.h"
#include "thread/IVF_simd.h"

struct IvfOptimizedSearchConfig {
    int n_threads;
    bool dynamic_schedule;
    size_t prefetch_ahead;

    IvfOptimizedSearchConfig()
        : n_threads(4),
          dynamic_schedule(true),
          prefetch_ahead(static_cast<size_t>(IVF_PREFETCH_AHEAD)) {}
};

class IvfSearchScratch {
public:
    std::vector<ScorePair> coarse_heap;
    std::vector<uint32_t> selected_clusters;
    std::vector<ScorePair> fine_heap;

    void reserve(size_t nlist, size_t nprobe, size_t k) {
        const size_t selected_cap = std::min(nlist, nprobe);
        if (coarse_heap.capacity() < selected_cap) {
            coarse_heap.reserve(selected_cap);
        }
        if (selected_clusters.capacity() < selected_cap) {
            selected_clusters.reserve(selected_cap);
        }
        if (fine_heap.capacity() < k) fine_heap.reserve(k);
    }

    void clear() {
        coarse_heap.clear();
        selected_clusters.clear();
        fine_heap.clear();
    }
};

inline IvfOptimizedSearchConfig ivf_optimized_search_config_from_env() {
    IvfOptimizedSearchConfig cfg;
    cfg.n_threads = ivf_env_int_or_default(
        "ANN_OPT_SEARCH_THREADS",
        ivf_env_int_or_default("ANN_SEARCH_THREADS", cfg.n_threads));
    cfg.dynamic_schedule =
        ivf_env_bool_or_default("ANN_OPT_DYNAMIC", cfg.dynamic_schedule);
    cfg.prefetch_ahead =
        ivf_env_size_or_default("ANN_OPT_PREFETCH_AHEAD", cfg.prefetch_ahead);
    return cfg;
}

inline void ivf_bounded_max_heap_push(std::vector<ScorePair>& heap,
                                      size_t limit,
                                      const ScorePair& item) {
    if (limit == 0) return;
    if (heap.size() < limit) {
        heap.push_back(item);
        if (heap.size() == limit) std::make_heap(heap.begin(), heap.end());
        return;
    }

    if (item.first < heap.front().first) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = item;
        std::push_heap(heap.begin(), heap.end());
    }
}

inline std::priority_queue<ScorePair> ivf_heap_vector_to_priority_queue(
    const std::vector<ScorePair>& heap) {
    std::priority_queue<ScorePair> result;
    for (size_t i = 0; i < heap.size(); ++i) result.push(heap[i]);
    return result;
}

inline void select_ivf_clusters_reuse(const IVFDataSIMD& index,
                                      const float* query, size_t nprobe,
                                      IvfSearchScratch& scratch,
                                      IvfSearchStats* stats = nullptr) {
    scratch.coarse_heap.clear();
    scratch.selected_clusters.clear();

    if (index.nlist == 0 || index.dim == 0 || nprobe == 0) return;
    const size_t selected_count = std::min(nprobe, index.nlist);
    scratch.reserve(index.nlist, selected_count, 0);

    if (stats != nullptr) {
        stats->coarse_distances += static_cast<unsigned long long>(index.nlist);
    }
    for (size_t c = 0; c < index.nlist; ++c) {
        const float dist =
            l2_distance_simd(query, &index.centroids[c * index.dim], index.dim);
        ivf_bounded_max_heap_push(scratch.coarse_heap, selected_count,
                                  ScorePair(dist, static_cast<uint32_t>(c)));
    }

    scratch.selected_clusters.reserve(selected_count);
    for (size_t i = 0; i < scratch.coarse_heap.size(); ++i) {
        scratch.selected_clusters.push_back(scratch.coarse_heap[i].second);
    }
    sort_ivf_clusters_by_memory_order(index, scratch.selected_clusters);
}

inline void search_ivf_optimized_heap(const IVFDataSIMD& index,
                                      const float* query, size_t k,
                                      size_t nprobe,
                                      std::vector<ScorePair>& result_heap,
                                      IvfSearchScratch& scratch,
                                      size_t prefetch_ahead = IVF_PREFETCH_AHEAD,
                                      IvfSearchStats* stats = nullptr) {
    result_heap.clear();
    if (stats != nullptr) ++stats->queries;
    if (k == 0 || nprobe == 0 || index.nlist == 0 || index.dim == 0) return;

    scratch.reserve(index.nlist, nprobe, k);
    select_ivf_clusters_reuse(index, query, nprobe, scratch, stats);

    for (size_t ci = 0; ci < scratch.selected_clusters.size(); ++ci) {
        const uint32_t c = scratch.selected_clusters[ci];
        const size_t start = index.list_offsets[c];
        const size_t end = index.list_offsets[c + 1];
        if (stats != nullptr) {
            const unsigned long long cluster_size =
                static_cast<unsigned long long>(end - start);
            stats->fine_distances += cluster_size;
            stats->candidates += cluster_size;
        }

        for (size_t i = start; i < end; ++i) {
            if (prefetch_ahead > 0) {
                const size_t prefetch_i = i + prefetch_ahead;
                if (prefetch_i < end) {
                    ivf_prefetch_read(
                        &index.rearranged_base[prefetch_i * index.dim]);
                    ivf_prefetch_read(&index.rearranged_ids[prefetch_i]);
                }
            }

            const float dist = l2_distance_simd(
                query, &index.rearranged_base[i * index.dim], index.dim);
            ivf_bounded_max_heap_push(result_heap, k,
                                      ScorePair(dist, index.rearranged_ids[i]));
        }
    }
}

inline std::priority_queue<ScorePair> search_ivf_optimized(
    const IVFDataSIMD& index, const float* query, size_t k, size_t nprobe,
    size_t prefetch_ahead = IVF_PREFETCH_AHEAD,
    IvfSearchStats* stats = nullptr) {
    IvfSearchScratch scratch;
    scratch.reserve(index.nlist, nprobe, k);
    search_ivf_optimized_heap(index, query, k, nprobe, scratch.fine_heap,
                              scratch, prefetch_ahead, stats);
    return ivf_heap_vector_to_priority_queue(scratch.fine_heap);
}

inline std::vector<ScorePair> search_ivf_optimized_topk_heap(
    const IVFDataSIMD& index, const float* query, size_t k, size_t nprobe,
    size_t prefetch_ahead = IVF_PREFETCH_AHEAD,
    IvfSearchStats* stats = nullptr) {
    IvfSearchScratch scratch;
    scratch.reserve(index.nlist, nprobe, k);
    search_ivf_optimized_heap(index, query, k, nprobe, scratch.fine_heap,
                              scratch, prefetch_ahead, stats);
    return scratch.fine_heap;
}

inline std::vector<std::vector<ScorePair>>
search_ivf_batch_optimized_omp_heaps(
    const IVFDataSIMD& index, const float* queries, size_t num_queries,
    size_t k, size_t nprobe, const IvfOptimizedSearchConfig& cfg,
    IvfSearchStats* aggregate_stats = nullptr) {
    std::vector<std::vector<ScorePair>> results(num_queries);
    if (aggregate_stats != nullptr) aggregate_stats->clear();
    if (num_queries == 0) return results;

    const int n_threads = std::max(1, cfg.n_threads);
    if (n_threads == 1) {
        IvfSearchScratch scratch;
        IvfSearchStats local_stats;
        scratch.reserve(index.nlist, nprobe, k);
        for (size_t qi = 0; qi < num_queries; ++qi) {
            search_ivf_optimized_heap(index, queries + qi * index.dim, k, nprobe,
                                      scratch.fine_heap, scratch,
                                      cfg.prefetch_ahead, &local_stats);
            results[qi] = scratch.fine_heap;
        }
        if (aggregate_stats != nullptr) aggregate_stats->add(local_stats);
        return results;
    }

    std::vector<IvfSearchScratch> scratch_by_thread(static_cast<size_t>(n_threads));
    std::vector<IvfSearchStats> stats_by_thread(static_cast<size_t>(n_threads));

    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        IvfSearchScratch& scratch = scratch_by_thread[static_cast<size_t>(tid)];
        IvfSearchStats& local_stats = stats_by_thread[static_cast<size_t>(tid)];
        scratch.reserve(index.nlist, nprobe, k);

        if (cfg.dynamic_schedule) {
            #pragma omp for schedule(dynamic, 1)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                search_ivf_optimized_heap(
                    index, queries + qi * index.dim, k, nprobe, scratch.fine_heap,
                    scratch, cfg.prefetch_ahead, &local_stats);
                results[qi] = scratch.fine_heap;
            }
        } else {
            #pragma omp for schedule(static)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                search_ivf_optimized_heap(
                    index, queries + qi * index.dim, k, nprobe, scratch.fine_heap,
                    scratch, cfg.prefetch_ahead, &local_stats);
                results[qi] = scratch.fine_heap;
            }
        }
    }

    if (aggregate_stats != nullptr) {
        for (int t = 0; t < n_threads; ++t) {
            aggregate_stats->add(stats_by_thread[static_cast<size_t>(t)]);
        }
    }
    return results;
}

inline std::vector<std::priority_queue<ScorePair>>
search_ivf_batch_optimized_omp(
    const IVFDataSIMD& index, const float* queries, size_t num_queries,
    size_t k, size_t nprobe, const IvfOptimizedSearchConfig& cfg,
    IvfSearchStats* aggregate_stats = nullptr) {
    const std::vector<std::vector<ScorePair>> heap_results =
        search_ivf_batch_optimized_omp_heaps(
            index, queries, num_queries, k, nprobe, cfg, aggregate_stats);
    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    for (size_t qi = 0; qi < num_queries; ++qi) {
        results[qi] = ivf_heap_vector_to_priority_queue(heap_results[qi]);
    }
    return results;
}

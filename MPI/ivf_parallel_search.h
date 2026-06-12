#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <vector>

#include <omp.h>

#include "ivf_config.h"
#include "thread/IVF_simd.h"

enum IvfRankSearchMode {
    IVF_RANK_SEARCH_AUTO = 0,
    IVF_RANK_SEARCH_SERIAL = 1,
    IVF_RANK_SEARCH_QUERY_PARALLEL = 2,
    IVF_RANK_SEARCH_CLUSTER_PARALLEL = 3,
    IVF_RANK_SEARCH_CLUSTER_MAJOR_BATCH = 4
};

struct IvfRankSearchConfig {
    int n_threads;
    bool dynamic_schedule;
    size_t min_queries_per_thread;
    IvfRankSearchMode mode;

    IvfRankSearchConfig()
        : n_threads(4),
          dynamic_schedule(true),
          min_queries_per_thread(2),
          mode(IVF_RANK_SEARCH_AUTO) {}
};

inline IvfRankSearchMode ivf_rank_search_mode_from_env() {
    const char* value = std::getenv("ANN_SEARCH_MODE");
    if (value == nullptr || value[0] == '\0') return IVF_RANK_SEARCH_AUTO;
    if (std::strcmp(value, "serial") == 0) return IVF_RANK_SEARCH_SERIAL;
    if (std::strcmp(value, "query") == 0) return IVF_RANK_SEARCH_QUERY_PARALLEL;
    if (std::strcmp(value, "cluster") == 0) return IVF_RANK_SEARCH_CLUSTER_PARALLEL;
    if (std::strcmp(value, "cluster_batch") == 0) {
        return IVF_RANK_SEARCH_CLUSTER_MAJOR_BATCH;
    }
    return IVF_RANK_SEARCH_AUTO;
}

inline const char* ivf_rank_search_mode_name(IvfRankSearchMode mode) {
    switch (mode) {
        case IVF_RANK_SEARCH_SERIAL:
            return "serial";
        case IVF_RANK_SEARCH_QUERY_PARALLEL:
            return "query";
        case IVF_RANK_SEARCH_CLUSTER_PARALLEL:
            return "cluster";
        case IVF_RANK_SEARCH_CLUSTER_MAJOR_BATCH:
            return "cluster_batch";
        default:
            return "auto";
    }
}

inline IvfRankSearchConfig ivf_rank_search_config_from_env() {
    IvfRankSearchConfig cfg;
    cfg.n_threads = ivf_env_threads_or_default("ANN_SEARCH_THREADS", 4);
    cfg.dynamic_schedule =
        ivf_env_bool_or_default("ANN_SEARCH_DYNAMIC", cfg.dynamic_schedule);
    cfg.min_queries_per_thread = ivf_env_positive_size_or_default(
        "ANN_MIN_QUERIES_PER_THREAD", cfg.min_queries_per_thread);
    cfg.mode = ivf_rank_search_mode_from_env();
    return cfg;
}

inline IvfRankSearchMode choose_ivf_rank_search_mode(
    size_t num_queries, size_t nprobe, const IvfRankSearchConfig& cfg) {
    if (cfg.n_threads <= 1 || num_queries == 0) return IVF_RANK_SEARCH_SERIAL;
    if (cfg.mode != IVF_RANK_SEARCH_AUTO) return cfg.mode;

    const size_t threads = static_cast<size_t>(cfg.n_threads);
    if (num_queries >= threads * cfg.min_queries_per_thread) {
        return IVF_RANK_SEARCH_QUERY_PARALLEL;
    }
    if (nprobe >= threads * 6) {
        return IVF_RANK_SEARCH_CLUSTER_PARALLEL;
    }
    return IVF_RANK_SEARCH_SERIAL;
}

inline void ivf_heap_vector_push(std::vector<ScorePair>& heap, size_t k,
                                 ScorePair item) {
    if (heap.size() < k) {
        heap.push_back(item);
        if (heap.size() == k) std::make_heap(heap.begin(), heap.end());
    } else if (item.first < heap.front().first) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = item;
        std::push_heap(heap.begin(), heap.end());
    }
}

inline void ivf_priority_queue_push(std::priority_queue<ScorePair>& heap,
                                    size_t k, const ScorePair& item) {
    if (heap.size() < k) {
        heap.push(item);
    } else if (item.first < heap.top().first) {
        heap.pop();
        heap.push(item);
    }
}

inline void scan_ivf_cluster_for_single_query(
    const IVFDataSIMD& index, const float* query, uint32_t c, size_t k,
    std::vector<ScorePair>& heap, IvfSearchStats* stats = nullptr) {
    const size_t start = index.list_offsets[c];
    const size_t end = index.list_offsets[c + 1];
    if (stats != nullptr) {
        const unsigned long long cluster_size =
            static_cast<unsigned long long>(end - start);
        stats->fine_distances += cluster_size;
        stats->candidates += cluster_size;
    }
    for (size_t i = start; i < end; ++i) {
        const size_t prefetch_i = i + static_cast<size_t>(IVF_PREFETCH_AHEAD);
        if (prefetch_i < end) {
            ivf_prefetch_read(&index.rearranged_base[prefetch_i * index.dim]);
            ivf_prefetch_read(&index.rearranged_ids[prefetch_i]);
        }
        const float dist = l2_distance_simd(
            query, &index.rearranged_base[i * index.dim], index.dim);
        ivf_heap_vector_push(heap, k, ScorePair(dist, index.rearranged_ids[i]));
    }
}

inline std::vector<std::priority_queue<ScorePair>> search_ivf_batch_omp_query(
    const IVFDataSIMD& index, const float* queries, size_t num_queries,
    size_t k, size_t nprobe, int n_threads, bool use_dynamic,
    IvfSearchStats* aggregate_stats = nullptr) {
    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    if (n_threads <= 1) {
        for (size_t i = 0; i < num_queries; ++i) {
            results[i] =
                search_ivf_simd(index, queries + i * index.dim, k, nprobe,
                                aggregate_stats);
        }
        return results;
    }

    std::vector<IvfSearchStats> stats_by_thread;
    if (aggregate_stats != nullptr) {
        stats_by_thread.resize(static_cast<size_t>(n_threads));
    }

    omp_set_num_threads(n_threads);
    if (use_dynamic) {
        #pragma omp parallel
        {
            IvfSearchStats* local_stats = nullptr;
            if (aggregate_stats != nullptr) {
                local_stats =
                    &stats_by_thread[static_cast<size_t>(omp_get_thread_num())];
            }
            #pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < num_queries; ++i) {
                results[i] =
                    search_ivf_simd(index, queries + i * index.dim, k, nprobe,
                                    local_stats);
            }
        }
    } else {
        #pragma omp parallel
        {
            IvfSearchStats* local_stats = nullptr;
            if (aggregate_stats != nullptr) {
                local_stats =
                    &stats_by_thread[static_cast<size_t>(omp_get_thread_num())];
            }
            #pragma omp for schedule(static)
            for (size_t i = 0; i < num_queries; ++i) {
                results[i] =
                    search_ivf_simd(index, queries + i * index.dim, k, nprobe,
                                    local_stats);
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

inline std::priority_queue<ScorePair> search_ivf_single_omp_cluster(
    const IVFDataSIMD& index, const float* query, size_t k, size_t nprobe,
    int n_threads, bool use_dynamic, IvfSearchStats* stats = nullptr) {
    if (n_threads <= 1) return search_ivf_simd(index, query, k, nprobe, stats);

    if (stats != nullptr) ++stats->queries;
    std::vector<uint32_t> selected_clusters =
        select_ivf_clusters_simd(index, query, nprobe, true, stats);
    std::priority_queue<ScorePair> global_heap;
    std::vector<IvfSearchStats> stats_by_thread;
    if (stats != nullptr) {
        stats_by_thread.resize(static_cast<size_t>(n_threads));
    }

    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        IvfSearchStats* local_stats = nullptr;
        if (stats != nullptr) {
            local_stats =
                &stats_by_thread[static_cast<size_t>(omp_get_thread_num())];
        }
        std::vector<ScorePair> local_heap;
        local_heap.reserve(k + 1);

        if (use_dynamic) {
            #pragma omp for schedule(dynamic, 1) nowait
            for (size_t i = 0; i < selected_clusters.size(); ++i) {
                scan_ivf_cluster_for_single_query(
                    index, query, selected_clusters[i], k, local_heap,
                    local_stats);
            }
        } else {
            #pragma omp for schedule(static) nowait
            for (size_t i = 0; i < selected_clusters.size(); ++i) {
                scan_ivf_cluster_for_single_query(
                    index, query, selected_clusters[i], k, local_heap,
                    local_stats);
            }
        }

        #pragma omp critical
        {
            for (const ScorePair& item : local_heap) {
                ivf_priority_queue_push(global_heap, k, item);
            }
        }
    }
    if (stats != nullptr) {
        for (int t = 0; t < n_threads; ++t) {
            stats->add(stats_by_thread[static_cast<size_t>(t)]);
        }
    }

    return global_heap;
}

inline void scan_ivf_cluster_for_queries(
    const IVFDataSIMD& index, const float* queries, uint32_t c,
    const std::vector<uint32_t>& qs, size_t k,
    std::vector<std::vector<ScorePair>>& local_heaps,
    IvfSearchStats* stats = nullptr) {
    size_t start = index.list_offsets[c];
    size_t end = index.list_offsets[c + 1];
    if (stats != nullptr) {
        const unsigned long long distance_count =
            static_cast<unsigned long long>(end - start) *
            static_cast<unsigned long long>(qs.size());
        stats->fine_distances += distance_count;
        stats->candidates += distance_count;
    }
    for (size_t i = start; i < end; ++i) {
        const size_t prefetch_i = i + static_cast<size_t>(IVF_PREFETCH_AHEAD);
        if (prefetch_i < end) {
            ivf_prefetch_read(&index.rearranged_base[prefetch_i * index.dim]);
            ivf_prefetch_read(&index.rearranged_ids[prefetch_i]);
        }
        const float* base_vec = &index.rearranged_base[i * index.dim];
        uint32_t id = index.rearranged_ids[i];
        for (uint32_t q : qs) {
            float dist =
                l2_distance_simd(queries + q * index.dim, base_vec, index.dim);
            ivf_heap_vector_push(local_heaps[q], k, ScorePair(dist, id));
        }
    }
}

inline std::vector<std::priority_queue<ScorePair>>
search_ivf_batch_cluster_major_omp(
    const IVFDataSIMD& index, const float* queries, size_t num_queries,
    size_t k, size_t nprobe, int n_threads, bool use_dynamic,
    IvfSearchStats* aggregate_stats = nullptr) {
    n_threads = std::max(1, n_threads);

    std::vector<std::vector<uint32_t>> query_clusters(num_queries);
    if (aggregate_stats != nullptr) {
        aggregate_stats->queries +=
            static_cast<unsigned long long>(num_queries);
        aggregate_stats->coarse_distances +=
            static_cast<unsigned long long>(num_queries) *
            static_cast<unsigned long long>(index.nlist);
    }
    omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static) if(n_threads > 1)
    for (size_t q = 0; q < num_queries; ++q) {
        query_clusters[q] =
            select_ivf_clusters_simd(index, queries + q * index.dim, nprobe, false);
    }

    std::vector<std::vector<uint32_t>> cluster_queries(index.nlist);
    for (size_t q = 0; q < num_queries; ++q) {
        for (uint32_t c : query_clusters[q]) {
            cluster_queries[c].push_back(static_cast<uint32_t>(q));
        }
    }

    std::vector<uint32_t> active_clusters;
    active_clusters.reserve(index.nlist);
    for (size_t c = 0; c < index.nlist; ++c) {
        if (!cluster_queries[c].empty()) {
            active_clusters.push_back(static_cast<uint32_t>(c));
        }
    }
    sort_ivf_clusters_by_memory_order(index, active_clusters);

    std::vector<std::vector<std::vector<ScorePair>>> thread_heaps(
        static_cast<size_t>(n_threads),
        std::vector<std::vector<ScorePair>>(num_queries));
    std::vector<IvfSearchStats> stats_by_thread;
    if (aggregate_stats != nullptr) {
        stats_by_thread.resize(static_cast<size_t>(n_threads));
    }

    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::vector<std::vector<ScorePair>>& local_heaps =
            thread_heaps[static_cast<size_t>(tid)];
        IvfSearchStats* local_stats = nullptr;
        if (aggregate_stats != nullptr) {
            local_stats = &stats_by_thread[static_cast<size_t>(tid)];
        }

        if (use_dynamic) {
            #pragma omp for schedule(dynamic, 1)
            for (size_t ci = 0; ci < active_clusters.size(); ++ci) {
                uint32_t c = active_clusters[ci];
                scan_ivf_cluster_for_queries(index, queries, c,
                                             cluster_queries[c], k, local_heaps,
                                             local_stats);
            }
        } else {
            #pragma omp for schedule(static)
            for (size_t ci = 0; ci < active_clusters.size(); ++ci) {
                uint32_t c = active_clusters[ci];
                scan_ivf_cluster_for_queries(index, queries, c,
                                             cluster_queries[c], k, local_heaps,
                                             local_stats);
            }
        }
    }
    if (aggregate_stats != nullptr) {
        for (int t = 0; t < n_threads; ++t) {
            aggregate_stats->add(stats_by_thread[static_cast<size_t>(t)]);
        }
    }

    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        for (int t = 0; t < n_threads; ++t) {
            for (const ScorePair& item : thread_heaps[static_cast<size_t>(t)][q]) {
                ivf_priority_queue_push(results[q], k, item);
            }
        }
    }
    return results;
}

inline std::vector<std::priority_queue<ScorePair>> search_ivf_rank_queries_omp(
    const IVFDataSIMD& index, const float* queries, size_t num_queries,
    size_t k, size_t nprobe, const IvfRankSearchConfig& cfg,
    IvfRankSearchMode* effective_mode = nullptr,
    IvfSearchStats* aggregate_stats = nullptr) {
    IvfRankSearchMode mode = choose_ivf_rank_search_mode(num_queries, nprobe, cfg);
    if (effective_mode != nullptr) *effective_mode = mode;

    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    if (mode == IVF_RANK_SEARCH_SERIAL || cfg.n_threads <= 1) {
        for (size_t i = 0; i < num_queries; ++i) {
            results[i] = search_ivf_simd(index, queries + i * index.dim, k,
                                         nprobe, aggregate_stats);
        }
        return results;
    }

    if (mode == IVF_RANK_SEARCH_QUERY_PARALLEL) {
        return search_ivf_batch_omp_query(index, queries, num_queries, k, nprobe,
                                          cfg.n_threads, cfg.dynamic_schedule,
                                          aggregate_stats);
    }

    if (mode == IVF_RANK_SEARCH_CLUSTER_MAJOR_BATCH) {
        return search_ivf_batch_cluster_major_omp(
            index, queries, num_queries, k, nprobe, cfg.n_threads,
            cfg.dynamic_schedule, aggregate_stats);
    }

    for (size_t i = 0; i < num_queries; ++i) {
        results[i] = search_ivf_single_omp_cluster(
            index, queries + i * index.dim, k, nprobe, cfg.n_threads,
            cfg.dynamic_schedule, aggregate_stats);
    }
    return results;
}

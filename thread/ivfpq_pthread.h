#pragma once

#include <pthread.h>
#include <atomic>
#include <vector>
#include <queue>
#include <algorithm>
#include "ivfpq_simd.h" // 依赖你的基础数据结构和 search_ivfpq_simd_refactored

// ==============================================================================
// 0. 公共核心算子：单簇扫描 (使用宏防卫，避免和 omp 版本冲突)
// ==============================================================================
#ifndef SCAN_CLUSTER_IVFPQ_SHARED_DEFINED
#define SCAN_CLUSTER_IVFPQ_SHARED_DEFINED
inline void scan_cluster_ivfpq_shared(const IVFPQDataSIMD& index, const float* query, uint32_t c, 
                                      size_t k, std::vector<ScorePair>& heap) {
    // 1. 独立计算残差
    std::vector<float> q_residual(index.dim);
    const float* centroid = &index.coarse_centroids[c * index.dim];
    for(size_t d = 0; d < index.dim; ++d) {
        q_residual[d] = query[d] - centroid[d];
    }

    // 2. 构建局部的、线程私有的 LUT
    std::vector<float> lut(index.M * index.Ks);
    for (size_t m = 0; m < index.M; ++m) {
        for (size_t ks = 0; ks < index.Ks; ++ks) {
            lut[m * index.Ks + ks] = l2_distance_simd(
                &q_residual[m * index.sub_dim], 
                &index.pq_centroids[m * index.Ks * index.sub_dim + ks * index.sub_dim], 
                index.sub_dim);
        }
    }

    // 3. 极速扫描重排后的连续内存
    size_t start = index.list_offsets[c];
    size_t end   = index.list_offsets[c + 1];
    
    for (size_t i = start; i < end; ++i) {
        const uint8_t* code = &index.rearranged_pq_codes[i * index.M];
        float dist = 0.0f;
        for (size_t m = 0; m < index.M; ++m) dist += lut[m * index.Ks + code[m]];
        
        // 极简 Top-K 堆维护 (利用 std::make_heap 维护一个 max-heap)
        if (heap.size() < k) {
            heap.push_back({dist, index.rearranged_ids[i]});
            if (heap.size() == k) std::make_heap(heap.begin(), heap.end());
        } else if (dist < heap.front().first) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {dist, index.rearranged_ids[i]};
            std::push_heap(heap.begin(), heap.end());
        }
    }
}
#endif // SCAN_CLUSTER_IVFPQ_SHARED_DEFINED

// ==============================================================================
// 1. Pthread: Query 级并行 (高吞吐 Batch)
// ==============================================================================
struct ivfpq_query_param_t {
    const IVFPQDataSIMD* index;
    const float* queries;
    size_t k, nprobe;
    size_t start_q, end_q; // 静态分配范围
    std::atomic<size_t>* next_q; size_t total_q; // 动态分配计数器
    std::vector<std::priority_queue<ScorePair>>* results;
};

static void* ivfpq_query_static_thread(void* arg) {
    auto* p = (ivfpq_query_param_t*)arg;
    size_t dim = p->index->dim;
    for (size_t qi = p->start_q; qi < p->end_q; ++qi) {
        (*p->results)[qi] = search_ivfpq_simd_refactored(*p->index, p->queries + qi * dim, p->k, p->nprobe);
    }
    pthread_exit(NULL);
    return NULL;
}

static void* ivfpq_query_dynamic_thread(void* arg) {
    auto* p = (ivfpq_query_param_t*)arg;
    size_t dim = p->index->dim;
    while (true) {
        size_t qi = p->next_q->fetch_add(1); 
        if (qi >= p->total_q) break;
        (*p->results)[qi] = search_ivfpq_simd_refactored(*p->index, p->queries + qi * dim, p->k, p->nprobe);
    }
    pthread_exit(NULL);
    return NULL;
}

inline std::vector<std::priority_queue<ScorePair>> search_ivfpq_batch_pthread_query(
    const IVFPQDataSIMD& index, const float* queries, size_t num_queries, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    if (n_threads <= 1) {
        for (size_t i = 0; i < num_queries; ++i) 
            results[i] = search_ivfpq_simd_refactored(index, queries + i * index.dim, k, nprobe);
        return results;
    }

    std::vector<pthread_t> handles(n_threads);
    std::vector<ivfpq_query_param_t> params(n_threads);
    std::atomic<size_t> next_q(0);
    size_t chunk = (num_queries + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        params[t].index = &index; params[t].queries = queries;
        params[t].k = k; params[t].nprobe = nprobe; params[t].results = &results;
        if (use_dynamic) {
            params[t].next_q = &next_q; params[t].total_q = num_queries;
            pthread_create(&handles[t], NULL, ivfpq_query_dynamic_thread, &params[t]);
        } else {
            params[t].start_q = t * chunk; params[t].end_q = std::min((t + 1) * chunk, num_queries);
            pthread_create(&handles[t], NULL, ivfpq_query_static_thread, &params[t]);
        }
    }
    for (int t = 0; t < n_threads; ++t) pthread_join(handles[t], NULL);
    return results;
}

// ==============================================================================
// 2. Pthread: Cluster 级并行 (低延迟 Map-Reduce)
// ==============================================================================
struct ivfpq_cluster_param_t {
    const IVFPQDataSIMD* index;
    const float* query;
    const std::vector<uint32_t>* selected_clusters;
    size_t k;
    size_t start_c, end_c; // 静态分配
    std::atomic<size_t>* next_c; // 动态分配
    std::vector<ScorePair> local_heap; // 线程私有堆
};

static void* ivfpq_cluster_static_thread(void* arg) {
    auto* p = (ivfpq_cluster_param_t*)arg;
    p->local_heap.reserve(p->k + 1);
    for (size_t idx = p->start_c; idx < p->end_c; ++idx) {
        scan_cluster_ivfpq_shared(*p->index, p->query, (*p->selected_clusters)[idx], p->k, p->local_heap);
    }
    pthread_exit(NULL);
    return NULL;
}

static void* ivfpq_cluster_dynamic_thread(void* arg) {
    auto* p = (ivfpq_cluster_param_t*)arg;
    p->local_heap.reserve(p->k + 1);
    size_t total_c = p->selected_clusters->size();
    while (true) {
        size_t idx = p->next_c->fetch_add(1); 
        if (idx >= total_c) break;
        scan_cluster_ivfpq_shared(*p->index, p->query, (*p->selected_clusters)[idx], p->k, p->local_heap);
    }
    pthread_exit(NULL);
    return NULL;
}

inline std::priority_queue<ScorePair> search_ivfpq_single_pthread_cluster(
    const IVFPQDataSIMD& index, const float* query, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    // 主线程完成 Coarse Search
    std::priority_queue<ScorePair> coarse_heap; 
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.coarse_centroids[c * index.dim], index.dim);
        if (coarse_heap.size() < nprobe) coarse_heap.push({dist, static_cast<uint32_t>(c)});
        else if (dist < coarse_heap.top().first) {
            coarse_heap.pop(); coarse_heap.push({dist, static_cast<uint32_t>(c)});
        }
    }
    std::vector<uint32_t> selected_clusters;
    while (!coarse_heap.empty()) {
        selected_clusters.push_back(coarse_heap.top().second); coarse_heap.pop();
    }

    if (n_threads <= 1) return search_ivfpq_simd_refactored(index, query, k, nprobe);

    std::vector<pthread_t> handles(n_threads);
    std::vector<ivfpq_cluster_param_t> params(n_threads);
    std::atomic<size_t> next_c(0);
    size_t chunk = (nprobe + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        params[t].index = &index; params[t].query = query;
        params[t].selected_clusters = &selected_clusters; params[t].k = k;
        if (use_dynamic) {
            params[t].next_c = &next_c;
            pthread_create(&handles[t], NULL, ivfpq_cluster_dynamic_thread, &params[t]);
        } else {
            params[t].start_c = t * chunk; params[t].end_c = std::min((t + 1) * chunk, nprobe);
            pthread_create(&handles[t], NULL, ivfpq_cluster_static_thread, &params[t]);
        }
    }

    // Reduce 归约阶段
    std::priority_queue<ScorePair> global_heap; 
    for (int t = 0; t < n_threads; ++t) {
        pthread_join(handles[t], NULL);
        for (const auto& item : params[t].local_heap) {
            if (global_heap.size() < k) global_heap.push(item);
            else if (item.first < global_heap.top().first) {
                global_heap.pop(); global_heap.push(item);
            }
        }
    }
    return global_heap;
}
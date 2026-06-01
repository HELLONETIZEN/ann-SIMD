#pragma once

#include <omp.h>
#include <vector>
#include <queue>
#include <algorithm>
#include "ivfpq_simd.h" // 依赖你的基础数据结构

// ==============================================================================
// 0. 公共核心算子：单簇扫描 (如果引入了 pthread 的头文件，这里不会重复定义)
// ==============================================================================
#ifndef SCAN_CLUSTER_IVFPQ_SHARED_DEFINED
#define SCAN_CLUSTER_IVFPQ_SHARED_DEFINED
inline void scan_cluster_ivfpq_shared(const IVFPQDataSIMD& index, const float* query, uint32_t c, 
                                      size_t k, std::vector<ScorePair>& heap) {
    std::vector<float> q_residual(index.dim);
    const float* centroid = &index.coarse_centroids[c * index.dim];
    for(size_t d = 0; d < index.dim; ++d) q_residual[d] = query[d] - centroid[d];

    std::vector<float> lut(index.M * index.Ks);
    for (size_t m = 0; m < index.M; ++m) {
        for (size_t ks = 0; ks < index.Ks; ++ks) {
            lut[m * index.Ks + ks] = l2_distance_simd(
                &q_residual[m * index.sub_dim], 
                &index.pq_centroids[m * index.Ks * index.sub_dim + ks * index.sub_dim], 
                index.sub_dim);
        }
    }

    size_t start = index.list_offsets[c];
    size_t end   = index.list_offsets[c + 1];
    
    for (size_t i = start; i < end; ++i) {
        const uint8_t* code = &index.rearranged_pq_codes[i * index.M];
        float dist = 0.0f;
        for (size_t m = 0; m < index.M; ++m) dist += lut[m * index.Ks + code[m]];
        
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
// 1. OMP: Query 级并行 (高吞吐 Batch)
// ==============================================================================
inline std::vector<std::priority_queue<ScorePair>> search_ivfpq_batch_omp_query(
    const IVFPQDataSIMD& index, const float* queries, size_t num_queries, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    if (n_threads <= 1) {
        for (size_t i = 0; i < num_queries; ++i) 
            results[i] = search_ivfpq_simd_refactored(index, queries + i * index.dim, k, nprobe);
        return results;
    }

    // 局部控制线程数，防止修改全局 omp_set_num_threads 状态
    if (use_dynamic) {
        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
        for (size_t i = 0; i < num_queries; ++i) 
            results[i] = search_ivfpq_simd_refactored(index, queries + i * index.dim, k, nprobe);
    } else {
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (size_t i = 0; i < num_queries; ++i) 
            results[i] = search_ivfpq_simd_refactored(index, queries + i * index.dim, k, nprobe);
    }
    
    return results;
}

// ==============================================================================
// 2. OMP: Cluster 级并行 (低延迟 Map-Reduce)
// ==============================================================================
inline std::priority_queue<ScorePair> search_ivfpq_single_omp_cluster(
    const IVFPQDataSIMD& index, const float* query, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    std::priority_queue<ScorePair> coarse_heap;
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.coarse_centroids[c * index.dim], index.dim);
        if (coarse_heap.size() < nprobe) coarse_heap.push({dist, static_cast<uint32_t>(c)});
        else if (dist < coarse_heap.top().first) {
            coarse_heap.pop(); coarse_heap.push({dist, static_cast<uint32_t>(c)});
        }
    }

    std::vector<uint32_t> selected_clusters;
    selected_clusters.reserve(nprobe);
    while (!coarse_heap.empty()) {
        selected_clusters.push_back(coarse_heap.top().second);
        coarse_heap.pop();
    }

    if (n_threads <= 1) return search_ivfpq_simd_refactored(index, query, k, nprobe);

    std::priority_queue<ScorePair> global_heap;

    #pragma omp parallel num_threads(n_threads)
    {
        // 线程私有堆，防止写竞争
        std::vector<ScorePair> local_heap;
        local_heap.reserve(k + 1);

        if (use_dynamic) {
            #pragma omp for schedule(dynamic, 1) nowait
            for (size_t idx = 0; idx < nprobe; ++idx) {
                scan_cluster_ivfpq_shared(index, query, selected_clusters[idx], k, local_heap);
            }
        } else {
            #pragma omp for schedule(static) nowait
            for (size_t idx = 0; idx < nprobe; ++idx) {
                scan_cluster_ivfpq_shared(index, query, selected_clusters[idx], k, local_heap);
            }
        }

        // Reduce 归约阶段
        #pragma omp critical
        {
            for (const auto& item : local_heap) {
                if (global_heap.size() < k) {
                    global_heap.push(item);
                } else if (item.first < global_heap.top().first) {
                    global_heap.pop();
                    global_heap.push(item);
                }
            }
        }
    } 

    return global_heap;
}
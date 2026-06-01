#pragma once

#include <omp.h>
#include <vector>
#include <queue>
#include <algorithm> // 确保支持 make_heap, push_heap 等
#include "IVF_simd.h" // 依然复用 SIMD 和内存重排的底层核心

// ==============================================================================
// 0. 辅助函数：扫簇逻辑 
// ==============================================================================
inline void scan_cluster_omp_helper(const IVFDataSIMD& index, const float* query, uint32_t c, 
                                    size_t k, std::vector<ScorePair>& heap) {
    // 删除了 cmp_max
    size_t start = index.list_offsets[c];
    size_t end   = index.list_offsets[c + 1];
    
    for (size_t i = start; i < end; ++i) {
        float dist = l2_distance_simd(query, &index.rearranged_base[i * index.dim], index.dim);
        if (heap.size() < k) {
            heap.push_back({dist, index.rearranged_ids[i]});
            // 使用原生默认的最大堆比较
            if (heap.size() == k) std::make_heap(heap.begin(), heap.end());
        } else if (dist < heap.front().first) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {dist, index.rearranged_ids[i]};
            std::push_heap(heap.begin(), heap.end());
        }
    }
}

// ==============================================================================
// 0.5 步骤一：IVF 索引构建 (OpenMP 多线程 + SIMD + 内存重排)
// ==============================================================================
inline IVFDataSIMD build_ivf_omp(const float* base, size_t n, size_t dim, size_t nlist, 
                                 size_t max_iter = 15, int n_threads = 4) {
    IVFDataSIMD index;
    index.dim = dim;
    index.nlist = nlist;
    index.centroids.resize(nlist * dim);
    
    // 1. 随机初始化质心 (单线程即可，极快)
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = i;
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < nlist; ++i) {
        std::memcpy(&index.centroids[i * dim], &base[perm[i] * dim], dim * sizeof(float));
    }

    std::vector<int> assignments(n, 0); 

    omp_set_num_threads(n_threads);

    // 2. 多线程 KMeans 迭代
    for (size_t iter = 0; iter < max_iter; ++iter) {
        // 全局的累加器
        std::vector<float> global_new_centroids(nlist * dim, 0.0f);
        std::vector<size_t> global_counts(nlist, 0);

        #pragma omp parallel
        {
            // 【核心并发技巧】：Thread-Local 线程私有累加器
            // 避免所有线程抢一把锁导致性能坍塌
            std::vector<float> local_new_centroids(nlist * dim, 0.0f);
            std::vector<size_t> local_counts(nlist, 0);

            // E-step: 分配簇 (数据级并行切西瓜)
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                float min_dist = std::numeric_limits<float>::max();
                int best_c = 0;
                
                // 这里的距离计算复用了我们的 SIMD 引擎
                for (size_t c = 0; c < nlist; ++c) {
                    float dist = l2_distance_simd(base + i * dim, &index.centroids[c * dim], dim);
                    if (dist < min_dist) {
                        min_dist = dist;
                        best_c = c;
                    }
                }
                assignments[i] = best_c;
                
                // M-step 准备：写入线程私有小本本 (无锁，极速)
                local_counts[best_c]++;
                for (size_t d = 0; d < dim; ++d) {
                    local_new_centroids[best_c * dim + d] += base[i * dim + d];
                }
            }

            // M-step 合并：排队汇总给全局 (轻量级锁)
            #pragma omp critical
            {
                for (size_t c = 0; c < nlist; ++c) {
                    global_counts[c] += local_counts[c];
                    for (size_t d = 0; d < dim; ++d) {
                        global_new_centroids[c * dim + d] += local_new_centroids[c * dim + d];
                    }
                }
            }
        } // 并行域结束

        // 主线程最终更新质心坐标
        for (size_t c = 0; c < nlist; ++c) {
            if (global_counts[c] > 0) {
                for (size_t d = 0; d < dim; ++d) {
                    index.centroids[c * dim + d] = global_new_centroids[c * dim + d] / global_counts[c];
                }
            }
        }
    }

    // 3. 内存重排 (Memory Rearrangement)
    // 【修复】：删除了会导致越界和作用域报错的旧版 global_counts 逻辑
    // 直接严谨地重新统计一次 final_counts
    
    index.list_offsets.resize(nlist + 1, 0);
    std::vector<size_t> final_counts(nlist, 0);
    for (size_t i = 0; i < n; ++i) final_counts[assignments[i]]++;
    for (size_t c = 0; c < nlist; ++c) index.list_offsets[c + 1] = index.list_offsets[c] + final_counts[c];

    index.rearranged_base.resize(n * dim);
    index.rearranged_ids.resize(n);
    std::vector<size_t> write_cursors = index.list_offsets;

    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        size_t cursor = write_cursors[c];
        std::memcpy(&index.rearranged_base[cursor * dim], &base[i * dim], dim * sizeof(float));
        index.rearranged_ids[cursor] = i;
        write_cursors[c]++;
    }

    return index;
}

// ==============================================================================
// 1. Query 级并行 (适合 Batch 批量查询)
// 极其优雅的 OpenMP for 循环切分
// ==============================================================================
inline std::vector<std::priority_queue<ScorePair>> search_ivf_batch_omp_query(
    const IVFDataSIMD& index, const float* queries, size_t num_queries, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    if (n_threads <= 1) {
        for (size_t i = 0; i < num_queries; ++i) {
            results[i] = search_ivf_simd(index, queries + i * index.dim, k, nprobe);
        }
        return results;
    }

    omp_set_num_threads(n_threads);

    if (use_dynamic) {
        // 【魔法1】：一行代码替代 Pthread 的 atomic 抢占式调度
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < num_queries; ++i) {
            results[i] = search_ivf_simd(index, queries + i * index.dim, k, nprobe);
        }
    } else {
        // 静态分块调度
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < num_queries; ++i) {
            results[i] = search_ivf_simd(index, queries + i * index.dim, k, nprobe);
        }
    }
    
    return results;
}

// ==============================================================================
// 2. 簇级并行 (Cluster-Level, 适合单次极速查询)
// 教科书级的 OpenMP Map-Reduce 实现
// ==============================================================================
inline std::priority_queue<ScorePair> search_ivf_single_omp_cluster(
    const IVFDataSIMD& index, const float* query, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    // 1. 主线程快速完成粗排 (Coarse Search)
    // 删除了 cmp_max，直接使用原生最大堆
    std::priority_queue<ScorePair> coarse_heap;
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.centroids[c * index.dim], index.dim);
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

    if (n_threads <= 1) {
        return search_ivf_simd(index, query, k, nprobe);
    }

    // 2. 派发给多线程做精排 (Fine Search) + Map-Reduce 合并
    omp_set_num_threads(n_threads);
    
    // 全局堆也使用原生堆
    std::priority_queue<ScorePair> global_heap;

    // 开启并行域
    #pragma omp parallel
    {
        // 【魔法2：线程私有内存 (Map)】
        std::vector<ScorePair> local_heap;
        local_heap.reserve(k + 1);

        // 使用 nowait 避免线程在 for 循环结束时进行无意义的同步等待
        if (use_dynamic) {
            #pragma omp for schedule(dynamic, 1) nowait
            for (size_t idx = 0; idx < nprobe; ++idx) {
                scan_cluster_omp_helper(index, query, selected_clusters[idx], k, local_heap);
            }
        } else {
            #pragma omp for schedule(static) nowait
            for (size_t idx = 0; idx < nprobe; ++idx) {
                scan_cluster_omp_helper(index, query, selected_clusters[idx], k, local_heap);
            }
        }

        // 【魔法3：临界区合并 (Reduce)】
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
    } // 并行域结束

    return global_heap;
}
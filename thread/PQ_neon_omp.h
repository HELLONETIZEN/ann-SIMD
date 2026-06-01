#pragma once

#include "simd_wrapper.h" // 确保包含你的基础 PQ 头文件（里面有单线程算子）
#include "flat_PQ.h"
#include <omp.h>
#include <vector>
#include <queue>
#include <algorithm>

// ==============================================================================
// 1. PQ 离线训练：OpenMP 版 (维度级切分)
// ==============================================================================

inline PQData train_pq_omp(const float* base, size_t n, size_t dim,
                           size_t M = 8, size_t Ks = 256,
                           size_t max_iter = 20, uint64_t seed = 42, int n_threads = 4) {
    PQData pdata;
    pdata.config = PQConfig(M, Ks, dim);
    pdata.n = n;
    pdata.sub_dim = dim / M;
    
    pdata.codes.resize(n * M);
    pdata.centroids_soa.resize(M * pdata.sub_dim * Ks);

    if (n_threads <= 1) {
        return train_pq(base, n, dim, M, Ks, max_iter, seed);
    }

    omp_set_num_threads(n_threads);

    // 开启并行域
    #pragma omp parallel
    {
        // 【关键】这些 vector 必须声明在 parallel 块内部！
        // 这样每个线程才会拥有自己独立的内存空间，避免多个线程写同一个数组导致数据竞争。
        std::vector<float> sub_vectors(n * pdata.sub_dim);
        std::vector<float> centroids_aos(Ks * pdata.sub_dim);
        std::vector<int> assignments(n);

        // 使用 dynamic 调度：因为有的子空间可能迭代 5 次就收敛了，有的需要 20 次。
        // 动态调度能保证先做完的线程主动去领新的子空间任务，防止负载不均。
        #pragma omp for schedule(dynamic, 1)
        for (size_t m = 0; m < M; ++m) {
            size_t sub_offset = m * pdata.sub_dim;
            float* centroids_soa_m = pdata.centroids_soa.data() + m * pdata.sub_dim * Ks;

            // 提取子空间数据
            for (size_t i = 0; i < n; ++i) {
                memcpy(sub_vectors.data() + i * pdata.sub_dim,
                       base + i * dim + sub_offset,
                       pdata.sub_dim * sizeof(float));
            }

            // KMeans++ 初始化
            kmeanspp_init(sub_vectors.data(), n, pdata.sub_dim, centroids_aos.data(), Ks, seed + m);
            convert_centroids_aos_to_soa(centroids_aos.data(), centroids_soa_m, Ks, pdata.sub_dim);

            // KMeans 迭代
            for (size_t iter = 0; iter < max_iter; ++iter) {
                bool changed = kmeans_iteration_soa(sub_vectors.data(), n, pdata.sub_dim,
                                                    centroids_aos.data(), centroids_soa_m,
                                                    Ks, assignments);
                if (!changed) break;
            }

            // 最终编码分配
            batch_assign_centroids(sub_vectors.data(), n, pdata.sub_dim, centroids_soa_m, Ks,
                                   assignments, pdata.codes.data(), M, m);
        }
    }
    return pdata;
}

// ==============================================================================
// 2. PQ 在线粗排：OpenMP 版 (Base-level 切西瓜)
// ==============================================================================

inline std::vector<ScorePair> coarse_search_pq_omp(
    const PQData& pdata, const float* query, size_t p, int n_threads) 
{
    if (n_threads <= 1) {
        return coarse_search_pq(pdata, query, p);
    }

    // 主线程统一计算 LUT，开销极小且避免重复计算
    std::vector<float> lut = compute_pq_lut(pdata, query);
    
    size_t M = pdata.config.M;
    size_t Ks = pdata.config.Ks;
    const uint8_t* codes_ptr = pdata.codes.data();

    omp_set_num_threads(n_threads);
    
    // 提前为每个线程准备一个局部堆
    std::vector<std::vector<ScorePair>> local_heaps(n_threads);
    auto cmp = [](const ScorePair& a, const ScorePair& b) { return a.first < b.first; };

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        local_heaps[tid].reserve(p + 1);
        auto& heap = local_heaps[tid];

        // 【关键】查表操作每一轮的时间绝对一致，直接用 static 零开销切西瓜！
        #pragma omp for schedule(static)
        for (size_t i = 0; i < pdata.n; ++i) {
            const uint8_t* code = codes_ptr + i * M;
            float dist = 0.0f;
            
            // LUT 查表计算距离
            for (size_t m = 0; m < M; ++m) {
                dist += lut[m * Ks + code[m]];
            }

            // 维护局部堆
            if (heap.size() < p) {
                heap.push_back({dist, static_cast<uint32_t>(i)});
                if (heap.size() == p) {
                    std::make_heap(heap.begin(), heap.end(), cmp);
                }
            } else if (dist < heap.front().first) {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                heap.back() = {dist, static_cast<uint32_t>(i)};
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
    }

    // 退出并行域，主线程进行结果合并
    std::vector<ScorePair> global_heap;
    global_heap.reserve(p + 1);

    for (int t = 0; t < n_threads; ++t) {
        for (const auto& item : local_heaps[t]) {
            if (global_heap.size() < p) {
                global_heap.push_back(item);
                if (global_heap.size() == p) {
                    std::make_heap(global_heap.begin(), global_heap.end(), cmp);
                }
            } else if (item.first < global_heap.front().first) {
                std::pop_heap(global_heap.begin(), global_heap.end(), cmp);
                global_heap.back() = item;
                std::push_heap(global_heap.begin(), global_heap.end(), cmp);
            }
        }
    }

    std::sort(global_heap.begin(), global_heap.end(), cmp);
    return global_heap;
}

// ==============================================================================
// 3. 多线程完整搜索接口：OpenMP 版
// ==============================================================================

inline std::priority_queue<ScorePair> pq_search_omp(
    const PQData& pdata, const float* base, const float* query,
    size_t k, size_t p, int n_threads) 
{
    auto coarse_results = coarse_search_pq_omp(pdata, query, p, n_threads);
    return rerank_pq(base, query, coarse_results, pdata.config.dim, k);
}
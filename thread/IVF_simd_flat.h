#pragma once

#include <vector>
#include <queue>
#include <limits>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <random>

#include "simd_wrapper.h" // 引入 SIMD

using ScorePair = std::pair<float, uint32_t>;

// ==============================================================================
// 1. 无内存重排的 IVF 数据结构 (离散的二维数组)
// ==============================================================================
struct IVFData {
    size_t dim;
    size_t nlist;
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> inverted_lists; // 依然是离散的 ID 列表！
};

// ==============================================================================
// 2. 建库：SIMD + 无内存重排
// ==============================================================================
inline IVFData build_ivf(const float* base, size_t n, size_t dim, size_t nlist, size_t max_iter = 15) {
    IVFData index;
    index.dim = dim;
    index.nlist = nlist;
    index.centroids.resize(nlist * dim);
    index.inverted_lists.resize(nlist);

    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = i;
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < nlist; ++i) {
        std::memcpy(&index.centroids[i * dim], &base[perm[i] * dim], dim * sizeof(float));
    }

    std::vector<int> assignments(n, 0);

    for (size_t iter = 0; iter < max_iter; ++iter) {
        std::vector<float> new_centroids(nlist * dim, 0.0f);
        std::vector<int> counts(nlist, 0);

        for (size_t i = 0; i < n; ++i) {
            float min_dist = std::numeric_limits<float>::max();
            int best_c = 0;
            for (size_t c = 0; c < nlist; ++c) {
                // 【已替换为 SIMD 计算】
                float dist = l2_distance_simd(base + i * dim, &index.centroids[c * dim], dim);
                if (dist < min_dist) { min_dist = dist; best_c = c; }
            }
            assignments[i] = best_c;
            counts[best_c]++;
            for (size_t d = 0; d < dim; ++d) new_centroids[best_c * dim + d] += base[i * dim + d];
        }

        for (size_t c = 0; c < nlist; ++c) {
            if (counts[c] > 0) {
                for (size_t d = 0; d < dim; ++d) {
                    index.centroids[c * dim + d] = new_centroids[c * dim + d] / counts[c];
                }
            }
        }
    }

    // 依然用最原始的 push_back 挂载 ID，不搬运底库向量
    for (size_t i = 0; i < n; ++i) {
        index.inverted_lists[assignments[i]].push_back(i);
    }
    return index;
}

// ==============================================================================
// 3. 查表：SIMD + 离散内存访问 (触发 Cache Miss 的元凶)
// ==============================================================================
inline std::priority_queue<ScorePair> search_ivf(
    const IVFData& index, const float* base, const float* query, size_t k, size_t nprobe) 
{
    // 1. 彻底删掉 cmp_max，直接使用默认的最大堆
    std::priority_queue<ScorePair> coarse_heap;
    
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.centroids[c * index.dim], index.dim); // SIMD
        if (coarse_heap.size() < nprobe) {
            coarse_heap.push({dist, static_cast<uint32_t>(c)});
        } else if (dist < coarse_heap.top().first) {
            coarse_heap.pop(); 
            coarse_heap.push({dist, static_cast<uint32_t>(c)});
        }
    }

    std::vector<uint32_t> selected_clusters;
    selected_clusters.reserve(nprobe);
    while (!coarse_heap.empty()) {
        selected_clusters.push_back(coarse_heap.top().second); 
        coarse_heap.pop();
    }

    // 2. 精排堆也直接使用默认类型，且只声明一次
    std::priority_queue<ScorePair> fine_heap;
    
    for (uint32_t c : selected_clusters) {
        const auto& list = index.inverted_lists[c];
        for (uint32_t id : list) {
            // 【核心瓶颈】：此处虽然是 SIMD 计算，但 base + id * dim 是极其离散的内存跳跃！
            float dist = l2_distance_simd(query, base + id * index.dim, index.dim); 
            if (fine_heap.size() < k) {
                fine_heap.push({dist, id});
            } else if (dist < fine_heap.top().first) {
                fine_heap.pop(); 
                fine_heap.push({dist, id});
            }
        }
    }
    
    // 3. 完美匹配函数签名的返回类型
    return fine_heap;
}
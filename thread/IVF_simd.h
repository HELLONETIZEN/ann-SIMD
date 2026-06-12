#pragma once

#include <vector>
#include <queue>
#include <limits>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>

// 引入我们的 SIMD 接口库
#include "simd_wrapper.h"

using ScorePair = std::pair<float, uint32_t>;

#ifndef IVF_SEARCH_STATS_DEFINED
#define IVF_SEARCH_STATS_DEFINED
struct IvfSearchStats {
    unsigned long long queries;
    unsigned long long coarse_distances;
    unsigned long long fine_distances;
    unsigned long long candidates;

    IvfSearchStats()
        : queries(0), coarse_distances(0), fine_distances(0), candidates(0) {}

    void clear() {
        queries = 0;
        coarse_distances = 0;
        fine_distances = 0;
        candidates = 0;
    }

    void add(const IvfSearchStats& other) {
        queries += other.queries;
        coarse_distances += other.coarse_distances;
        fine_distances += other.fine_distances;
        candidates += other.candidates;
    }
};
#endif

#ifndef IVF_PREFETCH_AHEAD
#define IVF_PREFETCH_AHEAD 8
#endif

// ==============================================================================
// 0. 核心算子：基于 simd_wrapper 的极速 L2 距离计算
// ==============================================================================
inline float l2_distance_simd(const float* a, const float* b, size_t dim) {
    SimdFloat32x4 sum_vec = SimdFloat32x4::zero();
    size_t i = 0;
    
    // 每次处理 4 个维度
    for (; i + 4 <= dim; i += 4) {
        SimdFloat32x4 va(a + i);
        SimdFloat32x4 vb(b + i);
        SimdFloat32x4 diff = va - vb;
        sum_vec += diff * diff; // 自动调用 operator* 和 operator+=
    }
    
    float sum = sum_vec.horizontal_sum();
    
    // 处理尾部不足 4 维的部分
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

// ==============================================================================
// 1. 内存重排后的 IVF 数据结构
// ==============================================================================
struct IVFDataSIMD {
    size_t dim;
    size_t nlist;
    std::vector<float> centroids; 
    
    // --- 【核心优化】：Cache-friendly 连续内存布局 ---
    // list_offsets[c] 表示第 c 个簇的数据在下面两个数组里的起始下标
    std::vector<size_t> list_offsets;      
    // 物理连续存储的向量数据！大小为 n * dim
    std::vector<float> rearranged_base;    
    // 物理连续存储的原始 ID！大小为 n
    std::vector<uint32_t> rearranged_ids;  
};

inline void ivf_prefetch_read(const void* ptr) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#else
    (void)ptr;
#endif
}

inline void sort_ivf_clusters_by_memory_order(
    const IVFDataSIMD& index, std::vector<uint32_t>& clusters) {
    std::sort(clusters.begin(), clusters.end(),
              [&index](uint32_t a, uint32_t b) {
                  return index.list_offsets[a] < index.list_offsets[b];
              });
}

inline std::vector<uint32_t> select_ivf_clusters_simd(
    const IVFDataSIMD& index, const float* query, size_t nprobe,
    bool sort_by_memory_order = true, IvfSearchStats* stats = nullptr) {
    std::priority_queue<ScorePair> coarse_heap;

    if (stats != nullptr) {
        stats->coarse_distances +=
            static_cast<unsigned long long>(index.nlist);
    }
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.centroids[c * index.dim], index.dim);

        if (coarse_heap.size() < nprobe) {
            coarse_heap.push({dist, static_cast<uint32_t>(c)});
        } else if (dist < coarse_heap.top().first) {
            coarse_heap.pop();
            coarse_heap.push({dist, static_cast<uint32_t>(c)});
        }
    }

    std::vector<uint32_t> selected_clusters;
    selected_clusters.reserve(std::min(nprobe, index.nlist));
    while (!coarse_heap.empty()) {
        selected_clusters.push_back(coarse_heap.top().second);
        coarse_heap.pop();
    }
    if (sort_by_memory_order) sort_ivf_clusters_by_memory_order(index, selected_clusters);
    return selected_clusters;
}

// ==============================================================================
// 2. 步骤一：IVF 索引构建 (KMeans + 内存重排)
// ==============================================================================
inline IVFDataSIMD build_ivf_simd(const float* base, size_t n, size_t dim, size_t nlist, size_t max_iter = 15) {
    IVFDataSIMD index;
    index.dim = dim;
    index.nlist = nlist;
    index.centroids.resize(nlist * dim);
    
    // 随机初始化质心
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = i;
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < nlist; ++i) {
        std::memcpy(&index.centroids[i * dim], &base[perm[i] * dim], dim * sizeof(float));
    }

    std::vector<int> assignments(n, 0); 
    std::vector<size_t> counts(nlist, 0);

    // KMeans 迭代 (这里也换成了 SIMD 计算加速离线训练)
    for (size_t iter = 0; iter < max_iter; ++iter) {
        std::vector<float> new_centroids(nlist * dim, 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        for (size_t i = 0; i < n; ++i) {
            float min_dist = std::numeric_limits<float>::max();
            int best_c = 0;
            
            for (size_t c = 0; c < nlist; ++c) {
                float dist = l2_distance_simd(base + i * dim, &index.centroids[c * dim], dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_c = c;
                }
            }
            assignments[i] = best_c;
            counts[best_c]++;
            
            for (size_t d = 0; d < dim; ++d) {
                new_centroids[best_c * dim + d] += base[i * dim + d];
            }
        }

        for (size_t c = 0; c < nlist; ++c) {
            if (counts[c] > 0) {
                for (size_t d = 0; d < dim; ++d) {
                    index.centroids[c * dim + d] = new_centroids[c * dim + d] / counts[c];
                }
            }
        }
    }

    // --- 【核心优化】：执行内存重排 (Memory Rearrangement) ---
    index.list_offsets.resize(nlist + 1, 0);
    // 计算前缀和，得到每个簇在连续数组中的起始 offset
    for (size_t c = 0; c < nlist; ++c) {
        index.list_offsets[c + 1] = index.list_offsets[c] + counts[c];
    }

    index.rearranged_base.resize(n * dim);
    index.rearranged_ids.resize(n);
    
    // 临时标记每个簇当前写到了哪个位置
    std::vector<size_t> write_cursors = index.list_offsets;

    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        size_t cursor = write_cursors[c];
        
        // 把向量本体硬拷贝到连续的新数组里
        std::memcpy(&index.rearranged_base[cursor * dim], &base[i * dim], dim * sizeof(float));
        // 同步记录下原始 ID
        index.rearranged_ids[cursor] = i;
        
        write_cursors[c]++;
    }

    return index;
}

// ==============================================================================
// 3. 步骤二：IVF 在线查询 (SIMD 极速版 + Cache Friendly)
// ==============================================================================
inline std::priority_queue<ScorePair> search_ivf_simd(
    const IVFDataSIMD& index, const float* query, size_t k, size_t nprobe,
    IvfSearchStats* stats = nullptr) 
{
    if (stats != nullptr) ++stats->queries;
    std::vector<uint32_t> selected_clusters =
        select_ivf_clusters_simd(index, query, nprobe, true, stats);

    // --- 阶段 B：精排 (Fine Search) 纯连续内存读取 ---
    // 同样直接使用原生默认堆
    std::priority_queue<ScorePair> fine_heap;

    for (uint32_t c : selected_clusters) {
        size_t start = index.list_offsets[c];
        size_t end   = index.list_offsets[c + 1];
        if (stats != nullptr) {
            const unsigned long long cluster_size =
                static_cast<unsigned long long>(end - start);
            stats->fine_distances += cluster_size;
            stats->candidates += cluster_size;
        }
        
        // 【此时的循环是极度线性的，硬件预取器可以完美起飞】
        for (size_t i = start; i < end; ++i) {
            const size_t prefetch_i = i + static_cast<size_t>(IVF_PREFETCH_AHEAD);
            if (prefetch_i < end) {
                ivf_prefetch_read(&index.rearranged_base[prefetch_i * index.dim]);
                ivf_prefetch_read(&index.rearranged_ids[prefetch_i]);
            }
            // 直接从重排后的紧凑数组取向量
            float dist = l2_distance_simd(query, &index.rearranged_base[i * index.dim], index.dim);
            
            if (fine_heap.size() < k) {
                // 存入真实 ID
                fine_heap.push({dist, index.rearranged_ids[i]});
            } else if (dist < fine_heap.top().first) {
                fine_heap.pop();
                fine_heap.push({dist, index.rearranged_ids[i]});
            }
        }
    }

    // 完美匹配函数返回值类型
    return fine_heap;
}

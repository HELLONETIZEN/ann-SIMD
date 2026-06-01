#pragma once

#include <vector>
#include <queue>
#include <cmath>
#include <limits>
#include <cstring>
#include <iostream>
#include <random>
#include <algorithm>
#include <omp.h>
#include "IVF_simd.h" // 复用 l2_distance_simd

// ============================================================================
// [辅助工具]
// ============================================================================
inline void update_max_heap(std::priority_queue<ScorePair>& heap, float dist, uint32_t id, size_t k) {
    if (heap.size() < k) {
        heap.push({dist, id});
    } else if (dist < heap.top().first) {
        heap.pop();
        heap.push({dist, id});
    }
}

// ============================================================================
// [核心工具组件] 通用极简 KMeans 训练器 (支持多线程)
// ============================================================================
inline void mini_kmeans(const std::vector<float>& data, size_t n, size_t dim, size_t k, size_t max_iter, 
                        std::vector<float>& centroids, std::vector<int>& assignments) 
{
    centroids.resize(k * dim);
    assignments.resize(n, 0);
    if (n == 0) return;

    std::mt19937 rng(42);
    std::vector<size_t> perm(n);
    for (size_t i = 0; i < n; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < k; ++i) {
        size_t idx = perm[i % n]; 
        std::memcpy(&centroids[i * dim], &data[idx * dim], dim * sizeof(float));
    }

    for (size_t iter = 0; iter < max_iter; ++iter) {
        std::vector<float> new_centroids(k * dim, 0.0f);
        std::vector<size_t> counts(k, 0);

        #pragma omp parallel
        {
            std::vector<float> local_centroids(k * dim, 0.0f);
            std::vector<size_t> local_counts(k, 0);

            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                float min_dist = std::numeric_limits<float>::max();
                int best_c = 0;
                for (size_t c = 0; c < k; ++c) {
                    float dist = l2_distance_simd(&data[i * dim], &centroids[c * dim], dim);
                    if (dist < min_dist) { min_dist = dist; best_c = c; }
                }
                assignments[i] = best_c;
                local_counts[best_c]++;
                for (size_t d = 0; d < dim; ++d) local_centroids[best_c * dim + d] += data[i * dim + d];
            }

            #pragma omp critical
            {
                for (size_t c = 0; c < k; ++c) {
                    counts[c] += local_counts[c];
                    for (size_t d = 0; d < dim; ++d) new_centroids[c * dim + d] += local_centroids[c * dim + d];
                }
            }
        }

        for (size_t c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                for (size_t d = 0; d < dim; ++d) centroids[c * dim + d] = new_centroids[c * dim + d] / counts[c];
            }
        }
    }
}

// ============================================================================
// 方案一：Global PQ + IVF (先全局量化，再分簇)
// ============================================================================
struct IVFPQ_Method1_Data {
    size_t dim, nlist, M, Ks, sub_dim;
    std::vector<float> coarse_centroids;
    std::vector<float> global_pq_centroids; // 仅有 1 个全局码本
    
    std::vector<size_t> list_offsets;
    std::vector<uint8_t> rearranged_pq_codes;
    std::vector<uint32_t> rearranged_ids;
};

inline IVFPQ_Method1_Data build_method1_global_pq(
    const float* base, size_t n, size_t dim, size_t nlist, size_t M, size_t Ks=256) 
{
    IVFPQ_Method1_Data index;
    index.dim = dim; index.nlist = nlist; index.M = M; index.Ks = Ks; index.sub_dim = dim / M;
    
    std::cout << "  [Method 1] 1. 训练 IVF 粗聚类中心 (Global)..." << std::endl;
    std::vector<float> base_vec(base, base + n * dim);
    std::vector<int> assignments;
    mini_kmeans(base_vec, n, dim, nlist, 10, index.coarse_centroids, assignments);

    std::cout << "  [Method 1] 2. 对全局数据进行 PQ 训练与编码..." << std::endl;
    index.global_pq_centroids.resize(M * Ks * index.sub_dim);
    std::vector<uint8_t> temp_pq_codes(n * M);

    for (size_t m = 0; m < M; ++m) {
        std::vector<float> sub_data(n * index.sub_dim);
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(&sub_data[i * index.sub_dim], &base[i * dim + m * index.sub_dim], index.sub_dim * sizeof(float));
        }
        std::vector<float> sub_centroids;
        std::vector<int> sub_assigns;
        mini_kmeans(sub_data, n, index.sub_dim, Ks, 10, sub_centroids, sub_assigns); 

        std::memcpy(&index.global_pq_centroids[m * Ks * index.sub_dim], sub_centroids.data(), Ks * index.sub_dim * sizeof(float));
        for (size_t i = 0; i < n; ++i) temp_pq_codes[i * M + m] = static_cast<uint8_t>(sub_assigns[i]);
    }

    std::cout << "  [Method 1] 3. 内存重排..." << std::endl;
    index.list_offsets.resize(nlist + 1, 0);
    std::vector<size_t> counts(nlist, 0);
    for(size_t i=0; i<n; ++i) counts[assignments[i]]++;
    for(size_t c=0; c<nlist; ++c) index.list_offsets[c+1] = index.list_offsets[c] + counts[c];
    
    index.rearranged_pq_codes.resize(n * M);
    index.rearranged_ids.resize(n);
    std::vector<size_t> cursors = index.list_offsets;

    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        size_t pos = cursors[c]++;
        index.rearranged_ids[pos] = i;
        std::memcpy(&index.rearranged_pq_codes[pos * M], &temp_pq_codes[i * M], M * sizeof(uint8_t));
    }
    return index;
}

inline std::priority_queue<ScorePair> search_method1_global_pq(
    const IVFPQ_Method1_Data& index, const float* query, size_t k, size_t nprobe) 
{
    std::priority_queue<ScorePair> coarse_heap;
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.coarse_centroids[c * index.dim], index.dim);
        update_max_heap(coarse_heap, dist, static_cast<uint32_t>(c), nprobe);
    }
    std::vector<uint32_t> selected_clusters;
    while (!coarse_heap.empty()) { selected_clusters.push_back(coarse_heap.top().second); coarse_heap.pop(); }

    std::priority_queue<ScorePair> fine_heap;
    
    // Query 只建立 1 张 LUT 距离表
    std::vector<float> global_lut(index.M * index.Ks);
    for (size_t m = 0; m < index.M; ++m) {
        for (size_t ks = 0; ks < index.Ks; ++ks) {
            global_lut[m * index.Ks + ks] = l2_distance_simd(
                query + m * index.sub_dim, 
                &index.global_pq_centroids[m * index.Ks * index.sub_dim + ks * index.sub_dim], 
                index.sub_dim);
        }
    }

    for (uint32_t c : selected_clusters) {
        size_t start = index.list_offsets[c];
        size_t end   = index.list_offsets[c + 1];
        
        for (size_t i = start; i < end; ++i) {
            const uint8_t* code = &index.rearranged_pq_codes[i * index.M];
            float dist = 0.0f;
            for (size_t m = 0; m < index.M; ++m) dist += global_lut[m * index.Ks + code[m]]; 
            
            update_max_heap(fine_heap, dist, index.rearranged_ids[i], k);
        }
    }
    return fine_heap;
}

// ============================================================================
// 方案二：IVF + Local PQ (先分簇，然后在每个簇内部单独训一个 PQ)
// ============================================================================
struct IVFPQ_Method2_Data {
    size_t dim, nlist, M, Ks, sub_dim;
    std::vector<float> coarse_centroids;
    std::vector<std::vector<float>> local_pq_centroids; // NLIST 个独立码本
    std::vector<size_t> list_offsets;
    std::vector<uint8_t> rearranged_pq_codes;
    std::vector<uint32_t> rearranged_ids;
};

inline IVFPQ_Method2_Data build_method2_local_pq(
    const float* base, size_t n, size_t dim, size_t nlist, size_t M, size_t Ks=256) 
{
    IVFPQ_Method2_Data index;
    index.dim = dim; index.nlist = nlist; index.M = M; index.Ks = Ks; index.sub_dim = dim / M;
    
    std::cout << "  [Method 2] 1. 训练 IVF 粗聚类中心..." << std::endl;
    std::vector<float> base_vec(base, base + n * dim);
    std::vector<int> assignments;
    mini_kmeans(base_vec, n, dim, nlist, 10, index.coarse_centroids, assignments);

    std::cout << "  [Method 2] 2. 为 " << nlist << " 个簇分别训练独立的 PQ 码本" << std::endl;
    index.local_pq_centroids.resize(nlist);
    std::vector<uint8_t> temp_pq_codes(n * M);

    #pragma omp parallel for schedule(dynamic) 
    for (size_t c = 0; c < nlist; ++c) {
        index.local_pq_centroids[c].resize(M * Ks * index.sub_dim, 0.0f);
        
        std::vector<size_t> cluster_ids;
        for (size_t i = 0; i < n; ++i) {
            if (static_cast<size_t>(assignments[i]) == c) cluster_ids.push_back(i);
        }
        size_t cn = cluster_ids.size();
        if (cn == 0) continue;

        for (size_t m = 0; m < M; ++m) {
            std::vector<float> sub_data(cn * index.sub_dim);
            for (size_t i = 0; i < cn; ++i) {
                std::memcpy(&sub_data[i * index.sub_dim], &base[cluster_ids[i] * dim + m * index.sub_dim], index.sub_dim * sizeof(float));
            }
            std::vector<float> sub_centroids;
            std::vector<int> sub_assigns;
            size_t actual_ks = std::min(Ks, cn); 
            mini_kmeans(sub_data, cn, index.sub_dim, actual_ks, 3, sub_centroids, sub_assigns); 

            std::memcpy(&index.local_pq_centroids[c][m * Ks * index.sub_dim], sub_centroids.data(), actual_ks * index.sub_dim * sizeof(float));
            for (size_t i = 0; i < cn; ++i) temp_pq_codes[cluster_ids[i] * M + m] = static_cast<uint8_t>(sub_assigns[i]);
        }
    }

    std::cout << "  [Method 2] 3. 内存重排..." << std::endl;
    index.list_offsets.resize(nlist + 1, 0);
    std::vector<size_t> counts(nlist, 0);
    for(size_t i=0; i<n; ++i) counts[assignments[i]]++;
    for(size_t c=0; c<nlist; ++c) index.list_offsets[c+1] = index.list_offsets[c] + counts[c];
    
    index.rearranged_pq_codes.resize(n * M);
    index.rearranged_ids.resize(n);
    std::vector<size_t> cursors = index.list_offsets;

    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        size_t pos = cursors[c]++;
        index.rearranged_ids[pos] = i;
        std::memcpy(&index.rearranged_pq_codes[pos * M], &temp_pq_codes[i * M], M * sizeof(uint8_t));
    }
    return index;
}

inline std::priority_queue<ScorePair> search_method2_local_pq(
    const IVFPQ_Method2_Data& index, const float* query, size_t k, size_t nprobe) 
{
    std::priority_queue<ScorePair> coarse_heap;
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.coarse_centroids[c * index.dim], index.dim);
        update_max_heap(coarse_heap, dist, static_cast<uint32_t>(c), nprobe);
    }
    std::vector<uint32_t> selected_clusters;
    while (!coarse_heap.empty()) { selected_clusters.push_back(coarse_heap.top().second); coarse_heap.pop(); }

    std::priority_queue<ScorePair> fine_heap;
    
    // 【关键优化】：将 local_lut 的内存分配提到了外层，避免动态内存灾难！
    std::vector<float> local_lut(index.M * index.Ks);

    for (uint32_t c : selected_clusters) {
        // 直接覆写 local_lut 即可
        for (size_t m = 0; m < index.M; ++m) {
            for (size_t ks = 0; ks < index.Ks; ++ks) {
                local_lut[m * index.Ks + ks] = l2_distance_simd(
                    query + m * index.sub_dim, 
                    &index.local_pq_centroids[c][m * index.Ks * index.sub_dim + ks * index.sub_dim], 
                    index.sub_dim);
            }
        }

        size_t start = index.list_offsets[c];
        size_t end   = index.list_offsets[c + 1];
        for (size_t i = start; i < end; ++i) {
            const uint8_t* code = &index.rearranged_pq_codes[i * index.M];
            float dist = 0.0f;
            for (size_t m = 0; m < index.M; ++m) dist += local_lut[m * index.Ks + code[m]]; 
            
            update_max_heap(fine_heap, dist, index.rearranged_ids[i], k);
        }
    }
    return fine_heap;
}
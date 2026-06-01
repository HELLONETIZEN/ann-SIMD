#pragma once

#include <vector>
#include <queue>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <algorithm>
#include <limits>
#include <omp.h>
#include "IVF_simd.h" 
#include "ivfpq_ablation.h" // 借用 mini_kmeans 和 update_max_heap

// ==============================================================================
// 1. 数据结构 (保持不变)
// ==============================================================================
struct IVFPQDataSIMD {
    size_t dim, nlist, M, Ks, sub_dim;
    std::vector<float> coarse_centroids;
    std::vector<float> pq_centroids; 
    std::vector<size_t> list_offsets;
    std::vector<uint8_t> rearranged_pq_codes;
    std::vector<uint32_t> rearranged_ids;
};

// ==============================================================================
// 2. 建库引擎 (核心优化：引入降采样与解耦编码)
// ==============================================================================
inline IVFPQDataSIMD build_ivfpq_simd_refactored(
    const float* base, size_t n, size_t dim, 
    size_t nlist, size_t M, size_t Ks = 256, size_t coarse_iter = 15, size_t pq_iter = 40)
{
    IVFPQDataSIMD index;
    index.dim = dim; index.nlist = nlist; index.M = M; index.Ks = Ks; index.sub_dim = dim / M;

    // --------------------------------------------------------------------------
    // 步骤 1: 训练 IVF 粗聚类中心
    // --------------------------------------------------------------------------
    std::cout << "  [Method 3 Opt] 1. 训练 IVF 粗聚类中心..." << std::endl;
    index.coarse_centroids.resize(nlist * dim);
    std::vector<int> assignments;
    std::vector<float> base_vec(base, base + n * dim);
    mini_kmeans(base_vec, n, dim, nlist, coarse_iter, index.coarse_centroids, assignments);

    // --------------------------------------------------------------------------
    // 步骤 2: 计算全体残差
    // --------------------------------------------------------------------------
    std::cout << "  [Method 3 Opt] 2. 计算全体数据残差..." << std::endl;
    std::vector<float> residuals(n * dim);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        for (size_t d = 0; d < dim; ++d) {
            residuals[i * dim + d] = base[i * dim + d] - index.coarse_centroids[c * dim + d];
        }
    }

    // --------------------------------------------------------------------------
    // 步骤 3: 降采样并训练 PQ 全局码本 (解决收敛灾难)
    // --------------------------------------------------------------------------
    // 经验值：每个聚类中心分配 256 个训练样本通常足以收敛
    size_t train_size = std::min(n, Ks * 256); 
    std::cout << "  [Method 3 Opt] 3. 抽取 " << train_size << " 个样本训练 PQ 码本 (Iter=" << pq_iter << ")..." << std::endl;
    
    std::vector<size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<float> sampled_residuals(train_size * dim);
    for (size_t i = 0; i < train_size; ++i) {
        std::memcpy(&sampled_residuals[i * dim], &residuals[perm[i] * dim], dim * sizeof(float));
    }

    index.pq_centroids.resize(M * Ks * index.sub_dim, 0.0f);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t m = 0; m < M; ++m) {
        std::vector<float> sub_data(train_size * index.sub_dim);
        for (size_t i = 0; i < train_size; ++i) {
            std::memcpy(&sub_data[i * index.sub_dim], &sampled_residuals[i * dim + m * index.sub_dim], index.sub_dim * sizeof(float));
        }
        std::vector<float> sub_centroids;
        std::vector<int> dummy_assigns; 
        // 使用更高的迭代次数 (pq_iter) 保证残差空间充分散开
        mini_kmeans(sub_data, train_size, index.sub_dim, Ks, pq_iter, sub_centroids, dummy_assigns); 
        std::memcpy(&index.pq_centroids[m * Ks * index.sub_dim], sub_centroids.data(), Ks * index.sub_dim * sizeof(float));
    }

    // --------------------------------------------------------------------------
    // 步骤 4: 对全体残差进行严格 PQ 编码 (独立剥离的步骤)
    // --------------------------------------------------------------------------
    std::cout << "  [Method 3 Opt] 4. 对全体数据进行量化编码..." << std::endl;
    std::vector<uint8_t> temp_pq_codes(n * M);
    
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        for (size_t m = 0; m < M; ++m) {
            float min_dist = std::numeric_limits<float>::max();
            int best_ks = 0;
            const float* sub_res = &residuals[i * dim + m * index.sub_dim];
            const float* codebook = &index.pq_centroids[m * Ks * index.sub_dim];
            
            for (size_t ks = 0; ks < Ks; ++ks) {
                float dist = l2_distance_simd(sub_res, codebook + ks * index.sub_dim, index.sub_dim);
                if (dist < min_dist) { 
                    min_dist = dist; 
                    best_ks = ks; 
                }
            }
            temp_pq_codes[i * M + m] = static_cast<uint8_t>(best_ks);
        }
    }

    // --------------------------------------------------------------------------
    // 步骤 5: 内存重排 (倒排表构建)
    // --------------------------------------------------------------------------
    std::cout << "  [Method 3 Opt] 5. 倒排表内存重排..." << std::endl;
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

// ==============================================================================
// 3. 在线检索算子 (基本保持不变，这是完全正确的逻辑)
// ==============================================================================
inline std::priority_queue<ScorePair> search_ivfpq_simd_refactored(
    const IVFPQDataSIMD& index, const float* query, size_t k, size_t nprobe) 
{
    std::priority_queue<ScorePair> coarse_heap;
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.coarse_centroids[c * index.dim], index.dim);
        update_max_heap(coarse_heap, dist, static_cast<uint32_t>(c), nprobe);
    }

    std::vector<uint32_t> selected_clusters;
    while (!coarse_heap.empty()) {
        selected_clusters.push_back(coarse_heap.top().second);
        coarse_heap.pop();
    }

    std::priority_queue<ScorePair> fine_heap;
    std::vector<float> q_residual(index.dim);
    std::vector<float> lut(index.M * index.Ks);

    for (uint32_t c : selected_clusters) {
        const float* centroid = &index.coarse_centroids[c * index.dim];
        for (size_t d = 0; d < index.dim; ++d) q_residual[d] = query[d] - centroid[d];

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
            update_max_heap(fine_heap, dist, index.rearranged_ids[i], k);
        }
    }
    return fine_heap;
}
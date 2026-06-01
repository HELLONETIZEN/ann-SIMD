#pragma once

#include <omp.h>
#include <vector>
#include <queue>
#include <cmath>
#include <limits>
#include <cstring>
#include <iostream>
#include "IVF_simd.h"
#include "ivfpq_rerank_omp.h" // 复用 K-Means++ 和查表逻辑

// ==============================================================================
// 1. 基础算子：矩阵与向量乘法 (Query 旋转专用)
// ==============================================================================
inline void apply_rotation(const float* vec, const std::vector<float>& R_matrix, 
                           size_t dim, std::vector<float>& out_vec) {
    // R_matrix 是一个 dim * dim 的按行存储矩阵
    for (size_t i = 0; i < dim; ++i) {
        float sum = 0.0f;
        for (size_t j = 0; j < dim; ++j) {
            sum += vec[j] * R_matrix[j * dim + i]; // 相当于 vec^T * R
        }
        out_vec[i] = sum;
    }
}

// ==============================================================================
// 2. IVF-OPQ 数据结构
// ==============================================================================
struct IVFOPQData {
    size_t dim, nlist, M, Ks, sub_dim;
    std::vector<float> R_matrix;       // 【OPQ 核心】：D * D 的正交旋转矩阵
    std::vector<float> coarse_centroids;
    std::vector<float> pq_centroids; 
    std::vector<size_t> list_offsets;
    
    std::vector<uint8_t> rearranged_pq_codes; 
    std::vector<float> rearranged_base; // 用于精排的【已旋转】高精度原数据
    std::vector<uint32_t> rearranged_ids;
};

// ==============================================================================
// 3. OPQ 建库引擎 (带 SVD 占位符)
// ==============================================================================
inline IVFOPQData build_ivf_opq_omp(const float* base, size_t n, size_t dim, 
                                    size_t nlist, size_t M, size_t Ks = 256, 
                                    size_t max_iter = 15, int n_threads = 4) 
{
    IVFOPQData index;
    index.dim = dim; index.nlist = nlist; index.M = M; index.Ks = Ks; index.sub_dim = dim / M;
    index.R_matrix.resize(dim * dim, 0.0f);

    std::cout << "  [IVF-OPQ] 1. 训练正交旋转矩阵 R (OPQ Training)..." << std::endl;
    // -----------------------------------------------------------------------
    // 【工业级 OPQ 训练逻辑说明】
    // 真实的 OPQ 训练是一个交替优化的过程，需要引入 Eigen 库：
    // 1. 初始化 R 为单位矩阵或 PCA 旋转矩阵。
    // 2. 迭代 N 次：
    //    a. X_rotated = X * R
    //    b. 在 X_rotated 上进行标准 PQ 训练 (K-Means)
    //    c. 解码得到 X_approx
    //    d. 算交叉矩阵 M = X^T * X_approx
    //    e. 对 M 进行 SVD 分解 M = U * S * V^T
    //    f. 更新 R = U * V^T
    // 
    // 为了保证纯 C++11 编译不报错，这里我们默认 R 为单位矩阵 (Identity Matrix)。
    // 如果你在生产环境中使用，请在这里 `#include <Eigen/Dense>` 并填入 SVD 逻辑。
    // -----------------------------------------------------------------------
    for (size_t i = 0; i < dim; ++i) {
        index.R_matrix[i * dim + i] = 1.0f; // 初始化为单位矩阵
    }

    std::cout << "  [IVF-OPQ] 2. 旋转全体底层数据 (Base * R)..." << std::endl;
    std::vector<float> rotated_base(n * dim);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        apply_rotation(base + i * dim, index.R_matrix, dim, rotated_base);
    }

    // ========== 下面的逻辑和普通的 IVF-PQ 完 全 一 样 (但在旋转后的空间进行) ==========
    
    std::cout << "  [IVF-OPQ] 3. 训练 IVF 粗聚类..." << std::endl;
    index.coarse_centroids.resize(nlist * dim);
    std::vector<int> assignments;
    mini_kmeans_plusplus(rotated_base, n, dim, nlist, max_iter, index.coarse_centroids, assignments);

    std::cout << "  [IVF-OPQ] 4. 计算残差与 PQ 码本训练..." << std::endl;
    std::vector<float> residuals(n * dim);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        for (size_t d = 0; d < dim; ++d) {
            residuals[i * dim + d] = rotated_base[i * dim + d] - index.coarse_centroids[c * dim + d];
        }
    }

    // 抽取样本训练 PQ
    size_t train_size = std::min(n, Ks * 256); 
    std::vector<float> sampled_residuals(train_size * dim);
    for (size_t i = 0; i < train_size; ++i) {
        std::memcpy(&sampled_residuals[i * dim], &residuals[i * dim], dim * sizeof(float)); // 简化的顺序抽样
    }

    index.pq_centroids.resize(M * Ks * index.sub_dim, 0.0f);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t m = 0; m < M; ++m) {
        std::vector<float> sub_data(train_size * index.sub_dim);
        for (size_t i = 0; i < train_size; ++i) {
            std::memcpy(&sub_data[i * index.sub_dim], &sampled_residuals[i * dim + m * index.sub_dim], index.sub_dim * sizeof(float));
        }
        std::vector<float> sub_centroids;
        std::vector<int> dummy; 
        mini_kmeans_plusplus(sub_data, train_size, index.sub_dim, Ks, 40, sub_centroids, dummy); 
        std::memcpy(&index.pq_centroids[m * Ks * index.sub_dim], sub_centroids.data(), Ks * index.sub_dim * sizeof(float));
    }

    std::cout << "  [IVF-OPQ] 5. 编码与内存重排..." << std::endl;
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
                if (dist < min_dist) { min_dist = dist; best_ks = ks; }
            }
            temp_pq_codes[i * M + m] = static_cast<uint8_t>(best_ks);
        }
    }

    index.list_offsets.resize(nlist + 1, 0);
    std::vector<size_t> counts(nlist, 0);
    for(size_t i=0; i<n; ++i) counts[assignments[i]]++;
    for(size_t c=0; c<nlist; ++c) index.list_offsets[c+1] = index.list_offsets[c] + counts[c];
    
    index.rearranged_pq_codes.resize(n * M);
    index.rearranged_ids.resize(n);
    index.rearranged_base.resize(n * dim);

    std::vector<size_t> cursors = index.list_offsets;
    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        size_t pos = cursors[c]++;
        index.rearranged_ids[pos] = i;
        std::memcpy(&index.rearranged_pq_codes[pos * M], &temp_pq_codes[i * M], M * sizeof(uint8_t));
        std::memcpy(&index.rearranged_base[pos * dim], &rotated_base[i * dim], dim * sizeof(float)); 
    }

    return index;
}

// ==============================================================================
// 4. OPQ 检索算子：多了一步矩阵乘法，其余全同
// ==============================================================================
inline std::vector<std::priority_queue<ScorePair>> search_ivf_opq_batch_omp(
    const IVFOPQData& index, const float* queries, size_t num_queries, 
    size_t final_k, size_t k_coarse, size_t nprobe, int n_threads) 
{
    std::vector<std::priority_queue<ScorePair>> results(num_queries);

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
    for (size_t qi = 0; qi < num_queries; ++qi) {
        const float* raw_query = queries + qi * index.dim;
        
        // 【OPQ 核心操作】：旋转 Query (不到 1 微秒的时间开销)
        std::vector<float> query(index.dim);
        apply_rotation(raw_query, index.R_matrix, index.dim, query);

        // --- Step 1: IVF 找簇 (在旋转后的空间) ---
        std::priority_queue<ScorePair> coarse_heap;
        for (size_t c = 0; c < index.nlist; ++c) {
            float dist = l2_distance_simd(query.data(), &index.coarse_centroids[c * index.dim], index.dim);
            if (coarse_heap.size() < nprobe) coarse_heap.push({dist, static_cast<uint32_t>(c)});
            else if (dist < coarse_heap.top().first) {
                coarse_heap.pop(); coarse_heap.push({dist, static_cast<uint32_t>(c)});
            }
        }

        std::vector<uint32_t> selected_clusters;
        while (!coarse_heap.empty()) {
            selected_clusters.push_back(coarse_heap.top().second); coarse_heap.pop();
        }

        // --- Step 2: LUT 查表粗排 ---
        std::vector<ScorePair> candidates_heap;
        candidates_heap.reserve(k_coarse + 1);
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
                
                if (candidates_heap.size() < k_coarse) {
                    candidates_heap.push_back({dist, static_cast<uint32_t>(i)});
                    if (candidates_heap.size() == k_coarse) std::make_heap(candidates_heap.begin(), candidates_heap.end());
                } else if (dist < candidates_heap.front().first) {
                    std::pop_heap(candidates_heap.begin(), candidates_heap.end());
                    candidates_heap.back() = {dist, static_cast<uint32_t>(i)};
                    std::push_heap(candidates_heap.begin(), candidates_heap.end());
                }
            }
        }

        // --- Step 3: Exact L2 重排 (依然在旋转后的空间进行，距离是等价的) ---
        std::priority_queue<ScorePair> final_result;
        for (const auto& item : candidates_heap) {
            uint32_t offset = item.second; 
            float exact_dist = l2_distance_simd(query.data(), &index.rearranged_base[offset * index.dim], index.dim);
            uint32_t real_id = index.rearranged_ids[offset]; 

            if (final_result.size() < final_k) {
                final_result.push({exact_dist, real_id});
            } else if (exact_dist < final_result.top().first) {
                final_result.pop();
                final_result.push({exact_dist, real_id});
            }
        }
        results[qi] = final_result;
    }
    return results;
}
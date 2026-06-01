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

// ============================================================================
// 1. 工业级 KMeans++ (带空簇救援与完美同步)
// ============================================================================
inline void mini_kmeans_plusplus(const std::vector<float>& data, size_t n, size_t dim, size_t k, size_t max_iter, 
                                 std::vector<float>& centroids, std::vector<int>& assignments) 
{
    centroids.resize(k * dim);
    assignments.resize(n, 0);
    if (n == 0 || k == 0) return;

    std::mt19937 rng(42);
    
    // --- K-Means++ 初始化 ---
    std::uniform_int_distribution<size_t> uni_init(0, n - 1);
    size_t first_center = uni_init(rng);
    std::memcpy(&centroids[0], &data[first_center * dim], dim * sizeof(float));

    std::vector<float> min_dists(n, std::numeric_limits<float>::max());
    for (size_t c = 1; c < k; ++c) {
        float sum_sq = 0.0f;
        #pragma omp parallel for reduction(+:sum_sq)
        for (size_t i = 0; i < n; ++i) {
            float dist = l2_distance_simd(&data[i * dim], &centroids[(c - 1) * dim], dim);
            if (dist < min_dists[i]) min_dists[i] = dist;
            sum_sq += min_dists[i];
        }

        std::uniform_real_distribution<float> dist_uni(0.0f, sum_sq);
        float target = dist_uni(rng);
        float cumulative = 0.0f;
        size_t selected = n - 1;
        for (size_t i = 0; i < n; ++i) {
            cumulative += min_dists[i];
            if (cumulative >= target) { selected = i; break; }
        }
        std::memcpy(&centroids[c * dim], &data[selected * dim], dim * sizeof(float));
    }

    // --- 经典 Lloyd 迭代 ---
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

        // --- 空簇救援 ---
        for (size_t c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                for (size_t d = 0; d < dim; ++d) centroids[c * dim + d] = new_centroids[c * dim + d] / counts[c];
            } else {
                size_t rescue_idx = uni_init(rng);
                std::memcpy(&centroids[c * dim], &data[rescue_idx * dim], dim * sizeof(float));
            }
        }
    }

    // --- 完美同步 Assignments ---
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float min_dist = std::numeric_limits<float>::max();
        int best_c = 0;
        for (size_t c = 0; c < k; ++c) {
            float dist = l2_distance_simd(&data[i * dim], &centroids[c * dim], dim);
            if (dist < min_dist) { min_dist = dist; best_c = c; }
        }
        assignments[i] = best_c; 
    }
}

// ==============================================================================
// 2. 支持 Re-rank 的数据结构 (增加 rearranged_base 防止 Cache Miss)
// ==============================================================================
struct IVFPQRerankDataSIMD {
    size_t dim, nlist, M, Ks, sub_dim;
    std::vector<float> coarse_centroids;
    std::vector<float> pq_centroids; 
    std::vector<size_t> list_offsets;
    
    std::vector<uint8_t> rearranged_pq_codes; // 用于粗排查表 (极度压缩)
    std::vector<float> rearranged_base;       // 用于精排算距离 (高精度原数据)
    std::vector<uint32_t> rearranged_ids;     // 原始向量 ID
};

// ==============================================================================
// 3. 建库引擎
// ==============================================================================
inline IVFPQRerankDataSIMD build_ivfpq_rerank_omp(
    const float* base, size_t n, size_t dim, 
    size_t nlist, size_t M, size_t Ks = 256, size_t coarse_iter = 20, size_t pq_iter = 40)
{
    IVFPQRerankDataSIMD index;
    index.dim = dim; index.nlist = nlist; index.M = M; index.Ks = Ks; index.sub_dim = dim / M;

    std::cout << "  [ReRank OMP] 1. K-Means++ 训练 IVF 粗聚类..." << std::endl;
    index.coarse_centroids.resize(nlist * dim);
    std::vector<int> assignments;
    std::vector<float> base_vec(base, base + n * dim);
    mini_kmeans_plusplus(base_vec, n, dim, nlist, coarse_iter, index.coarse_centroids, assignments);

    std::cout << "  [ReRank OMP] 2. 计算残差与抽样..." << std::endl;
    std::vector<float> residuals(n * dim);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        for (size_t d = 0; d < dim; ++d) {
            residuals[i * dim + d] = base[i * dim + d] - index.coarse_centroids[c * dim + d];
        }
    }

    size_t train_size = std::min(n, Ks * 256); 
    std::vector<size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<float> sampled_residuals(train_size * dim);
    for (size_t i = 0; i < train_size; ++i) {
        std::memcpy(&sampled_residuals[i * dim], &residuals[perm[i] * dim], dim * sizeof(float));
    }

    std::cout << "  [ReRank OMP] 3. K-Means++ 并行训练 PQ 码本..." << std::endl;
    index.pq_centroids.resize(M * Ks * index.sub_dim, 0.0f);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t m = 0; m < M; ++m) {
        std::vector<float> sub_data(train_size * index.sub_dim);
        for (size_t i = 0; i < train_size; ++i) {
            std::memcpy(&sub_data[i * index.sub_dim], &sampled_residuals[i * dim + m * index.sub_dim], index.sub_dim * sizeof(float));
        }
        std::vector<float> sub_centroids;
        std::vector<int> dummy_assigns; 
        mini_kmeans_plusplus(sub_data, train_size, index.sub_dim, Ks, pq_iter, sub_centroids, dummy_assigns); 
        std::memcpy(&index.pq_centroids[m * Ks * index.sub_dim], sub_centroids.data(), Ks * index.sub_dim * sizeof(float));
    }

    std::cout << "  [ReRank OMP] 4. 全局严格量化编码..." << std::endl;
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

    std::cout << "  [ReRank OMP] 5. 内存重排 (三缓冲：Code, IDs, Base Vector)..." << std::endl;
    index.list_offsets.resize(nlist + 1, 0);
    std::vector<size_t> counts(nlist, 0);
    for(size_t i=0; i<n; ++i) counts[assignments[i]]++;
    for(size_t c=0; c<nlist; ++c) index.list_offsets[c+1] = index.list_offsets[c] + counts[c];
    
    index.rearranged_pq_codes.resize(n * M);
    index.rearranged_ids.resize(n);
    index.rearranged_base.resize(n * dim); // 新增精排用缓存

    std::vector<size_t> cursors = index.list_offsets;
    for (size_t i = 0; i < n; ++i) {
        int c = assignments[i];
        size_t pos = cursors[c]++;
        index.rearranged_ids[pos] = i;
        std::memcpy(&index.rearranged_pq_codes[pos * M], &temp_pq_codes[i * M], M * sizeof(uint8_t));
        std::memcpy(&index.rearranged_base[pos * dim], &base[i * dim], dim * sizeof(float)); // 同步重排原向量
    }

    return index;
}

// ==============================================================================
// 4. 检索算子：单 Query 粗排 + 精排流水线
// ==============================================================================
inline std::priority_queue<ScorePair> search_single_rerank(
    const IVFPQRerankDataSIMD& index, const float* query, 
    size_t final_k, size_t k_coarse, size_t nprobe) 
{
    // --- Step 1: IVF 找簇 ---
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

    // --- Step 2: 粗排 (查表计算近似距离，获得 Top-k_coarse) ---
    // 【重点】这里的 heap 不存 original_id，而是存“内存偏移量 i”，供精排高速调用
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
            
            // push 进候选池的是内存索引 'i'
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

    // --- Step 3: 精排 (Exact L2 Re-ranking) ---
    std::priority_queue<ScorePair> final_result;
    
    // 遍历筛选出的 k_coarse 个候选者
    for (const auto& item : candidates_heap) {
        uint32_t offset = item.second; // 这是重排数组的物理偏移量！
        
        // 【极限速度】：直接用连续内存取原浮点向量算精确 L2 距离，绝对没有 Cache Miss
        float exact_dist = l2_distance_simd(query, &index.rearranged_base[offset * index.dim], index.dim);
        uint32_t real_id = index.rearranged_ids[offset]; // 取回真正的点 ID

        // 维护最终的 Top-K 堆
        if (final_result.size() < final_k) {
            final_result.push({exact_dist, real_id});
        } else if (exact_dist < final_result.top().first) {
            final_result.pop();
            final_result.push({exact_dist, real_id});
        }
    }

    return final_result;
}

// ==============================================================================
// 5. OpenMP Batch 高并发接口
// ==============================================================================
inline std::vector<std::priority_queue<ScorePair>> search_ivfpq_rerank_batch_omp(
    const IVFPQRerankDataSIMD& index, const float* queries, size_t num_queries, 
    size_t final_k, size_t k_coarse, size_t nprobe, int n_threads) 
{
    std::vector<std::priority_queue<ScorePair>> results(num_queries);

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
    for (size_t i = 0; i < num_queries; ++i) {
        results[i] = search_single_rerank(index, queries + i * index.dim, final_k, k_coarse, nprobe);
    }
    
    return results;
}
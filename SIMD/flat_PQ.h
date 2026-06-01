#pragma once

#include "simd_wrapper.h"
#include <cstddef>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <limits>
#include <cstring>
#include <queue>
#include <cstdio>
#include <chrono>

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX__) || defined(__SSE__)
#include <immintrin.h>
#endif

// ==================== PQ 配置 ====================

struct PQConfig {
    size_t M;          // 子空间数量
    size_t Ks;         // 每个子空间的聚类中心数 (建议 256)
    size_t dim;        // 向量维度

    PQConfig(size_t M_ = 8, size_t Ks_ = 256, size_t dim_ = 128)
        : M(M_), Ks(Ks_), dim(dim_) {}
};

// ==================== PQ 编码数据 ====================

struct PQData {
    PQConfig config;
    std::vector<uint8_t> codes;
    std::vector<float> centroids_soa;
    size_t sub_dim;
    size_t n;
};

// ==================== 辅助函数 ====================

inline size_t get_sub_dim(const PQConfig& cfg) {
    return cfg.dim / cfg.M;
}

// ==================== SoA 布局转换 ====================

inline void convert_centroids_aos_to_soa(const float* aos, float* soa,
                                          size_t Ks, size_t sub_dim) {
    for (size_t d = 0; d < sub_dim; ++d) {
        for (size_t k = 0; k < Ks; ++k) {
            soa[d * Ks + k] = aos[k * sub_dim + d];
        }
    }
}

// ==============================================================================
// 核心底层算子：单对单距离计算 (AoS) - 用于 KMeans++ 初始化
// 复用 SimdFloat32x4 接口
// ==============================================================================

inline float l2_dist_sq_simd(const float* a, const float* b, size_t dim) {
    SimdFloat32x4 sum_vec = SimdFloat32x4::zero();
    size_t i = 0;
    const size_t step4 = 4;

    for (; i + step4 <= dim; i += step4) {
        SimdFloat32x4 va(a + i);
        SimdFloat32x4 vb(b + i);
        SimdFloat32x4 diff = va - vb;
        sum_vec += diff * diff;
    }

    float sum = sum_vec.horizontal_sum();

    for (; i < dim; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

// ==============================================================================
// 核心底层算子：多对多距离批量计算引擎 (SoA)
// 用途：KMeans迭代(n=全部向量)、PQ编码(n=全部向量)、LUT查表构建(n=1)
// 集成三大优化：
//   1. SIMD 跨 Centroid 并行 (SoA 布局)
//   2. 跨向量并行 (每次处理 4 个 Query)
//   3. L2 Cache 友好的分块 (由调用方 batch_assign_centroids 控制)
// ==============================================================================

inline void compute_batch_l2_distances_soa_optimized(
    const float* centroids_soa, size_t Ks, size_t sub_dim,
    const float* queries, size_t n, float* results) {

    size_t i = 0;

#if defined(__AVX__)
    constexpr size_t simd_width = 8;
    // 跨向量并行：每次处理 4 个 Query
    for (; i + 4 <= n; i += 4) {
        const float* q0 = queries + (i + 0) * sub_dim;
        const float* q1 = queries + (i + 1) * sub_dim;
        const float* q2 = queries + (i + 2) * sub_dim;
        const float* q3 = queries + (i + 3) * sub_dim;

        float* r0 = results + (i + 0) * Ks;
        float* r1 = results + (i + 1) * Ks;
        float* r2 = results + (i + 2) * Ks;
        float* r3 = results + (i + 3) * Ks;

        for (size_t k = 0; k < Ks; ++k) {
            r0[k] = 0.0f; r1[k] = 0.0f; r2[k] = 0.0f; r3[k] = 0.0f;
        }

        size_t k = 0;
        for (; k + simd_width <= Ks; k += simd_width) {
            __m256 sum0 = _mm256_loadu_ps(r0 + k);
            __m256 sum1 = _mm256_loadu_ps(r1 + k);
            __m256 sum2 = _mm256_loadu_ps(r2 + k);
            __m256 sum3 = _mm256_loadu_ps(r3 + k);

            for (size_t d = 0; d < sub_dim; ++d) {
                // 同一维度的 8 个中心只从内存加载 1 次
                __m256 c = _mm256_loadu_ps(centroids_soa + d * Ks + k);

                __m256 diff0 = _mm256_sub_ps(_mm256_set1_ps(q0[d]), c);
                sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);

                __m256 diff1 = _mm256_sub_ps(_mm256_set1_ps(q1[d]), c);
                sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);

                __m256 diff2 = _mm256_sub_ps(_mm256_set1_ps(q2[d]), c);
                sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);

                __m256 diff3 = _mm256_sub_ps(_mm256_set1_ps(q3[d]), c);
                sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
            }

            _mm256_storeu_ps(r0 + k, sum0);
            _mm256_storeu_ps(r1 + k, sum1);
            _mm256_storeu_ps(r2 + k, sum2);
            _mm256_storeu_ps(r3 + k, sum3);
        }
        for (; k < Ks; ++k) {
            for (size_t d = 0; d < sub_dim; ++d) {
                float c_val = centroids_soa[d * Ks + k];
                float d0 = q0[d] - c_val; r0[k] += d0 * d0;
                float d1 = q1[d] - c_val; r1[k] += d1 * d1;
                float d2 = q2[d] - c_val; r2[k] += d2 * d2;
                float d3 = q3[d] - c_val; r3[k] += d3 * d3;
            }
        }
    }
#elif defined(__ARM_NEON)
    constexpr size_t simd_width = 4;
    // 跨向量并行：每次处理 4 个 Query
    for (; i + 4 <= n; i += 4) {
        const float* q0 = queries + (i + 0) * sub_dim;
        const float* q1 = queries + (i + 1) * sub_dim;
        const float* q2 = queries + (i + 2) * sub_dim;
        const float* q3 = queries + (i + 3) * sub_dim;

        float* r0 = results + (i + 0) * Ks;
        float* r1 = results + (i + 1) * Ks;
        float* r2 = results + (i + 2) * Ks;
        float* r3 = results + (i + 3) * Ks;

        for (size_t k = 0; k < Ks; ++k) {
            r0[k] = 0.0f; r1[k] = 0.0f; r2[k] = 0.0f; r3[k] = 0.0f;
        }

        size_t k = 0;
        for (; k + simd_width <= Ks; k += simd_width) {
            float32x4_t sum0 = vld1q_f32(r0 + k);
            float32x4_t sum1 = vld1q_f32(r1 + k);
            float32x4_t sum2 = vld1q_f32(r2 + k);
            float32x4_t sum3 = vld1q_f32(r3 + k);

            for (size_t d = 0; d < sub_dim; ++d) {
                float32x4_t c = vld1q_f32(centroids_soa + d * Ks + k);

                float32x4_t diff0 = vsubq_f32(vdupq_n_f32(q0[d]), c);
                sum0 = vfmaq_f32(sum0, diff0, diff0);

                float32x4_t diff1 = vsubq_f32(vdupq_n_f32(q1[d]), c);
                sum1 = vfmaq_f32(sum1, diff1, diff1);

                float32x4_t diff2 = vsubq_f32(vdupq_n_f32(q2[d]), c);
                sum2 = vfmaq_f32(sum2, diff2, diff2);

                float32x4_t diff3 = vsubq_f32(vdupq_n_f32(q3[d]), c);
                sum3 = vfmaq_f32(sum3, diff3, diff3);
            }

            vst1q_f32(r0 + k, sum0);
            vst1q_f32(r1 + k, sum1);
            vst1q_f32(r2 + k, sum2);
            vst1q_f32(r3 + k, sum3);
        }
        for (; k < Ks; ++k) {
            for (size_t d = 0; d < sub_dim; ++d) {
                float c_val = centroids_soa[d * Ks + k];
                float d0 = q0[d] - c_val; r0[k] += d0 * d0;
                float d1 = q1[d] - c_val; r1[k] += d1 * d1;
                float d2 = q2[d] - c_val; r2[k] += d2 * d2;
                float d3 = q3[d] - c_val; r3[k] += d3 * d3;
            }
        }
    }
#endif

    // 处理余下的 Query（当 n 非 4 的倍数，或者 n=1 构建 LUT 时完美退化为单向量版）
    for (; i < n; ++i) {
        const float* query = queries + i * sub_dim;
        float* result_row = results + i * Ks;

        for (size_t k = 0; k < Ks; ++k) result_row[k] = 0.0f;

        size_t k = 0;
#if defined(__AVX__)
        constexpr size_t simd_width = 8;
        for (; k + simd_width <= Ks; k += simd_width) {
            __m256 sum = _mm256_loadu_ps(result_row + k);
            for (size_t d = 0; d < sub_dim; ++d) {
                __m256 c = _mm256_loadu_ps(centroids_soa + d * Ks + k);
                __m256 diff = _mm256_sub_ps(_mm256_set1_ps(query[d]), c);
                sum = _mm256_fmadd_ps(diff, diff, sum);
            }
            _mm256_storeu_ps(result_row + k, sum);
        }
#elif defined(__ARM_NEON)
        constexpr size_t simd_width = 4;
        for (; k + simd_width <= Ks; k += simd_width) {
            float32x4_t sum = vld1q_f32(result_row + k);
            for (size_t d = 0; d < sub_dim; ++d) {
                float32x4_t c = vld1q_f32(centroids_soa + d * Ks + k);
                float32x4_t diff = vsubq_f32(vdupq_n_f32(query[d]), c);
                sum = vfmaq_f32(sum, diff, diff);
            }
            vst1q_f32(result_row + k, sum);
        }
#endif
        for (; k < Ks; ++k) {
            for (size_t d = 0; d < sub_dim; ++d) {
                float diff = query[d] - centroids_soa[d * Ks + k];
                result_row[k] += diff * diff;
            }
        }
    }
}

// ==================== KMeans++ 初始化 ====================

inline void kmeanspp_init(const float* data, size_t n, size_t dim,
                          float* centroids_aos, size_t K,
                          uint64_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    size_t first_idx = std::uniform_int_distribution<size_t>(0, n - 1)(rng);
    memcpy(centroids_aos, data + first_idx * dim, dim * sizeof(float));

    std::vector<float> min_dist_sq(n, std::numeric_limits<float>::max());

    for (size_t k = 1; k < K; ++k) {
        float total_weight = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float d = l2_dist_sq_simd(data + i * dim, centroids_aos + (k - 1) * dim, dim);
            if (d < min_dist_sq[i]) {
                min_dist_sq[i] = d;
            }
            total_weight += min_dist_sq[i];
        }

        float target = dist(rng) * total_weight;
        float cumulative = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            cumulative += min_dist_sq[i];
            if (cumulative >= target) {
                memcpy(centroids_aos + k * dim, data + i * dim, dim * sizeof(float));
                break;
            }
        }
    }
}

// ==================== 带 L2 Cache 分块的批量分配 ====================

inline bool batch_assign_centroids(const float* sub_vectors, size_t n, size_t sub_dim,
                                   const float* centroids_soa, size_t Ks,
                                   std::vector<int>& assignments,
                                   uint8_t* codes = nullptr, size_t M = 0, size_t m_idx = 0) {
    bool changed = false;
    assignments.resize(n);

    constexpr size_t BLOCK_SIZE = 1024;
    std::vector<float> dist_matrix(BLOCK_SIZE * Ks);

    for (size_t i = 0; i < n; i += BLOCK_SIZE) {
        size_t current_n = std::min(BLOCK_SIZE, n - i);

        compute_batch_l2_distances_soa_optimized(centroids_soa, Ks, sub_dim,
                                                 sub_vectors + i * sub_dim,
                                                 current_n, dist_matrix.data());

        for (size_t j = 0; j < current_n; ++j) {
            float* dists = dist_matrix.data() + j * Ks;
            size_t global_idx = i + j;

            float min_dist = dists[0];
            int best_k = 0;
            for (size_t k = 1; k < Ks; ++k) {
                if (dists[k] < min_dist) {
                    min_dist = dists[k];
                    best_k = static_cast<int>(k);
                }
            }

            if (assignments[global_idx] != best_k) {
                changed = true;
                assignments[global_idx] = best_k;
            }

            if (codes != nullptr) {
                codes[global_idx * M + m_idx] = static_cast<uint8_t>(best_k);
            }
        }
    }
    return changed;
}

// ==================== KMeans 迭代 (SoA) ====================

inline bool kmeans_iteration_soa(const float* data, size_t n, size_t dim,
                                 float* centroids_aos, float* centroids_soa,
                                 size_t K, std::vector<int>& assignments) {
    bool changed = batch_assign_centroids(data, n, dim, centroids_soa, K, assignments);

    std::vector<size_t> counts(K, 0);
    std::fill(centroids_aos, centroids_aos + K * dim, 0.0f);

    for (size_t i = 0; i < n; ++i) {
        int k = assignments[i];
        counts[k]++;
        const float* vec = data + i * dim;
        float* center = centroids_aos + k * dim;
        for (size_t d = 0; d < dim; ++d) {
            center[d] += vec[d];
        }
    }

    for (size_t k = 0; k < K; ++k) {
        if (counts[k] > 0) {
            float inv_count = 1.0f / counts[k];
            float* center = centroids_aos + k * dim;
            for (size_t d = 0; d < dim; ++d) {
                center[d] *= inv_count;
            }
        }
    }

    convert_centroids_aos_to_soa(centroids_aos, centroids_soa, K, dim);
    return changed;
}

// ==================== PQ 训练 ====================

inline PQData train_pq(const float* base, size_t n, size_t dim,
                       size_t M = 8, size_t Ks = 256,
                       size_t max_iter = 20, uint64_t seed = 42) {
    using clock = std::chrono::steady_clock;
    auto t_start = clock::now();

    PQData pdata;
    pdata.config = PQConfig(M, Ks, dim);
    pdata.n = n;
    pdata.sub_dim = dim / M;
    size_t sub_dim = pdata.sub_dim;

    pdata.codes.resize(n * M);
    pdata.centroids_soa.resize(M * sub_dim * Ks);

    std::vector<int> assignments(n);
    std::vector<float> sub_vectors(n * sub_dim);
    std::vector<float> centroids_aos(Ks * sub_dim);

    double total_sec = 0.0;

    for (size_t m = 0; m < M; ++m) {
        auto t_m_start = clock::now();
        size_t sub_offset = m * sub_dim;
        float* centroids_soa_m = pdata.centroids_soa.data() + m * sub_dim * Ks;

        for (size_t i = 0; i < n; ++i) {
            memcpy(sub_vectors.data() + i * sub_dim,
                   base + i * dim + sub_offset,
                   sub_dim * sizeof(float));
        }

        // KMeans++ 初始化
        kmeanspp_init(sub_vectors.data(), n, sub_dim, centroids_aos.data(), Ks, seed + m);
        convert_centroids_aos_to_soa(centroids_aos.data(), centroids_soa_m, Ks, sub_dim);

        // KMeans 迭代
        size_t actual_iter = 0;
        for (size_t iter = 0; iter < max_iter; ++iter) {
            bool changed = kmeans_iteration_soa(sub_vectors.data(), n, sub_dim,
                                                centroids_aos.data(), centroids_soa_m,
                                                Ks, assignments);
            actual_iter = iter + 1;
            if (!changed) break;
        }

        // 编码
        batch_assign_centroids(sub_vectors.data(), n, sub_dim, centroids_soa_m, Ks,
                               assignments, pdata.codes.data(), M, m);

        auto t_m_end = clock::now();
        total_sec += std::chrono::duration<double>(t_m_end - t_m_start).count();
    }

    fprintf(stderr, "[PQ Train] total: %.2fs\n", total_sec);
    return pdata;
}

// ==================== PQ LUT 构建 (n=1 的 batch 特例) ====================

inline std::vector<float> compute_pq_lut(const PQData& pdata, const float* query) {
    size_t M = pdata.config.M;
    size_t Ks = pdata.config.Ks;
    size_t sub_dim = pdata.sub_dim;

    std::vector<float> lut(M * Ks);

    for (size_t m = 0; m < M; ++m) {
        const float* query_sub = query + m * sub_dim;
        const float* centroids_soa_m = pdata.centroids_soa.data() + m * sub_dim * Ks;
        float* lut_m = lut.data() + m * Ks;

        // n=1：batch 引擎自动退化为单向量计算
        compute_batch_l2_distances_soa_optimized(centroids_soa_m, Ks, sub_dim, query_sub, 1, lut_m);
    }
    return lut;
}

// ==================== 粗排查询 ====================

using ScorePair = std::pair<float, uint32_t>;

inline std::vector<ScorePair> coarse_search_pq(
    const PQData& pdata, const float* query, size_t p) {

    std::vector<float> lut = compute_pq_lut(pdata, query);
    size_t M = pdata.config.M;
    size_t Ks = pdata.config.Ks;

    std::vector<ScorePair> heap;
    heap.reserve(p + 1);

    auto cmp = [](const ScorePair& a, const ScorePair& b) {
        return a.first < b.first;
    };

    const uint8_t* codes_ptr = pdata.codes.data();

    for (size_t i = 0; i < pdata.n; ++i) {
        const uint8_t* code = codes_ptr + i * M;
        float dist = 0.0f;

        for (size_t m = 0; m < M; ++m) {
            dist += lut[m * Ks + code[m]];
        }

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

    std::sort(heap.begin(), heap.end(), [](const ScorePair& a, const ScorePair& b) {
        return a.first < b.first;
    });

    return heap;
}

// ==================== 精排查询 ====================

inline std::priority_queue<ScorePair> rerank_pq(
    const float* base, const float* query,
    const std::vector<ScorePair>& candidates,
    size_t vecdim, size_t k) {

    std::priority_queue<ScorePair> q;

    for (const auto& cand : candidates) {
        uint32_t idx = cand.second;

        float ip = dot_product_simd(base + idx * vecdim, query, vecdim);
        float dis = 1.0f - ip;

        if (q.size() < k) {
            q.push({dis, idx});
        } else if (dis < q.top().first) {
            q.pop();
            q.push({dis, idx});
        }
    }
    return q;
}

// ==================== 完整两阶段检索接口 ====================

inline std::priority_queue<ScorePair> pq_search(
    const PQData& pdata, const float* base, const float* query,
    size_t k, size_t p) {

    auto coarse_results = coarse_search_pq(pdata, query, p);
    return rerank_pq(base, query, coarse_results, pdata.config.dim, k);
}

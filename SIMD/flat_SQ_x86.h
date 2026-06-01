#pragma once

#include "simd_wrapper.h"
#include <cstddef>
#include <cstdint>
#include <queue>
#include <vector>
#include <algorithm>
#include <cmath>
#include <immintrin.h>

#if defined(__AVX__) || defined(__SSE__)

// ==================== 量化数据结构 ====================

struct QuantizedData {
    std::vector<int8_t> codes;  // base 的量化码 [n * dim]
    float global_scale;         // 全局缩放因子
    float inv_scale_sq;         // 1.0 / (scale * scale) 用于恢复近似内积
    size_t n;                   // 向量数量
    size_t dim;                 // 维度
};

// ==================== 对称量化（SDC）====================

// 计算全局量化参数（全局对称量化）
inline void compute_quant_params_sym(const float* data, size_t total_elements,
                                     float& scale, float& inv_scale_sq) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < total_elements; ++i) {
        float v = fabsf(data[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs < 1e-6f) max_abs = 1.0f;

    scale = 127.0f / max_abs;  // 映射到 [-127, 127]
    inv_scale_sq = 1.0f / (scale * scale);
}

// 量化：v' = round(v * scale)，使用 int8_t 无偏置
inline void quantize_sym(const float* vec, int8_t* code, float scale, size_t dim) {
    for (size_t i = 0; i < dim; ++i) {
        int val = static_cast<int>(roundf(vec[i] * scale));
        if (val > 127) val = 127;
        if (val < -127) val = -127;
        code[i] = static_cast<int8_t>(val);
    }
}

// ==================== SDC 内积计算（粗排用，AVX2 int8 优化）====================

// SDC int8 dot product (AVX2): 每次处理 32 个 int8
inline float sdc_dot_avx2(const int8_t* q, const int8_t* b, size_t dim, float inv_scale_sq) {
    __m256i sum = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 32 <= dim; i += 32) {
        __m256i qv = _mm256_loadu_si256((const __m256i*)(q + i));
        __m256i bv = _mm256_loadu_si256((const __m256i*)(b + i));

        // 低 16 个 int8 -> 8 个 int16
        __m256i q_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 0));
        __m256i b_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bv, 0));
        __m256i mul_lo = _mm256_mullo_epi16(q_lo, b_lo);

        // 高 16 个 int8 -> 8 个 int16
        __m256i q_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 1));
        __m256i b_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bv, 1));
        __m256i mul_hi = _mm256_mullo_epi16(q_hi, b_hi);

        // 16bit 结果加到 32bit 累加器
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_lo, 0)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_lo, 1)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_hi, 0)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_hi, 1)));
    }

    // 水平求和 32-bit: 正确累加 8 个 lane
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    int32_t total = _mm_cvtsi128_si32(sum128);

    // 标量尾部
    for (; i < dim; ++i)
        total += (int32_t)q[i] * (int32_t)b[i];

    return (float)total * inv_scale_sq;
}

// ==================== 构建与释放数据库 ====================

inline QuantizedData build_quantized_base(const float* base, size_t n, size_t dim) {
    QuantizedData qdata;
    qdata.n = n;
    qdata.dim = dim;
    qdata.codes.resize(n * dim);

    compute_quant_params_sym(base, n * dim, qdata.global_scale, qdata.inv_scale_sq);

    for (size_t i = 0; i < n; ++i) {
        quantize_sym(base + i * dim, qdata.codes.data() + i * dim,
                     qdata.global_scale, dim);
    }

    return qdata;
}

inline void free_quantized_data(QuantizedData& qdata) {
    qdata.codes.clear();
    qdata.codes.shrink_to_fit();
}

// ==================== 两阶段检索 ====================

using ScorePair = std::pair<float, uint32_t>;

// 粗排：SDC 量化检索
inline std::vector<ScorePair> coarse_search(
    const QuantizedData& qdata, const float* query_float, size_t p) {

    // 栈分配 query 的量化内存（dim < 256）
    int8_t query_codes[256];
    quantize_sym(query_float, query_codes, qdata.global_scale, qdata.dim);

    std::vector<ScorePair> heap;
    heap.reserve(p + 1);

    // 小顶堆的比较器 (保证堆顶是当前 Top-p 中最小的内积)
    auto cmp = [](const ScorePair& a, const ScorePair& b) {
        return a.first > b.first;
    };

    for (size_t i = 0; i < qdata.n; ++i) {
        float ip = sdc_dot_avx2(query_codes,
                                qdata.codes.data() + i * qdata.dim,
                                qdata.dim, qdata.inv_scale_sq);

        if (heap.size() < p) {
            heap.push_back({ip, static_cast<uint32_t>(i)});
            if (heap.size() == p) {
                std::make_heap(heap.begin(), heap.end(), cmp);
            }
        } else if (ip > heap.front().first) { // 遇到更大的内积
            std::pop_heap(heap.begin(), heap.end(), cmp); // 弹出最小的
            heap.back() = {ip, static_cast<uint32_t>(i)};
            std::push_heap(heap.begin(), heap.end(), cmp); // 压入新的
        }
    }

    // 按内积从大到小排序输出
    std::sort(heap.begin(), heap.end(), [](const ScorePair& a, const ScorePair& b){
        return a.first > b.first;
    });

    return heap;
}

// 精排：使用原始 float 数据计算 Distance
inline std::priority_queue<ScorePair> rerank(
    const float* base, const float* query,
    const std::vector<ScorePair>& candidates,
    size_t vecdim, size_t k) {

    std::priority_queue<ScorePair> q; // 默认大顶堆，堆顶是距离最大的

    for (const auto& cand : candidates) {
        uint32_t idx = cand.second;
        // 复用 Simd 封装接口
        float ip = dot_product_simd(base + idx * vecdim, query, vecdim);

        // 假设向量已归一化，使用 1.0f - ip 映射为距离（值越小表示越相似）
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

inline std::priority_queue<ScorePair> sq_search(
    const QuantizedData& qdata, const float* base, const float* query,
    size_t k, size_t p) {

    // 1. 粗排：在 int8 量化空间计算 Top-p
    auto coarse_results = coarse_search(qdata, query, p);

    // 2. 精排：使用 AVX2 SIMD 计算真正的 Top-k 距离
    auto final_q = rerank(base, query, coarse_results, qdata.dim, k);

    return final_q;
}

#endif

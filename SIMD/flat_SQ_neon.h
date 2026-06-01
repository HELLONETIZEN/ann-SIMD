#pragma once

#include "simd_wrapper.h" // 包含你的 SIMD 封装接口
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <vector>
#include <algorithm>
#include <cmath>

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)

// ==================== 量化数据结构 ====================

struct QuantizedData {
    int8_t* base_codes;       // base 的量化码 [n * dim] (使用int8_t避免offset偏置问题)
    float global_scale;       // 全局缩放因子
    float inv_scale_sq;       // 1.0 / (scale * scale) 用于恢复近似内积
    size_t n;                 // 向量数量
    size_t dim;               // 维度
};

// ==================== 对称量化（SDC）====================

// 计算全局量化参数（全局对称量化）
inline void compute_quant_params_sym(const float* data, size_t n, size_t dim,
                                     float& scale, float& inv_scale_sq) {
    float max_abs = 0.0f;
    size_t total_elements = n * dim;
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

// ==================== SDC 内积计算（粗排用，NEON int8优化）====================

// 计算 16 个 int8 的内积
inline int32_t sdc_dot_16(const int8_t* q, const int8_t* b) {
    int8x16_t qv = vld1q_s8(q);
    int8x16_t bv = vld1q_s8(b);

    // 1. 8位有符号相乘，结果扩展为16位 (vmull_s8)
    int16x8_t mul_low = vmull_s8(vget_low_s8(qv), vget_low_s8(bv));
    int16x8_t mul_hi  = vmull_s8(vget_high_s8(qv), vget_high_s8(bv));

    // 2. 相邻的 16位元素相加，并累加扩展到 32位 (vpaddlq_s16 / vpadalq_s16)
    int32x4_t sum_vec = vpaddlq_s16(mul_low);       
    sum_vec = vpadalq_s16(sum_vec, mul_hi);         

    // 3. 水平相加 sum_vec 中的 4 个 int32
#if defined(__aarch64__)
    return vaddvq_s32(sum_vec); // ARMv8 专有指令，一步到位
#else
    int32x2_t sum64 = vpadd_s32(vget_low_s32(sum_vec), vget_high_s32(sum_vec));
    sum64 = vpadd_s32(sum64, sum64);
    return vget_lane_s32(sum64, 0);
#endif
}

// SDC 完整内积
inline float sdc_dot(const int8_t* q_code, const int8_t* b_code,
                     size_t dim, float inv_scale_sq) {
    int32_t sum = 0;
    size_t i = 0;

    for (; i + 16 <= dim; i += 16) {
        sum += sdc_dot_16(q_code + i, b_code + i);
    }

    // 处理剩余维度
    for (; i < dim; ++i) {
        sum += static_cast<int32_t>(q_code[i]) * static_cast<int32_t>(b_code[i]);
    }

    return static_cast<float>(sum) * inv_scale_sq;
}

// ==================== 构建与释放数据库 ====================

inline QuantizedData build_quantized_base(const float* base, size_t n, size_t dim) {
    QuantizedData qdata;
    qdata.n = n;
    qdata.dim = dim;
    qdata.base_codes = new int8_t[n * dim];

    compute_quant_params_sym(base, n, dim, qdata.global_scale, qdata.inv_scale_sq);

    for (size_t i = 0; i < n; ++i) {
        quantize_sym(base + i * dim, qdata.base_codes + i * dim,
                     qdata.global_scale, dim);
    }

    return qdata;
}

inline void free_quantized_data(QuantizedData& qdata) {
    delete[] qdata.base_codes;
    qdata.base_codes = nullptr;
}

// ==================== 两阶段检索 ====================

using ScorePair = std::pair<float, uint32_t>;

// 粗排：SDC 量化检索
inline std::vector<ScorePair> coarse_search(
    const QuantizedData& qdata, const float* query_float, size_t p) {

    // 局部申请 query 的量化内存，保证并发搜索时的线程安全
    std::vector<int8_t> query_codes(qdata.dim);
    quantize_sym(query_float, query_codes.data(), qdata.global_scale, qdata.dim);

    std::vector<ScorePair> heap;
    heap.reserve(p + 1);

    // 小顶堆的比较器 (保证堆顶是当前 Top-p 中最小的内积)
    auto cmp = [](const ScorePair& a, const ScorePair& b) {
        return a.first > b.first; 
    };

    for (size_t i = 0; i < qdata.n; ++i) {
        float ip = sdc_dot(query_codes.data(),
                           qdata.base_codes + i * qdata.dim,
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
        // 复用你的 Simd 封装接口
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

    // 2. 精排：使用你的 SimdFloat32x8 计算真正的 Top-k 距离
    auto final_q = rerank(base, query, coarse_results, qdata.dim, k);

    return final_q;
}

#endif
#pragma once

#include "simd_wrapper.h"
#include <cstdint>
#include <cstddef>
#include <cassert>
#include <queue>
#include <immintrin.h>

#if defined(__AVX__) || defined(__SSE__)

// ==================== Flat-SIMD (x86 AVX2+FMA) ====================

inline float InnerProductSIMD_x86(const float* a, const float* b, size_t dim) {
    __m256 sum = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        sum = _mm256_fmadd_ps(va, vb, sum);
    }
    // 水平求和：8 个 float -> 1 个 float
    __m128 low = _mm256_castps256_ps128(sum);
    __m128 high = _mm256_extractf128_ps(sum, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float dis = _mm_cvtss_f32(sums);

    // 标量尾部
    for (; i < dim; ++i) dis += a[i] * b[i];

    // DEEP100K 使用 IP 距离：dis = 1 - dot(a, b)
    return 1.0f - dis;
}

inline std::priority_queue<std::pair<float, uint32_t>> flat_search(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {

    std::priority_queue<std::pair<float, uint32_t>> q;

    for (size_t i = 0; i < base_number; ++i) {
        float dis = InnerProductSIMD_x86(base + i * vecdim, query, vecdim);

        if (q.size() < k) {
            q.push({dis, static_cast<uint32_t>(i)});
        } else {
            if (dis < q.top().first) {
                q.push({dis, static_cast<uint32_t>(i)});
                q.pop();
            }
        }
    }

    return q;
}

#endif

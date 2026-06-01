#pragma once

#include "simd_wrapper.h"
#include <cstddef>
#include <cassert>
#include <queue>

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)

inline float InnerProductSIMDNeon(float* b1, float* b2, size_t vecdim) {
    SimdFloat32x8 sum = SimdFloat32x8::zero();

    size_t i = 0;
    for (; i + 8 <= vecdim; i += 8) {
        SimdFloat32x8 s1(b1 + i);
        SimdFloat32x8 s2(b2 + i);
        sum += s1 * s2;
    }

    float dis = sum.horizontal_sum();

    for (; i < vecdim; ++i) {
        dis += b1[i] * b2[i];
    }

    return 1.0f - dis;
}

inline std::priority_queue<std::pair<float, uint32_t> > flat_search(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {

    std::priority_queue<std::pair<float, uint32_t> > q;

    for (size_t i = 0; i < base_number; ++i) {
        float dis = InnerProductSIMDNeon(base + i * vecdim, query, vecdim);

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

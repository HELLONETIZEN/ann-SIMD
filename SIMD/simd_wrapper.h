#pragma once

#include <cstddef>

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)

#include <arm_neon.h>

struct SimdFloat32x8 {
    float32x4x2_t data;

    SimdFloat32x8() = default;
    SimdFloat32x8(float32x4x2_t v) : data(v) {}

    explicit SimdFloat32x8(const float* x)
        : data{vld1q_f32(x), vld1q_f32(x + 4)} {}

    static SimdFloat32x8 broadcast(float val) {
        float32x4_t v = vdupq_n_f32(val);
        return SimdFloat32x8(float32x4x2_t{v, v});
    }

    static SimdFloat32x8 zero() {
        float32x4_t v = vdupq_n_f32(0.0f);
        return SimdFloat32x8(float32x4x2_t{v, v});
    }

    SimdFloat32x8 operator*(const SimdFloat32x8& other) const {
        return SimdFloat32x8(float32x4x2_t{
            vmulq_f32(data.val[0], other.data.val[0]),
            vmulq_f32(data.val[1], other.data.val[1])
        });
    }

    SimdFloat32x8 operator+(const SimdFloat32x8& other) const {
        return SimdFloat32x8(float32x4x2_t{
            vaddq_f32(data.val[0], other.data.val[0]),
            vaddq_f32(data.val[1], other.data.val[1])
        });
    }

    SimdFloat32x8 operator-(const SimdFloat32x8& other) const {
        return SimdFloat32x8(float32x4x2_t{
            vsubq_f32(data.val[0], other.data.val[0]),
            vsubq_f32(data.val[1], other.data.val[1])
        });
    }

    SimdFloat32x8& operator*=(const SimdFloat32x8& other) {
        data.val[0] = vmulq_f32(data.val[0], other.data.val[0]);
        data.val[1] = vmulq_f32(data.val[1], other.data.val[1]);
        return *this;
    }

    SimdFloat32x8& operator+=(const SimdFloat32x8& other) {
        data.val[0] = vaddq_f32(data.val[0], other.data.val[0]);
        data.val[1] = vaddq_f32(data.val[1], other.data.val[1]);
        return *this;
    }

    // float horizontal_sum() const {
    //     float32x4_t sum0 = vpaddq_f32(data.val[0], data.val[1]);
    //     float32x4_t sum1 = vpaddq_f32(sum0, sum0);
    //     return vgetq_lane_f32(sum1, 0) + vgetq_lane_f32(sum1, 2);
    // }
    float horizontal_sum() const {
    // 1. 先把两个 128 位向量相加，得到 4 个部分和
    // 此时 sum128 = [a0+a4, a1+a5, a2+a6, a3+a7]
    float32x4_t sum128 = vaddq_f32(data.val[0], data.val[1]);

    // 2. 使用 Neon 特有的跨向量累加指令，直接把这 4 个值加起来
    return vaddvq_f32(sum128); 
    }

    void store(float* dst) const {
        vst1q_f32(dst, data.val[0]);
        vst1q_f32(dst + 4, data.val[1]);
    }
};

struct SimdFloat32x4 {
    float32x4_t data;

    SimdFloat32x4() = default;
    SimdFloat32x4(float32x4_t v) : data(v) {}

    explicit SimdFloat32x4(const float* x)
        : data(vld1q_f32(x)) {}

    static SimdFloat32x4 broadcast(float val) {
        return SimdFloat32x4(vdupq_n_f32(val));
    }

    static SimdFloat32x4 zero() {
        return SimdFloat32x4(vdupq_n_f32(0.0f));
    }

    SimdFloat32x4 operator*(const SimdFloat32x4& other) const {
        return SimdFloat32x4(vmulq_f32(data, other.data));
    }

    SimdFloat32x4 operator+(const SimdFloat32x4& other) const {
        return SimdFloat32x4(vaddq_f32(data, other.data));
    }

    SimdFloat32x4 operator-(const SimdFloat32x4& other) const {
        return SimdFloat32x4(vsubq_f32(data, other.data));
    }

    SimdFloat32x4& operator*=(const SimdFloat32x4& other) {
        data = vmulq_f32(data, other.data);
        return *this;
    }

    SimdFloat32x4& operator+=(const SimdFloat32x4& other) {
        data = vaddq_f32(data, other.data);
        return *this;
    }

    float horizontal_sum() const {
        float32x4_t sum0 = vpaddq_f32(data, data);
        float32x4_t sum1 = vpaddq_f32(sum0, sum0);
        return vgetq_lane_f32(sum1, 0);
    }

    void store(float* dst) const {
        vst1q_f32(dst, data);
    }
};

using SimdFloat = SimdFloat32x4;

inline float dot_product_simd(const float* a, const float* b, size_t dim) {
    SimdFloat32x4 sum_vec = SimdFloat32x4::zero();

    size_t i = 0;

    const size_t step4 = 4;
    for (; i + step4 <= dim; i += step4) {
        SimdFloat32x4 va(a + i);
        SimdFloat32x4 vb(b + i);
        sum_vec += va * vb;
    }

    float sum = sum_vec.horizontal_sum();

    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }

    return sum;
}

#else

#include <immintrin.h>

struct SimdFloat32x8 {
    __m256 data;

    SimdFloat32x8() = default;
    SimdFloat32x8(__m256 v) : data(v) {}

    explicit SimdFloat32x8(const float* x)
        : data(_mm256_loadu_ps(x)) {}

    static SimdFloat32x8 broadcast(float val) {
        return SimdFloat32x8(_mm256_set1_ps(val));
    }

    static SimdFloat32x8 zero() {
        return SimdFloat32x8(_mm256_setzero_ps());
    }

    SimdFloat32x8 operator*(const SimdFloat32x8& other) const {
        return SimdFloat32x8(_mm256_mul_ps(data, other.data));
    }

    SimdFloat32x8 operator+(const SimdFloat32x8& other) const {
        return SimdFloat32x8(_mm256_add_ps(data, other.data));
    }

    SimdFloat32x8 operator-(const SimdFloat32x8& other) const {
        return SimdFloat32x8(_mm256_sub_ps(data, other.data));
    }

    SimdFloat32x8& operator*=(const SimdFloat32x8& other) {
        data = _mm256_mul_ps(data, other.data);
        return *this;
    }

    SimdFloat32x8& operator+=(const SimdFloat32x8& other) {
        data = _mm256_add_ps(data, other.data);
        return *this;
    }

    float horizontal_sum() const {
        __m128 low = _mm256_castps256_ps128(data);
        __m128 high = _mm256_extractf128_ps(data, 1);
        __m128 sum128 = _mm_add_ps(low, high);
        __m128 shuf = _mm_movehdup_ps(sum128);
        __m128 sums = _mm_add_ps(sum128, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
    }

    void store(float* dst) const {
        _mm256_storeu_ps(dst, data);
    }
};

struct SimdFloat32x4 {
    __m128 data;

    SimdFloat32x4() = default;
    SimdFloat32x4(__m128 v) : data(v) {}

    explicit SimdFloat32x4(const float* x)
        : data(_mm_loadu_ps(x)) {}

    static SimdFloat32x4 broadcast(float val) {
        return SimdFloat32x4(_mm_set1_ps(val));
    }

    static SimdFloat32x4 zero() {
        return SimdFloat32x4(_mm_setzero_ps());
    }

    SimdFloat32x4 operator*(const SimdFloat32x4& other) const {
        return SimdFloat32x4(_mm_mul_ps(data, other.data));
    }

    SimdFloat32x4 operator+(const SimdFloat32x4& other) const {
        return SimdFloat32x4(_mm_add_ps(data, other.data));
    }

    SimdFloat32x4 operator-(const SimdFloat32x4& other) const {
        return SimdFloat32x4(_mm_sub_ps(data, other.data));
    }

    SimdFloat32x4& operator*=(const SimdFloat32x4& other) {
        data = _mm_mul_ps(data, other.data);
        return *this;
    }

    SimdFloat32x4& operator+=(const SimdFloat32x4& other) {
        data = _mm_add_ps(data, other.data);
        return *this;
    }

    float horizontal_sum() const {
        __m128 shuf = _mm_movehdup_ps(data);
        __m128 sums = _mm_add_ps(data, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
    }

    void store(float* dst) const {
        _mm_storeu_ps(dst, data);
    }
};

#if defined(__AVX__)
using SimdFloat = SimdFloat32x8;
#else
using SimdFloat = SimdFloat32x4;
#endif

inline float dot_product_simd(const float* a, const float* b, size_t dim) {
    SimdFloat sum_vec = SimdFloat::zero();

    size_t i = 0;

#if defined(__AVX__)
    const size_t step = 8;
    for (; i + step <= dim; i += step) {
        SimdFloat va(a + i);
        SimdFloat vb(b + i);
        sum_vec += va * vb;
    }
#endif

    const size_t step4 = 4;
    for (; i + step4 <= dim; i += step4) {
        SimdFloat32x4 va(a + i);
        SimdFloat32x4 vb(b + i);
#if defined(__AVX__)
        // accumulate 4-wide result into 8-wide sum by placing in low half
        __m128 prod = _mm_mul_ps(va.data, vb.data);
        __m256 extended = _mm256_insertf128_ps(_mm256_castps128_ps256(prod), _mm_setzero_ps(), 1);
        sum_vec = SimdFloat32x8(_mm256_add_ps(sum_vec.data, extended));
#else
        sum_vec += SimdFloat(va * vb);
#endif
    }

    float sum = sum_vec.horizontal_sum();

    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }

    return sum;
}

#endif

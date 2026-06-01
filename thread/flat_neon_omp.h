#pragma once

#include "flat_SIMD_neon.h" // 确保包含你的 SIMD 内积计算函数
#include <cstdint>
#include <vector>
#include <queue>
#include <cstdlib>
#include <algorithm>
#include <omp.h>

// ================================================================
// 公共：局部 top-k 堆操作 + 结果合并 (与 Pthread 版逻辑一致)
// ================================================================

inline void heap_push_down(float* dists, uint32_t* ids, int n, int pos) {
    while (true) {
        int largest = pos;
        int l = 2 * pos + 1, r = 2 * pos + 2;
        if (l < n && dists[l] > dists[largest]) largest = l;
        if (r < n && dists[r] > dists[largest]) largest = r;
        if (largest == pos) break;
        
        std::swap(dists[pos], dists[largest]);
        std::swap(ids[pos], ids[largest]);
        pos = largest;
    }
}

typedef struct {
    float* dists;
    uint32_t* ids;
    int       cnt;
} local_heap_t;

static std::priority_queue<std::pair<float, uint32_t>>
merge_local_heaps(const std::vector<local_heap_t>& heaps, size_t k) {
    std::vector<std::pair<float, uint32_t>> top_k;
    top_k.reserve(k);

    for (const auto& heap : heaps) {
        for (int j = 0; j < heap.cnt; ++j) {
            float d = heap.dists[j];
            uint32_t id = heap.ids[j];
            
            if (top_k.size() < k) {
                top_k.push_back({d, id});
                if (top_k.size() == k) std::make_heap(top_k.begin(), top_k.end());
            } else if (d < top_k.front().first) {
                std::pop_heap(top_k.begin(), top_k.end());
                top_k.back() = {d, id};
                std::push_heap(top_k.begin(), top_k.end());
            }
        }
    }

    std::priority_queue<std::pair<float, uint32_t>> result;
    for (auto& pr : top_k) result.push(pr);
    return result;
}

// ================================================================
// 策略 1：静态调度 (Static Schedule)
// 逻辑：发令枪响前，提前将 base_number 均分为 N 块，线程醒来直接算固定块。
// ================================================================

std::priority_queue<std::pair<float, uint32_t>>
flat_search_omp_static(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int n_threads)
{
    if (n_threads <= 1) return flat_search(base, query, base_number, vecdim, k);

    omp_set_num_threads(n_threads);
    size_t cap = k + 1;
    std::vector<std::vector<float>>    buffer_dists(n_threads, std::vector<float>(cap));
    std::vector<std::vector<uint32_t>> buffer_ids(n_threads, std::vector<uint32_t>(cap));
    std::vector<local_heap_t>          heaps(n_threads);

    #pragma omp parallel 
    {
        int tid = omp_get_thread_num();
        float* dists = buffer_dists[tid].data();
        uint32_t* ids = buffer_ids[tid].data();
        int cnt = 0;

        // 【核心差异】schedule(static)
        #pragma omp for schedule(static)
        for (size_t i = 0; i < base_number; ++i) {
            float dis = InnerProductSIMDNeon(base + i * vecdim, query, vecdim);
            if (cnt < (int)k) {
                dists[cnt] = dis; ids[cnt] = (uint32_t)i; ++cnt;
                if (cnt == (int)k) {
                    for (int j = k / 2 - 1; j >= 0; --j) heap_push_down(dists, ids, (int)k, j);
                }
            } else if (dis < dists[0]) {
                dists[0] = dis; ids[0] = (uint32_t)i;
                heap_push_down(dists, ids, (int)k, 0);
            }
        }
        heaps[tid] = {dists, ids, cnt};
    }
    return merge_local_heaps(heaps, k);
}

// ================================================================
// 策略 2：普通动态调度 (Dynamic Schedule)
// 逻辑：线程维护一个公共原子计数器，每次抢 1 个向量来计算。
// 警告：在 Flat-SIMD 中抢锁开销极大，大概率反向优化。
// ================================================================

std::priority_queue<std::pair<float, uint32_t>>
flat_search_omp_dynamic(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int n_threads)
{
    if (n_threads <= 1) return flat_search(base, query, base_number, vecdim, k);

    omp_set_num_threads(n_threads);
    size_t cap = k + 1;
    std::vector<std::vector<float>>    buffer_dists(n_threads, std::vector<float>(cap));
    std::vector<std::vector<uint32_t>> buffer_ids(n_threads, std::vector<uint32_t>(cap));
    std::vector<local_heap_t>          heaps(n_threads);

    #pragma omp parallel 
    {
        int tid = omp_get_thread_num();
        float* dists = buffer_dists[tid].data();
        uint32_t* ids = buffer_ids[tid].data();
        int cnt = 0;

        // 【核心差异】schedule(dynamic, 1) - 每次拿 1 个
        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < base_number; ++i) {
            float dis = InnerProductSIMDNeon(base + i * vecdim, query, vecdim);
            if (cnt < (int)k) {
                dists[cnt] = dis; ids[cnt] = (uint32_t)i; ++cnt;
                if (cnt == (int)k) {
                    for (int j = k / 2 - 1; j >= 0; --j) heap_push_down(dists, ids, (int)k, j);
                }
            } else if (dis < dists[0]) {
                dists[0] = dis; ids[0] = (uint32_t)i;
                heap_push_down(dists, ids, (int)k, 0);
            }
        }
        heaps[tid] = {dists, ids, cnt};
    }
    return merge_local_heaps(heaps, k);
}

// ================================================================
// 策略 3：分块/启发式动态调度 (Batch Dynamic / Guided)
// 逻辑：每次原子抢夺一批向量（如 1024 个），兼顾负载均衡与抢锁开销。
// ================================================================

std::priority_queue<std::pair<float, uint32_t>>
flat_search_omp_dynamic_batch(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int n_threads)
{
    if (n_threads <= 1) return flat_search(base, query, base_number, vecdim, k);

    omp_set_num_threads(n_threads);
    size_t cap = k + 1;
    std::vector<std::vector<float>>    buffer_dists(n_threads, std::vector<float>(cap));
    std::vector<std::vector<uint32_t>> buffer_ids(n_threads, std::vector<uint32_t>(cap));
    std::vector<local_heap_t>          heaps(n_threads);

    // 假设设定 Batch Size 为 1024，也可以尝试 OpenMP 原生的 schedule(guided)
    const int BATCH_SIZE = 1024; 

    #pragma omp parallel 
    {
        int tid = omp_get_thread_num();
        float* dists = buffer_dists[tid].data();
        uint32_t* ids = buffer_ids[tid].data();
        int cnt = 0;

        // 【核心差异】schedule(dynamic, BATCH_SIZE) - 每次抢 1024 个
        #pragma omp for schedule(dynamic, BATCH_SIZE)
        for (size_t i = 0; i < base_number; ++i) {
            float dis = InnerProductSIMDNeon(base + i * vecdim, query, vecdim);
            if (cnt < (int)k) {
                dists[cnt] = dis; ids[cnt] = (uint32_t)i; ++cnt;
                if (cnt == (int)k) {
                    for (int j = k / 2 - 1; j >= 0; --j) heap_push_down(dists, ids, (int)k, j);
                }
            } else if (dis < dists[0]) {
                dists[0] = dis; ids[0] = (uint32_t)i;
                heap_push_down(dists, ids, (int)k, 0);
            }
        }
        heaps[tid] = {dists, ids, cnt};
    }
    return merge_local_heaps(heaps, k);
}
#pragma once

#include "SIMD/flat_SIMD_x86.h"
#include <thread>
#include <vector>

// ==================== Flat-Search 多线程 (query-level 并行, std::thread) ====================
// 手动将 query 均分给 num_threads 个 std::thread，每个线程处理一段连续的 query

inline void flat_search_mt_thread(
    float* base, float* queries, size_t base_number, size_t vecdim,
    size_t k, size_t query_n,
    std::vector<std::priority_queue<std::pair<float, uint32_t>>>& results,
    int num_threads)
{
    results.resize(query_n);

    // 实际线程数不超过 query_n
    int actual_threads = std::min(num_threads, (int)query_n);
    if (actual_threads <= 1) {
        // 单线程退化
        for (size_t qi = 0; qi < query_n; ++qi) {
            results[qi] = flat_search(base, queries + qi * vecdim,
                                      base_number, vecdim, k);
        }
        return;
    }

    // 均分 query 范围
    std::vector<std::thread> threads(actual_threads);
    size_t chunk = (query_n + actual_threads - 1) / actual_threads;

    for (int t = 0; t < actual_threads; ++t) {
        size_t start = t * chunk;
        size_t end = std::min(start + chunk, query_n);
        threads[t] = std::thread([&, start, end]() {
            for (size_t qi = start; qi < end; ++qi) {
                results[qi] = flat_search(base, queries + qi * vecdim,
                                          base_number, vecdim, k);
            }
        });
    }

    for (auto& th : threads) th.join();
}

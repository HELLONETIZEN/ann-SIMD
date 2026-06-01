#pragma once

#include "SIMD/flat_SIMD_x86.h"
#include <omp.h>
#include <vector>

// ==================== Flat-Search 多线程 (base-level 并行, OpenMP) ====================
// 按 base 向量划分：每个线程遍历一部分 base 向量，维护局部 top-k 堆
// 最后合并所有线程的局部堆得到全局 top-k
// 优势：即使只有 1 个 query，也能用满所有线程

inline std::priority_queue<std::pair<float, uint32_t>> flat_search_mt(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int num_threads)
{
    omp_set_num_threads(num_threads);

    // 每个线程维护独立的局部大顶堆（堆顶是当前最大距离）
    auto cmp = [](const std::pair<float, uint32_t>& a,
                  const std::pair<float, uint32_t>& b) {
        return a.first < b.first;  // 大顶堆
    };

    // 使用 openmp reduction 的替代方案：threadprivate 局部堆
    // OpenMP 无法直接 reduction priority_queue，所以用数组索引
    int max_threads = omp_get_max_threads();
    std::vector<std::vector<std::pair<float, uint32_t>>> local_heaps(max_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& heap = local_heaps[tid];
        heap.reserve(k + 1);

        #pragma omp for schedule(dynamic, 1024)
        for (size_t i = 0; i < base_number; ++i) {
            float dis = InnerProductSIMD_x86(base + i * vecdim, query, vecdim);

            if (heap.size() < k) {
                heap.push_back({dis, static_cast<uint32_t>(i)});
                if (heap.size() == k) {
                    std::make_heap(heap.begin(), heap.end(), cmp);
                }
            } else if (dis < heap.front().first) {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                heap.back() = {dis, static_cast<uint32_t>(i)};
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
    }

    // 合并所有局部堆：用大顶堆维护当前 top-k（距离最小的 k 个）
    // 大顶堆的堆顶是当前 k 个中距离最大的，新距离比它小才替换
    std::vector<std::pair<float, uint32_t>> merged;
    merged.reserve(max_threads * k);
    for (auto& h : local_heaps) {
        for (auto& pr : h) merged.push_back(pr);
    }

    auto cmp_max = [](const std::pair<float, uint32_t>& a,
                      const std::pair<float, uint32_t>& b) {
        return a.first < b.first;  // 大顶堆
    };

    std::vector<std::pair<float, uint32_t>> top_k;
    top_k.reserve(k);

    for (auto& pr : merged) {
        if (top_k.size() < k) {
            top_k.push_back(pr);
            if (top_k.size() == k) {
                std::make_heap(top_k.begin(), top_k.end(), cmp_max);
            }
        } else if (pr.first < top_k.front().first) {
            std::pop_heap(top_k.begin(), top_k.end(), cmp_max);
            top_k.back() = pr;
            std::push_heap(top_k.begin(), top_k.end(), cmp_max);
        }
    }

    // 转为大顶堆返回（保持与 flat_search 一致的接口）
    std::priority_queue<std::pair<float, uint32_t>> result;
    for (auto& pr : top_k) result.push(pr);
    return result;
}

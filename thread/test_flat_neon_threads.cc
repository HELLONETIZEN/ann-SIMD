// ========================================================================
// test_flat_neon_threads.cc
// 测试 7 种 Flat-NEON 并行实现的性能：
//   1. Base-level 动态 (pthread)         -- 静态切西瓜
//   2. Base-level 静态 (pthread池)       -- 静态切西瓜
//   3. Base-level OMP (static)           -- 静态均分
//   4. Base-level OMP (dynamic, 1)       -- 动态逐个原子抢占
//   5. Base-level OMP (dynamic, 1024)    -- 动态按块抢占
//   6. Query-level 动态 (pthread)        -- 静态切西瓜
//   7. Query-level 静态 (pthread池)      -- 动态原子抢占 (fetch_add)
//
// 编译：g++ test_flat_neon_threads.cc -o test -O2 -march=native -fopenmp -lpthread -std=c++11
// ========================================================================

#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/time.h>
#include <omp.h>
#include <queue>
#include <cmath>
#include <algorithm>

#include "flat_SIMD_neon.h"
#include "flat_neon_pthread_base.h"  // 包含 Base 级的 pthread 实现
#include "flat_neon_omp.h"           // 包含 Base 级的 3 种 OMP 实现
#include "flat_neon_pthread_query.h" // 包含 Query 级的 pthread 实现

// ========================================================================
// 数据加载
// ========================================================================

template<typename T>
T* LoadData(std::string data_path, size_t& n, size_t& d)
{
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    if (!fin.is_open()) {
        std::cerr << "Failed to open " << data_path << "\n";
        exit(1);
    }
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    int sz = sizeof(T);
    for (size_t i = 0; i < n; ++i) {
        fin.read(((char*)data + i * d * sz), d * sz);
    }
    fin.close();
    std::cerr << "load " << data_path << "  dim=" << d << "  num=" << n << "\n";
    return data;
}

// ========================================================================
// 计时 & 统计
// ========================================================================

float compute_recall(const std::priority_queue<std::pair<float, uint32_t>>& result,
                     const std::set<uint32_t>& gt_set, size_t k) {
    size_t acc = 0;
    auto tmp = result;
    while (!tmp.empty()) {
        if (gt_set.count(tmp.top().second)) ++acc;
        tmp.pop();
    }
    return (float)acc / k;
}

struct LatRec {
    float latency_us;
    float recall;
};

static void heap_to_result(const std::priority_queue<std::pair<float, uint32_t>>& heap,
                           float* dists, uint32_t* ids, size_t k)
{
    std::vector<std::pair<float, uint32_t>> tmp;
    tmp.reserve(k);
    auto h = heap;
    while (!h.empty()) { tmp.push_back(h.top()); h.pop(); }
    for (int i = (int)tmp.size() - 1; i >= 0; --i) {
        dists[k - 1 - i] = tmp[i].first;
        ids[k - 1 - i]   = tmp[i].second;
    }
}

// ========================================================================
// 主测试
// ========================================================================

int main() {
    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;

    std::string data_path = "/anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt    = LoadData<int>(   data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base       = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);

    const size_t N_QUERIES = 1000;
    const size_t K         = 50;
    const int    NRUNS     = 4;
    std::vector<int> threads = {1, 2, 4, 7};

    if (N_QUERIES > test_number) {
        std::cerr << "ERROR: N_QUERIES=" << N_QUERIES << " > test_number=" << test_number << "\n";
        return 1;
    }

    std::vector<std::set<uint32_t>> gt_sets(N_QUERIES);
    for (size_t qi = 0; qi < N_QUERIES; ++qi)
        for (size_t j = 0; j < K && j < test_gt_d; ++j)
            gt_sets[qi].insert(test_gt[qi * test_gt_d + j]);

    // Warm-up
    for (size_t i = 0; i < 10; ++i) {
        flat_search(base, test_query + (i % test_number) * vecdim, base_number, vecdim, K);
    }

    std::cout << "=================================================================\n";
    std::cout << "  Flat-NEON 并行实现性能测试  (queries=" << N_QUERIES
              << "  k=" << K << "  base=" << base_number
              << "  runs=" << NRUNS << ")\n";
    std::cout << "=================================================================\n\n";

    std::cout << std::left << std::setw(28) << "Algorithm"
              << std::setw(8)  << "T"
              << std::setw(14) << "Latency(us)"
              << std::setw(12) << "QPS"
              << "Recall@" << K << "\n";
    std::cout << std::string(80, '-') << "\n";

    for (int T : threads) {
        const size_t cap = K + 1;

        // ========== 1. Base-level 动态 (pthread) ==========
        {
            float sum_avg_lat = 0, sum_avg_rec = 0;
            for (int run = 0; run < NRUNS; ++run) {
                std::vector<LatRec> res(N_QUERIES);
                std::vector<float>    all_dists(N_QUERIES * cap);
                std::vector<uint32_t> all_ids(N_QUERIES * cap);

                for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                    struct timeval tv0, tv1;
                    gettimeofday(&tv0, NULL);
                    auto heap = flat_search_pthread_dynamic(base, test_query + qi * vecdim, base_number, vecdim, K, T);
                    gettimeofday(&tv1, NULL);
                    
                    heap_to_result(heap, &all_dists[qi * cap], &all_ids[qi * cap], K);
                    res[qi].latency_us = (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
                    res[qi].recall = compute_recall(heap, gt_sets[qi], K);
                }
                float avg_lat = 0, avg_rec = 0;
                for (auto& r : res) { avg_lat += r.latency_us; avg_rec += r.recall; }
                sum_avg_lat += avg_lat / N_QUERIES; sum_avg_rec += avg_rec / N_QUERIES;
            }
            float avg_lat = sum_avg_lat / NRUNS;
            std::cout << std::left << std::setw(28) << "1. Base-pth-dynamic" << std::setw(8) << T
                      << std::fixed << std::setprecision(2) << std::setw(14) << avg_lat
                      << std::setw(12) << 1000000.0f / avg_lat << std::setprecision(4) << sum_avg_rec / NRUNS << "\n";
        }

        // ========== 2. Base-level 静态 (pthread池) ==========
        {
            float sum_avg_lat = 0, sum_avg_rec = 0;
            for (int run = 0; run < NRUNS; ++run) {
                std::vector<LatRec> res(N_QUERIES);
                std::vector<float>    all_dists(N_QUERIES * cap);
                std::vector<uint32_t> all_ids(N_QUERIES * cap);

                for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                    struct timeval tv0, tv1;
                    gettimeofday(&tv0, NULL);
                    auto heap = flat_search_pthread_static(base, test_query + qi * vecdim, base_number, vecdim, K, T);
                    gettimeofday(&tv1, NULL);
                    
                    heap_to_result(heap, &all_dists[qi * cap], &all_ids[qi * cap], K);
                    res[qi].latency_us = (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
                    res[qi].recall = compute_recall(heap, gt_sets[qi], K);
                }
                float avg_lat = 0, avg_rec = 0;
                for (auto& r : res) { avg_lat += r.latency_us; avg_rec += r.recall; }
                sum_avg_lat += avg_lat / N_QUERIES; sum_avg_rec += avg_rec / N_QUERIES;
            }
            float avg_lat = sum_avg_lat / NRUNS;
            std::cout << std::left << std::setw(28) << "2. Base-pth-static" << std::setw(8) << T
                      << std::fixed << std::setprecision(2) << std::setw(14) << avg_lat
                      << std::setw(12) << 1000000.0f / avg_lat << std::setprecision(4) << sum_avg_rec / NRUNS << "\n";
        }

        // ========== 3. Base-level OMP (static) ==========
        {
            float sum_avg_lat = 0, sum_avg_rec = 0;
            for (int run = 0; run < NRUNS; ++run) {
                std::vector<LatRec> res(N_QUERIES);
                for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                    struct timeval tv0, tv1;
                    gettimeofday(&tv0, NULL);
                    auto heap = flat_search_omp_static(base, test_query + qi * vecdim, base_number, vecdim, K, T);
                    gettimeofday(&tv1, NULL);
                    res[qi].latency_us = (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
                    res[qi].recall = compute_recall(heap, gt_sets[qi], K);
                }
                float avg_lat = 0, avg_rec = 0;
                for (auto& r : res) { avg_lat += r.latency_us; avg_rec += r.recall; }
                sum_avg_lat += avg_lat / N_QUERIES; sum_avg_rec += avg_rec / N_QUERIES;
            }
            float avg_lat = sum_avg_lat / NRUNS;
            std::cout << std::left << std::setw(28) << "3. Base-omp-static" << std::setw(8) << T
                      << std::fixed << std::setprecision(2) << std::setw(14) << avg_lat
                      << std::setw(12) << 1000000.0f / avg_lat << std::setprecision(4) << sum_avg_rec / NRUNS << "\n";
        }

        // ========== 4. Base-level OMP (dynamic, 1) ==========
        {
            float sum_avg_lat = 0, sum_avg_rec = 0;
            for (int run = 0; run < NRUNS; ++run) {
                std::vector<LatRec> res(N_QUERIES);
                for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                    struct timeval tv0, tv1;
                    gettimeofday(&tv0, NULL);
                    auto heap = flat_search_omp_dynamic(base, test_query + qi * vecdim, base_number, vecdim, K, T);
                    gettimeofday(&tv1, NULL);
                    res[qi].latency_us = (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
                    res[qi].recall = compute_recall(heap, gt_sets[qi], K);
                }
                float avg_lat = 0, avg_rec = 0;
                for (auto& r : res) { avg_lat += r.latency_us; avg_rec += r.recall; }
                sum_avg_lat += avg_lat / N_QUERIES; sum_avg_rec += avg_rec / N_QUERIES;
            }
            float avg_lat = sum_avg_lat / NRUNS;
            std::cout << std::left << std::setw(28) << "4. Base-omp-dyn-1" << std::setw(8) << T
                      << std::fixed << std::setprecision(2) << std::setw(14) << avg_lat
                      << std::setw(12) << 1000000.0f / avg_lat << std::setprecision(4) << sum_avg_rec / NRUNS << "\n";
        }

        // ========== 5. Base-level OMP (dynamic, 1024) ==========
        {
            float sum_avg_lat = 0, sum_avg_rec = 0;
            for (int run = 0; run < NRUNS; ++run) {
                std::vector<LatRec> res(N_QUERIES);
                for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                    struct timeval tv0, tv1;
                    gettimeofday(&tv0, NULL);
                    auto heap = flat_search_omp_dynamic_batch(base, test_query + qi * vecdim, base_number, vecdim, K, T);
                    gettimeofday(&tv1, NULL);
                    res[qi].latency_us = (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
                    res[qi].recall = compute_recall(heap, gt_sets[qi], K);
                }
                float avg_lat = 0, avg_rec = 0;
                for (auto& r : res) { avg_lat += r.latency_us; avg_rec += r.recall; }
                sum_avg_lat += avg_lat / N_QUERIES; sum_avg_rec += avg_rec / N_QUERIES;
            }
            float avg_lat = sum_avg_lat / NRUNS;
            std::cout << std::left << std::setw(28) << "5. Base-omp-dyn-batch" << std::setw(8) << T
                      << std::fixed << std::setprecision(2) << std::setw(14) << avg_lat
                      << std::setw(12) << 1000000.0f / avg_lat << std::setprecision(4) << sum_avg_rec / NRUNS << "\n";
        }

        // ========== 6. Query-level 动态 (pthread) ==========
        {
            float sum_avg_lat = 0, sum_avg_rec = 0;
            std::vector<float>    all_dists(N_QUERIES * cap);
            std::vector<uint32_t> all_ids(N_QUERIES * cap);

            for (int run = 0; run < NRUNS; ++run) {
                struct timeval tv0, tv1;
                gettimeofday(&tv0, NULL);
                // 注意这里调用的是 query 级的动态函数
                auto results = flat_search_query_pthread_dynamic(base, test_query, base_number, vecdim, K, N_QUERIES, T);
                gettimeofday(&tv1, NULL);
                
                float total_us = (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
                float avg_lat = total_us / N_QUERIES; // 吞吐量均摊延迟

                float avg_rec = 0;
                for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                    std::priority_queue<std::pair<float, uint32_t>> heap;
                    for (int j = 0; j < (int)results[qi].cnt; ++j)
                        heap.push({results[qi].dists[j], results[qi].ids[j]});
                    avg_rec += compute_recall(heap, gt_sets[qi], K);

                    memcpy(&all_dists[qi * cap], results[qi].dists, cap * sizeof(float));
                    memcpy(&all_ids[qi * cap],   results[qi].ids,   cap * sizeof(uint32_t));
                    free(results[qi].dists);
                    free(results[qi].ids);
                }
                sum_avg_lat += avg_lat;
                sum_avg_rec += avg_rec / N_QUERIES;
            }
            float avg_lat = sum_avg_lat / NRUNS;
            std::cout << std::left << std::setw(28) << "6. Query-pth-dynamic" << std::setw(8) << T
                      << std::fixed << std::setprecision(2) << std::setw(14) << avg_lat
                      << std::setw(12) << 1000000.0f / avg_lat << std::setprecision(4) << sum_avg_rec / NRUNS << "\n";
        }

        // ========== 7. Query-level 静态 (pthread池) ==========
        {
            float sum_avg_lat = 0, sum_avg_rec = 0;
            std::vector<float>    all_dists(N_QUERIES * cap);
            std::vector<uint32_t> all_ids(N_QUERIES * cap);
            
            // 指针预留给静态池统一分配结果写入
            float* out_dists = nullptr;
            uint32_t* out_ids = nullptr;

            for (int run = 0; run < NRUNS; ++run) {
                struct timeval tv0, tv1;
                gettimeofday(&tv0, NULL);
                // 注意这里调用的静态函数名（含 _with_pool）需与你 query 级头文件中的声明一致
                auto results = flat_search_query_pthread_static_with_pool(
                    base, test_query, base_number, vecdim, K, N_QUERIES, T, &out_dists, &out_ids);
                gettimeofday(&tv1, NULL);

                float total_us = (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
                float avg_lat = total_us / N_QUERIES; 

                float avg_rec = 0;
                for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                    std::priority_queue<std::pair<float, uint32_t>> heap;
                    for (int j = 0; j < (int)results[qi].cnt; ++j)
                        heap.push({results[qi].dists[j], results[qi].ids[j]});
                    avg_rec += compute_recall(heap, gt_sets[qi], K);
                }
                
                // 统一释放一整块内存
                if (out_dists) free(out_dists);
                if (out_ids) free(out_ids);

                sum_avg_lat += avg_lat;
                sum_avg_rec += avg_rec / N_QUERIES;
            }
            float avg_lat = sum_avg_lat / NRUNS;
            std::cout << std::left << std::setw(28) << "7. Query-pth-static" << std::setw(8) << T
                      << std::fixed << std::setprecision(2) << std::setw(14) << avg_lat
                      << std::setw(12) << 1000000.0f / avg_lat << std::setprecision(4) << sum_avg_rec / NRUNS << "\n";
        }

        std::cout << "\n";
    }

    // ---- 销毁池化资源 ----
    flat_search_pthread_static_destroy();
    // 这里的销毁函数名需与 Query 级头文件中一致
    flat_search_query_pthread_static_destroy();
    
    delete[] base;
    delete[] test_query;
    delete[] test_gt;

    std::cout << "Done.\n";
    return 0;
}
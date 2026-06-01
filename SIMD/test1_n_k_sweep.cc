// ========================================================================
// test1_n_k_sweep.cc
// 基于原 main_arm.cc 风格，测试一：query 数量 & k 值扫描，四种算法对比
// 编译：g++ test1_n_k_sweep.cc -o test1_n_k_sweep -O2 -march=native -fopenmp -lpthread -std=c++11
// 运行：./test1_n_k_sweep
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
#include "flat_SQ_neon.h"
#include "flat_PQ.h"

// ========================================================================
// flat_scan 中的标量暴力搜索（内联替代 #include "flat_scan.h"）
// DEEP100K 使用 IP 距离：dis = 1 - dot(base, query)
// ========================================================================

std::priority_queue<std::pair<float, uint32_t>>
flat_search_scalar(float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;

    for (size_t i = 0; i < base_number; ++i) {
        float dis = 0.0f;
        for (size_t d = 0; d < vecdim; ++d) {
            dis += base[d + i * vecdim] * query[d];
        }
        dis = 1.0f - dis;

        if (q.size() < k) {
            q.push({dis, (uint32_t)i});
        } else {
            if (dis < q.top().first) {
                q.push({dis, (uint32_t)i});
                q.pop();
            }
        }
    }
    return q;
}

// ========================================================================
// 数据加载
// ========================================================================

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d)
{
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    int sz = sizeof(T);
    for (int i = 0; i < n; ++i) {
        fin.read(((char*)data + i * d * sz), d * sz);
    }
    fin.close();

    std::cerr << "load data " << data_path << "\n";
    std::cerr << "dimension: " << d << "  number:" << n << "  size_per_element:" << sizeof(T) << "\n";

    return data;
}

// ========================================================================
// 计时 & 统计
// ========================================================================

struct SearchResult {
    float recall;
    int64_t latency; // 单位 us
};

float compute_recall(const std::priority_queue<std::pair<float, uint32_t>>& result,
                     const std::set<uint32_t>& gtset, size_t k) {
    auto tmp = result;
    size_t acc = 0;
    while (!tmp.empty()) {
        if (gtset.count(tmp.top().second)) ++acc;
        tmp.pop();
    }
    return (float)acc / k;
}

// ========================================================================
// 主测试
// ========================================================================

int main() {
    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;

    // ---- 加载数据（保持原代码路径和方式） ----
    std::string data_path = "/anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt    = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base       = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);

    // ---- 构建 SQ / PQ 索引 ----
    const unsigned long Converter = 1000 * 1000;
    struct timeval t_val;

    gettimeofday(&t_val, NULL);
    int64_t sq_build_start = t_val.tv_sec * Converter + t_val.tv_usec;
    QuantizedData qdata = build_quantized_base(base, base_number, vecdim);
    gettimeofday(&t_val, NULL);
    int64_t sq_build_end = t_val.tv_sec * Converter + t_val.tv_usec;
    std::cout << "SQ build: " << (sq_build_end - sq_build_start) / 1000.0 << " ms\n";

    gettimeofday(&t_val, NULL);
    int64_t pq_train_start = t_val.tv_sec * Converter + t_val.tv_usec;
    PQData pqdata = train_pq(base, base_number, vecdim, 8, 256, 20, 42);
    gettimeofday(&t_val, NULL);
    int64_t pq_train_end = t_val.tv_sec * Converter + t_val.tv_usec;
    std::cout << "PQ train (M=8, Ks=256): " << (pq_train_end - pq_train_start) / 1000.0 << " ms\n\n";

    // ---- Warm-up ----
    for (size_t i = 0; i < 10; ++i) {
        const float* q = test_query + (i % test_number) * vecdim;
        flat_search(base, const_cast<float*>(q), base_number, vecdim, 10);
        sq_search(qdata, base, q, 10, 200);
        pq_search(pqdata, base, q, 10, 200);
    }

    // ---- 测试参数 ----
    std::vector<size_t> n_vals = {500, 1000, 2000};
    std::vector<size_t> k_vals = {10, 50, 100};
    const size_t sq_p = 200;
    const size_t pq_p = 200;

    std::cout << "=============================================================\n";
    std::cout << "Test 1: n-queries & k sweep  (sq_p=" << sq_p << "  pq_p=" << pq_p << ")\n";
    std::cout << "=============================================================\n";

    for (size_t n : n_vals) {
        if (n > test_number) {
            std::cout << "[SKIP] n=" << n << " > " << test_number << "\n\n";
            continue;
        }
        for (size_t k : k_vals) {
            std::cout << "Query=" << n << "  k=" << k << "\n";
            std::cout << std::left << std::setw(20) << "Algorithm"
                      << std::setw(14) << "Latency(us)"
                      << "Recall@" << k << "\n";

            // 预建 GT 集合
            std::vector<std::set<uint32_t>> gt_sets(n);
            for (size_t qi = 0; qi < n; ++qi)
                for (size_t j = 0; j < k && j < test_gt_d; ++j)
                    gt_sets[qi].insert(test_gt[qi * test_gt_d + j]);

            // ---- Flat-Scalar: 标量暴力搜索 ----
            {
                std::vector<SearchResult> results(n);
                for (size_t qi = 0; qi < n; ++qi) {
                    const float* query = test_query + qi * vecdim;
                    struct timeval val, newVal;
                    gettimeofday(&val, NULL);

                    auto res = flat_search_scalar(base, const_cast<float*>(query), base_number, vecdim, k);

                    gettimeofday(&newVal, NULL);
                    int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                 - (val.tv_sec * Converter + val.tv_usec);

                    results[qi] = {compute_recall(res, gt_sets[qi], k), diff};
                }
                float avg_recall = 0, avg_latency = 0;
                for (size_t i = 0; i < n; ++i) {
                    avg_recall += results[i].recall;
                    avg_latency += results[i].latency;
                }
                std::cout << std::left << std::setw(20) << "Flat-Scalar"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_latency / n
                          << std::setprecision(4) << avg_recall / n << "\n";
            }

            // ---- Flat-SIMD: NEON SIMD 加速暴力搜索 ----
            {
                std::vector<SearchResult> results(n);
                for (size_t qi = 0; qi < n; ++qi) {
                    const float* query = test_query + qi * vecdim;
                    struct timeval val, newVal;
                    gettimeofday(&val, NULL);

                    auto res = flat_search(base, const_cast<float*>(query), base_number, vecdim, k);

                    gettimeofday(&newVal, NULL);
                    int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                 - (val.tv_sec * Converter + val.tv_usec);

                    results[qi] = {compute_recall(res, gt_sets[qi], k), diff};
                }
                float avg_recall = 0, avg_latency = 0;
                for (size_t i = 0; i < n; ++i) {
                    avg_recall += results[i].recall;
                    avg_latency += results[i].latency;
                }
                std::cout << std::left << std::setw(20) << "Flat-SIMD"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_latency / n
                          << std::setprecision(4) << avg_recall / n << "\n";
            }

            // ---- SQ-SIMD: 对称量化两阶段搜索 ----
            {
                std::vector<SearchResult> results(n);
                for (size_t qi = 0; qi < n; ++qi) {
                    const float* query = test_query + qi * vecdim;
                    struct timeval val, newVal;
                    gettimeofday(&val, NULL);

                    auto res = sq_search(qdata, base, query, k, sq_p);

                    gettimeofday(&newVal, NULL);
                    int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                 - (val.tv_sec * Converter + val.tv_usec);

                    results[qi] = {compute_recall(res, gt_sets[qi], k), diff};
                }
                float avg_recall = 0, avg_latency = 0;
                for (size_t i = 0; i < n; ++i) {
                    avg_recall += results[i].recall;
                    avg_latency += results[i].latency;
                }
                std::cout << std::left << std::setw(20) << "SQ-SIMD"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_latency / n
                          << std::setprecision(4) << avg_recall / n << "\n";
            }

            // ---- PQ-SIMD: 乘积量化两阶段搜索 ----
            {
                std::vector<SearchResult> results(n);
                for (size_t qi = 0; qi < n; ++qi) {
                    const float* query = test_query + qi * vecdim;
                    struct timeval val, newVal;
                    gettimeofday(&val, NULL);

                    auto res = pq_search(pqdata, base, query, k, pq_p);

                    gettimeofday(&newVal, NULL);
                    int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                 - (val.tv_sec * Converter + val.tv_usec);

                    results[qi] = {compute_recall(res, gt_sets[qi], k), diff};
                }
                float avg_recall = 0, avg_latency = 0;
                for (size_t i = 0; i < n; ++i) {
                    avg_recall += results[i].recall;
                    avg_latency += results[i].latency;
                }
                std::cout << std::left << std::setw(20) << "PQ-SIMD"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_latency / n
                          << std::setprecision(4) << avg_recall / n << "\n";
            }

            std::cout << "\n";
        }
    }

    delete[] base;
    delete[] test_query;
    delete[] test_gt;

    std::cout << "Done.\n";
    return 0;
}

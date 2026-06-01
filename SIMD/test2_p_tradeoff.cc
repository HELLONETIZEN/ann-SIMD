// ========================================================================
// test2_p_tradeoff.cc
// 基于原 main_arm.cc 风格，测试二：SQ/PQ p 值 trade-off（n=1000, k=10）
// 编译：g++ test2_p_tradeoff.cc -o test2_p_tradeoff -O2 -march=native -fopenmp -lpthread -std=c++11
// 运行：./test2_p_tradeoff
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

    const size_t trade_n = 1000;
    const size_t trade_k = 10;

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
        const float* q = test_query + (i % trade_n) * vecdim;
        sq_search(qdata, base, q, trade_k, 200);
        pq_search(pqdata, base, q, trade_k, 200);
    }

    // ---- 测试参数 ----
    std::vector<size_t> p_values = {50, 100, 200, 300};

    std::cout << "=============================================================\n";
    std::cout << "Test 2: p-value trade-off  (n=" << trade_n << ", k=" << trade_k << ")\n";
    std::cout << "=============================================================\n";

    // 预建 GT 集合
    std::vector<std::set<uint32_t>> gt_sets(trade_n);
    for (size_t qi = 0; qi < trade_n; ++qi)
        for (size_t j = 0; j < trade_k && j < test_gt_d; ++j)
            gt_sets[qi].insert(test_gt[qi * test_gt_d + j]);

    // ---- SQ p sweep ----
    std::cout << "\nSQ p-value:\n";
    std::cout << std::left << std::setw(10) << "p"
              << std::setw(16) << "Latency(us)"
              << "Recall@" << trade_k << "\n";
    for (size_t p : p_values) {
        std::vector<SearchResult> results(trade_n);
        for (size_t qi = 0; qi < trade_n; ++qi) {
            const float* query = test_query + qi * vecdim;
            struct timeval val, newVal;
            gettimeofday(&val, NULL);

            auto res = sq_search(qdata, base, query, trade_k, p);

            gettimeofday(&newVal, NULL);
            int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                         - (val.tv_sec * Converter + val.tv_usec);

            results[qi] = {compute_recall(res, gt_sets[qi], trade_k), diff};
        }
        float avg_recall = 0, avg_latency = 0;
        for (size_t i = 0; i < trade_n; ++i) {
            avg_recall += results[i].recall;
            avg_latency += results[i].latency;
        }
        std::cout << std::left << std::setw(10) << p
                  << std::fixed << std::setprecision(2) << std::setw(16) << avg_latency / trade_n
                  << std::setprecision(4) << avg_recall / trade_n << "\n";
    }

    // ---- PQ p sweep ----
    std::cout << "\nPQ p-value:\n";
    std::cout << std::left << std::setw(10) << "p"
              << std::setw(16) << "Latency(us)"
              << "Recall@" << trade_k << "\n";
    for (size_t p : p_values) {
        std::vector<SearchResult> results(trade_n);
        for (size_t qi = 0; qi < trade_n; ++qi) {
            const float* query = test_query + qi * vecdim;
            struct timeval val, newVal;
            gettimeofday(&val, NULL);

            auto res = pq_search(pqdata, base, query, trade_k, p);

            gettimeofday(&newVal, NULL);
            int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                         - (val.tv_sec * Converter + val.tv_usec);

            results[qi] = {compute_recall(res, gt_sets[qi], trade_k), diff};
        }
        float avg_recall = 0, avg_latency = 0;
        for (size_t i = 0; i < trade_n; ++i) {
            avg_recall += results[i].recall;
            avg_latency += results[i].latency;
        }
        std::cout << std::left << std::setw(10) << p
                  << std::fixed << std::setprecision(2) << std::setw(16) << avg_latency / trade_n
                  << std::setprecision(4) << avg_recall / trade_n << "\n";
    }

    delete[] base;
    delete[] test_query;
    delete[] test_gt;

    std::cout << "\nDone.\n";
    return 0;
}

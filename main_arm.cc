// ========================================================================
// main_arm.cc
// 编译：g++ main_arm.cc -o main_arm -O2 -march=native -fopenmp -lpthread -std=c++11
// ========================================================================

#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <queue>
#include <sys/time.h>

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
    fin.read((char*)&n,4);
    fin.read((char*)&d,4);
    T* data = new T[n*d];
    int sz = sizeof(T);
    for(int i = 0; i < n; ++i){
        fin.read(((char*)data + i*d*sz), d*sz);
    }
    fin.close();

    std::cerr<<"load data "<<data_path<<"\n";
    std::cerr<<"dimension: "<<d<<"  number:"<<n<<"  size_per_element:"<<sizeof(T)<<"\n";

    return data;
}

// ========================================================================
// 计时 & 统计
// ========================================================================

double trimmed_mean(std::vector<double>& latencies) {
    std::sort(latencies.begin(), latencies.end());
    size_t trim = std::max((size_t)1, (size_t)(latencies.size() * 0.05));
    double sum = 0;
    for (size_t i = trim; i + trim < latencies.size(); ++i) sum += latencies[i];
    return sum / (latencies.size() - 2 * trim);
}

float compute_recall(const std::priority_queue<std::pair<float, uint32_t>>& result,
                     const std::set<uint32_t>& gtset, size_t k) {
    auto tmp = result;
    size_t acc = 0;
    while (!tmp.empty()) { if (gtset.count(tmp.top().second)) ++acc; tmp.pop(); }
    return (float)acc / k;
}

// ========================================================================
// 主测试
// ========================================================================

int main() {
    const size_t warmup = 10;
    const size_t run_rounds = 5;

    // ---- 加载数据 ----
    size_t total_n = 0, dim = 0, gt_d = 0, total_query_n = 0;
    std::string data_path = "/anndata/";
    auto base_all = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", total_n, dim);
    auto query_all = LoadData<float>(data_path + "DEEP100K.query.fbin", total_query_n, dim);
    auto gt_all = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", total_query_n, gt_d);
    const size_t base_n = total_n;

    std::cout << "Data: dim=" << dim << "  base_n=" << base_n
              << "  query_n=" << total_query_n << "\n";

    // ---- 构建 SQ / PQ 索引 ----
    const unsigned long Converter = 1000 * 1000;
    struct timeval t_val;

    gettimeofday(&t_val, NULL);
    int64_t sq_build_start = t_val.tv_sec * Converter + t_val.tv_usec;
    QuantizedData qdata = build_quantized_base(base_all, base_n, dim);
    gettimeofday(&t_val, NULL);
    int64_t sq_build_end = t_val.tv_sec * Converter + t_val.tv_usec;
    std::cout << "SQ build: " << (sq_build_end - sq_build_start) / 1000.0
              << " ms\n";

    gettimeofday(&t_val, NULL);
    int64_t pq_train_start = t_val.tv_sec * Converter + t_val.tv_usec;
    PQData pqdata = train_pq(base_all, base_n, dim, 8, 256, 20, 42);
    gettimeofday(&t_val, NULL);
    int64_t pq_train_end = t_val.tv_sec * Converter + t_val.tv_usec;
    std::cout << "PQ train (M=8, Ks=256): " << (pq_train_end - pq_train_start) / 1000.0
              << " ms\n\n";

    // ---- Warm-up ----
    for (size_t i = 0; i < warmup; ++i) {
        const float* q = query_all + (i % total_query_n) * dim;
        flat_search(base_all, const_cast<float*>(q), base_n, dim, 10);
        sq_search(qdata, base_all, q, 10, 200);
        pq_search(pqdata, base_all, q, 10, 200);
    }

    // ==================================================================
    // 测试一：query=1000/2000/5000，k=10/50/100
    // Flat-Scalar：手动标量 IP 距离暴力搜索
    // Flat-SIMD：flat_SIMD_neon.h NEON 加速版
    // SQ-SIMD：flat_SQ_neon.h 对称量化两阶段
    // PQ-SIMD：flat_PQ.h 乘积量化两阶段
    // ==================================================================
    std::vector<size_t> test_n_vals = {1000, 2000, 5000};
    std::vector<size_t> k_vals = {10, 50, 100};
    const size_t sq_p = 200;
    const size_t pq_p = 200;

    std::cout << "=============================================================\n";
    std::cout << "Test 1: n-queries & k sweep  (sq_p=" << sq_p << "  pq_p=" << pq_p << ")\n";
    std::cout << "=============================================================\n";

    for (size_t test_n : test_n_vals) {
        if (test_n > total_query_n) {
            std::cout << "[SKIP] n=" << test_n << " > " << total_query_n << "\n\n";
            continue;
        }
        for (size_t k : k_vals) {
            std::cout << "Query=" << test_n << "  k=" << k << "\n";
            std::cout << std::left << std::setw(20) << "Algorithm"
                      << std::setw(14) << "Latency(ms)"
                      << "Recall@" << k << "\n";

            // 预建 GT 集合
            std::vector<std::set<uint32_t>> gt_sets(test_n);
            for (size_t qi = 0; qi < test_n; ++qi)
                for (size_t j = 0; j < k && j < gt_d; ++j)
                    gt_sets[qi].insert(gt_all[qi * gt_d + j]);

            // ---- Flat-Scalar: 标量暴力搜索 ----
            {
                std::vector<double> all_lats;
                float total_recall = 0.0f;
                for (size_t round = 0; round < run_rounds; ++round) {
                    std::vector<double> latencies;
                    for (size_t qi = 0; qi < test_n; ++qi) {
                        const float* query = query_all + qi * dim;
                        struct timeval val, newVal;
                        gettimeofday(&val, NULL);
                        // 标量 IP 距离暴力搜索
                        std::priority_queue<std::pair<float, uint32_t>> res;
                        for (size_t i = 0; i < base_n; ++i) {
                            float dis = 0.0f;
                            for (size_t d = 0; d < dim; ++d)
                                dis += base_all[i * dim + d] * query[d];
                            dis = 1.0f - dis;
                            if (res.size() < k) res.push({dis, (uint32_t)i});
                            else if (dis < res.top().first) { res.push({dis, (uint32_t)i}); res.pop(); }
                        }
                        gettimeofday(&newVal, NULL);
                        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                     - (val.tv_sec * Converter + val.tv_usec);
                        latencies.push_back(diff / 1000.0);
                        total_recall += compute_recall(res, gt_sets[qi], k);
                    }
                    all_lats.push_back(trimmed_mean(latencies));
                }
                double avg_ms = trimmed_mean(all_lats);
                float avg_recall = total_recall / (test_n * run_rounds);
                std::cout << std::left << std::setw(20) << "Flat-Scalar"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_ms
                          << std::setprecision(4) << avg_recall << "\n";
            }

            // ---- Flat-SIMD: NEON SIMD 加速暴力搜索 ----
            {
                std::vector<double> all_lats;
                float total_recall = 0.0f;
                for (size_t round = 0; round < run_rounds; ++round) {
                    std::vector<double> latencies;
                    for (size_t qi = 0; qi < test_n; ++qi) {
                        const float* query = query_all + qi * dim;
                        struct timeval val, newVal;
                        gettimeofday(&val, NULL);
                        // flat_SIMD_neon.h: NEON SIMD IP 距离暴力搜索
                        auto res = flat_search(base_all, const_cast<float*>(query), base_n, dim, k);
                        gettimeofday(&newVal, NULL);
                        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                     - (val.tv_sec * Converter + val.tv_usec);
                        latencies.push_back(diff / 1000.0);
                        total_recall += compute_recall(res, gt_sets[qi], k);
                    }
                    all_lats.push_back(trimmed_mean(latencies));
                }
                double avg_ms = trimmed_mean(all_lats);
                float avg_recall = total_recall / (test_n * run_rounds);
                std::cout << std::left << std::setw(20) << "Flat-SIMD"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_ms
                          << std::setprecision(4) << avg_recall << "\n";
            }

            // ---- SQ-SIMD: 对称量化两阶段搜索 ----
            {
                std::vector<double> all_lats;
                float total_recall = 0.0f;
                for (size_t round = 0; round < run_rounds; ++round) {
                    std::vector<double> latencies;
                    for (size_t qi = 0; qi < test_n; ++qi) {
                        const float* query = query_all + qi * dim;
                        struct timeval val, newVal;
                        gettimeofday(&val, NULL);
                        // flat_SQ_neon.h: SQ int8 粗排 + SIMD 精排
                        auto res = sq_search(qdata, base_all, query, k, sq_p);
                        gettimeofday(&newVal, NULL);
                        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                     - (val.tv_sec * Converter + val.tv_usec);
                        latencies.push_back(diff / 1000.0);
                        total_recall += compute_recall(res, gt_sets[qi], k);
                    }
                    all_lats.push_back(trimmed_mean(latencies));
                }
                double avg_ms = trimmed_mean(all_lats);
                float avg_recall = total_recall / (test_n * run_rounds);
                std::cout << std::left << std::setw(20) << "SQ-SIMD"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_ms
                          << std::setprecision(4) << avg_recall << "\n";
            }

            // ---- PQ-SIMD: 乘积量化两阶段搜索 ----
            {
                std::vector<double> all_lats;
                float total_recall = 0.0f;
                for (size_t round = 0; round < run_rounds; ++round) {
                    std::vector<double> latencies;
                    for (size_t qi = 0; qi < test_n; ++qi) {
                        const float* query = query_all + qi * dim;
                        struct timeval val, newVal;
                        gettimeofday(&val, NULL);
                        // flat_PQ.h: PQ LUT 粗排 + SIMD 精排
                        auto res = pq_search(pqdata, base_all, query, k, pq_p);
                        gettimeofday(&newVal, NULL);
                        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                     - (val.tv_sec * Converter + val.tv_usec);
                        latencies.push_back(diff / 1000.0);
                        total_recall += compute_recall(res, gt_sets[qi], k);
                    }
                    all_lats.push_back(trimmed_mean(latencies));
                }
                double avg_ms = trimmed_mean(all_lats);
                float avg_recall = total_recall / (test_n * run_rounds);
                std::cout << std::left << std::setw(20) << "PQ-SIMD"
                          << std::fixed << std::setprecision(2) << std::setw(14) << avg_ms
                          << std::setprecision(4) << avg_recall << "\n";
            }

            std::cout << "\n";
        }
    }

    // ==================================================================
    // 测试二：SQ/PQ p 值 trade-off（n=1000, k=10）
    // ==================================================================
    {
        const size_t trade_n = 1000;
        const size_t trade_k = 10;
        std::vector<size_t> p_values = {50, 100, 200, 300};

        std::cout << "=============================================================\n";
        std::cout << "Test 2: p-value trade-off  (n=" << trade_n << ", k=" << trade_k << ")\n";
        std::cout << "=============================================================\n";

        std::vector<std::set<uint32_t>> gt_sets(trade_n);
        for (size_t qi = 0; qi < trade_n; ++qi)
            for (size_t j = 0; j < trade_k && j < gt_d; ++j)
                gt_sets[qi].insert(gt_all[qi * gt_d + j]);

        // --- SQ p sweep ---
        std::cout << "\nSQ p-value:\n";
        std::cout << std::left << std::setw(10) << "p"
                  << std::setw(16) << "Latency(ms)"
                  << "Recall@" << trade_k << "\n";
        for (size_t p : p_values) {
            std::vector<double> all_lats;
            float total_recall = 0.0f;
            for (size_t round = 0; round < run_rounds; ++round) {
                std::vector<double> latencies;
                for (size_t qi = 0; qi < trade_n; ++qi) {
                    struct timeval val, newVal;
                    gettimeofday(&val, NULL);
                    auto res = sq_search(qdata, base_all, query_all + qi * dim, trade_k, p);
                    gettimeofday(&newVal, NULL);
                    int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                 - (val.tv_sec * Converter + val.tv_usec);
                    latencies.push_back(diff / 1000.0);
                    total_recall += compute_recall(res, gt_sets[qi], trade_k);
                }
                all_lats.push_back(trimmed_mean(latencies));
            }
            std::cout << std::left << std::setw(10) << p
                      << std::fixed << std::setprecision(2) << std::setw(16) << trimmed_mean(all_lats)
                      << std::setprecision(4) << (total_recall / (trade_n * run_rounds)) << "\n";
        }

        // --- PQ p sweep ---
        std::cout << "\nPQ p-value:\n";
        std::cout << std::left << std::setw(10) << "p"
                  << std::setw(16) << "Latency(ms)"
                  << "Recall@" << trade_k << "\n";
        for (size_t p : p_values) {
            std::vector<double> all_lats;
            float total_recall = 0.0f;
            for (size_t round = 0; round < run_rounds; ++round) {
                std::vector<double> latencies;
                for (size_t qi = 0; qi < trade_n; ++qi) {
                    struct timeval val, newVal;
                    gettimeofday(&val, NULL);
                    auto res = pq_search(pqdata, base_all, query_all + qi * dim, trade_k, p);
                    gettimeofday(&newVal, NULL);
                    int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                 - (val.tv_sec * Converter + val.tv_usec);
                    latencies.push_back(diff / 1000.0);
                    total_recall += compute_recall(res, gt_sets[qi], trade_k);
                }
                all_lats.push_back(trimmed_mean(latencies));
            }
            std::cout << std::left << std::setw(10) << p
                      << std::fixed << std::setprecision(2) << std::setw(16) << trimmed_mean(all_lats)
                      << std::setprecision(4) << (total_recall / (trade_n * run_rounds)) << "\n";
        }

        // --- PQ M sweep ---
        std::cout << "\nPQ M-value (p=200):\n";
        std::cout << std::left << std::setw(10) << "M"
                  << std::setw(16) << "Latency(ms)"
                  << "Recall@" << trade_k << "\n";
        std::vector<size_t> M_values = {4, 6, 8, 12, 16};
        for (size_t M_test : M_values) {
            PQData pqdata_m = train_pq(base_all, base_n, dim, M_test, 256, 20, 42);
            std::vector<double> all_lats;
            float total_recall = 0.0f;
            for (size_t round = 0; round < run_rounds; ++round) {
                std::vector<double> latencies;
                for (size_t qi = 0; qi < trade_n; ++qi) {
                    struct timeval val, newVal;
                    gettimeofday(&val, NULL);
                    auto res = pq_search(pqdata_m, base_all, query_all + qi * dim, trade_k, 200);
                    gettimeofday(&newVal, NULL);
                    int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                                 - (val.tv_sec * Converter + val.tv_usec);
                    latencies.push_back(diff / 1000.0);
                    total_recall += compute_recall(res, gt_sets[qi], trade_k);
                }
                all_lats.push_back(trimmed_mean(latencies));
            }
            std::cout << std::left << std::setw(10) << M_test
                      << std::fixed << std::setprecision(2) << std::setw(16) << trimmed_mean(all_lats)
                      << std::setprecision(4) << (total_recall / (trade_n * run_rounds)) << "\n";
        }
    }

    delete[] base_all;
    delete[] query_all;
    delete[] gt_all;

    std::cout << "\nDone.\n";
    return 0;
}

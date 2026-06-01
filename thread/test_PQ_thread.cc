// ========================================================================
// test_pq_pipeline.cc
// PQ 算法全链路 (End-to-End) 多线程消融实验
// 编译：g++ test_pq_pipeline.cc -o test_pq_pipeline -O2 -march=native -fopenmp -lpthread -std=c++11
// ========================================================================

#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sys/time.h>
#include <algorithm>

#include "flat_PQ.h"      // 原始串行代码
#include "pq_pthread.h"   // Pthread 并行代码
#include "pq_omp.h"       // OpenMP 并行代码

// ==================== 数据加载 ====================
template<typename T>
T* LoadData(std::string data_path, size_t& n, size_t& d) {
    std::ifstream fin(data_path, std::ios::in | std::ios::binary);
    if (!fin.is_open()) { std::cerr << "Failed to open " << data_path << "\n"; exit(1); }
    fin.read((char*)&n, 4); fin.read((char*)&d, 4);
    T* data = new T[n * d];
    fin.read((char*)data, n * d * sizeof(T));
    fin.close();
    return data;
}

float compute_recall(const std::priority_queue<ScorePair>& result, const std::set<uint32_t>& gt_set, size_t k) {
    size_t acc = 0;
    auto tmp = result;
    while (!tmp.empty()) {
        if (gt_set.count(tmp.top().second)) ++acc;
        tmp.pop();
    }
    return (float)acc / k;
}

int main() {
    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    std::string data_path = "/anndata/";
    
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt    = LoadData<int>(  data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base       = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);

    // ==================== 测试参数设置 ====================
    const size_t N_QUERIES = 1000;
    const size_t K         = 50;     
    const size_t P         = 1000;   
    const size_t M         = 8;      
    const size_t Ks        = 256;    
    const size_t MAX_ITER  = 15;     
    
    std::vector<std::set<uint32_t>> gt_sets(N_QUERIES);
    for (size_t qi = 0; qi < N_QUERIES; ++qi)
        for (size_t j = 0; j < K && j < test_gt_d; ++j)
            gt_sets[qi].insert(test_gt[qi * test_gt_d + j]);

    std::vector<int> threads = {2, 4, 7};

    std::cout << "\n==========================================================================================\n";
    std::cout << "  PQ 全链路 (End-to-End) 多线程消融实验 (Queries=" << N_QUERIES << ", M=" << M << ", Iter=" << MAX_ITER << ")\n";
    std::cout << "==========================================================================================\n";
    std::cout << std::left << std::setw(30) << "Pipeline Strategy" << std::setw(6) << "T" 
              << std::setw(14) << "Train(s)" << std::setw(14) << "Search(us)" 
              << std::setw(12) << "QPS" << "Recall@" << K << "\n";
    std::cout << std::string(90, '-') << "\n";

    // ========================================================================
    // 0. Baseline: 纯串行建表 -> 纯串行查表
    // ========================================================================
    auto t_start = std::chrono::high_resolution_clock::now();
    PQData pdata_serial = train_pq(base, base_number, vecdim, M, Ks, MAX_ITER, 42); 
    auto t_end = std::chrono::high_resolution_clock::now();
    double train_time_serial = std::chrono::duration<double>(t_end - t_start).count();

    float total_us_serial = 0, avg_rec_serial = 0;
    for (size_t qi = 0; qi < N_QUERIES; ++qi) {
        struct timeval tv0, tv1; gettimeofday(&tv0, NULL);
        auto res = pq_search(pdata_serial, base, test_query + qi * vecdim, K, P); 
        gettimeofday(&tv1, NULL);
        total_us_serial += (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
        avg_rec_serial += compute_recall(res, gt_sets[qi], K);
    }
    float lat_serial = total_us_serial / N_QUERIES;

    std::cout << std::left << std::setw(30) << "0. Pure Serial (Baseline)" << std::setw(6) << 1 
              << std::fixed << std::setprecision(3) << std::setw(14) << train_time_serial 
              << std::fixed << std::setprecision(2) << std::setw(14) << lat_serial
              << std::setw(12) << 1000000.0f / lat_serial << std::setprecision(4) << avg_rec_serial / N_QUERIES << "\n";

    // ========================================================================
    // 1~3. 多线程流水线对比
    // ========================================================================
    for (int T : threads) {
        std::cout << "\n[ Threads = " << T << " ]\n";

        // --- 训练阶段：多线程建表 ---
        t_start = std::chrono::high_resolution_clock::now();
        PQData pdata_pth = train_pq_pthread(base, base_number, vecdim, M, Ks, MAX_ITER, 42, T);
        t_end = std::chrono::high_resolution_clock::now();
        double train_time_pth = std::chrono::duration<double>(t_end - t_start).count();

        t_start = std::chrono::high_resolution_clock::now();
        PQData pdata_omp = train_pq_omp(base, base_number, vecdim, M, Ks, MAX_ITER, 42, T);
        t_end = std::chrono::high_resolution_clock::now();
        double train_time_omp = std::chrono::duration<double>(t_end - t_start).count();

        // -----------------------------------------------------------
        // Pipeline 1: 多线程建表(Pth) -> 纯串行查表
        // -----------------------------------------------------------
        float total_us_p1 = 0, avg_rec_p1 = 0;
        for (size_t qi = 0; qi < N_QUERIES; ++qi) {
            struct timeval tv0, tv1; gettimeofday(&tv0, NULL);
            auto res = pq_search(pdata_pth, base, test_query + qi * vecdim, K, P); // 强制串行查表！
            gettimeofday(&tv1, NULL);
            total_us_p1 += (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
            avg_rec_p1 += compute_recall(res, gt_sets[qi], K);
        }
        float lat_p1 = total_us_p1 / N_QUERIES;
        std::cout << std::left << std::setw(30) << "1. MT-Train + Serial-Search" << std::setw(6) << T 
                  << std::fixed << std::setprecision(3) << std::setw(14) << train_time_pth 
                  << std::fixed << std::setprecision(2) << std::setw(14) << lat_p1
                  << std::setw(12) << 1000000.0f / lat_p1 << std::setprecision(4) << avg_rec_p1 / N_QUERIES << "\n";

        // -----------------------------------------------------------
        // Pipeline 2: 多线程建表(Pth) -> 多线程查表(Pth)
        // -----------------------------------------------------------
        float total_us_p2 = 0, avg_rec_p2 = 0;
        for (size_t qi = 0; qi < N_QUERIES; ++qi) {
            struct timeval tv0, tv1; gettimeofday(&tv0, NULL);
            auto res = pq_search_pthread(pdata_pth, base, test_query + qi * vecdim, K, P, T); // 全链路并行！
            gettimeofday(&tv1, NULL);
            total_us_p2 += (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
            avg_rec_p2 += compute_recall(res, gt_sets[qi], K);
        }
        float lat_p2 = total_us_p2 / N_QUERIES;
        std::cout << std::left << std::setw(30) << "2. MT-Train + MT-Search(Pth)" << std::setw(6) << T 
                  << std::fixed << std::setprecision(3) << std::setw(14) << train_time_pth 
                  << std::fixed << std::setprecision(2) << std::setw(14) << lat_p2
                  << std::setw(12) << 1000000.0f / lat_p2 << std::setprecision(4) << avg_rec_p2 / N_QUERIES << "\n";

        // -----------------------------------------------------------
        // Pipeline 3: 多线程建表(OMP) -> 多线程查表(OMP)
        // -----------------------------------------------------------
        float total_us_p3 = 0, avg_rec_p3 = 0;
        for (size_t qi = 0; qi < N_QUERIES; ++qi) {
            struct timeval tv0, tv1; gettimeofday(&tv0, NULL);
            auto res = pq_search_omp(pdata_omp, base, test_query + qi * vecdim, K, P, T); // 全链路并行！
            gettimeofday(&tv1, NULL);
            total_us_p3 += (tv1.tv_sec - tv0.tv_sec) * 1000000.0f + (tv1.tv_usec - tv0.tv_usec);
            avg_rec_p3 += compute_recall(res, gt_sets[qi], K);
        }
        float lat_p3 = total_us_p3 / N_QUERIES;
        std::cout << std::left << std::setw(30) << "3. MT-Train + MT-Search(OMP)" << std::setw(6) << T 
                  << std::fixed << std::setprecision(3) << std::setw(14) << train_time_omp 
                  << std::fixed << std::setprecision(2) << std::setw(14) << lat_p3
                  << std::setw(12) << 1000000.0f / lat_p3 << std::setprecision(4) << avg_rec_p3 / N_QUERIES << "\n";
    }

    delete[] base; delete[] test_query; delete[] test_gt;
    std::cout << "\nDone.\n";
    return 0;
}
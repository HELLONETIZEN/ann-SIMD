#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <omp.h>
#include <set>
#include <functional>
#include <fstream>
#include <cstring>

// 包含你的所有头文件 (请确保头文件路径正确)
#include "IVF_simd.h"
#include "flat_PQ.h"           // 基础 Flat PQ
#include "PQ_neon_omp.h"       // 单纯 PQ 多线程版
#include "ivf_omp.h"           // 单纯 IVF 多线程版
#include "ivfpq_rerank_omp.h"  // IVF-PQ 粗排+精排多线程版
#include "ivf_opq_omp.h"       // 【新增】IVF-OPQ 正交旋转量化版

using namespace std;
using namespace std::chrono;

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

// ==================== Recall 计算 ====================
float compute_recall(const std::vector<std::priority_queue<ScorePair>>& results, 
                     const int* gt_data, size_t num_queries, size_t gt_dim, size_t k) {
    size_t total_acc = 0;
    for (size_t i = 0; i < num_queries; ++i) {
        std::set<int> gt_set;
        for (size_t j = 0; j < k; ++j) {
            gt_set.insert(gt_data[i * gt_dim + j]);
        }

        auto tmp = results[i];
        size_t acc = 0;
        while (!tmp.empty()) {
            if (gt_set.count(tmp.top().second)) ++acc;
            tmp.pop();
        }
        total_acc += acc;
    }
    return (float)total_acc / (num_queries * k);
}

int main() {
    size_t nq = 0, nb = 0, gt_dim = 0, d = 0;
    std::string data_path = "/anndata/"; // 请根据实际路径修改
    
    std::cout << "[System] Loading datasets..." << std::endl;
    auto query_data   = LoadData<float>(data_path + "DEEP100K.query.fbin", nq, d);
    auto ground_truth = LoadData<int>(  data_path + "DEEP100K.gt.query.100k.top100.bin", nq, gt_dim);
    auto base_data    = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", nb, d);

    // =========================================================================
    // 评测统一超参数
    // =========================================================================
    size_t K = 50;                  // 目标召回 Top-50
    size_t TEST_QUERIES = 1000;     // 测试 1000 个查询以稳定平均耗时
    const int NUM_RUNS = 3;         // 跑 3 轮取平均
    const int THREADS = 8;          // 统一分配 8 个物理线程

    // 算法各自的配置
    size_t PQ_M = 8;
    size_t PQ_Ks = 256;
    size_t PQ_P = 1000;             
    
    size_t IVF_NLIST = 1024;
    size_t IVF_NPROBE = 64;         

    size_t IVFPQ_NLIST = 512;
    size_t IVFPQ_M = 24;            // 普通 IVFPQ 必须靠 M=24 撑精度
    size_t IVFPQ_Ks = 256;
    size_t IVFPQ_NPROBE = 25;       
    size_t IVFPQ_K_COARSE = 200;    

    // 【新增】：IVF-OPQ 配置 (极限压缩挑战)
    size_t OPQ_M = 8;               // OPQ 强行压回 M=8！
    size_t OPQ_K_COARSE = 200;

    using ResultVec = std::vector<std::priority_queue<ScorePair>>;

    auto run_benchmark = [&](const string& name, const std::function<ResultVec()>& func) {
        double total_lat = 0.0;
        float rec = 0.0;
        
        for (int r = 0; r < NUM_RUNS; ++r) {
            auto t0 = high_resolution_clock::now();
            auto res = func(); 
            auto t1 = high_resolution_clock::now();
            
            total_lat += duration_cast<microseconds>(t1 - t0).count() / (double)TEST_QUERIES;
            if (r == 0) rec = compute_recall(res, ground_truth, TEST_QUERIES, gt_dim, K); 
        }
        
        double avg_lat = total_lat / NUM_RUNS;
        cout << left << setw(35) << name 
             << setw(12) << setprecision(2) << fixed << avg_lat 
             << setw(12) << 1000000.0/avg_lat 
             << setprecision(4) << rec << endl;
    };

    // =========================================================================
    // 阶段一：离线建库阶段 (Offline Build)
    // =========================================================================
    std::cout << "\n================================================================================" << std::endl;
    std::cout << " PART 1: Offline Index Building (Threads = " << THREADS << ")" << std::endl;
    std::cout << "================================================================================" << std::endl;

    auto t0 = high_resolution_clock::now();
    auto index_pure_pq = train_pq_omp(base_data, nb, d, PQ_M, PQ_Ks, 15, 42, THREADS);
    auto t1 = high_resolution_clock::now();
    std::cout << left << setw(35) << "[1] Pure PQ Build Time:" << duration_cast<duration<double>>(t1 - t0).count() << " s" << std::endl;

    t0 = high_resolution_clock::now();
    auto index_pure_ivf = build_ivf_omp(base_data, nb, d, IVF_NLIST, 15, THREADS);
    t1 = high_resolution_clock::now();
    std::cout << left << setw(35) << "[2] Pure IVF Build Time:" << duration_cast<duration<double>>(t1 - t0).count() << " s" << std::endl;

    t0 = high_resolution_clock::now();
    auto index_ivfpq = build_ivfpq_rerank_omp(base_data, nb, d, IVFPQ_NLIST, IVFPQ_M, IVFPQ_Ks, 15, 40);
    t1 = high_resolution_clock::now();
    std::cout << left << setw(35) << "[3] IVF-PQ ReRank Build Time:" << duration_cast<duration<double>>(t1 - t0).count() << " s" << std::endl;

    // 【新增】构建 IVF-OPQ
    t0 = high_resolution_clock::now();
    auto index_ivf_opq = build_ivf_opq_omp(base_data, nb, d, IVF_NLIST, OPQ_M, IVFPQ_Ks, 15, THREADS);
    t1 = high_resolution_clock::now();
    std::cout << left << setw(35) << "[4] IVF-OPQ Build Time:" << duration_cast<duration<double>>(t1 - t0).count() << " s" << std::endl;

    // =========================================================================
    // 阶段二：在线检索架构终极对决 (Online Search)
    // =========================================================================
    std::cout << "\n================================================================================" << std::endl;
    std::cout << " PART 2: Algorithm Battle" << std::endl;
    std::cout << " Params: N=" << TEST_QUERIES << ", Threads=" << THREADS << ", Target: Recall@" << K << std::endl;
    std::cout << "================================================================================" << std::endl;
    std::cout << left << setw(35) << "Algorithm Structure" 
              << setw(12) << "Latency(us)" 
              << setw(12) << "QPS" 
              << "Recall@" << K << std::endl;
    std::cout << "--------------------------------------------------------------------------------" << std::endl;

    run_benchmark("1. Pure PQ (P=1000)", [&]() -> ResultVec {
        ResultVec res(TEST_QUERIES);
        #pragma omp parallel for num_threads(THREADS) schedule(dynamic, 1)
        for(size_t i = 0; i < TEST_QUERIES; ++i) {
            res[i] = pq_search_omp(index_pure_pq, base_data, query_data + i * d, K, PQ_P, 1); 
        }
        return res;
    });

    run_benchmark("2. Pure IVF (NPROBE=64)", [&]() -> ResultVec {
        return search_ivf_batch_omp_query(index_pure_ivf, query_data, TEST_QUERIES, K, IVF_NPROBE, THREADS, true);
    });

    run_benchmark("3. IVF-PQ ReRank (M=24, C=200)", [&]() -> ResultVec {
        return search_ivfpq_rerank_batch_omp(index_ivfpq, query_data, TEST_QUERIES, K, IVFPQ_K_COARSE, IVFPQ_NPROBE, THREADS);
    });

    // 【新增】评测 IVF-OPQ
    run_benchmark("4. IVF-OPQ ReRank (M=8, C=200)", [&]() -> ResultVec {
        return search_ivf_opq_batch_omp(index_ivf_opq, query_data, TEST_QUERIES, K, OPQ_K_COARSE, IVF_NPROBE, THREADS);
    });

    std::cout << "--------------------------------------------------------------------------------" << std::endl;

    delete[] base_data; delete[] query_data; delete[] ground_truth;
    return 0;
}
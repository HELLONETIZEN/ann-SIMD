#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <omp.h>
#include <set>
#include <functional> // C++11 必须包含此头文件以使用 std::function

#include "IVF_simd.h"
#include "ivfpq_ablation.h"
#include "ivfpq_simd.h"
#include "ivfpq_omp.h"
#include "ivfpq_pthread.h"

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
    std::string data_path = "/anndata/";
    
    auto query_data   = LoadData<float>(data_path + "DEEP100K.query.fbin", nq, d);
    auto ground_truth = LoadData<int>(  data_path + "DEEP100K.gt.query.100k.top100.bin", nq, gt_dim);
    auto base_data    = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", nb, d);

    size_t K = 50;           
    size_t NLIST = 128;      // 保持 128 避免 Method 2 退化为暴力搜索
    size_t M = 8;            
    size_t Ks = 256;         
    size_t NPROBE = 16;      
    size_t TEST_QUERIES = 1000; 
    size_t CLUSTER_QUERIES = 100; // Cluster 级别降延迟测试用小 batch
    const int NUM_RUNS = 3; 

    // =========================================================================
    // [极简评测引擎] 适配 C++11 (将 auto&& 替换为 std::function)
    // =========================================================================
    using ResultVec = std::vector<std::priority_queue<ScorePair>>;
    auto run_benchmark = [&](const string& name, int threads, size_t query_count, 
                             const std::function<ResultVec()>& func) {
        double total_lat = 0.0;
        float rec = 0.0;
        
        for (int r = 0; r < NUM_RUNS; ++r) {
            auto t0 = high_resolution_clock::now();
            auto res = func(); 
            auto t1 = high_resolution_clock::now();
            
            total_lat += duration_cast<microseconds>(t1 - t0).count() / (double)query_count;
            if (r == 0) rec = compute_recall(res, ground_truth, query_count, gt_dim, K); 
        }
        
        double avg_lat = total_lat / NUM_RUNS;
        cout << left << setw(28) << name << right << setw(2) << threads << "    "
             << setw(8) << setprecision(2) << avg_lat << "      "
             << setw(8) << 1000000.0/avg_lat << "    " << setprecision(4) << rec << endl;
    };

    // =========================================================================
    // PART 1: Ablation Study (公平对决)
    // =========================================================================
    cout << "\n================================================================================" << endl;
    cout << " PART 1: IVFPQ Ablation Study (NLIST=" << NLIST << ", M=" << M << ", NPROBE=" << NPROBE << ")" << endl;
    cout << "================================================================================" << endl;
    
    // 1.1 Method 1 (Global PQ)
    auto t0 = high_resolution_clock::now();
    auto index_m1 = build_method1_global_pq(base_data, nb, d, NLIST, M, Ks);
    auto t1 = high_resolution_clock::now();
    double build_m1 = duration_cast<duration<double>>(t1 - t0).count();

    std::vector<std::priority_queue<ScorePair>> res_m1(TEST_QUERIES);
    t0 = high_resolution_clock::now();
    for(size_t i=0; i<TEST_QUERIES; ++i) res_m1[i] = search_method1_global_pq(index_m1, query_data + i*d, K, NPROBE);
    t1 = high_resolution_clock::now();
    double time_m1 = duration_cast<microseconds>(t1 - t0).count() / (double)TEST_QUERIES;
    float recall_m1 = compute_recall(res_m1, ground_truth, TEST_QUERIES, gt_dim, K);

    // 1.2 Method 2 (Local PQ)
    t0 = high_resolution_clock::now();
    auto index_m2 = build_method2_local_pq(base_data, nb, d, NLIST, M, Ks);
    t1 = high_resolution_clock::now();
    double build_m2 = duration_cast<duration<double>>(t1 - t0).count();

    std::vector<std::priority_queue<ScorePair>> res_m2(TEST_QUERIES);
    t0 = high_resolution_clock::now();
    for(size_t i=0; i<TEST_QUERIES; ++i) res_m2[i] = search_method2_local_pq(index_m2, query_data + i*d, K, NPROBE);
    t1 = high_resolution_clock::now();
    double time_m2 = duration_cast<microseconds>(t1 - t0).count() / (double)TEST_QUERIES;
    float recall_m2 = compute_recall(res_m2, ground_truth, TEST_QUERIES, gt_dim, K);

    // 1.3 Method 3 (Residual PQ - 最优解)
    t0 = high_resolution_clock::now();
    auto index_opt = build_ivfpq_simd_refactored(base_data, nb, d, NLIST, M, Ks, 15, 40);
    t1 = high_resolution_clock::now();
    double build_opt = duration_cast<duration<double>>(t1 - t0).count();

    std::vector<std::priority_queue<ScorePair>> res_opt(TEST_QUERIES);
    t0 = high_resolution_clock::now();
    for(size_t i=0; i<TEST_QUERIES; ++i) res_opt[i] = search_ivfpq_simd_refactored(index_opt, query_data + i*d, K, NPROBE);
    t1 = high_resolution_clock::now();
    double time_opt = duration_cast<microseconds>(t1 - t0).count() / (double)TEST_QUERIES;
    float recall_opt = compute_recall(res_opt, ground_truth, TEST_QUERIES, gt_dim, K);

    cout << "Algorithm                  Build(s)    Latency(us)    QPS        Recall@" << K << endl;
    cout << "--------------------------------------------------------------------------------" << endl;
    cout << fixed << setprecision(2);
    cout << "Method 1 (Global PQ)       " << setw(8) << build_m1 << "    " << setw(8) << time_m1 << "    " << setw(8) << 1000000.0/time_m1 << "   " << setprecision(4) << recall_m1 << endl;
    cout << "Method 2 (Local PQ)        " << setw(8) << build_m2 << "    " << setw(8) << time_m2 << "    " << setw(8) << 1000000.0/time_m2 << "   " << setprecision(4) << recall_m2 << endl;
    cout << "Method 3 (Residual PQ)     " << setw(8) << build_opt << "    " << setw(8) << time_opt << "    " << setw(8) << 1000000.0/time_opt << "   " << setprecision(4) << recall_opt << endl;

    // =========================================================================
    // PART 2: NLIST & NPROBE Grid Search (寻找 IVFPQ 的工业级甜点参数)
    // =========================================================================
    cout << "\n================================================================================" << endl;
    cout << " PART 2: Hyperparameter Grid Search (NLIST vs NPROBE) for IVFPQ" << endl;
    cout << "================================================================================" << endl;
    cout << left << setw(10) << "NLIST" << setw(10) << "NPROBE" 
         << setw(15) << "Latency(us)" << setw(15) << "QPS" << "Recall@" << K << endl;
    cout << "--------------------------------------------------------------------------------" << endl;
    
    // 我们设定 4 组典型的 NLIST 进行交叉对比
    std::vector<size_t> nlist_options = {128, 256, 512, 1024}; 
    // 设定阶梯式的 NPROBE
    std::vector<size_t> probe_options = {4, 16, 32, 64};

    for (size_t current_nlist : nlist_options) {
        // 1. 动态重建当前 NLIST 下的索引 
        // (测试时我们先关闭 ReRank，纯测基础 Method 3 的量化表现，M 保持较高的 24)
        auto t0_build = high_resolution_clock::now();
        auto temp_index = build_ivfpq_simd_refactored(base_data, nb, d, current_nlist, 24, 256, 15, 40);
        auto t1_build = high_resolution_clock::now();
        double build_time = duration_cast<duration<double>>(t1_build - t0_build).count();
        
        cout << "[System] Built NLIST=" << current_nlist << " in " 
             << fixed << setprecision(2) << build_time << "s" << endl;

        // 2. 遍历探查深度
        for (size_t probe : probe_options) {
            if (probe > current_nlist) continue; // 防止探查数超过簇总数

            std::vector<std::priority_queue<ScorePair>> res_tradeoff(TEST_QUERIES);
            
            auto tp0 = high_resolution_clock::now();
            // 开启 OpenMP 加速测试过程，模拟真实吞吐量
            #pragma omp parallel for num_threads(8) schedule(dynamic, 1)
            for(size_t i = 0; i < TEST_QUERIES; ++i) {
                res_tradeoff[i] = search_ivfpq_simd_refactored(temp_index, query_data + i*d, K, probe);
            }
            auto tp1 = high_resolution_clock::now();
            
            double lat = duration_cast<microseconds>(tp1 - tp0).count() / (double)TEST_QUERIES;
            float rec = compute_recall(res_tradeoff, ground_truth, TEST_QUERIES, gt_dim, K);
            
            cout << left << setw(10) << current_nlist << setw(10) << probe 
                 << fixed << setprecision(2) << setw(15) << lat 
                 << setw(15) << 1000000.0/lat << setprecision(4) << rec << endl;
        }
        cout << "- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -" << endl;
    }

    // =========================================================================
    // PART 3: 在线检索架构大比武 (完整复原)
    // =========================================================================
    cout << "\n================================================================================" << endl;
    cout << " PART 3: IVF 在线检索多线程架构大比武  (NPROBE=" << NPROBE << ", " << NUM_RUNS << "-Run Average)" << endl;
    cout << "================================================================================" << endl;
    
    cout << "Strategy                       T    Latency(us)   QPS         Recall@" << K << endl;
    cout << "--------------------------------------------------------------------------------" << endl;
    
    // 基础 Baseline (Query 级别)
    run_benchmark("1. SIMD + Layout Rearrange", 1, TEST_QUERIES, [&]() -> ResultVec {
        ResultVec res(TEST_QUERIES);
        for(size_t i = 0; i < TEST_QUERIES; ++i) 
            res[i] = search_ivfpq_simd_refactored(index_opt, query_data + i*d, K, NPROBE);
        return res;
    });

    std::vector<int> thread_counts = {2, 4, 8}; 

    // --- Query-Level 并行测试 (Batch Mode) ---
    cout << "\n[ Query-Level Parallelism (Batch Mode, N=" << TEST_QUERIES << ") ]" << endl;
    for (int t : thread_counts) {
        run_benchmark("Pthread Query Static", t, TEST_QUERIES, [&]() { 
            return search_ivfpq_batch_pthread_query(index_opt, query_data, TEST_QUERIES, K, NPROBE, t, false); 
        });
        run_benchmark("Pthread Query Dynamic", t, TEST_QUERIES, [&]() { 
            return search_ivfpq_batch_pthread_query(index_opt, query_data, TEST_QUERIES, K, NPROBE, t, true); 
        });
        run_benchmark("OpenMP Query Static", t, TEST_QUERIES, [&]() { 
            return search_ivfpq_batch_omp_query(index_opt, query_data, TEST_QUERIES, K, NPROBE, t, false); 
        });
        run_benchmark("OpenMP Query Dynamic", t, TEST_QUERIES, [&]() { 
            return search_ivfpq_batch_omp_query(index_opt, query_data, TEST_QUERIES, K, NPROBE, t, true); 
        });
        cout << "----------------------------------------" << endl;
    }

    // --- Cluster-Level 并行测试 (Map-Reduce Mode) ---
    cout << "\n[ Cluster-Level Parallelism (Map-Reduce Mode, N=" << CLUSTER_QUERIES << ") ]" << endl;
    
    // 为 Cluster 级单独打一次小规模 Baseline
    run_benchmark("1. SIMD + Layout (Cluster)", 1, CLUSTER_QUERIES, [&]() -> ResultVec {
        ResultVec res(CLUSTER_QUERIES);
        for(size_t i = 0; i < CLUSTER_QUERIES; ++i) 
            res[i] = search_ivfpq_simd_refactored(index_opt, query_data + i*d, K, NPROBE);
        return res;
    });
    cout << "----------------------------------------" << endl;

    for (int t : thread_counts) {
        run_benchmark("Pthread Cluster Static", t, CLUSTER_QUERIES, [&]() { 
            ResultVec res(CLUSTER_QUERIES);
            for(size_t i=0; i<CLUSTER_QUERIES; ++i) 
                res[i] = search_ivfpq_single_pthread_cluster(index_opt, query_data + i*d, K, NPROBE, t, false);
            return res;
        });
        run_benchmark("Pthread Cluster Dynamic", t, CLUSTER_QUERIES, [&]() { 
            ResultVec res(CLUSTER_QUERIES);
            for(size_t i=0; i<CLUSTER_QUERIES; ++i) 
                res[i] = search_ivfpq_single_pthread_cluster(index_opt, query_data + i*d, K, NPROBE, t, true);
            return res;
        });
        run_benchmark("OpenMP Cluster Static", t, CLUSTER_QUERIES, [&]() { 
            ResultVec res(CLUSTER_QUERIES);
            for(size_t i=0; i<CLUSTER_QUERIES; ++i) 
                res[i] = search_ivfpq_single_omp_cluster(index_opt, query_data + i*d, K, NPROBE, t, false);
            return res;
        });
        run_benchmark("OpenMP Cluster Dynamic", t, CLUSTER_QUERIES, [&]() { 
            ResultVec res(CLUSTER_QUERIES);
            for(size_t i=0; i<CLUSTER_QUERIES; ++i) 
                res[i] = search_ivfpq_single_omp_cluster(index_opt, query_data + i*d, K, NPROBE, t, true);
            return res;
        });
        cout << "----------------------------------------" << endl;
    }

    delete[] base_data; delete[] query_data; delete[] ground_truth;
    return 0;
}
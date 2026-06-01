// ========================================================================
// test_ivf_algorithms.cc
// IVF 并行架构全景测试 (多轮平均降噪 + 动态测试规模)
// 编译：g++ test_ivf_algorithms.cc -o test_ivf_algos -O2 -march=native -fopenmp -lpthread -std=c++11
// ========================================================================

#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sys/time.h>
#include <algorithm>
#include <functional>

#include "IVF_simd.h" 
#include "IVF_simd_flat.h" 
#include "ivf_pthread.h"
#include "ivf_omp.h"

// ==================== 辅助测试工具 ====================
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

double get_time_sec() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main() {
    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    std::string data_path = "/anndata/"; // 请确保路径正确
    
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt    = LoadData<int>(  data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base       = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);

    // 【修改 1】：拆分测试规模，引入多轮平均
    const size_t N_QUERIES_BATCH0  = 100; // Query 并行：测吞吐，保持大数量
    const size_t N_QUERIES_BATCH1  = 1000; // Query 并行：测吞吐，保持大数量
    const size_t N_QUERIES_SINGLE = 100;  // Cluster 并行：测延迟，降低数量防 OS 线程过载
    const int    NUM_RUNS         = 3;    // 循环 3 轮取平均
    
    const size_t K         = 50;
    const size_t NLIST     = 1024; 
    const size_t NPROBE    = 64;   
    const size_t MAX_ITER  = 15;
    
    std::vector<std::set<uint32_t>> gt_sets(test_number);
    for (size_t qi = 0; qi < test_number; ++qi)
        for (size_t j = 0; j < K && j < test_gt_d; ++j)
            gt_sets[qi].insert(test_gt[qi * test_gt_d + j]);

    std::cout << "\n========================================================================================\n";
    std::cout << "  PART 1: IVF 离线建库 (Training & Indexing) 性能对比  (NLIST=" << NLIST << ")\n";
    std::cout << "========================================================================================\n";
    std::cout << std::left << std::setw(30) << "Algorithm" << std::setw(8) << "T" << "Build Time (s)\n";
    std::cout << std::string(60, '-') << "\n";

    double t0, t1;

    // 1. SIMD 版 (无内存重排)
    t0 = get_time_sec();
    IVFData index_simd_no_layout = build_ivf(base, base_number, vecdim, NLIST, MAX_ITER);
    t1 = get_time_sec();
    std::cout << std::left << std::setw(30) << "1. SIMD (No Layout Opt)" << std::setw(8) << 1 << std::fixed << std::setprecision(3) << (t1 - t0) << "\n";

    // 2. SIMD 版 (有内存重排)
    t0 = get_time_sec();
    IVFDataSIMD index_simd_layout = build_ivf_simd(base, base_number, vecdim, NLIST, MAX_ITER);
    t1 = get_time_sec();
    std::cout << std::left << std::setw(30) << "2. SIMD + Layout Rearrange" << std::setw(8) << 1 << std::fixed << std::setprecision(3) << (t1 - t0) << "\n";

    // 3. OpenMP 多核极速建库
    int target_T = 7;
    t0 = get_time_sec();
    IVFDataSIMD index_omp = build_ivf_omp(base, base_number, vecdim, NLIST, MAX_ITER, target_T);
    t1 = get_time_sec();
    std::cout << std::left << std::setw(30) << "3. OpenMP Data-Parallel Build" << std::setw(8) << target_T << std::fixed << std::setprecision(3) << (t1 - t0) << "\n";

    std::cout << "\n========================================================================================\n";
    std::cout << "  PART 2: IVF 在线检索架构大比武  (NPROBE=" << NPROBE << ", 3-Run Average)\n";
    std::cout << "========================================================================================\n";
    std::cout << std::left << std::setw(30) << "Strategy" << std::setw(6) << "T" 
              << std::setw(14) << "Latency(us)" << std::setw(12) << "QPS" << "Recall@" << K << "\n";
    std::cout << std::string(80, '-') << "\n";

    // 【修改 2】：单次评估闭包内置了 NUM_RUNS 平均逻辑
    using SingleFunc = std::function<std::priority_queue<ScorePair>(const IVFDataSIMD&, const float*, size_t, size_t, int)>;
    auto eval_single = [&](std::string name, int T, size_t num_q, SingleFunc func) {
        double total_lat_us = 0;
        float final_recall = 0;
        for (int run = 0; run < NUM_RUNS; ++run) {
            double start = get_time_sec();
            float avg_rec = 0;
            for (size_t qi = 0; qi < num_q; ++qi) {
                auto res = func(index_omp, test_query + qi * vecdim, K, NPROBE, T);
                if (run == 0) avg_rec += compute_recall(res, gt_sets[qi], K); // 只在第一轮算准确率
            }
            double end = get_time_sec();
            total_lat_us += (end - start) * 1e6 / num_q;
            if (run == 0) final_recall = avg_rec / num_q;
        }
        float lat_us = total_lat_us / NUM_RUNS;
        std::cout << std::left << std::setw(30) << name << std::setw(6) << T 
                  << std::fixed << std::setprecision(2) << std::setw(14) << lat_us
                  << std::setw(12) << 1e6 / lat_us << std::setprecision(4) << final_recall << "\n";
    };

    // 【修改 3】：Batch 评估闭包也内置多轮平均逻辑
    using BatchFunc = std::function<std::vector<std::priority_queue<ScorePair>>(const IVFDataSIMD&, const float*, size_t, size_t, size_t, int)>;
    auto eval_batch = [&](std::string name, int T, size_t num_q, BatchFunc func) {
        double total_lat_us = 0;
        float final_recall = 0;
        for (int run = 0; run < NUM_RUNS; ++run) {
            double start = get_time_sec();
            auto res_vec = func(index_omp, test_query, num_q, K, NPROBE, T);
            double end = get_time_sec();
            
            if (run == 0) {
                float avg_rec = 0;
                for (size_t qi = 0; qi < num_q; ++qi) avg_rec += compute_recall(res_vec[qi], gt_sets[qi], K);
                final_recall = avg_rec / num_q;
            }
            total_lat_us += (end - start) * 1e6 / num_q;
        }
        float lat_us = total_lat_us / NUM_RUNS;
        std::cout << std::left << std::setw(30) << name << std::setw(6) << T 
                  << std::fixed << std::setprecision(2) << std::setw(14) << lat_us
                  << std::setw(12) << 1e6 / lat_us << std::setprecision(4) << final_recall << "\n";
    };

    // --- 单线程 Cache 消融对比 (只跑 1 遍即可) ---
    double start = get_time_sec();
    float avg_rec_no_opt = 0;
    for (size_t qi = 0; qi < N_QUERIES_BATCH0; ++qi) {
        auto res = search_ivf(index_simd_no_layout, base, test_query + qi * vecdim, K, NPROBE);
        avg_rec_no_opt += compute_recall(res, gt_sets[qi], K);
    }
    double end = get_time_sec();
    float lat_no_opt = (end - start) * 1e6 / N_QUERIES_BATCH0;
    std::cout << std::left << std::setw(30) << "0. SIMD (No Layout Opt)" << std::setw(6) << 1 
              << std::fixed << std::setprecision(2) << std::setw(14) << lat_no_opt
              << std::setw(12) << 1e6 / lat_no_opt << std::setprecision(4) << avg_rec_no_opt / N_QUERIES_BATCH0 << "\n";

    eval_single("1. SIMD + Layout Rearrange", 1, N_QUERIES_BATCH0, [&](const IVFDataSIMD& idx, const float* q, size_t k, size_t np, int t) {
        return search_ivf_simd(idx, q, k, np);
    });
    
    // start = get_time_sec();
    // avg_rec_no_opt = 0;
    // for (size_t qi = 0; qi < N_QUERIES_BATCH1; ++qi) {
    //     auto res = search_ivf(index_simd_no_layout, base, test_query + qi * vecdim, K, NPROBE);
    //     avg_rec_no_opt += compute_recall(res, gt_sets[qi], K);
    // }
    // end = get_time_sec();
    // lat_no_opt = (end - start) * 1e6 / N_QUERIES_BATCH1;
    // std::cout << std::left << std::setw(30) << "0. SIMD (No Layout Opt)" << std::setw(6) << 1 
    //           << std::fixed << std::setprecision(2) << std::setw(14) << lat_no_opt
    //           << std::setw(12) << 1e6 / lat_no_opt << std::setprecision(4) << avg_rec_no_opt / N_QUERIES_BATCH1 << "\n";

    // eval_single("1. SIMD + Layout Rearrange", 1, N_QUERIES_BATCH1, [&](const IVFDataSIMD& idx, const float* q, size_t k, size_t np, int t) {
    //     return search_ivf_simd(idx, q, k, np);
    // });

    std::vector<int> thread_counts = {2, 4};
    
    // // 【修改 4】：修复了循环里仍传入 target_T 的问题，现在传真实的 T
    // std::cout << "\n[ Query-Level Parallelism (Batch Mode, N=" << N_QUERIES_BATCH0 << ") ]\n";
    // for (int T : thread_counts) {
    //     eval_batch("Pthread Query Static", T, N_QUERIES_BATCH0, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_pthread_query(idx, q, nq, k, np, t, false);
    //     });
    //     eval_batch("Pthread Query Dynamic", T, N_QUERIES_BATCH0, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_pthread_query(idx, q, nq, k, np, t, true);
    //     });
    //     eval_batch("OpenMP Query Static", T, N_QUERIES_BATCH0, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_omp_query(idx, q, nq, k, np, t, false);
    //     });
    //     eval_batch("OpenMP Query Dynamic", T, N_QUERIES_BATCH0, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_omp_query(idx, q, nq, k, np, t, true);
    //     });
    //     std::cout << std::string(40, '-') << "\n"; // 分隔线更清晰
    // }

    // std::cout << "\n[ Query-Level Parallelism (Batch Mode, N=" << N_QUERIES_BATCH1 << ") ]\n";
    // for (int T : thread_counts) {
    //     eval_batch("Pthread Query Static", T, N_QUERIES_BATCH1, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_pthread_query(idx, q, nq, k, np, t, false);
    //     });
    //     eval_batch("Pthread Query Dynamic", T, N_QUERIES_BATCH1, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_pthread_query(idx, q, nq, k, np, t, true);
    //     });
    //     eval_batch("OpenMP Query Static", T, N_QUERIES_BATCH1, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_omp_query(idx, q, nq, k, np, t, false);
    //     });
    //     eval_batch("OpenMP Query Dynamic", T, N_QUERIES_BATCH1, [](const IVFDataSIMD& idx, const float* q, size_t nq, size_t k, size_t np, int t) {
    //         return search_ivf_batch_omp_query(idx, q, nq, k, np, t, true);
    //     });
    //     std::cout << std::string(40, '-') << "\n"; // 分隔线更清晰
    // }

    std::cout << "\n[ Cluster-Level Parallelism (Map-Reduce Mode, N=" << N_QUERIES_SINGLE << ") ]\n";
    for (int T : thread_counts) {
        eval_single("Pthread Cluster Static", T, N_QUERIES_SINGLE, [](const IVFDataSIMD& idx, const float* q, size_t k, size_t np, int t) {
            return search_ivf_single_pthread_cluster(idx, q, k, np, t, false);
        });
        eval_single("Pthread Cluster Dynamic", T, N_QUERIES_SINGLE, [](const IVFDataSIMD& idx, const float* q, size_t k, size_t np, int t) {
            return search_ivf_single_pthread_cluster(idx, q, k, np, t, true);
        });
        eval_single("OpenMP Cluster Static", T, N_QUERIES_SINGLE, [](const IVFDataSIMD& idx, const float* q, size_t k, size_t np, int t) {
            return search_ivf_single_omp_cluster(idx, q, k, np, t, false);
        });
        eval_single("OpenMP Cluster Dynamic", T, N_QUERIES_SINGLE, [](const IVFDataSIMD& idx, const float* q, size_t k, size_t np, int t) {
            return search_ivf_single_omp_cluster(idx, q, k, np, t, true);
        });
        std::cout << std::string(40, '-') << "\n";
    }

    // 【修改 5】：把内存释放移到循环外面，防止提前 free 导致段错误
    delete[] base; 
    delete[] test_query; 
    delete[] test_gt;

    return 0;
}
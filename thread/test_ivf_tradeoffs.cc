// ========================================================================
// test_ivf_tradeoffs.cc
// IVF 超参数寻优：NLIST 与 NPROBE 对 Recall-QPS 曲线的影响 (修复版)
// 编译：g++ test_ivf_tradeoffs.cc -o test_ivf_tradeoffs -O2 -march=native -fopenmp -std=c++11
// ========================================================================

#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sys/time.h>

#include "IVF_simd_flat.h"
#include "ivf_omp.h"

// ==================== 必须包含的辅助工具 ====================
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

// ==================== 主函数 ====================
int main() {
    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    std::string data_path = "/anndata/"; // 请确保路径正确
    
    // 加载数据
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt    = LoadData<int>(  data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base       = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);

    const size_t N_QUERIES = 1000;
    const size_t K         = 50;
    const int    T         = 7; 

    // 构建 Ground Truth 集合
    std::vector<std::set<uint32_t>> gt_sets(N_QUERIES);
    for (size_t qi = 0; qi < N_QUERIES; ++qi)
        for (size_t j = 0; j < K && j < test_gt_d; ++j)
            gt_sets[qi].insert(test_gt[qi * test_gt_d + j]);

    std::vector<size_t> nlist_configs = {256, 1024, 4096}; 
    
    std::cout << "\n=================================================================\n";
    std::cout << "  IVF Hyper-parameter Trade-off Analysis (T=" << T << ")\n";
    std::cout << "=================================================================\n";
    
    for (size_t nlist : nlist_configs) {
        std::cout << "\n>>> Building Index for NLIST = " << nlist << " ...\n";
        auto t0 = get_time_sec();
        IVFDataSIMD index = build_ivf_omp(base, base_number, vecdim, nlist, 15, T);
        auto t1 = get_time_sec();
        std::cout << ">>> Build Time: " << std::fixed << std::setprecision(2) << (t1 - t0) << " s\n";
        
        std::cout << std::string(60, '-') << "\n";
        std::cout << std::left << std::setw(10) << "NPROBE" << std::setw(15) << "Latency(us)" 
                  << std::setw(15) << "QPS" << "Recall@" << K << "\n";
        std::cout << std::string(60, '-') << "\n";

        std::vector<size_t> probe_configs = {1, 4, 16, 64, 128, 256}; 
        
        for (size_t nprobe : probe_configs) {
            if (nprobe > nlist) continue;

            double start = get_time_sec();
            auto res_vec = search_ivf_batch_omp_query(index, test_query, N_QUERIES, K, nprobe, T, true);
            double end = get_time_sec();
            
            float avg_rec = 0;
            for (size_t qi = 0; qi < N_QUERIES; ++qi) {
                avg_rec += compute_recall(res_vec[qi], gt_sets[qi], K);
            }
            
            float lat_us = (end - start) * 1e6 / N_QUERIES;
            float qps = 1e6 / lat_us;
            
            std::cout << std::left << std::setw(10) << nprobe 
                      << std::fixed << std::setprecision(2) << std::setw(15) << lat_us
                      << std::setw(15) << qps << std::setprecision(4) << avg_rec / N_QUERIES << "\n";
        }
    }

    delete[] base; delete[] test_query; delete[] test_gt;
    return 0;
}

#pragma once

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <set>
#include <string>
#include <sys/time.h>
#include <vector>

struct HnswMpiContext {
    int rank;
    int world_size;
};

struct HnswAnnData {
    size_t test_number;
    size_t base_number;
    size_t test_gt_d;
    size_t vecdim;

    float* test_query;
    int* test_gt;
    float* base;

    HnswAnnData()
        : test_number(0),
          base_number(0),
          test_gt_d(0),
          vecdim(0),
          test_query(nullptr),
          test_gt(nullptr),
          base(nullptr) {}
};

struct HnswLocalEval {
    unsigned long long queries;
    unsigned long long result_items;
    double recall_sum;
    double elapsed_sec;
    double build_sec;

    HnswLocalEval()
        : queries(0),
          result_items(0),
          recall_sum(0.0),
          elapsed_sec(0.0),
          build_sec(0.0) {}
};

struct HnswMpiSummary {
    unsigned long long queries;
    unsigned long long result_items;
    double recall;
    double latency_us;
    double qps;
    double wall_time_sec;
    double build_time_sec;

    HnswMpiSummary()
        : queries(0),
          result_items(0),
          recall(0.0),
          latency_us(0.0),
          qps(0.0),
          wall_time_sec(0.0),
          build_time_sec(0.0) {}
};

inline HnswMpiContext init_hnsw_mpi_context(int* argc, char*** argv) {
    MPI_Init(argc, argv);

    HnswMpiContext ctx;
    ctx.rank = 0;
    ctx.world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.world_size);
    return ctx;
}

inline double hnsw_get_time_sec() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

inline size_t hnsw_mpi_env_size_or_default(const char* name, size_t fallback) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') return fallback;

    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || parsed == 0) return fallback;

    return static_cast<size_t>(parsed);
}

inline std::string hnsw_get_data_path() {
    const char* env_path = std::getenv("ANN_DATA_PATH");
    if (env_path != nullptr && env_path[0] != '\0') {
        std::string path(env_path);
        if (path.back() != '/') path += "/";
        return path;
    }
    return "/anndata/";
}

template<typename T>
T* hnsw_load_data(const std::string& data_path, size_t& n, size_t& d) {
    std::ifstream fin(data_path.c_str(), std::ios::in | std::ios::binary);
    if (!fin.is_open()) {
        std::cerr << "Failed to open " << data_path << "\n";
        std::exit(1);
    }

    fin.read(reinterpret_cast<char*>(&n), 4);
    fin.read(reinterpret_cast<char*>(&d), 4);

    T* data = new T[n * d];
    fin.read(reinterpret_cast<char*>(data), n * d * sizeof(T));
    fin.close();

    return data;
}

inline HnswAnnData hnsw_load_query_gt_all_ranks_or_abort(
    const std::string& data_path,
    const HnswMpiContext& mpi) {
    HnswAnnData data;

    data.test_query = hnsw_load_data<float>(
        data_path + "DEEP100K.query.fbin",
        data.test_number,
        data.vecdim);

    data.test_gt = hnsw_load_data<int>(
        data_path + "DEEP100K.gt.query.100k.top100.bin",
        data.test_number,
        data.test_gt_d);

    if (mpi.rank == 0) {
        std::cerr << "Loaded query/gt: queries=" << data.test_number
                  << ", dim=" << data.vecdim
                  << ", gt_d=" << data.test_gt_d << "\n";
    }

    return data;
}

inline HnswAnnData hnsw_load_query_gt_base_all_ranks_or_abort(
    const std::string& data_path,
    const HnswMpiContext& mpi) {
    HnswAnnData data = hnsw_load_query_gt_all_ranks_or_abort(data_path, mpi);

    size_t base_dim = 0;
    data.base = hnsw_load_data<float>(
        data_path + "DEEP100K.base.100k.fbin",
        data.base_number,
        base_dim);

    if (base_dim != data.vecdim) {
        if (mpi.rank == 0) {
            std::cerr << "Dimension mismatch: query dim=" << data.vecdim
                      << ", base dim=" << base_dim << "\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (mpi.rank == 0) {
        std::cerr << "Loaded base: vectors=" << data.base_number
                  << ", dim=" << base_dim << "\n";
    }

    return data;
}

inline HnswAnnData hnsw_load_base_on_root_or_abort(
    const std::string& data_path,
    const HnswMpiContext& mpi) {
    HnswAnnData data;

    if (mpi.rank == 0) {
        size_t base_dim = 0;
        data.base = hnsw_load_data<float>(
            data_path + "DEEP100K.base.100k.fbin",
            data.base_number,
            base_dim);
        data.vecdim = base_dim;

        std::cerr << "Loaded base on root: vectors=" << data.base_number
                  << ", dim=" << data.vecdim << "\n";
    }

    return data;
}

inline void hnsw_free_ann_data(HnswAnnData& data) {
    delete[] data.test_query;
    delete[] data.test_gt;
    delete[] data.base;

    data.test_query = nullptr;
    data.test_gt = nullptr;
    data.base = nullptr;
}

inline void hnsw_make_range(size_t total, int world_size, int rank,
                            size_t& begin, size_t& end) {
    const size_t p = static_cast<size_t>(world_size);
    const size_t r = static_cast<size_t>(rank);

    const size_t base = total / p;
    const size_t rem = total % p;

    begin = r * base + std::min(r, rem);
    end = begin + base + (r < rem ? 1 : 0);
}

inline std::vector<std::set<uint32_t>> hnsw_make_gt_sets(
    const int* test_gt,
    size_t n_queries,
    size_t test_gt_d,
    size_t k) {
    std::vector<std::set<uint32_t>> gt_sets(n_queries);

    for (size_t qi = 0; qi < n_queries; ++qi) {
        for (size_t j = 0; j < k && j < test_gt_d; ++j) {
            gt_sets[qi].insert(
                static_cast<uint32_t>(test_gt[qi * test_gt_d + j]));
        }
    }

    return gt_sets;
}

template<typename ResultPair>
inline double hnsw_compute_recall_from_priority_queue(
    std::priority_queue<ResultPair> result,
    const std::set<uint32_t>& gt_set,
    size_t k) {
    size_t acc = 0;

    while (!result.empty()) {
        if (gt_set.count(result.top().second)) ++acc;
        result.pop();
    }

    return k > 0 ? static_cast<double>(acc) / static_cast<double>(k) : 0.0;
}

template<typename ResultPair>
inline double hnsw_compute_recall_from_vector(
    const std::vector<ResultPair>& result,
    const std::set<uint32_t>& gt_set,
    size_t k) {
    size_t acc = 0;

    for (size_t i = 0; i < result.size(); ++i) {
        if (gt_set.count(result[i].second)) ++acc;
    }

    return k > 0 ? static_cast<double>(acc) / static_cast<double>(k) : 0.0;
}

inline HnswMpiSummary hnsw_reduce_local_eval(const HnswLocalEval& local,
                                             const HnswMpiContext& mpi) {
    HnswMpiSummary summary;

    unsigned long long global_queries = 0;
    unsigned long long global_result_items = 0;
    double global_recall_sum = 0.0;
    double global_elapsed_sec = 0.0;
    double global_build_sec = 0.0;

    MPI_Reduce(&local.queries, &global_queries, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Reduce(&local.result_items, &global_result_items, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Reduce(&local.recall_sum, &global_recall_sum, 1,
               MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // 并行搜索总耗时取最慢 rank。
    MPI_Reduce(&local.elapsed_sec, &global_elapsed_sec, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // 构建成本通常是 root 或分布式各 rank 的 wall time，因此也取 max。
    MPI_Reduce(&local.build_sec, &global_build_sec, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (mpi.rank == 0) {
        summary.queries = global_queries;
        summary.result_items = global_result_items;
        summary.wall_time_sec = global_elapsed_sec;
        summary.build_time_sec = global_build_sec;

        summary.recall =
            global_queries > 0
                ? global_recall_sum / static_cast<double>(global_queries)
                : 0.0;

        summary.latency_us =
            global_queries > 0
                ? global_elapsed_sec * 1e6 / static_cast<double>(global_queries)
                : 0.0;

        summary.qps =
            global_elapsed_sec > 0.0
                ? static_cast<double>(global_queries) / global_elapsed_sec
                : 0.0;
    }

    return summary;
}

inline void hnsw_print_mpi_result_header(size_t k) {
    std::cout << std::left << std::setw(20) << "Strategy"
              << std::setw(8) << "Ranks"
              << std::setw(12) << "Queries"
              << std::setw(16) << "Latency(us)"
              << std::setw(14) << "QPS"
              << std::setw(14) << "Build(s)"
              << "Recall@" << k << "\n";
}

inline void hnsw_print_mpi_result_row(const std::string& strategy,
                                      const HnswMpiContext& mpi,
                                      const HnswMpiSummary& summary,
                                      size_t k) {
    if (mpi.rank != 0) return;

    hnsw_print_mpi_result_header(k);

    std::cout << std::left << std::setw(20) << strategy
              << std::setw(8) << mpi.world_size
              << std::setw(12) << summary.queries
              << std::fixed << std::setprecision(2)
              << std::setw(16) << summary.latency_us
              << std::setw(14) << summary.qps
              << std::setw(14) << std::setprecision(3) << summary.build_time_sec
              << std::setprecision(4) << summary.recall << "\n";

    std::cout << "MPI stats: ranks=" << mpi.world_size
              << ", queries=" << summary.queries
              << ", result_items=" << summary.result_items
              << ", wall_time_sec=" << std::fixed << std::setprecision(6)
              << summary.wall_time_sec
              << ", build_time_sec=" << summary.build_time_sec << "\n";
}

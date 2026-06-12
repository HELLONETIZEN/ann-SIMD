#pragma once

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <set>
#include <string>
#include <sys/time.h>
#include <utility>
#include <vector>

#include "ivf_config.h"
#include "thread/IVF_simd.h"

struct MpiContext {
    int rank;
    int world_size;
};

struct IvfBenchmarkConfig {
    size_t k;
    size_t nlist;
    size_t nprobe;
    size_t max_iter;
    size_t n_queries;
};

inline IvfBenchmarkConfig ivf_benchmark_config_from_env() {
    IvfBenchmarkConfig cfg;
    cfg.k = ivf_env_positive_size_or_default("ANN_K", 50);
    cfg.nlist = ivf_env_positive_size_or_default("ANN_NLIST", 1024);
    cfg.nprobe = ivf_env_positive_size_or_default("ANN_NPROBE", 64);
    cfg.max_iter = ivf_env_positive_size_or_default("ANN_MAX_ITER", 15);
    cfg.n_queries = ivf_env_positive_size_or_default("ANN_NQUERIES", 1000);
    return cfg;
}

inline int ivf_benchmark_runs_from_env() {
    return ivf_env_int_or_default("ANN_RUNS", 3);
}

struct AnnData {
    size_t test_number;
    size_t base_number;
    size_t test_gt_d;
    size_t vecdim;
    float* test_query;
    int* test_gt;
    float* base;
};

inline MpiContext init_mpi_context(int* argc, char*** argv) {
    MPI_Init(argc, argv);

    MpiContext ctx;
    ctx.rank = 0;
    ctx.world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.world_size);
    return ctx;
}

template<typename T>
T* LoadData(const std::string& data_path, size_t& n, size_t& d) {
    std::ifstream fin(data_path, std::ios::in | std::ios::binary);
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

inline double get_time_sec() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

inline std::string get_data_path() {
    const char* env_path = std::getenv("ANN_DATA_PATH");
    if (env_path != nullptr && env_path[0] != '\0') {
        std::string path(env_path);
        if (path.back() != '/') path += "/";
        return path;
    }

    return "/anndata/";
}

inline AnnData load_ann_data_or_abort(const std::string& data_path, int rank) {
    AnnData data;
    data.test_number = 0;
    data.base_number = 0;
    data.test_gt_d = 0;
    data.vecdim = 0;
    data.test_query = LoadData<float>(data_path + "DEEP100K.query.fbin",
                                      data.test_number, data.vecdim);
    data.test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin",
                                 data.test_number, data.test_gt_d);

    size_t base_dim = 0;
    data.base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin",
                                data.base_number, base_dim);
    if (base_dim != data.vecdim) {
        if (rank == 0) {
            std::cerr << "Dimension mismatch: query dim=" << data.vecdim
                      << ", base dim=" << base_dim << "\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    return data;
}

inline AnnData load_ann_data_on_root_or_abort(const std::string& data_path, int rank) {
    AnnData data;
    data.test_number = 0;
    data.base_number = 0;
    data.test_gt_d = 0;
    data.vecdim = 0;
    data.test_query = nullptr;
    data.test_gt = nullptr;
    data.base = nullptr;

    if (rank == 0) {
        data = load_ann_data_or_abort(data_path, rank);
    }

    return data;
}

inline AnnData load_ann_query_gt_all_base_on_root_or_abort(
    const std::string& data_path, int rank) {
    AnnData data;
    data.test_number = 0;
    data.base_number = 0;
    data.test_gt_d = 0;
    data.vecdim = 0;
    data.base = nullptr;

    data.test_query = LoadData<float>(data_path + "DEEP100K.query.fbin",
                                      data.test_number, data.vecdim);
    data.test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin",
                                 data.test_number, data.test_gt_d);

    if (rank == 0) {
        size_t base_dim = 0;
        data.base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin",
                                    data.base_number, base_dim);
        if (base_dim != data.vecdim) {
            std::cerr << "Dimension mismatch: query dim=" << data.vecdim
                      << ", base dim=" << base_dim << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    return data;
}

inline void free_ann_data(AnnData& data) {
    delete[] data.base;
    delete[] data.test_query;
    delete[] data.test_gt;
    data.base = nullptr;
    data.test_query = nullptr;
    data.test_gt = nullptr;
}

inline float compute_recall(
    std::priority_queue<std::pair<float, uint32_t>> result,
    const std::set<uint32_t>& gt_set, size_t k) {
    size_t acc = 0;
    while (!result.empty()) {
        if (gt_set.count(result.top().second)) ++acc;
        result.pop();
    }
    return static_cast<float>(acc) / k;
}

inline float compute_recall_from_score_pairs(
    const std::vector<std::pair<float, uint32_t>>& result,
    const std::set<uint32_t>& gt_set, size_t k) {
    size_t acc = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        if (gt_set.count(result[i].second)) ++acc;
    }
    return static_cast<float>(acc) / k;
}

inline void mpi_bcast_size_value(size_t& value, int root, MPI_Comm comm) {
    unsigned long long wire_value = static_cast<unsigned long long>(value);
    MPI_Bcast(&wire_value, 1, MPI_UNSIGNED_LONG_LONG, root, comm);
    value = static_cast<size_t>(wire_value);
}

inline void mpi_bcast_float_vector(std::vector<float>& values, int root,
                                   MPI_Comm comm) {
    size_t count = values.size();
    mpi_bcast_size_value(count, root, comm);
    values.resize(count);
    if (count > 0) {
        MPI_Bcast(values.data(), static_cast<int>(count), MPI_FLOAT, root, comm);
    }
}

inline void mpi_bcast_uint32_vector(std::vector<uint32_t>& values, int root,
                                    MPI_Comm comm) {
    size_t count = values.size();
    mpi_bcast_size_value(count, root, comm);
    values.resize(count);
    if (count > 0) {
        MPI_Bcast(values.data(), static_cast<int>(count), MPI_UNSIGNED, root,
                  comm);
    }
}

inline void mpi_bcast_size_vector(std::vector<size_t>& values, int root,
                                  MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    size_t count = values.size();
    mpi_bcast_size_value(count, root, comm);

    std::vector<unsigned long long> wire_values(count);
    if (rank == root) {
        for (size_t i = 0; i < count; ++i) {
            wire_values[i] = static_cast<unsigned long long>(values[i]);
        }
    }
    if (count > 0) {
        MPI_Bcast(wire_values.data(), static_cast<int>(count),
                  MPI_UNSIGNED_LONG_LONG, root, comm);
    }
    if (rank != root) {
        values.resize(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = static_cast<size_t>(wire_values[i]);
        }
    }
}

inline void broadcast_ivf_index(IVFDataSIMD& index, int root,
                                MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    size_t dim = (rank == root) ? index.dim : 0;
    size_t nlist = (rank == root) ? index.nlist : 0;
    mpi_bcast_size_value(dim, root, comm);
    mpi_bcast_size_value(nlist, root, comm);
    index.dim = dim;
    index.nlist = nlist;

    mpi_bcast_float_vector(index.centroids, root, comm);
    mpi_bcast_size_vector(index.list_offsets, root, comm);
    mpi_bcast_float_vector(index.rearranged_base, root, comm);
    mpi_bcast_uint32_vector(index.rearranged_ids, root, comm);
}

inline std::vector<std::set<uint32_t>> make_gt_sets(
    const int* test_gt, size_t n_queries, size_t test_gt_d, size_t k) {
    std::vector<std::set<uint32_t>> gt_sets(n_queries);
    for (size_t qi = 0; qi < n_queries; ++qi) {
        for (size_t j = 0; j < k && j < test_gt_d; ++j) {
            gt_sets[qi].insert(static_cast<uint32_t>(test_gt[qi * test_gt_d + j]));
        }
    }
    return gt_sets;
}

inline void make_query_partition(size_t n_queries, int world_size, int rank,
                                 size_t& begin, size_t& end) {
    size_t base = n_queries / static_cast<size_t>(world_size);
    size_t rem = n_queries % static_cast<size_t>(world_size);
    size_t extra_before = std::min(static_cast<size_t>(rank), rem);
    begin = static_cast<size_t>(rank) * base + extra_before;
    end = begin + base + (static_cast<size_t>(rank) < rem ? 1 : 0);
}

inline void print_ivf_run_info(const std::string& title, const MpiContext& mpi,
                               const AnnData& data,
                               const IvfBenchmarkConfig& cfg,
                               size_t queries = 0) {
    std::cout << title << ": ranks=" << mpi.world_size
              << ", base=" << data.base_number
              << ", dim=" << data.vecdim
              << ", nlist=" << cfg.nlist
              << ", nprobe=" << cfg.nprobe;
    if (queries > 0) {
        std::cout << ", queries=" << queries;
    }
    std::cout << "\n";
}

inline void print_build_time(double seconds) {
    std::cout << "Build time: " << std::fixed << std::setprecision(3)
              << seconds << " s\n";
}

inline void print_ivf_result_header(size_t k) {
    std::cout << std::left << std::setw(16) << "Strategy"
              << std::setw(10) << "Ranks"
              << std::setw(14) << "Latency(us)"
              << std::setw(14) << "StdLat(us)"
              << std::setw(12) << "QPS"
              << "Recall@" << k << "\n";
}

inline void print_ivf_result_row(const std::string& strategy,
                                 int world_size,
                                 double latency_us,
                                 double recall,
                                 double latency_std_us = 0.0) {
    std::cout << std::left << std::setw(16) << strategy
              << std::setw(10) << world_size
              << std::fixed << std::setprecision(2) << std::setw(14)
              << latency_us
              << std::setw(14) << latency_std_us
              << std::setw(12) << 1e6 / latency_us
              << std::setprecision(4) << recall << "\n";
}

inline void print_ivf_scan_stats(const IvfSearchStats& stats, size_t dim,
                                 double search_seconds) {
    const double fine_gb =
        static_cast<double>(stats.fine_distances) *
        static_cast<double>(dim * sizeof(float)) / 1e9;
    const double coarse_gb =
        static_cast<double>(stats.coarse_distances) *
        static_cast<double>(dim * sizeof(float)) / 1e9;
    const double id_gb =
        static_cast<double>(stats.candidates) *
        static_cast<double>(sizeof(uint32_t)) / 1e9;
    const double total_gb = fine_gb + coarse_gb + id_gb;
    const double bandwidth_gbps =
        search_seconds > 0.0 ? total_gb / search_seconds : 0.0;

    std::cout << "Scan stats: queries=" << stats.queries
              << ", coarse_distances=" << stats.coarse_distances
              << ", fine_distances=" << stats.fine_distances
              << ", candidates=" << stats.candidates << "\n";
    std::cout << "Estimated scan bytes: fine=" << std::fixed
              << std::setprecision(3) << fine_gb
              << " GB, coarse=" << coarse_gb
              << " GB, ids=" << id_gb
              << " GB, total=" << total_gb
              << " GB, effective_bandwidth=" << bandwidth_gbps
              << " GB/s\n";
}

inline double mean_of_doubles(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    double sum = 0.0;
    for (double value : values) sum += value;
    return sum / static_cast<double>(values.size());
}

inline double sample_stddev_of_doubles(const std::vector<double>& values) {
    if (values.size() < 2) return 0.0;
    const double mean = mean_of_doubles(values);
    double sum_sq = 0.0;
    for (double value : values) {
        const double delta = value - mean;
        sum_sq += delta * delta;
    }
    return std::sqrt(sum_sq / static_cast<double>(values.size() - 1));
}

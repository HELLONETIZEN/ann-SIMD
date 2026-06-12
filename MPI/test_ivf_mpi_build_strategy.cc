// ============================================================================
// IVF MPI build-strategy benchmark
//
// Compile:
//   mpic++ test_ivf_mpi_build_strategy.cc -o main_build_strategy \
//     -O2 -march=native -std=c++11 -fopenmp
//
// This benchmark compares:
//   1. LocalBuild: every rank loads base and builds the IVF index.
//   2. RootBuild+Bcast: rank 0 loads base/builds once, then broadcasts index.
// ============================================================================

#include <mpi.h>

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "ivf_parallel_build.h"
#include "ivf_test_utils.h"

struct BuildTiming {
    double load_s;
    double build_s;
    double bcast_s;
    double total_s;
    unsigned long long index_bytes;
    unsigned long long base_number;
    unsigned long long dim;

    BuildTiming()
        : load_s(0.0),
          build_s(0.0),
          bcast_s(0.0),
          total_s(0.0),
          index_bytes(0),
          base_number(0),
          dim(0) {}
};

static unsigned long long index_size_bytes(const IVFDataSIMD& index) {
    return static_cast<unsigned long long>(
        index.centroids.size() * sizeof(float) +
        index.list_offsets.size() * sizeof(size_t) +
        index.rearranged_base.size() * sizeof(float) +
        index.rearranged_ids.size() * sizeof(uint32_t));
}

static double reduce_max_double(double value) {
    double out = 0.0;
    MPI_Reduce(&value, &out, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    return out;
}

static unsigned long long reduce_max_ull(unsigned long long value) {
    unsigned long long out = 0;
    MPI_Reduce(&value, &out, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0,
               MPI_COMM_WORLD);
    return out;
}

static BuildTiming reduce_timing(const BuildTiming& local) {
    BuildTiming out;
    out.load_s = reduce_max_double(local.load_s);
    out.build_s = reduce_max_double(local.build_s);
    out.bcast_s = reduce_max_double(local.bcast_s);
    out.total_s = reduce_max_double(local.total_s);
    out.index_bytes = reduce_max_ull(local.index_bytes);
    out.base_number = reduce_max_ull(local.base_number);
    out.dim = reduce_max_ull(local.dim);
    return out;
}

static BuildTiming add_timing(const BuildTiming& a, const BuildTiming& b) {
    BuildTiming out;
    out.load_s = a.load_s + b.load_s;
    out.build_s = a.build_s + b.build_s;
    out.bcast_s = a.bcast_s + b.bcast_s;
    out.total_s = a.total_s + b.total_s;
    out.index_bytes = b.index_bytes;
    out.base_number = b.base_number;
    out.dim = b.dim;
    return out;
}

static BuildTiming scale_timing(const BuildTiming& value, double scale) {
    BuildTiming out = value;
    out.load_s *= scale;
    out.build_s *= scale;
    out.bcast_s *= scale;
    out.total_s *= scale;
    return out;
}

static BuildTiming run_local_build(const std::string& data_path,
                                   size_t nlist,
                                   size_t max_iter,
                                   int build_threads) {
    BuildTiming local;

    MPI_Barrier(MPI_COMM_WORLD);
    const double total_start = get_time_sec();

    size_t base_number = 0;
    size_t dim = 0;
    const double load_start = get_time_sec();
    float* base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin",
                                  base_number, dim);
    MPI_Barrier(MPI_COMM_WORLD);
    const double load_end = get_time_sec();

    const double build_start = get_time_sec();
    IVFDataSIMD index = build_ivf_parallel(base, base_number, dim, nlist,
                                           max_iter, build_threads);
    MPI_Barrier(MPI_COMM_WORLD);
    const double build_end = get_time_sec();
    const double total_end = get_time_sec();

    local.load_s = load_end - load_start;
    local.build_s = build_end - build_start;
    local.bcast_s = 0.0;
    local.total_s = total_end - total_start;
    local.index_bytes = index_size_bytes(index);
    local.base_number = static_cast<unsigned long long>(base_number);
    local.dim = static_cast<unsigned long long>(dim);

    delete[] base;
    return reduce_timing(local);
}

static BuildTiming run_root_build_bcast(const std::string& data_path,
                                        int rank,
                                        size_t nlist,
                                        size_t max_iter,
                                        int build_threads) {
    BuildTiming local;

    MPI_Barrier(MPI_COMM_WORLD);
    const double total_start = get_time_sec();

    float* base = nullptr;
    size_t base_number = 0;
    size_t dim = 0;
    const double load_start = get_time_sec();
    if (rank == 0) {
        base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin",
                               base_number, dim);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double load_end = get_time_sec();

    IVFDataSIMD index;
    const double build_start = get_time_sec();
    if (rank == 0) {
        index = build_ivf_parallel(base, base_number, dim, nlist, max_iter,
                                   build_threads);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double build_end = get_time_sec();

    const double bcast_start = get_time_sec();
    broadcast_ivf_index(index, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    const double bcast_end = get_time_sec();
    const double total_end = get_time_sec();

    local.load_s = load_end - load_start;
    local.build_s = build_end - build_start;
    local.bcast_s = bcast_end - bcast_start;
    local.total_s = total_end - total_start;
    local.index_bytes = index_size_bytes(index);
    local.base_number = static_cast<unsigned long long>(base_number);
    local.dim = static_cast<unsigned long long>(dim);

    delete[] base;
    return reduce_timing(local);
}

static void print_timing_row(const char* strategy,
                             int ranks,
                             int runs,
                             const BuildTiming& timing) {
    const double index_mb =
        static_cast<double>(timing.index_bytes) / (1024.0 * 1024.0);
    std::cout << std::left
              << std::setw(18) << strategy
              << std::setw(8) << ranks
              << std::setw(8) << runs
              << std::fixed << std::setprecision(3)
              << std::setw(10) << timing.load_s
              << std::setw(10) << timing.build_s
              << std::setw(10) << timing.bcast_s
              << std::setw(10) << timing.total_s
              << std::setprecision(2)
              << index_mb << "\n";
}

int main(int argc, char** argv) {
    MpiContext mpi = init_mpi_context(&argc, &argv);

    const std::string data_path = get_data_path();
    const size_t nlist = ivf_env_positive_size_or_default("ANN_NLIST", 1024);
    const size_t max_iter =
        ivf_env_positive_size_or_default("ANN_MAX_ITER", 15);
    const int build_threads =
        ivf_env_threads_or_default("ANN_BUILD_THREADS", 4);
    const int runs = ivf_env_int_or_default("ANN_BUILD_RUNS", 1);

    BuildTiming local_sum;
    BuildTiming root_sum;

    for (int run = 0; run < runs; ++run) {
        local_sum = add_timing(
            local_sum,
            run_local_build(data_path, nlist, max_iter, build_threads));
        root_sum = add_timing(
            root_sum,
            run_root_build_bcast(data_path, mpi.rank, nlist, max_iter,
                                 build_threads));
    }

    const double scale = runs > 0 ? 1.0 / static_cast<double>(runs) : 1.0;
    const BuildTiming local_avg = scale_timing(local_sum, scale);
    const BuildTiming root_avg = scale_timing(root_sum, scale);

    if (mpi.rank == 0) {
        std::cout << "IVF build strategy benchmark: ranks=" << mpi.world_size
                  << ", base=" << root_avg.base_number
                  << ", dim=" << root_avg.dim
                  << ", nlist=" << nlist
                  << ", max_iter=" << max_iter
                  << ", build_threads=" << build_threads
                  << "\n";
        std::cout << "Times are max wall time across ranks, averaged over runs.\n";
        std::cout << std::left
                  << std::setw(18) << "Strategy"
                  << std::setw(8) << "Ranks"
                  << std::setw(8) << "Runs"
                  << std::setw(10) << "Load(s)"
                  << std::setw(10) << "Build(s)"
                  << std::setw(10) << "Bcast(s)"
                  << std::setw(10) << "Total(s)"
                  << "IndexMB\n";
        print_timing_row("LocalBuild", mpi.world_size, runs, local_avg);
        print_timing_row("RootBuild+Bcast", mpi.world_size, runs, root_avg);
    }

    MPI_Finalize();
    return 0;
}

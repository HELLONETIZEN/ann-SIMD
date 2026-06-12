// ============================================================================
// IVF MPI query-split + optimized rank-local OpenMP search benchmark
//
// Compile:
//   mpic++ test_ivf_mpi_optimized_query.cc -o main_optimized_query \
//     -O2 -march=native -std=c++11 -fopenmp
// ============================================================================

#include <mpi.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

#include "ivf_optimized_search.h"
#include "ivf_parallel.h"
#include "ivf_test_utils.h"
#include "ivf_index_cache.h"

int main(int argc, char** argv) {
    MpiContext mpi = init_mpi_context(&argc, &argv);

    const std::string data_path = get_data_path();
    const IvfBenchmarkConfig cfg = ivf_benchmark_config_from_env();
    const int runs = ivf_benchmark_runs_from_env();
    const int build_threads =
        ivf_env_threads_or_default("ANN_BUILD_THREADS", 4);
    IvfOptimizedSearchConfig search_cfg =
        ivf_optimized_search_config_from_env();
    const bool report_scan_stats =
        ivf_env_bool_or_default("ANN_REPORT_SCAN_STATS", false);

    AnnData data = load_ann_query_gt_all_base_on_root_or_abort(data_path, mpi.rank);

    const size_t eval_queries = std::min(cfg.n_queries, data.test_number);
    size_t begin = 0, end = 0;
    make_query_partition(eval_queries, mpi.world_size, mpi.rank, begin, end);

    std::vector<std::set<uint32_t>> gt_sets =
        make_gt_sets(data.test_gt, eval_queries, data.test_gt_d, cfg.k);

    // Get cache directory from environment or use default
    const char* cache_dir_env = std::getenv("ANN_CACHE_INDEX_DIR");
    std::string cache_dir = cache_dir_env ? std::string(cache_dir_env) : "/home/bingxing/file/indices";

    MPI_Barrier(MPI_COMM_WORLD);
    const double build_start = get_time_sec();
    IVFDataSIMD index;
    if (mpi.rank == 0) {
        ensure_cache_dir(cache_dir);
        index = load_or_build_ivf_index(
            data.base, data.base_number, data.vecdim, cfg.nlist, cfg.max_iter,
            build_threads,
            cache_dir, "DEEP100K");
    }
    broadcast_ivf_index(index, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    const double build_end = get_time_sec();

    double local_build_time = build_end - build_start;
    double max_build_time = 0.0;
    MPI_Reduce(&local_build_time, &max_build_time, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    unsigned long long local_query_count =
        static_cast<unsigned long long>(end - begin);
    unsigned long long global_query_count = 0;
    unsigned long long global_stats_pack[4] = {0, 0, 0, 0};
    MPI_Reduce(&local_query_count, &global_query_count, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    std::vector<double> latency_samples;
    if (mpi.rank == 0) latency_samples.reserve(static_cast<size_t>(runs));
    double global_recall_sum = 0.0;
    double search_time_sum = 0.0;
    IvfSearchStats local_scan_stats;
    for (int run = 0; run < runs; ++run) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double search_start = get_time_sec();

        std::vector<std::vector<ScorePair>> local_results =
            search_ivf_batch_optimized_omp_heaps(
                index, data.test_query + begin * data.vecdim, end - begin, cfg.k,
                cfg.nprobe, search_cfg,
                report_scan_stats ? &local_scan_stats : nullptr);

        MPI_Barrier(MPI_COMM_WORLD);
        const double search_end = get_time_sec();
        double local_search_time = search_end - search_start;
        double max_search_time = 0.0;
        MPI_Reduce(&local_search_time, &max_search_time, 1, MPI_DOUBLE, MPI_MAX,
                   0, MPI_COMM_WORLD);
        if (run == 0) {
            double local_recall_sum = 0.0;
            for (size_t local_i = 0; local_i < local_results.size(); ++local_i) {
                local_recall_sum += compute_recall_from_score_pairs(
                    local_results[local_i], gt_sets[begin + local_i], cfg.k);
            }
            MPI_Reduce(&local_recall_sum, &global_recall_sum, 1, MPI_DOUBLE,
                       MPI_SUM, 0, MPI_COMM_WORLD);
        }
        if (mpi.rank == 0) {
            search_time_sum += max_search_time;
            latency_samples.push_back(
                max_search_time * 1e6 /
                static_cast<double>(global_query_count));
        }
    }

    if (report_scan_stats) {
        unsigned long long local_stats_pack[4] = {
            local_scan_stats.queries,
            local_scan_stats.coarse_distances,
            local_scan_stats.fine_distances,
            local_scan_stats.candidates,
        };
        MPI_Reduce(local_stats_pack, global_stats_pack, 4,
                   MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    }

    if (mpi.rank == 0) {
        const double latency_us = mean_of_doubles(latency_samples);
        const double latency_std_us = sample_stddev_of_doubles(latency_samples);
        print_ivf_run_info("MPI IVF optimized query-split", mpi, data, cfg,
                           global_query_count);
        std::cout << "OpenMP optimized search_threads=" << search_cfg.n_threads
                  << ", dynamic=" << (search_cfg.dynamic_schedule ? 1 : 0)
                  << ", prefetch_ahead=" << search_cfg.prefetch_ahead
                  << ", runs=" << runs << "\n";
        print_build_time(max_build_time);
        print_ivf_result_header(cfg.k);
        print_ivf_result_row("OptQuery-OMP", mpi.world_size, latency_us,
                             global_recall_sum / global_query_count,
                             latency_std_us);
        if (report_scan_stats) {
            IvfSearchStats global_scan_stats;
            global_scan_stats.queries = global_stats_pack[0];
            global_scan_stats.coarse_distances = global_stats_pack[1];
            global_scan_stats.fine_distances = global_stats_pack[2];
            global_scan_stats.candidates = global_stats_pack[3];
            print_ivf_scan_stats(global_scan_stats, data.vecdim, search_time_sum);
        }
    }

    free_ann_data(data);

    MPI_Finalize();
    return 0;
}

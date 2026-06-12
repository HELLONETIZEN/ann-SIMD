// ============================================================================
// IVF MPI base-shard benchmark
//
// Each rank owns a contiguous base shard and builds its own local IVF index.
// Rank 0 broadcasts the query batch, every rank searches its local IVF and keeps
// local top-p, then rank 0 gathers local candidates and merges them into
// global top-k.
//
// Compile:
//   mpic++ test_ivf_mpi_base_shard_query.cc -o main_base_shard_query \
//     -O2 -march=native -std=c++11 -fopenmp
// ============================================================================

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <set>
#include <string>
#include <vector>

#include "ivf_mpi_base_shard.h"
#include "ivf_parallel_build.h"
#include "ivf_test_utils.h"

static void bcast_query_batch(std::vector<float>& queries,
                              size_t& eval_queries,
                              size_t& dim,
                              int root,
                              MPI_Comm comm) {
    mpi_bcast_size_value(eval_queries, root, comm);
    mpi_bcast_size_value(dim, root, comm);
    queries.resize(eval_queries * dim);
    if (!queries.empty()) {
        MPI_Bcast(queries.data(), static_cast<int>(queries.size()), MPI_FLOAT,
                  root, comm);
    }
}

static size_t local_top_p_from_env(size_t k) {
    const size_t configured =
        ivf_env_positive_size_or_default("ANN_LOCAL_TOPP", k);
    return std::max(k, configured);
}

static size_t local_nlist_from_env(size_t global_nlist, int world_size) {
    const size_t default_value = split_size_for_rank(global_nlist, world_size);
    return ivf_env_positive_size_or_default("ANN_LOCAL_NLIST", default_value);
}

static size_t local_nprobe_from_env(size_t global_nprobe, int world_size) {
    const size_t default_value = split_size_for_rank(global_nprobe, world_size);
    return ivf_env_positive_size_or_default("ANN_LOCAL_NPROBE", default_value);
}

static std::vector<ScorePair> heap_to_vector(
    std::priority_queue<ScorePair> heap) {
    std::vector<ScorePair> result;
    result.reserve(heap.size());
    while (!heap.empty()) {
        result.push_back(heap.top());
        heap.pop();
    }
    return result;
}

int main(int argc, char** argv) {
    MpiContext mpi = init_mpi_context(&argc, &argv);

    const std::string data_path = get_data_path();
    const IvfBenchmarkConfig cfg = ivf_benchmark_config_from_env();
    const int runs = ivf_benchmark_runs_from_env();
    const int build_threads = ivf_env_threads_or_default("ANN_BUILD_THREADS", 4);
    const bool report_scan_stats =
        ivf_env_bool_or_default("ANN_REPORT_SCAN_STATS", false);
    const size_t local_top_p = local_top_p_from_env(cfg.k);
    const size_t local_nlist = local_nlist_from_env(cfg.nlist, mpi.world_size);
    const size_t local_nprobe = local_nprobe_from_env(cfg.nprobe, mpi.world_size);

    size_t test_number = 0;
    size_t test_gt_d = 0;
    size_t dim = 0;
    size_t base_number = 0;
    std::vector<float> query_batch;
    int* test_gt = nullptr;
    float* base = nullptr;

    if (mpi.rank == 0) {
        size_t query_dim = 0;
        float* all_queries = LoadData<float>(
            data_path + "DEEP100K.query.fbin", test_number, query_dim);
        test_gt = LoadData<int>(
            data_path + "DEEP100K.gt.query.100k.top100.bin",
            test_number, test_gt_d);

        size_t base_dim = 0;
        base = LoadData<float>(
            data_path + "DEEP100K.base.100k.fbin", base_number, base_dim);
        if (base_dim != query_dim) {
            std::cerr << "Dimension mismatch: query dim=" << query_dim
                      << ", base dim=" << base_dim << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        dim = query_dim;
        const size_t eval_queries = std::min(cfg.n_queries, test_number);
        query_batch.assign(all_queries, all_queries + eval_queries * dim);
        delete[] all_queries;
    }

    size_t eval_queries = (mpi.rank == 0)
        ? (query_batch.size() / std::max<size_t>(dim, 1))
        : 0;
    bcast_query_batch(query_batch, eval_queries, dim, 0, MPI_COMM_WORLD);

    std::vector<std::set<uint32_t>> gt_sets;
    if (mpi.rank == 0) {
        gt_sets = make_gt_sets(test_gt, eval_queries, test_gt_d, cfg.k);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double build_start = get_time_sec();

    IvfBaseShard base_shard;
    scatter_base_by_id_range(base, base_number, dim, base_shard, 0,
                             MPI_COMM_WORLD);
    const size_t local_base_count =
        base_shard.base.size() / std::max<size_t>(base_shard.dim, 1);

    IVFDataSIMD local_index = build_ivf_parallel(
        base_shard.base.data(), local_base_count, base_shard.dim, local_nlist,
        cfg.max_iter, build_threads);
    add_global_id_offset(local_index, base_shard.global_id_begin);

    MPI_Barrier(MPI_COMM_WORLD);
    const double build_end = get_time_sec();
    const double local_build_time = build_end - build_start;
    double max_build_time = 0.0;
    MPI_Reduce(&local_build_time, &max_build_time, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    std::vector<double> latency_samples;
    if (mpi.rank == 0) latency_samples.reserve(static_cast<size_t>(runs));
    double global_recall_sum = 0.0;
    double search_time_sum = 0.0;
    IvfSearchStats local_scan_stats;

    std::vector<float> local_dist(local_top_p);
    std::vector<uint32_t> local_ids(local_top_p);
    std::vector<float> gathered_dist;
    std::vector<uint32_t> gathered_ids;
    if (mpi.rank == 0) {
        gathered_dist.resize(local_top_p * static_cast<size_t>(mpi.world_size));
        gathered_ids.resize(local_top_p * static_cast<size_t>(mpi.world_size));
    }

    for (int run = 0; run < runs; ++run) {
        std::vector<std::priority_queue<ScorePair>> merged_results;
        if (mpi.rank == 0 && run == 0) merged_results.resize(eval_queries);

        MPI_Barrier(MPI_COMM_WORLD);
        const double search_start = get_time_sec();

        for (size_t qi = 0; qi < eval_queries; ++qi) {
            const float* query = &query_batch[qi * dim];
            std::vector<ScorePair> local_top =
                heap_to_vector(search_ivf_simd(local_index, query, local_top_p,
                                               local_nprobe,
                                               report_scan_stats
                                                   ? &local_scan_stats
                                                   : nullptr));

            std::fill(local_dist.begin(), local_dist.end(),
                      std::numeric_limits<float>::infinity());
            std::fill(local_ids.begin(), local_ids.end(),
                      std::numeric_limits<uint32_t>::max());
            for (size_t i = 0; i < local_top.size() && i < local_top_p; ++i) {
                local_dist[i] = local_top[i].first;
                local_ids[i] = local_top[i].second;
            }

            MPI_Gather(local_dist.data(), static_cast<int>(local_top_p),
                       MPI_FLOAT, gathered_dist.data(),
                       static_cast<int>(local_top_p), MPI_FLOAT, 0,
                       MPI_COMM_WORLD);
            MPI_Gather(local_ids.data(), static_cast<int>(local_top_p),
                       MPI_UNSIGNED, gathered_ids.data(),
                       static_cast<int>(local_top_p), MPI_UNSIGNED, 0,
                       MPI_COMM_WORLD);

            if (mpi.rank == 0) {
                std::vector<ScorePair> candidates;
                candidates.reserve(local_top_p *
                                   static_cast<size_t>(mpi.world_size));
                for (size_t i = 0; i < gathered_dist.size(); ++i) {
                    candidates.push_back(
                        ScorePair(gathered_dist[i], gathered_ids[i]));
                }
                std::priority_queue<ScorePair> merged =
                    merge_score_pairs_to_top_k(candidates, cfg.k);
                if (run == 0) merged_results[qi] = merged;
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const double search_end = get_time_sec();
        const double local_search_time = search_end - search_start;
        double max_search_time = 0.0;
        MPI_Reduce(&local_search_time, &max_search_time, 1, MPI_DOUBLE, MPI_MAX,
                   0, MPI_COMM_WORLD);

        if (mpi.rank == 0) {
            search_time_sum += max_search_time;
            latency_samples.push_back(
                max_search_time * 1e6 / static_cast<double>(eval_queries));
            if (run == 0) {
                for (size_t qi = 0; qi < eval_queries; ++qi) {
                    global_recall_sum +=
                        compute_recall(merged_results[qi], gt_sets[qi], cfg.k);
                }
            }
        }
    }

    IvfSearchStats global_scan_stats;
    if (report_scan_stats) {
        unsigned long long local_stats_pack[4] = {
            local_scan_stats.queries,
            local_scan_stats.coarse_distances,
            local_scan_stats.fine_distances,
            local_scan_stats.candidates,
        };
        unsigned long long global_stats_pack[4] = {0, 0, 0, 0};
        MPI_Reduce(local_stats_pack, global_stats_pack, 4,
                   MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        if (mpi.rank == 0) {
            global_scan_stats.queries = global_stats_pack[0];
            global_scan_stats.coarse_distances = global_stats_pack[1];
            global_scan_stats.fine_distances = global_stats_pack[2];
            global_scan_stats.candidates = global_stats_pack[3];
        }
    }

    if (mpi.rank == 0) {
        AnnData info;
        info.test_number = test_number;
        info.base_number = base_number;
        info.test_gt_d = test_gt_d;
        info.vecdim = dim;
        info.test_query = nullptr;
        info.test_gt = nullptr;
        info.base = nullptr;

        const double latency_us = mean_of_doubles(latency_samples);
        const double latency_std_us = sample_stddev_of_doubles(latency_samples);
        print_ivf_run_info("MPI IVF base-shard", mpi, info, cfg, eval_queries);
        std::cout << "Mode=local-centroid"
                  << ", local_nlist=" << local_nlist
                  << ", local_nprobe=" << local_nprobe
                  << ", local_top-p=" << local_top_p
                  << ", runs=" << runs << "\n";
        print_build_time(max_build_time);
        print_ivf_result_header(cfg.k);
        print_ivf_result_row("LocalBaseShard", mpi.world_size, latency_us,
                             global_recall_sum / eval_queries,
                             latency_std_us);
        if (report_scan_stats) {
            print_ivf_scan_stats(global_scan_stats, dim, search_time_sum);
        }
    }

    delete[] base;
    delete[] test_gt;

    MPI_Finalize();
    return 0;
}

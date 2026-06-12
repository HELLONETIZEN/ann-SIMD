// ============================================================================
// MPI benchmark driver for HNSW-family algorithms
//
// Compile:
//   mpic++ test_hnsw_mpi.cc -o test_hnsw_mpi -O2 -march=native -std=c++11 -fopenmp
//
//     
// Notes:
//   - This file is a pure MPI benchmark driver.
//   - It does not call OpenMP batch search interfaces.
//   - Flat HNSW build/search is implemented here.
//   - Multi-entry / light / hybrid MPI functions are declared in
//     hnsw_mpi_algorithm_interfaces.h and will be implemented in their headers.
//
// Examples:
//   # Build cached Flat HNSW index; only rank 0 builds.
//   mpiexec -np 1 ./test_hnsw_mpi build 16 150 hnsw_M16_efC150.index
//
//   # Flat HNSW MPI query-parallel search.
//   mpiexec -np 4 ./test_hnsw_mpi flat 64 5000 hnsw_M16_efC150.index
//
//   # Aliases for flat.
//   mpiexec -np 4 ./test_hnsw_mpi search 64 5000 hnsw_M16_efC150.index
//   mpiexec -np 4 ./test_hnsw_mpi batch 64 5000 hnsw_M16_efC150.index
//
//   # To be implemented in headers later.
//   mpiexec -np 4 ./test_hnsw_mpi mentry 64 5000 4 8 32 hnsw_M16_efC150.index
//   mpiexec -np 4 ./test_hnsw_mpi light 16 4 5000 32
//   mpiexec -np 4 ./test_hnsw_mpi hybrid 512 4 5000 32
// ============================================================================

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <set>
#include <string>
#include <vector>

#include "hnsw_optimized_search.h"
// #include "hnsw_ensemble.h"   // 已注释
#include "hnsw_light_partition.h"
#include "hnsw_ivf_hybrid.h"

#include "hnsw_mpi_benchmark_utils.h"
#include "hnsw_mpi_paths.h"
#include "hnsw_mpi_algorithm_interfaces.h"

struct HnswMpiBenchConfig {
    size_t k;
    size_t n_queries;
    std::string index_dir;
    std::string index_path;

    HnswIndexConfig hnsw;
    HnswMultiEntrySearchConfig multi_entry;
    // HnswEnsembleConfig ensemble;   // 已注释
    HnswLightPartitionConfig light;
    HnswIvfHybridConfig hybrid;
    // HnswCoarseIvfConfig coarse;

    HnswMpiBenchConfig()
        : k(hnsw_mpi_env_size_or_default("ANN_K", 50)),
n_queries(hnsw_mpi_env_size_or_default("ANN_NQUERIES", 2000)),
          index_dir(hnsw_fixed_index_dir()),
          index_path(hnsw_join_path(index_dir, "hnsw.index")),
          hnsw(hnsw_config_from_env()),
          multi_entry(hnsw_multi_entry_config_from_env()),
        //   ensemble(hnsw_ensemble_config_from_env()),  // 已注释
          light(hnsw_light_partition_config_from_env()),
          hybrid(hnsw_ivf_hybrid_config_from_env())
          //   coarse(hnsw_coarse_ivf_config_from_env())  // 已注释,
          {
        force_single_process_local_config();
    }

    void force_single_process_local_config() {
        // 这个 driver 测 MPI；rank 内部不再使用 OpenMP。
        hnsw.build_threads = 1;
        hnsw.search_threads = 1;
        hnsw.build_mode = HnswBuildMode::Sequential;

        multi_entry.entry_search_threads = 1;
        // ensemble.index_build_parallelism = 1;   // 已注释
        // ensemble.build_threads_per_index = 1;    // 已注释
        // ensemble.search_threads = 1;             // 已注释
        light.partition_build_threads = 1;
        light.search_threads = 1;
        hybrid.coarse_threads = 1;
        hybrid.cluster_build_threads = 1;
        hybrid.search_threads = 1;
        // coarse.build_threads = 1;
        // coarse.search_threads = 1;
    }
};

static size_t parse_size_arg(int argc, char** argv, int idx, size_t fallback) {
    if (idx >= argc) return fallback;

    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(argv[idx], &end, 10);
    if (end == argv[idx] || parsed == 0) return fallback;

    return static_cast<size_t>(parsed);
}

static std::string parse_string_arg(int argc, char** argv, int idx,
                                    const std::string& fallback) {
    if (idx >= argc || argv[idx] == nullptr || argv[idx][0] == '\0') {
        return fallback;
    }
    return argv[idx];
}

static void print_flat_config(const HnswMpiBenchConfig& cfg) {
    std::cout << "Flat HNSW MPI"
              << ": metric=" << hnsw_metric_name(cfg.hnsw.metric)
              << ", M=" << cfg.hnsw.M
              << ", efConstruction=" << cfg.hnsw.ef_construction
              << ", efSearch=" << cfg.hnsw.ef_search
              << ", local_threads=1"
              << ", index=" << cfg.index_path << "\n";
}

static void print_multi_entry_config_mpi(const HnswMpiBenchConfig& cfg) {
    print_flat_config(cfg);
    std::cout << "Multi-entry"
              << ": max_entries=" << cfg.multi_entry.max_entries
              << ", entry_beam=" << cfg.multi_entry.entry_beam
              << ", ef_per_entry=" << cfg.multi_entry.ef_per_entry
              << ", local_entry_threads=1\n";
}

// static void print_ensemble_config_mpi(const HnswMpiBenchConfig& cfg) {}  // 已注释

static void print_light_config_mpi(const HnswMpiBenchConfig& cfg) {
    std::cout << "Light-partition HNSW MPI"
              << ": mode=" << hnsw_light_partition_mode_name(cfg.light.mode)
              << ", partitions=" << cfg.light.num_partitions
              << ", probes=" << cfg.light.num_probes
              << ", M=" << cfg.light.hnsw.M
              << ", efConstruction=" << cfg.light.hnsw.ef_construction
              << ", efSearch=" << cfg.light.hnsw.ef_search
              << ", index_dir=" << cfg.index_dir << "\n";
}

static void print_hybrid_config_mpi(const HnswMpiBenchConfig& cfg) {
    std::cout << "Hybrid IVF+HNSW MPI"
              << ": nlist=" << cfg.hybrid.nlist
              << ", nprobe=" << cfg.hybrid.nprobe
              << ", max_iter=" << cfg.hybrid.max_iter
              << ", cluster_M=" << cfg.hybrid.hnsw.M
              << ", cluster_efConstruction=" << cfg.hybrid.hnsw.ef_construction
              << ", cluster_efSearch=" << cfg.hybrid.hnsw.ef_search
              << ", index_dir=" << cfg.index_dir << "\n";
}

// ============================================================================
// Flat HNSW cached index build
// ============================================================================

static void build_flat_hnsw_index_root(const HnswMpiBenchConfig& cfg,
                                       const std::string& data_path,
                                       const HnswMpiContext& mpi) {
    if (mpi.rank != 0) {
        MPI_Barrier(MPI_COMM_WORLD);
        return;
    }

    std::cerr << "[build_flat_hnsw_index_root] data_path=" << data_path << "\n";
    std::cerr << "[build_flat_hnsw_index_root] index_path="
              << cfg.index_path << "\n";

    HnswAnnData data = hnsw_load_base_on_root_or_abort(data_path, mpi);

    print_flat_config(cfg);

    HnswFloatIndex index(data.vecdim, cfg.hnsw.metric);

    const double begin = hnsw_get_time_sec();
    index.build(data.base, data.base_number, cfg.hnsw);
    const double end = hnsw_get_time_sec();

    hnsw_ensure_dir_for_file(cfg.index_path);
    index.save(cfg.index_path);

    std::ifstream check_index(cfg.index_path.c_str(),
                              std::ios::binary | std::ios::ate);
    if (!check_index.is_open() || check_index.tellg() <= 0) {
        std::cerr << "[build_flat_hnsw_index_root] ERROR: failed to save index to "
                  << cfg.index_path << "\n";
        hnsw_free_ann_data(data);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    std::cout << "Build time: " << std::fixed << std::setprecision(3)
              << (end - begin) << " s\n";
    std::cout << "saved index to " << cfg.index_path << "\n";

    hnsw_free_ann_data(data);

    MPI_Barrier(MPI_COMM_WORLD);
}

// ============================================================================
// Flat HNSW MPI query-parallel search
// ============================================================================

static HnswMpiSummary search_flat_hnsw_query_parallel(
    const HnswMpiBenchConfig& cfg,
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    size_t eval_queries,
    const HnswMpiContext& mpi) {
    size_t local_begin = 0;
    size_t local_end = 0;
    hnsw_make_range(eval_queries, mpi.world_size, mpi.rank,
                    local_begin, local_end);

    HnswFloatIndex index(data.vecdim, cfg.hnsw.metric);
    index.load(cfg.index_path, cfg.hnsw.ef_search);

    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi.rank == 0) {
        print_flat_config(cfg);
        std::cout << "MPI partition: query-parallel"
                  << ", ranks=" << mpi.world_size
                  << ", total_queries=" << eval_queries << "\n";
    }

    HnswLocalEval local;
    local.queries = static_cast<unsigned long long>(local_end - local_begin);

    const double begin = hnsw_get_time_sec();

    for (size_t qi = local_begin; qi < local_end; ++qi) {
        std::priority_queue<HnswResultPair> result =
            index.search(data.test_query + qi * data.vecdim, cfg.k);

        local.recall_sum += hnsw_compute_recall_from_priority_queue(
            result, gt_sets[qi], cfg.k);

        local.result_items += static_cast<unsigned long long>(result.size());
    }

    const double end = hnsw_get_time_sec();
    local.elapsed_sec = end - begin;

    return hnsw_reduce_local_eval(local, mpi);
}

// ============================================================================
// Shared data preparation for search modes
// ============================================================================

static bool prepare_query_gt(const HnswMpiBenchConfig& cfg,
                             const std::string& data_path,
                             const HnswMpiContext& mpi,
                             HnswAnnData& data,
                             size_t& eval_queries,
                             std::vector<std::set<uint32_t>>& gt_sets) {
    data = hnsw_load_query_gt_all_ranks_or_abort(data_path, mpi);
    eval_queries = std::min(data.test_number, cfg.n_queries);

    if (eval_queries == 0) {
        if (mpi.rank == 0) {
            std::cerr << "No queries to evaluate.\n";
        }
        return false;
    }

    gt_sets = hnsw_make_gt_sets(data.test_gt, eval_queries,
                                data.test_gt_d, cfg.k);
    return true;
}

static void print_usage_if_root(const HnswMpiContext& mpi) {
    if (mpi.rank != 0) return;

    std::cerr
        << "Usage:\n"
        << "  build M efConstruction [index_name]\n"
        << "  flat efSearch nqueries [index_name]\n"
        << "  search efSearch nqueries [index_name]\n"
        << "  batch efSearch nqueries [index_name]\n"
        << "  mentry efSearch nqueries max_entries entry_beam ef_per_entry [index_name]\n"
        // << "  ensemble num_indexes efSearch nqueries M efConstruction\n"  // 已注释
        << "  light partitions probes nqueries efSearch\n"
        << "  hybrid nlist nprobe nqueries efSearch\n"
        << "\n"
        << "Examples:\n"
        << "  mpiexec -np 1 ./test_hnsw_mpi build 16 150 hnsw_M16_efC150.index\n"
        << "  mpiexec -np 4 ./test_hnsw_mpi flat 64 5000 hnsw_M16_efC150.index\n";
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    HnswMpiContext mpi = init_hnsw_mpi_context(&argc, &argv);

    const std::string mode = argc >= 2 ? argv[1] : "flat";
    const std::string data_path = hnsw_get_data_path();

    HnswMpiBenchConfig cfg;

    if (mode == "build") {
        cfg.hnsw.M = parse_size_arg(argc, argv, 2, cfg.hnsw.M);
        cfg.hnsw.ef_construction =
            parse_size_arg(argc, argv, 3, cfg.hnsw.ef_construction);

        const std::string index_name =
            parse_string_arg(argc, argv, 4,
                             hnsw_make_flat_index_name(cfg.hnsw.M,
                                                       cfg.hnsw.ef_construction));

        cfg.index_path = hnsw_join_path(cfg.index_dir, index_name);

        build_flat_hnsw_index_root(cfg, data_path, mpi);

        MPI_Finalize();
        return 0;
    }

    if (mode == "flat" || mode == "search" || mode == "batch") {
        cfg.hnsw.ef_search =
            parse_size_arg(argc, argv, 2, cfg.hnsw.ef_search);
        cfg.n_queries =
            parse_size_arg(argc, argv, 3, cfg.n_queries);

        const std::string index_name =
            parse_string_arg(argc, argv, 4, "hnsw.index");
        cfg.index_path = hnsw_join_path(cfg.index_dir, index_name);

        HnswAnnData data;
        size_t eval_queries = 0;
        std::vector<std::set<uint32_t>> gt_sets;

        if (!prepare_query_gt(cfg, data_path, mpi, data, eval_queries, gt_sets)) {
            hnsw_free_ann_data(data);
            MPI_Finalize();
            return 1;
        }

        HnswMpiSummary summary = search_flat_hnsw_query_parallel(
            cfg, data, gt_sets, eval_queries, mpi);

        hnsw_print_mpi_result_row("Flat-MPI", mpi, summary, cfg.k);

        hnsw_free_ann_data(data);
        MPI_Finalize();
        return 0;
    }

    if (mode == "mentry") {
        cfg.hnsw.ef_search =
            parse_size_arg(argc, argv, 2, cfg.hnsw.ef_search);
        cfg.n_queries =
            parse_size_arg(argc, argv, 3, cfg.n_queries);
        cfg.multi_entry.max_entries =
            parse_size_arg(argc, argv, 4, cfg.multi_entry.max_entries);
        cfg.multi_entry.entry_beam =
            parse_size_arg(argc, argv, 5, cfg.multi_entry.entry_beam);
        cfg.multi_entry.ef_per_entry =
            parse_size_arg(argc, argv, 6, cfg.multi_entry.ef_per_entry);

        const std::string index_name =
            parse_string_arg(argc, argv, 7, "hnsw.index");
        cfg.index_path = hnsw_join_path(cfg.index_dir, index_name);

        HnswAnnData data;
        size_t eval_queries = 0;
        std::vector<std::set<uint32_t>> gt_sets;

        if (!prepare_query_gt(cfg, data_path, mpi, data, eval_queries, gt_sets)) {
            hnsw_free_ann_data(data);
            MPI_Finalize();
            return 1;
        }

        if (mpi.rank == 0) {
            print_multi_entry_config_mpi(cfg);
        }

        HnswMpiSummary summary = hnsw_mpi_search_multi_entry_query_parallel(
            data, gt_sets, cfg.index_path, eval_queries, cfg.k,
            cfg.hnsw, cfg.multi_entry, mpi);

        hnsw_print_mpi_result_row("MEntry-MPI", mpi, summary, cfg.k);

        hnsw_free_ann_data(data);
        MPI_Finalize();
        return 0;
    }

    // ====================== 已完全注释 ensemble 模块 ======================
    // if (mode == "ensemble") {
    //     ... 全部删除 ...
    // }

    if (mode == "light") {
        cfg.light.num_partitions =
            parse_size_arg(argc, argv, 2, cfg.light.num_partitions);
        cfg.light.num_probes =
            parse_size_arg(argc, argv, 3, cfg.light.num_probes);
        cfg.n_queries =
            parse_size_arg(argc, argv, 4, cfg.n_queries);
        cfg.light.hnsw.ef_search =
            parse_size_arg(argc, argv, 5, cfg.light.hnsw.ef_search);

        HnswAnnData data = hnsw_load_query_gt_base_all_ranks_or_abort(
            data_path, mpi);

        const size_t eval_queries = std::min(data.test_number, cfg.n_queries);
        std::vector<std::set<uint32_t>> gt_sets =
            hnsw_make_gt_sets(data.test_gt, eval_queries,
                              data.test_gt_d, cfg.k);

        if (mpi.rank == 0) {
            print_light_config_mpi(cfg);
        }

        HnswMpiSummary summary =
            hnsw_mpi_build_search_light_partition_parallel(
                data, gt_sets, eval_queries, cfg.k,
                cfg.light, cfg.index_dir, mpi);

        hnsw_print_mpi_result_row("Light-MPI", mpi, summary, cfg.k);

        hnsw_free_ann_data(data);
        MPI_Finalize();
        return 0;
    }

    if (mode == "hybrid") {
        cfg.hybrid.nlist =
            parse_size_arg(argc, argv, 2, cfg.hybrid.nlist);
        cfg.hybrid.nprobe =
            parse_size_arg(argc, argv, 3, cfg.hybrid.nprobe);
        cfg.n_queries =
            parse_size_arg(argc, argv, 4, cfg.n_queries);
        cfg.hybrid.hnsw.ef_search =
            parse_size_arg(argc, argv, 5, cfg.hybrid.hnsw.ef_search);

        HnswAnnData data = hnsw_load_query_gt_base_all_ranks_or_abort(
            data_path, mpi);

        const size_t eval_queries = std::min(data.test_number, cfg.n_queries);
        std::vector<std::set<uint32_t>> gt_sets =
            hnsw_make_gt_sets(data.test_gt, eval_queries,
                              data.test_gt_d, cfg.k);

        if (mpi.rank == 0) {
            print_hybrid_config_mpi(cfg);
        }

        HnswMpiSummary summary =
            hnsw_mpi_build_search_hybrid_cluster_parallel(
                data, gt_sets, eval_queries, cfg.k,
                cfg.hybrid, cfg.index_dir, mpi);

        hnsw_print_mpi_result_row("Hybrid-MPI", mpi, summary, cfg.k);

        hnsw_free_ann_data(data);
        MPI_Finalize();
        return 0;
    }

    print_usage_if_root(mpi);

    MPI_Finalize();
    return 1;
}
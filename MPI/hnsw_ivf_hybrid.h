#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <queue>
#include <stdexcept>
#include <vector>

#include <omp.h>
#include <mpi.h>

#include "hnsw_optimized_search.h"
#include "ivf_parallel_build.h"
#include "hnsw_mpi_benchmark_utils.h"

struct HnswIvfHybridConfig {
    size_t nlist;
    size_t nprobe;
    size_t max_iter;
    int coarse_threads;
    int cluster_build_threads;
    int search_threads;
    bool dynamic_schedule;
    HnswIndexConfig hnsw;

    HnswIvfHybridConfig();
};

struct HnswIvfHybridStats {
    unsigned long long queries;
    unsigned long long probed_clusters;
    unsigned long long hnsw_searches;
    unsigned long long result_items;

    HnswIvfHybridStats();
    void clear();
    void add(const HnswIvfHybridStats& other);
};

HnswIvfHybridConfig hnsw_ivf_hybrid_config_from_env();

class HnswIvfHybridIndex {
public:
    HnswIvfHybridIndex();

    HnswIvfHybridIndex(const HnswIvfHybridIndex&) = delete;
    HnswIvfHybridIndex& operator=(const HnswIvfHybridIndex&) = delete;

    void build(const float* base, size_t n, size_t dim,
               const HnswIvfHybridConfig& cfg);

    std::priority_queue<HnswResultPair> search(
        const float* query, size_t k, const HnswIvfHybridConfig& cfg,
        HnswIvfHybridStats* stats = nullptr) const;

    std::vector<std::priority_queue<HnswResultPair>> search_batch_omp(
        const float* queries, size_t num_queries, size_t k,
        const HnswIvfHybridConfig& cfg,
        HnswIvfHybridStats* aggregate_stats = nullptr) const;

    // MPI helper: build only clusters owned by this rank from an already-built
    // coarse IVF index. Cluster ownership uses contiguous id ranges.
    void build_owned_clusters_from_coarse(
        const IVFDataSIMD& coarse, size_t n, size_t dim,
        const HnswIvfHybridConfig& cfg, int rank, int world_size);

    // MPI helper: search only the clusters owned by this rank among the
    // pre-selected IVF clusters for one query.
    std::priority_queue<HnswResultPair> search_owned_clusters(
        const float* query, const std::vector<uint32_t>& clusters, size_t k,
        const HnswIvfHybridConfig& cfg, int rank, int world_size,
        HnswIvfHybridStats* stats = nullptr) const;

    bool empty() const;
    size_t dim() const;
    size_t nlist() const;
    size_t size() const;
    const IVFDataSIMD& coarse_index() const;

private:
    std::priority_queue<HnswResultPair> merge_cluster_results(
        const float* query, const std::vector<uint32_t>& clusters, size_t k,
        const HnswIvfHybridConfig& cfg,
        HnswIvfHybridStats* stats) const;

    size_t dim_;
    size_t size_;
    IVFDataSIMD coarse_;
    std::vector<HnswFloatIndex> cluster_indexes_;
};

inline HnswIvfHybridConfig::HnswIvfHybridConfig()
    : nlist(256),
      nprobe(16),
      max_iter(15),
      coarse_threads(4),
      cluster_build_threads(4),
      search_threads(4),
      dynamic_schedule(true),
      hnsw() {
    hnsw.M = 12;
    hnsw.ef_construction = 100;
    hnsw.ef_search = 48;
    hnsw.build_threads = 1;
    hnsw.search_threads = 1;
    hnsw.build_mode = HnswBuildMode::Sequential;
}

inline HnswIvfHybridStats::HnswIvfHybridStats()
    : queries(0), probed_clusters(0), hnsw_searches(0), result_items(0) {}

inline void HnswIvfHybridStats::clear() {
    queries = 0;
    probed_clusters = 0;
    hnsw_searches = 0;
    result_items = 0;
}

inline void HnswIvfHybridStats::add(const HnswIvfHybridStats& other) {
    queries += other.queries;
    probed_clusters += other.probed_clusters;
    hnsw_searches += other.hnsw_searches;
    result_items += other.result_items;
}

static inline size_t hnsw_ivf_env_size_or_default(const char* name,
                                                  size_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || parsed == 0) return fallback;
    return static_cast<size_t>(parsed);
}

static inline int hnsw_ivf_env_int_or_default(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    const int parsed = std::atoi(value);
    return parsed > 0 ? parsed : fallback;
}

static inline bool hnsw_ivf_env_bool_or_default(const char* name,
                                                bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    if (value[0] == '0') return false;
    if (value[0] == 'f' || value[0] == 'F') return false;
    if (value[0] == 'n' || value[0] == 'N') return false;
    return true;
}

inline HnswIvfHybridConfig hnsw_ivf_hybrid_config_from_env() {
    HnswIvfHybridConfig cfg;
    cfg.hnsw = hnsw_config_from_env();
    cfg.nlist =
        hnsw_ivf_env_size_or_default("ANN_HYBRID_NLIST", cfg.nlist);
    cfg.nprobe =
        hnsw_ivf_env_size_or_default("ANN_HYBRID_NPROBE", cfg.nprobe);
    cfg.max_iter =
        hnsw_ivf_env_size_or_default("ANN_HYBRID_MAX_ITER", cfg.max_iter);
    cfg.coarse_threads =
        hnsw_ivf_env_int_or_default(
            "ANN_HYBRID_COARSE_THREADS",
            hnsw_ivf_env_int_or_default("ANN_BUILD_THREADS",
                                        cfg.coarse_threads));
    cfg.cluster_build_threads =
        hnsw_ivf_env_int_or_default("ANN_HYBRID_CLUSTER_BUILD_THREADS",
                                    cfg.cluster_build_threads);
    cfg.search_threads =
        hnsw_ivf_env_int_or_default(
            "ANN_HYBRID_SEARCH_THREADS",
            hnsw_ivf_env_int_or_default("ANN_SEARCH_THREADS",
                                        cfg.search_threads));
    cfg.dynamic_schedule =
        hnsw_ivf_env_bool_or_default("ANN_HYBRID_DYNAMIC",
                                     cfg.dynamic_schedule);
    return cfg;
}

static inline void hnsw_ivf_bounded_result_push(
    std::priority_queue<HnswResultPair>& heap, size_t k,
    const HnswResultPair& item) {
    if (k == 0) return;
    if (heap.size() < k) {
        heap.push(item);
    } else if (item.first < heap.top().first) {
        heap.pop();
        heap.push(item);
    }
}

inline HnswIvfHybridIndex::HnswIvfHybridIndex()
    : dim_(0), size_(0), coarse_(), cluster_indexes_() {}

inline void HnswIvfHybridIndex::build(const float* base, size_t n, size_t dim,
                                      const HnswIvfHybridConfig& cfg) {
    if (base == nullptr && n > 0) {
        throw std::runtime_error("hybrid HNSW base is null");
    }
    if (dim == 0) throw std::runtime_error("hybrid HNSW dimension is zero");
    if (cfg.nlist == 0) throw std::runtime_error("hybrid HNSW nlist is zero");

    dim_ = dim;
    size_ = n;
    const size_t nlist = std::min(cfg.nlist, std::max<size_t>(1, n));
    coarse_ = build_ivf_parallel(base, n, dim, nlist, cfg.max_iter,
                                 std::max(1, cfg.coarse_threads));

    cluster_indexes_.clear();
    cluster_indexes_.resize(nlist);

    const int cluster_threads = std::max(1, cfg.cluster_build_threads);
    omp_set_num_threads(cluster_threads);
    #pragma omp parallel for schedule(dynamic, 1) if(cluster_threads > 1)
    for (size_t c = 0; c < nlist; ++c) {
        const size_t start = coarse_.list_offsets[c];
        const size_t end = coarse_.list_offsets[c + 1];
        const size_t count = end - start;
        if (count == 0) continue;

        HnswIndexConfig local_hnsw = cfg.hnsw;
        if (cluster_threads > 1 && local_hnsw.build_threads > 1) {
            local_hnsw.build_threads = 1;
            local_hnsw.build_mode = HnswBuildMode::Sequential;
        }

        cluster_indexes_[c].reset(dim_, local_hnsw.metric);
        cluster_indexes_[c].build_with_labels(
            &coarse_.rearranged_base[start * dim_],
            &coarse_.rearranged_ids[start], count, local_hnsw);
    }
}


static inline HnswIvfHybridConfig hnsw_ivf_hybrid_force_local_serial(
    HnswIvfHybridConfig cfg) {
    cfg.coarse_threads = 1;
    cfg.cluster_build_threads = 1;
    cfg.search_threads = 1;
    cfg.dynamic_schedule = false;
    cfg.hnsw.build_threads = 1;
    cfg.hnsw.search_threads = 1;
    cfg.hnsw.build_mode = HnswBuildMode::Sequential;
    return cfg;
}

static inline void hnsw_ivf_mpi_cluster_range(size_t nlist, int rank,
                                              int world_size,
                                              size_t& begin,
                                              size_t& end) {
    hnsw_make_range(nlist, world_size, rank, begin, end);
}

static inline bool hnsw_ivf_mpi_owns_cluster(size_t cluster_id, size_t nlist,
                                             int rank, int world_size) {
    size_t begin = 0, end = 0;
    hnsw_ivf_mpi_cluster_range(nlist, rank, world_size, begin, end);
    return cluster_id >= begin && cluster_id < end;
}

inline void HnswIvfHybridIndex::build_owned_clusters_from_coarse(
    const IVFDataSIMD& coarse, size_t n, size_t dim,
    const HnswIvfHybridConfig& cfg, int rank, int world_size) {
    if (dim == 0) throw std::runtime_error("hybrid MPI dimension is zero");
    if (coarse.nlist == 0) {
        throw std::runtime_error("hybrid MPI coarse nlist is zero");
    }

    dim_ = dim;
    size_ = n;
    coarse_ = coarse;

    const size_t nlist = coarse_.nlist;
    cluster_indexes_.clear();
    cluster_indexes_.resize(nlist);

    size_t cluster_begin = 0, cluster_end = 0;
    hnsw_ivf_mpi_cluster_range(nlist, rank, world_size,
                               cluster_begin, cluster_end);

    HnswIndexConfig local_hnsw = cfg.hnsw;
    local_hnsw.build_threads = 1;
    local_hnsw.search_threads = 1;
    local_hnsw.build_mode = HnswBuildMode::Sequential;

    for (size_t c = cluster_begin; c < cluster_end; ++c) {
        const size_t start = coarse_.list_offsets[c];
        const size_t end = coarse_.list_offsets[c + 1];
        const size_t count = end - start;
        if (count == 0) continue;

        cluster_indexes_[c].reset(dim_, local_hnsw.metric);
        cluster_indexes_[c].build_with_labels(
            &coarse_.rearranged_base[start * dim_],
            &coarse_.rearranged_ids[start],
            count,
            local_hnsw);
    }
}

inline std::priority_queue<HnswResultPair>
HnswIvfHybridIndex::search_owned_clusters(
    const float* query, const std::vector<uint32_t>& clusters, size_t k,
    const HnswIvfHybridConfig& cfg, int rank, int world_size,
    HnswIvfHybridStats* stats) const {
    (void)cfg;

    std::priority_queue<HnswResultPair> merged;
    if (empty() || k == 0) return merged;

    if (stats != nullptr) {
        ++stats->queries;
        stats->probed_clusters += clusters.size();
    }

    const size_t nlist = coarse_.nlist;

    for (size_t ci = 0; ci < clusters.size(); ++ci) {
        const uint32_t c = clusters[ci];
        if (c >= cluster_indexes_.size()) continue;
        if (!hnsw_ivf_mpi_owns_cluster(c, nlist, rank, world_size)) continue;
        if (cluster_indexes_[c].empty()) continue;

        if (stats != nullptr) ++stats->hnsw_searches;

        std::priority_queue<HnswResultPair> local =
            cluster_indexes_[c].search(query, k);

        if (stats != nullptr) stats->result_items += local.size();

        while (!local.empty()) {
            hnsw_ivf_bounded_result_push(merged, k, local.top());
            local.pop();
        }
    }

    return merged;
}

inline std::priority_queue<HnswResultPair>
HnswIvfHybridIndex::merge_cluster_results(
    const float* query, const std::vector<uint32_t>& clusters, size_t k,
    const HnswIvfHybridConfig& cfg, HnswIvfHybridStats* stats) const {
    (void)cfg;
    std::priority_queue<HnswResultPair> merged;
    if (stats != nullptr) {
        ++stats->queries;
        stats->probed_clusters += clusters.size();
    }

    for (size_t ci = 0; ci < clusters.size(); ++ci) {
        const uint32_t c = clusters[ci];
        if (c >= cluster_indexes_.size() || cluster_indexes_[c].empty()) {
            continue;
        }
        if (stats != nullptr) ++stats->hnsw_searches;

        std::priority_queue<HnswResultPair> local =
            cluster_indexes_[c].search(query, k);
        if (stats != nullptr) stats->result_items += local.size();
        while (!local.empty()) {
            hnsw_ivf_bounded_result_push(merged, k, local.top());
            local.pop();
        }
    }
    return merged;
}

inline std::priority_queue<HnswResultPair> HnswIvfHybridIndex::search(
    const float* query, size_t k, const HnswIvfHybridConfig& cfg,
    HnswIvfHybridStats* stats) const {
    if (empty() || k == 0) return std::priority_queue<HnswResultPair>();
    std::vector<uint32_t> clusters =
        select_ivf_clusters_simd(coarse_, query, cfg.nprobe, true);
    return merge_cluster_results(query, clusters, k, cfg, stats);
}

inline std::vector<std::priority_queue<HnswResultPair>>
HnswIvfHybridIndex::search_batch_omp(
    const float* queries, size_t num_queries, size_t k,
    const HnswIvfHybridConfig& cfg,
    HnswIvfHybridStats* aggregate_stats) const {
    std::vector<std::priority_queue<HnswResultPair>> results(num_queries);
    if (aggregate_stats != nullptr) aggregate_stats->clear();
    if (num_queries == 0 || empty() || k == 0) return results;

    const int n_threads = std::max(1, cfg.search_threads);
    if (n_threads == 1) {
        HnswIvfHybridStats local_stats;
        for (size_t qi = 0; qi < num_queries; ++qi) {
            results[qi] = search(queries + qi * dim_, k, cfg, &local_stats);
        }
        if (aggregate_stats != nullptr) aggregate_stats->add(local_stats);
        return results;
    }

    std::vector<HnswIvfHybridStats> stats_by_thread(
        static_cast<size_t>(n_threads));
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        HnswIvfHybridStats& local_stats =
            stats_by_thread[static_cast<size_t>(tid)];

        if (cfg.dynamic_schedule) {
            #pragma omp for schedule(dynamic, 1)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                results[qi] =
                    search(queries + qi * dim_, k, cfg, &local_stats);
            }
        } else {
            #pragma omp for schedule(static)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                results[qi] =
                    search(queries + qi * dim_, k, cfg, &local_stats);
            }
        }
    }

    if (aggregate_stats != nullptr) {
        for (int t = 0; t < n_threads; ++t) {
            aggregate_stats->add(stats_by_thread[static_cast<size_t>(t)]);
        }
    }
    return results;
}

inline bool HnswIvfHybridIndex::empty() const {
    return size_ == 0 || cluster_indexes_.empty();
}

inline size_t HnswIvfHybridIndex::dim() const {
    return dim_;
}

inline size_t HnswIvfHybridIndex::nlist() const {
    return coarse_.nlist;
}

inline size_t HnswIvfHybridIndex::size() const {
    return size_;
}

inline const IVFDataSIMD& HnswIvfHybridIndex::coarse_index() const {
    return coarse_;
}


// ============================================================================
// MPI support for IVF + local HNSW hybrid
// ============================================================================

static inline void hnsw_ivf_mpi_bcast_size_value(size_t& value, int root,
                                                 MPI_Comm comm) {
    unsigned long long wire = static_cast<unsigned long long>(value);
    MPI_Bcast(&wire, 1, MPI_UNSIGNED_LONG_LONG, root, comm);
    value = static_cast<size_t>(wire);
}

static inline void hnsw_ivf_mpi_bcast_float_vector(std::vector<float>& values,
                                                   int root, MPI_Comm comm) {
    size_t count = values.size();
    hnsw_ivf_mpi_bcast_size_value(count, root, comm);
    values.resize(count);
    if (count > 0) {
        MPI_Bcast(values.data(), static_cast<int>(count), MPI_FLOAT,
                  root, comm);
    }
}

static inline void hnsw_ivf_mpi_bcast_uint32_vector(
    std::vector<uint32_t>& values, int root, MPI_Comm comm) {
    size_t count = values.size();
    hnsw_ivf_mpi_bcast_size_value(count, root, comm);
    values.resize(count);
    if (count > 0) {
        MPI_Bcast(values.data(), static_cast<int>(count), MPI_UNSIGNED,
                  root, comm);
    }
}

static inline void hnsw_ivf_mpi_bcast_size_vector(std::vector<size_t>& values,
                                                  int root, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    size_t count = values.size();
    hnsw_ivf_mpi_bcast_size_value(count, root, comm);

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

static inline void hnsw_ivf_mpi_broadcast_coarse_index(
    IVFDataSIMD& coarse, int root, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    size_t dim = (rank == root) ? coarse.dim : 0;
    size_t nlist = (rank == root) ? coarse.nlist : 0;

    hnsw_ivf_mpi_bcast_size_value(dim, root, comm);
    hnsw_ivf_mpi_bcast_size_value(nlist, root, comm);

    coarse.dim = dim;
    coarse.nlist = nlist;

    hnsw_ivf_mpi_bcast_float_vector(coarse.centroids, root, comm);
    hnsw_ivf_mpi_bcast_size_vector(coarse.list_offsets, root, comm);
    hnsw_ivf_mpi_bcast_float_vector(coarse.rearranged_base, root, comm);
    hnsw_ivf_mpi_bcast_uint32_vector(coarse.rearranged_ids, root, comm);
}

static inline void hnsw_ivf_mpi_pack_queue(
    std::priority_queue<HnswResultPair> result, size_t k,
    std::vector<float>& distances,
    std::vector<unsigned int>& labels,
    std::vector<int>& valid,
    size_t offset) {
    size_t written = 0;

    while (!result.empty() && written < k) {
        distances[offset + written] = result.top().first;
        labels[offset + written] =
            static_cast<unsigned int>(result.top().second);
        valid[offset + written] = 1;
        result.pop();
        ++written;
    }

    for (; written < k; ++written) {
        distances[offset + written] = std::numeric_limits<float>::infinity();
        labels[offset + written] = 0;
        valid[offset + written] = 0;
    }
}

static inline HnswMpiSummary hnsw_mpi_build_search_hybrid_cluster_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    size_t eval_queries,
    size_t k,
    const HnswIvfHybridConfig& hybrid_cfg,
    const std::string& index_dir,
    const HnswMpiContext& mpi) {
    (void)index_dir;

    HnswIvfHybridConfig cfg =
        hnsw_ivf_hybrid_force_local_serial(hybrid_cfg);

    IVFDataSIMD coarse;
    const size_t effective_nlist =
        std::min(cfg.nlist, std::max<size_t>(1, data.base_number));

    double local_build_sec = 0.0;

    if (mpi.rank == 0) {
        const double coarse_begin = hnsw_get_time_sec();
        coarse = build_ivf_parallel(data.base,
                                    data.base_number,
                                    data.vecdim,
                                    effective_nlist,
                                    cfg.max_iter,
                                    1);
        const double coarse_end = hnsw_get_time_sec();
        local_build_sec += coarse_end - coarse_begin;
    }

    hnsw_ivf_mpi_broadcast_coarse_index(coarse, 0, MPI_COMM_WORLD);

    HnswIvfHybridIndex local_index;

    const double local_build_begin = hnsw_get_time_sec();
    local_index.build_owned_clusters_from_coarse(
        coarse,
        data.base_number,
        data.vecdim,
        cfg,
        mpi.rank,
        mpi.world_size);
    const double local_build_end = hnsw_get_time_sec();

    local_build_sec += local_build_end - local_build_begin;

    MPI_Barrier(MPI_COMM_WORLD);

    const size_t slots = eval_queries * k;

    std::vector<float> local_distances(slots);
    std::vector<unsigned int> local_labels(slots);
    std::vector<int> local_valid(slots);

    HnswIvfHybridStats local_stats;

    const double search_begin = hnsw_get_time_sec();

    for (size_t qi = 0; qi < eval_queries; ++qi) {
        const float* query = data.test_query + qi * data.vecdim;

        std::vector<uint32_t> clusters =
            select_ivf_clusters_simd(coarse, query, cfg.nprobe, true);

        std::priority_queue<HnswResultPair> local_result =
            local_index.search_owned_clusters(query, clusters, k, cfg,
                                              mpi.rank, mpi.world_size,
                                              &local_stats);

        hnsw_ivf_mpi_pack_queue(local_result, k,
                                local_distances,
                                local_labels,
                                local_valid,
                                qi * k);
    }

    const double search_end = hnsw_get_time_sec();
    const double local_elapsed_sec = search_end - search_begin;

    std::vector<float> gathered_distances;
    std::vector<unsigned int> gathered_labels;
    std::vector<int> gathered_valid;

    if (mpi.rank == 0) {
        gathered_distances.resize(slots * static_cast<size_t>(mpi.world_size));
        gathered_labels.resize(slots * static_cast<size_t>(mpi.world_size));
        gathered_valid.resize(slots * static_cast<size_t>(mpi.world_size));
    }

    MPI_Gather(local_distances.data(), static_cast<int>(slots), MPI_FLOAT,
               mpi.rank == 0 ? gathered_distances.data() : nullptr,
               static_cast<int>(slots), MPI_FLOAT, 0, MPI_COMM_WORLD);

    MPI_Gather(local_labels.data(), static_cast<int>(slots), MPI_UNSIGNED,
               mpi.rank == 0 ? gathered_labels.data() : nullptr,
               static_cast<int>(slots), MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    MPI_Gather(local_valid.data(), static_cast<int>(slots), MPI_INT,
               mpi.rank == 0 ? gathered_valid.data() : nullptr,
               static_cast<int>(slots), MPI_INT, 0, MPI_COMM_WORLD);

    double global_elapsed_sec = 0.0;
    double global_build_sec = 0.0;
    unsigned long long global_result_items = 0;

    const unsigned long long local_result_items = local_stats.result_items;

    MPI_Reduce(&local_elapsed_sec, &global_elapsed_sec, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Reduce(&local_build_sec, &global_build_sec, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Reduce(&local_result_items, &global_result_items, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    HnswMpiSummary summary;

    if (mpi.rank == 0) {
        double recall_sum = 0.0;

        for (size_t qi = 0; qi < eval_queries; ++qi) {
            std::priority_queue<HnswResultPair> merged;
            std::set<uint32_t> seen;

            for (int r = 0; r < mpi.world_size; ++r) {
                const size_t rank_base =
                    static_cast<size_t>(r) * slots;
                const size_t query_base = rank_base + qi * k;

                for (size_t j = 0; j < k; ++j) {
                    const size_t pos = query_base + j;
                    if (!gathered_valid[pos]) continue;

                    const uint32_t label =
                        static_cast<uint32_t>(gathered_labels[pos]);
                    if (!seen.insert(label).second) continue;

                    hnsw_ivf_bounded_result_push(
                        merged, k,
                        HnswResultPair(gathered_distances[pos], label));
                }
            }

            recall_sum += hnsw_compute_recall_from_priority_queue(
                merged, gt_sets[qi], k);
        }

        summary.queries = static_cast<unsigned long long>(eval_queries);
        summary.result_items = global_result_items;
        summary.recall =
            eval_queries > 0
                ? recall_sum / static_cast<double>(eval_queries)
                : 0.0;
        summary.wall_time_sec = global_elapsed_sec;
        summary.build_time_sec = global_build_sec;
        summary.latency_us =
            eval_queries > 0
                ? global_elapsed_sec * 1e6 / static_cast<double>(eval_queries)
                : 0.0;
        summary.qps =
            global_elapsed_sec > 0.0
                ? static_cast<double>(eval_queries) / global_elapsed_sec
                : 0.0;
    }

    return summary;
}

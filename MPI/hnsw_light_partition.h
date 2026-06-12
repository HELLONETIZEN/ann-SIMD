#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>
#include <mpi.h>

#include "hnsw_optimized_search.h"
#include "thread/IVF_simd.h"
#include "hnsw_mpi_benchmark_utils.h"

enum class HnswLightPartitionMode {
    RoundRobin,
    Random,
    RandomAnchor,
};

struct HnswLightPartitionConfig {
    size_t num_partitions;
    size_t num_probes;
    HnswLightPartitionMode mode;
    unsigned random_seed;
    int partition_build_threads;
    int search_threads;
    bool dynamic_schedule;
    HnswIndexConfig hnsw;

    HnswLightPartitionConfig();
};

struct HnswLightPartitionStats {
    unsigned long long queries;
    unsigned long long probed_partitions;
    unsigned long long local_hnsw_searches;
    unsigned long long result_items;

    HnswLightPartitionStats();
    void clear();
    void add(const HnswLightPartitionStats& other);
};

HnswLightPartitionConfig hnsw_light_partition_config_from_env();
HnswLightPartitionMode hnsw_light_partition_mode_from_string(
    const std::string& value, HnswLightPartitionMode fallback);
const char* hnsw_light_partition_mode_name(HnswLightPartitionMode mode);

class HnswLightPartitionIndex {
public:
    HnswLightPartitionIndex();

    HnswLightPartitionIndex(const HnswLightPartitionIndex&) = delete;
    HnswLightPartitionIndex& operator=(const HnswLightPartitionIndex&) = delete;

    void build(const float* base, size_t n, size_t dim,
               const HnswLightPartitionConfig& cfg);

    std::priority_queue<HnswResultPair> search(
        const float* query, size_t k, const HnswLightPartitionConfig& cfg,
        HnswLightPartitionStats* stats = nullptr) const;

    std::vector<std::priority_queue<HnswResultPair>> search_batch_omp(
        const float* queries, size_t num_queries, size_t k,
        const HnswLightPartitionConfig& cfg,
        HnswLightPartitionStats* aggregate_stats = nullptr) const;

    // MPI helper: build only partitions owned by this rank.
    // Ownership uses contiguous partition id ranges.
    void build_owned_partitions(const float* base, size_t n, size_t dim,
                                const HnswLightPartitionConfig& cfg,
                                int rank, int world_size);

    // MPI helper: select partitions using global routing information, without
    // filtering by whether this rank owns or has built a partition.
    std::vector<uint32_t> select_partitions_global(
        const float* query, const HnswLightPartitionConfig& cfg) const;

    // MPI helper: search only owned partitions among selected partitions.
    std::priority_queue<HnswResultPair> search_owned_partitions(
        const float* query, const std::vector<uint32_t>& partitions, size_t k,
        const HnswLightPartitionConfig& cfg, int rank, int world_size,
        HnswLightPartitionStats* stats = nullptr) const;

    bool empty() const;
    size_t dim() const;
    size_t size() const;
    size_t num_partitions() const;

private:
    void choose_random_anchors(const float* base, size_t n,
                               const HnswLightPartitionConfig& cfg);
    std::vector<uint32_t> select_partitions(
        const float* query, const HnswLightPartitionConfig& cfg) const;

    size_t dim_;
    size_t size_;
    HnswLightPartitionMode mode_;
    std::vector<float> anchors_;
    std::vector<HnswFloatIndex> partition_indexes_;
};

inline HnswLightPartitionConfig::HnswLightPartitionConfig()
    : num_partitions(64),
      num_probes(8),
      mode(HnswLightPartitionMode::RandomAnchor),
      random_seed(100),
      partition_build_threads(4),
      search_threads(4),
      dynamic_schedule(true),
      hnsw() {
    hnsw.metric = HnswMetricKind::L2;
    hnsw.M = 12;
    hnsw.ef_construction = 100;
    hnsw.ef_search = 48;
    hnsw.build_threads = 1;
    hnsw.build_mode = HnswBuildMode::Sequential;
}

inline HnswLightPartitionStats::HnswLightPartitionStats()
    : queries(0), probed_partitions(0), local_hnsw_searches(0),
      result_items(0) {}

inline void HnswLightPartitionStats::clear() {
    queries = 0;
    probed_partitions = 0;
    local_hnsw_searches = 0;
    result_items = 0;
}

inline void HnswLightPartitionStats::add(
    const HnswLightPartitionStats& other) {
    queries += other.queries;
    probed_partitions += other.probed_partitions;
    local_hnsw_searches += other.local_hnsw_searches;
    result_items += other.result_items;
}

static inline size_t hnsw_light_env_size_or_default(const char* name,
                                                    size_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || parsed == 0) return fallback;
    return static_cast<size_t>(parsed);
}

static inline int hnsw_light_env_int_or_default(const char* name,
                                                int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    const int parsed = std::atoi(value);
    return parsed > 0 ? parsed : fallback;
}

static inline unsigned hnsw_light_env_unsigned_or_default(const char* name,
                                                          unsigned fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value) return fallback;
    return static_cast<unsigned>(parsed);
}

static inline bool hnsw_light_env_bool_or_default(const char* name,
                                                  bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    if (value[0] == '0') return false;
    if (value[0] == 'f' || value[0] == 'F') return false;
    if (value[0] == 'n' || value[0] == 'N') return false;
    return true;
}

inline HnswLightPartitionMode hnsw_light_partition_mode_from_string(
    const std::string& value, HnswLightPartitionMode fallback) {
    if (value == "round_robin" || value == "rr") {
        return HnswLightPartitionMode::RoundRobin;
    }
    if (value == "random") return HnswLightPartitionMode::Random;
    if (value == "anchor" || value == "random_anchor") {
        return HnswLightPartitionMode::RandomAnchor;
    }
    return fallback;
}

inline const char* hnsw_light_partition_mode_name(
    HnswLightPartitionMode mode) {
    switch (mode) {
        case HnswLightPartitionMode::RoundRobin:
            return "round_robin";
        case HnswLightPartitionMode::Random:
            return "random";
        case HnswLightPartitionMode::RandomAnchor:
            return "random_anchor";
    }
    return "unknown";
}

inline HnswLightPartitionConfig hnsw_light_partition_config_from_env() {
    HnswLightPartitionConfig cfg;
    cfg.hnsw = hnsw_config_from_env();
    cfg.num_partitions =
        hnsw_light_env_size_or_default("ANN_LIGHT_PARTITIONS",
                                       cfg.num_partitions);
    cfg.num_probes =
        hnsw_light_env_size_or_default("ANN_LIGHT_PROBES", cfg.num_probes);
    cfg.random_seed =
        hnsw_light_env_unsigned_or_default("ANN_LIGHT_RANDOM_SEED",
                                           cfg.random_seed);
    cfg.partition_build_threads =
        hnsw_light_env_int_or_default(
            "ANN_LIGHT_BUILD_THREADS",
            hnsw_light_env_int_or_default("ANN_BUILD_THREADS",
                                          cfg.partition_build_threads));
    cfg.search_threads =
        hnsw_light_env_int_or_default(
            "ANN_LIGHT_SEARCH_THREADS",
            hnsw_light_env_int_or_default("ANN_SEARCH_THREADS",
                                          cfg.search_threads));
    cfg.dynamic_schedule =
        hnsw_light_env_bool_or_default("ANN_LIGHT_DYNAMIC",
                                       cfg.dynamic_schedule);
    const char* mode = std::getenv("ANN_LIGHT_MODE");
    if (mode != nullptr) {
        cfg.mode = hnsw_light_partition_mode_from_string(mode, cfg.mode);
    }
    return cfg;
}

inline HnswLightPartitionIndex::HnswLightPartitionIndex()
    : dim_(0), size_(0), mode_(HnswLightPartitionMode::RandomAnchor),
      anchors_(), partition_indexes_() {}

inline void HnswLightPartitionIndex::choose_random_anchors(
    const float* base, size_t n, const HnswLightPartitionConfig& cfg) {
    anchors_.assign(cfg.num_partitions * dim_, 0.0f);
    if (n == 0 || cfg.num_partitions == 0) return;

    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(cfg.random_seed);
    std::shuffle(ids.begin(), ids.end(), rng);

    for (size_t p = 0; p < cfg.num_partitions; ++p) {
        const uint32_t src = ids[p % n];
        std::memcpy(&anchors_[p * dim_], base + src * dim_,
                    dim_ * sizeof(float));
    }
}

inline void HnswLightPartitionIndex::build(
    const float* base, size_t n, size_t dim,
    const HnswLightPartitionConfig& cfg) {
    if (base == nullptr && n > 0) {
        throw std::runtime_error("light partition HNSW base is null");
    }
    if (dim == 0) throw std::runtime_error("light partition HNSW dim is zero");
    if (cfg.num_partitions == 0) {
        throw std::runtime_error("light partition count is zero");
    }

    dim_ = dim;
    size_ = n;
    mode_ = cfg.mode;
    const size_t p_count = std::min(cfg.num_partitions, std::max<size_t>(1, n));
    partition_indexes_.clear();
    partition_indexes_.resize(p_count);

    HnswLightPartitionConfig local_cfg = cfg;
    local_cfg.num_partitions = p_count;
    if (mode_ == HnswLightPartitionMode::RandomAnchor) {
        choose_random_anchors(base, n, local_cfg);
    } else {
        anchors_.clear();
    }

    std::vector<std::vector<float>> partition_data(p_count);
    std::vector<std::vector<uint32_t>> partition_labels(p_count);
    std::mt19937 rng(cfg.random_seed + 11);
    std::uniform_int_distribution<size_t> random_partition(0, p_count - 1);

    for (size_t i = 0; i < n; ++i) {
        size_t p = 0;
        if (mode_ == HnswLightPartitionMode::RoundRobin) {
            p = i % p_count;
        } else if (mode_ == HnswLightPartitionMode::Random) {
            p = random_partition(rng);
        } else {
            float best_dist = std::numeric_limits<float>::max();
            for (size_t a = 0; a < p_count; ++a) {
                const float dist =
                    l2_distance_simd(base + i * dim_, &anchors_[a * dim_], dim_);
                if (dist < best_dist) {
                    best_dist = dist;
                    p = a;
                }
            }
        }

        std::vector<float>& dst = partition_data[p];
        dst.insert(dst.end(), base + i * dim_, base + (i + 1) * dim_);
        partition_labels[p].push_back(static_cast<uint32_t>(i));
    }

    const int build_threads = std::max(1, cfg.partition_build_threads);
    omp_set_num_threads(build_threads);
    #pragma omp parallel for schedule(dynamic, 1) if(build_threads > 1)
    for (size_t p = 0; p < p_count; ++p) {
        if (partition_labels[p].empty()) continue;

        HnswIndexConfig hnsw_cfg = cfg.hnsw;
        if (build_threads > 1 && hnsw_cfg.build_threads > 1) {
            hnsw_cfg.build_threads = 1;
            hnsw_cfg.build_mode = HnswBuildMode::Sequential;
        }
        partition_indexes_[p].reset(dim_, hnsw_cfg.metric);
        partition_indexes_[p].build_with_labels(
            partition_data[p].data(), partition_labels[p].data(),
            partition_labels[p].size(), hnsw_cfg);
    }
}


static inline HnswLightPartitionConfig hnsw_light_force_local_serial(
    HnswLightPartitionConfig cfg) {
    cfg.partition_build_threads = 1;
    cfg.search_threads = 1;
    cfg.dynamic_schedule = false;
    cfg.hnsw.build_threads = 1;
    cfg.hnsw.search_threads = 1;
    cfg.hnsw.build_mode = HnswBuildMode::Sequential;
    return cfg;
}

static inline void hnsw_light_mpi_partition_range(size_t num_partitions,
                                                  int rank,
                                                  int world_size,
                                                  size_t& begin,
                                                  size_t& end) {
    hnsw_make_range(num_partitions, world_size, rank, begin, end);
}

static inline bool hnsw_light_mpi_owns_partition(size_t partition_id,
                                                 size_t num_partitions,
                                                 int rank,
                                                 int world_size) {
    size_t begin = 0, end = 0;
    hnsw_light_mpi_partition_range(num_partitions, rank, world_size,
                                   begin, end);
    return partition_id >= begin && partition_id < end;
}

inline void HnswLightPartitionIndex::build_owned_partitions(
    const float* base, size_t n, size_t dim,
    const HnswLightPartitionConfig& cfg, int rank, int world_size) {
    if (base == nullptr && n > 0) {
        throw std::runtime_error("light MPI base is null");
    }
    if (dim == 0) throw std::runtime_error("light MPI dim is zero");
    if (cfg.num_partitions == 0) {
        throw std::runtime_error("light MPI partition count is zero");
    }

    dim_ = dim;
    size_ = n;
    mode_ = cfg.mode;

    const size_t p_count = std::min(cfg.num_partitions, std::max<size_t>(1, n));
    partition_indexes_.clear();
    partition_indexes_.resize(p_count);

    HnswLightPartitionConfig local_cfg = cfg;
    local_cfg.num_partitions = p_count;
    local_cfg = hnsw_light_force_local_serial(local_cfg);

    if (mode_ == HnswLightPartitionMode::RandomAnchor) {
        choose_random_anchors(base, n, local_cfg);
    } else {
        anchors_.clear();
    }

    size_t part_begin = 0, part_end = 0;
    hnsw_light_mpi_partition_range(p_count, rank, world_size,
                                   part_begin, part_end);

    std::vector<std::vector<float>> partition_data(part_end - part_begin);
    std::vector<std::vector<uint32_t>> partition_labels(part_end - part_begin);

    std::mt19937 rng(cfg.random_seed + 11);
    std::uniform_int_distribution<size_t> random_partition(0, p_count - 1);

    for (size_t i = 0; i < n; ++i) {
        size_t p = 0;

        if (mode_ == HnswLightPartitionMode::RoundRobin) {
            p = i % p_count;
        } else if (mode_ == HnswLightPartitionMode::Random) {
            p = random_partition(rng);
        } else {
            float best_dist = std::numeric_limits<float>::max();
            for (size_t a = 0; a < p_count; ++a) {
                const float dist =
                    l2_distance_simd(base + i * dim_, &anchors_[a * dim_], dim_);
                if (dist < best_dist) {
                    best_dist = dist;
                    p = a;
                }
            }
        }

        if (p < part_begin || p >= part_end) continue;

        const size_t local_p = p - part_begin;
        std::vector<float>& dst = partition_data[local_p];
        dst.insert(dst.end(), base + i * dim_, base + (i + 1) * dim_);
        partition_labels[local_p].push_back(static_cast<uint32_t>(i));
    }

    HnswIndexConfig hnsw_cfg = local_cfg.hnsw;
    hnsw_cfg.build_threads = 1;
    hnsw_cfg.search_threads = 1;
    hnsw_cfg.build_mode = HnswBuildMode::Sequential;

    for (size_t local_p = 0; local_p < partition_labels.size(); ++local_p) {
        if (partition_labels[local_p].empty()) continue;

        const size_t global_p = part_begin + local_p;
        partition_indexes_[global_p].reset(dim_, hnsw_cfg.metric);
        partition_indexes_[global_p].build_with_labels(
            partition_data[local_p].data(),
            partition_labels[local_p].data(),
            partition_labels[local_p].size(),
            hnsw_cfg);
    }
}

inline std::vector<uint32_t> HnswLightPartitionIndex::select_partitions_global(
    const float* query, const HnswLightPartitionConfig& cfg) const {
    std::vector<uint32_t> selected;
    const size_t p_count = partition_indexes_.size();
    if (p_count == 0) return selected;

    const size_t probes = std::min(cfg.num_probes, p_count);

    if (mode_ != HnswLightPartitionMode::RandomAnchor || probes >= p_count) {
        selected.reserve(p_count);
        for (size_t p = 0; p < p_count; ++p) {
            selected.push_back(static_cast<uint32_t>(p));
        }
        return selected;
    }

    std::priority_queue<HnswResultPair> heap;
    for (size_t p = 0; p < p_count; ++p) {
        const float dist =
            l2_distance_simd(query, &anchors_[p * dim_], dim_);
        hnsw_bounded_result_push(
            heap, probes, HnswResultPair(dist, static_cast<uint32_t>(p)));
    }

    while (!heap.empty()) {
        selected.push_back(heap.top().second);
        heap.pop();
    }

    std::sort(selected.begin(), selected.end());
    return selected;
}

inline std::priority_queue<HnswResultPair>
HnswLightPartitionIndex::search_owned_partitions(
    const float* query, const std::vector<uint32_t>& partitions, size_t k,
    const HnswLightPartitionConfig& cfg, int rank, int world_size,
    HnswLightPartitionStats* stats) const {
    (void)cfg;

    std::priority_queue<HnswResultPair> merged;
    if (empty() || k == 0) return merged;

    if (stats != nullptr) {
        ++stats->queries;
        stats->probed_partitions += partitions.size();
    }

    const size_t p_count = partition_indexes_.size();

    for (size_t i = 0; i < partitions.size(); ++i) {
        const uint32_t p = partitions[i];
        if (p >= partition_indexes_.size()) continue;
        if (!hnsw_light_mpi_owns_partition(p, p_count, rank, world_size)) {
            continue;
        }
        if (partition_indexes_[p].empty()) continue;

        if (stats != nullptr) ++stats->local_hnsw_searches;

        std::priority_queue<HnswResultPair> local =
            partition_indexes_[p].search(query, k);

        while (!local.empty()) {
            hnsw_bounded_result_push(merged, k, local.top());
            local.pop();
        }
    }

    if (stats != nullptr) stats->result_items += merged.size();
    return merged;
}

inline std::vector<uint32_t> HnswLightPartitionIndex::select_partitions(
    const float* query, const HnswLightPartitionConfig& cfg) const {
    std::vector<uint32_t> selected;
    const size_t p_count = partition_indexes_.size();
    if (p_count == 0) return selected;

    const size_t probes = std::min(cfg.num_probes, p_count);
    if (mode_ != HnswLightPartitionMode::RandomAnchor || probes >= p_count) {
        selected.reserve(p_count);
        for (size_t p = 0; p < p_count; ++p) {
            if (!partition_indexes_[p].empty()) selected.push_back(p);
        }
        return selected;
    }

    std::priority_queue<HnswResultPair> heap;
    for (size_t p = 0; p < p_count; ++p) {
        const float dist =
            l2_distance_simd(query, &anchors_[p * dim_], dim_);
        hnsw_bounded_result_push(heap, probes,
                                 HnswResultPair(dist, static_cast<uint32_t>(p)));
    }

    while (!heap.empty()) {
        const uint32_t p = heap.top().second;
        heap.pop();
        if (!partition_indexes_[p].empty()) selected.push_back(p);
    }
    std::sort(selected.begin(), selected.end());
    return selected;
}

inline std::priority_queue<HnswResultPair> HnswLightPartitionIndex::search(
    const float* query, size_t k, const HnswLightPartitionConfig& cfg,
    HnswLightPartitionStats* stats) const {
    std::priority_queue<HnswResultPair> merged;
    if (empty() || k == 0) return merged;

    const std::vector<uint32_t> partitions = select_partitions(query, cfg);
    if (stats != nullptr) {
        ++stats->queries;
        stats->probed_partitions += partitions.size();
    }

    for (size_t i = 0; i < partitions.size(); ++i) {
        const uint32_t p = partitions[i];
        if (p >= partition_indexes_.size() || partition_indexes_[p].empty()) {
            continue;
        }
        if (stats != nullptr) ++stats->local_hnsw_searches;

        std::priority_queue<HnswResultPair> local =
            partition_indexes_[p].search(query, k);
        while (!local.empty()) {
            hnsw_bounded_result_push(merged, k, local.top());
            local.pop();
        }
    }

    if (stats != nullptr) stats->result_items += merged.size();
    return merged;
}

inline std::vector<std::priority_queue<HnswResultPair>>
HnswLightPartitionIndex::search_batch_omp(
    const float* queries, size_t num_queries, size_t k,
    const HnswLightPartitionConfig& cfg,
    HnswLightPartitionStats* aggregate_stats) const {
    std::vector<std::priority_queue<HnswResultPair>> results(num_queries);
    if (aggregate_stats != nullptr) aggregate_stats->clear();
    if (num_queries == 0 || empty() || k == 0) return results;

    const int n_threads = std::max(1, cfg.search_threads);
    if (n_threads == 1) {
        HnswLightPartitionStats local_stats;
        for (size_t qi = 0; qi < num_queries; ++qi) {
            results[qi] = search(queries + qi * dim_, k, cfg, &local_stats);
        }
        if (aggregate_stats != nullptr) aggregate_stats->add(local_stats);
        return results;
    }

    std::vector<HnswLightPartitionStats> stats_by_thread(
        static_cast<size_t>(n_threads));
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        HnswLightPartitionStats& local_stats =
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

inline bool HnswLightPartitionIndex::empty() const {
    return size_ == 0 || partition_indexes_.empty();
}

inline size_t HnswLightPartitionIndex::dim() const {
    return dim_;
}

inline size_t HnswLightPartitionIndex::size() const {
    return size_;
}

inline size_t HnswLightPartitionIndex::num_partitions() const {
    return partition_indexes_.size();
}


// ============================================================================
// MPI support for Light Partition + local HNSW
// ============================================================================

static inline void hnsw_light_mpi_pack_queue(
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

static inline HnswMpiSummary hnsw_mpi_build_search_light_partition_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    size_t eval_queries,
    size_t k,
    const HnswLightPartitionConfig& light_cfg,
    const std::string& index_dir,
    const HnswMpiContext& mpi) {
    (void)index_dir;

    HnswLightPartitionConfig cfg = hnsw_light_force_local_serial(light_cfg);

    HnswLightPartitionIndex local_index;

    const double build_begin = hnsw_get_time_sec();
    local_index.build_owned_partitions(data.base,
                                       data.base_number,
                                       data.vecdim,
                                       cfg,
                                       mpi.rank,
                                       mpi.world_size);
    const double build_end = hnsw_get_time_sec();

    MPI_Barrier(MPI_COMM_WORLD);

    const size_t slots = eval_queries * k;

    std::vector<float> local_distances(slots);
    std::vector<unsigned int> local_labels(slots);
    std::vector<int> local_valid(slots);

    HnswLightPartitionStats local_stats;

    const double search_begin = hnsw_get_time_sec();

    for (size_t qi = 0; qi < eval_queries; ++qi) {
        const float* query = data.test_query + qi * data.vecdim;

        std::vector<uint32_t> partitions =
            local_index.select_partitions_global(query, cfg);

        std::priority_queue<HnswResultPair> local_result =
            local_index.search_owned_partitions(query, partitions, k, cfg,
                                                mpi.rank, mpi.world_size,
                                                &local_stats);

        hnsw_light_mpi_pack_queue(local_result, k,
                                  local_distances,
                                  local_labels,
                                  local_valid,
                                  qi * k);
    }

    const double search_end = hnsw_get_time_sec();

    const double local_elapsed_sec = search_end - search_begin;
    const double local_build_sec = build_end - build_begin;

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

                    hnsw_bounded_result_push(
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

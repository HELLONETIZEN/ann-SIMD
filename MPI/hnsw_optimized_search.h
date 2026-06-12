#pragma once

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "hnswlib/hnswlib/hnswlib.h"

#include "hnsw_mpi_benchmark_utils.h"
#include "hnsw_mpi_paths.h"

using HnswResultPair = std::pair<float, uint32_t>;

enum class HnswMetricKind {
    InnerProduct,
    L2,
};

enum class HnswBuildMode {
    Sequential,
    OpenMP,
};

struct HnswIndexConfig {
    size_t M;
    size_t ef_construction;
    size_t ef_search;
    int build_threads;
    int search_threads;
    bool dynamic_schedule;
    size_t build_chunk_size;
    unsigned random_seed;
    HnswMetricKind metric;
    HnswBuildMode build_mode;

    HnswIndexConfig();
};

struct HnswSearchStats {
    unsigned long long queries;
    unsigned long long result_items;

    HnswSearchStats();
    void clear();
    void add(const HnswSearchStats& other);
};

struct HnswMultiEntrySearchConfig {
    size_t entry_beam;
    size_t max_entries;
    size_t ef_per_entry;
    int entry_search_threads;
    bool parallel_base_layer;
    bool dynamic_schedule;

    HnswMultiEntrySearchConfig();
};

HnswIndexConfig hnsw_config_from_env();
HnswMultiEntrySearchConfig hnsw_multi_entry_config_from_env();
HnswMetricKind hnsw_metric_from_string(const std::string& value,
                                       HnswMetricKind fallback);
HnswBuildMode hnsw_build_mode_from_string(const std::string& value,
                                          HnswBuildMode fallback);
const char* hnsw_metric_name(HnswMetricKind metric);
const char* hnsw_build_mode_name(HnswBuildMode mode);

class HnswFloatIndex {
public:
    HnswFloatIndex();
    HnswFloatIndex(size_t dim, HnswMetricKind metric);

    HnswFloatIndex(const HnswFloatIndex&) = delete;
    HnswFloatIndex& operator=(const HnswFloatIndex&) = delete;
    HnswFloatIndex(HnswFloatIndex&& other) noexcept;
    HnswFloatIndex& operator=(HnswFloatIndex&& other) noexcept;

    void reset(size_t dim, HnswMetricKind metric);
    void build(const float* base, size_t n, const HnswIndexConfig& cfg);
    void build_with_labels(const float* base, const uint32_t* labels, size_t n,
                           const HnswIndexConfig& cfg);
    void load(const std::string& index_path, size_t ef_search = 0);
    void save(const std::string& index_path) const;
    void set_ef(size_t ef_search);

    std::priority_queue<HnswResultPair> search(const float* query,
                                               size_t k) const;
    std::priority_queue<HnswResultPair> search_multi_entry(
        const float* query, size_t k, const HnswMultiEntrySearchConfig& cfg,
        HnswSearchStats* stats = nullptr) const;
    std::vector<std::priority_queue<HnswResultPair>> search_batch_omp(
        const float* queries, size_t num_queries, size_t k,
        const HnswIndexConfig& cfg,
        HnswSearchStats* aggregate_stats = nullptr) const;
    std::vector<std::priority_queue<HnswResultPair>>
    search_batch_multi_entry_omp(const float* queries, size_t num_queries,
                                 size_t k, const HnswIndexConfig& batch_cfg,
                                 const HnswMultiEntrySearchConfig& entry_cfg,
                                 HnswSearchStats* aggregate_stats = nullptr) const;

    bool empty() const;
    size_t dim() const;
    size_t size() const;
    HnswMetricKind metric() const;
    const hnswlib::HierarchicalNSW<float>* raw_index() const;

private:
    hnswlib::SpaceInterface<float>* space_ptr() const;
    void init_space();
    std::vector<hnswlib::tableint> select_multi_entry_points(
        const float* query, const HnswMultiEntrySearchConfig& cfg) const;

    size_t dim_;
    HnswMetricKind metric_;
    std::unique_ptr<hnswlib::L2Space> l2_space_;
    std::unique_ptr<hnswlib::InnerProductSpace> ip_space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index_;
};

inline HnswIndexConfig::HnswIndexConfig()
    : M(16),
      ef_construction(150),
      ef_search(64),
      build_threads(1),
      search_threads(4),
      dynamic_schedule(true),
      build_chunk_size(64),
      random_seed(100),
      metric(HnswMetricKind::InnerProduct),
      build_mode(HnswBuildMode::Sequential) {}

inline HnswSearchStats::HnswSearchStats() : queries(0), result_items(0) {}

inline void HnswSearchStats::clear() {
    queries = 0;
    result_items = 0;
}

inline void HnswSearchStats::add(const HnswSearchStats& other) {
    queries += other.queries;
    result_items += other.result_items;
}

inline HnswMultiEntrySearchConfig::HnswMultiEntrySearchConfig()
    : entry_beam(8),
      max_entries(4),
      ef_per_entry(64),
      entry_search_threads(4),
      parallel_base_layer(true),
      dynamic_schedule(true) {}

static inline int hnsw_env_int_or_default(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    const int parsed = std::atoi(value);
    return parsed > 0 ? parsed : fallback;
}

static inline size_t hnsw_env_size_or_default(const char* name,
                                              size_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || parsed == 0) return fallback;
    return static_cast<size_t>(parsed);
}

static inline unsigned hnsw_env_unsigned_or_default(const char* name,
                                                    unsigned fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value) return fallback;
    return static_cast<unsigned>(parsed);
}

static inline bool hnsw_env_bool_or_default(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    if (value[0] == '0') return false;
    if (value[0] == 'f' || value[0] == 'F') return false;
    if (value[0] == 'n' || value[0] == 'N') return false;
    return true;
}

inline HnswMetricKind hnsw_metric_from_string(const std::string& value,
                                              HnswMetricKind fallback) {
    if (value == "ip" || value == "inner_product" || value == "cosine") {
        return HnswMetricKind::InnerProduct;
    }
    if (value == "l2" || value == "euclidean") return HnswMetricKind::L2;
    return fallback;
}

inline HnswBuildMode hnsw_build_mode_from_string(const std::string& value,
                                                 HnswBuildMode fallback) {
    if (value == "seq" || value == "sequential") {
        return HnswBuildMode::Sequential;
    }
    if (value == "omp" || value == "openmp" || value == "parallel") {
        return HnswBuildMode::OpenMP;
    }
    return fallback;
}

inline const char* hnsw_metric_name(HnswMetricKind metric) {
    switch (metric) {
        case HnswMetricKind::InnerProduct:
            return "ip";
        case HnswMetricKind::L2:
            return "l2";
    }
    return "unknown";
}

inline const char* hnsw_build_mode_name(HnswBuildMode mode) {
    switch (mode) {
        case HnswBuildMode::Sequential:
            return "sequential";
        case HnswBuildMode::OpenMP:
            return "openmp";
    }
    return "unknown";
}

inline HnswIndexConfig hnsw_config_from_env() {
    HnswIndexConfig cfg;
    cfg.M = hnsw_env_size_or_default("ANN_HNSW_M", cfg.M);
    cfg.ef_construction =
        hnsw_env_size_or_default("ANN_HNSW_EF_CONSTRUCTION",
                                 cfg.ef_construction);
    cfg.ef_search =
        hnsw_env_size_or_default("ANN_HNSW_EF_SEARCH", cfg.ef_search);
    cfg.build_threads =
        hnsw_env_int_or_default(
            "ANN_HNSW_BUILD_THREADS",
            hnsw_env_int_or_default("ANN_BUILD_THREADS", cfg.build_threads));
    cfg.search_threads =
        hnsw_env_int_or_default(
            "ANN_HNSW_SEARCH_THREADS",
            hnsw_env_int_or_default("ANN_SEARCH_THREADS", cfg.search_threads));
    cfg.dynamic_schedule =
        hnsw_env_bool_or_default("ANN_HNSW_DYNAMIC", cfg.dynamic_schedule);
    cfg.build_chunk_size =
        hnsw_env_size_or_default("ANN_HNSW_BUILD_CHUNK",
                                 cfg.build_chunk_size);
    cfg.random_seed =
        hnsw_env_unsigned_or_default("ANN_HNSW_RANDOM_SEED", cfg.random_seed);

    const char* metric = std::getenv("ANN_HNSW_METRIC");
    if (metric != nullptr) {
        cfg.metric = hnsw_metric_from_string(metric, cfg.metric);
    }
    const char* build_mode = std::getenv("ANN_HNSW_BUILD_MODE");
    if (build_mode != nullptr) {
        cfg.build_mode =
            hnsw_build_mode_from_string(build_mode, cfg.build_mode);
    }
    if (cfg.build_threads > 1 && build_mode == nullptr) {
        cfg.build_mode = HnswBuildMode::OpenMP;
    }
    return cfg;
}

inline HnswMultiEntrySearchConfig hnsw_multi_entry_config_from_env() {
    HnswMultiEntrySearchConfig cfg;
    cfg.entry_beam =
        hnsw_env_size_or_default("ANN_HNSW_ENTRY_BEAM", cfg.entry_beam);
    cfg.max_entries =
        hnsw_env_size_or_default("ANN_HNSW_MAX_ENTRIES", cfg.max_entries);
    cfg.ef_per_entry =
        hnsw_env_size_or_default("ANN_HNSW_EF_PER_ENTRY", cfg.ef_per_entry);
    cfg.entry_search_threads =
        hnsw_env_int_or_default("ANN_HNSW_ENTRY_THREADS",
                                cfg.entry_search_threads);
    cfg.parallel_base_layer =
        hnsw_env_bool_or_default("ANN_HNSW_ENTRY_PARALLEL",
                                 cfg.parallel_base_layer);
    cfg.dynamic_schedule =
        hnsw_env_bool_or_default("ANN_HNSW_ENTRY_DYNAMIC",
                                 cfg.dynamic_schedule);
    return cfg;
}

static inline std::priority_queue<HnswResultPair> hnsw_convert_queue(
    std::priority_queue<std::pair<float, hnswlib::labeltype>> raw) {
    std::priority_queue<HnswResultPair> result;
    while (!raw.empty()) {
        result.push(HnswResultPair(
            raw.top().first, static_cast<uint32_t>(raw.top().second)));
        raw.pop();
    }
    return result;
}

static inline void hnsw_bounded_result_push(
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

inline HnswFloatIndex::HnswFloatIndex()
    : dim_(0),
      metric_(HnswMetricKind::InnerProduct),
      l2_space_(nullptr),
      ip_space_(nullptr),
      index_(nullptr) {}

inline HnswFloatIndex::HnswFloatIndex(size_t dim, HnswMetricKind metric)
    : dim_(dim),
      metric_(metric),
      l2_space_(nullptr),
      ip_space_(nullptr),
      index_(nullptr) {
    init_space();
}

inline HnswFloatIndex::HnswFloatIndex(HnswFloatIndex&& other) noexcept
    : dim_(other.dim_),
      metric_(other.metric_),
      l2_space_(std::move(other.l2_space_)),
      ip_space_(std::move(other.ip_space_)),
      index_(std::move(other.index_)) {
    other.dim_ = 0;
}

inline HnswFloatIndex& HnswFloatIndex::operator=(
    HnswFloatIndex&& other) noexcept {
    if (this != &other) {
        dim_ = other.dim_;
        metric_ = other.metric_;
        l2_space_ = std::move(other.l2_space_);
        ip_space_ = std::move(other.ip_space_);
        index_ = std::move(other.index_);
        other.dim_ = 0;
    }
    return *this;
}

inline void HnswFloatIndex::reset(size_t dim, HnswMetricKind metric) {
    index_.reset();
    l2_space_.reset();
    ip_space_.reset();
    dim_ = dim;
    metric_ = metric;
    init_space();
}

inline void HnswFloatIndex::init_space() {
    if (dim_ == 0) return;
    if (metric_ == HnswMetricKind::L2) {
        l2_space_.reset(new hnswlib::L2Space(dim_));
        ip_space_.reset();
    } else {
        ip_space_.reset(new hnswlib::InnerProductSpace(dim_));
        l2_space_.reset();
    }
}

inline hnswlib::SpaceInterface<float>* HnswFloatIndex::space_ptr() const {
    if (metric_ == HnswMetricKind::L2) return l2_space_.get();
    return ip_space_.get();
}

inline void HnswFloatIndex::build(const float* base, size_t n,
                                  const HnswIndexConfig& cfg) {
    std::vector<uint32_t> labels(n);
    for (size_t i = 0; i < n; ++i) labels[i] = static_cast<uint32_t>(i);
    build_with_labels(base, labels.empty() ? nullptr : labels.data(), n, cfg);
}

inline void HnswFloatIndex::build_with_labels(const float* base,
                                              const uint32_t* labels,
                                              size_t n,
                                              const HnswIndexConfig& cfg) {
    if (dim_ == 0) throw std::runtime_error("HNSW dimension is zero");
    if (base == nullptr && n > 0) throw std::runtime_error("HNSW base is null");
    if (labels == nullptr && n > 0) {
        throw std::runtime_error("HNSW labels are null");
    }
    init_space();
    index_.reset(new hnswlib::HierarchicalNSW<float>(
        space_ptr(), n, cfg.M, cfg.ef_construction, cfg.random_seed));
    index_->setEf(cfg.ef_search);
    if (n == 0) return;

    const bool use_openmp =
        cfg.build_mode == HnswBuildMode::OpenMP && cfg.build_threads > 1;
    if (!use_openmp || n == 1) {
        for (size_t i = 0; i < n; ++i) {
            index_->addPoint(base + i * dim_, labels[i]);
        }
        return;
    }

    // Establish a deterministic entry point before parallel insertion.
    index_->addPoint(base, labels[0]);
    omp_set_num_threads(std::max(1, cfg.build_threads));
    const int chunk =
        static_cast<int>(std::max<size_t>(1, cfg.build_chunk_size));
    #pragma omp parallel for schedule(dynamic, chunk)
    for (size_t i = 1; i < n; ++i) {
        index_->addPoint(base + i * dim_, labels[i]);
    }
}

inline void HnswFloatIndex::load(const std::string& index_path,
                                 size_t ef_search) {
    if (dim_ == 0) throw std::runtime_error("HNSW dimension is zero");
    init_space();
    index_.reset(new hnswlib::HierarchicalNSW<float>(space_ptr(), index_path));
    if (ef_search > 0) index_->setEf(ef_search);
}

inline void HnswFloatIndex::save(const std::string& index_path) const {
    if (index_.get() == nullptr) throw std::runtime_error("HNSW index is empty");
    index_->saveIndex(index_path);
}

inline void HnswFloatIndex::set_ef(size_t ef_search) {
    if (index_.get() != nullptr && ef_search > 0) index_->setEf(ef_search);
}

inline std::priority_queue<HnswResultPair> HnswFloatIndex::search(
    const float* query, size_t k) const {
    if (index_.get() == nullptr || k == 0) {
        return std::priority_queue<HnswResultPair>();
    }
    return hnsw_convert_queue(index_->searchKnn(query, k));
}

inline std::vector<hnswlib::tableint> HnswFloatIndex::select_multi_entry_points(
    const float* query, const HnswMultiEntrySearchConfig& cfg) const {
    std::vector<hnswlib::tableint> entries;
    if (index_.get() == nullptr || index_->getCurrentElementCount() == 0) {
        return entries;
    }

    const hnswlib::tableint entry = index_->enterpoint_node_;
    if (static_cast<int>(entry) < 0) return entries;
    entries.push_back(entry);

    const size_t beam_width =
        std::max<size_t>(1, std::max(cfg.entry_beam, cfg.max_entries));
    const size_t n = index_->getCurrentElementCount();

    for (int level = index_->maxlevel_; level > 0; --level) {
        std::vector<hnswlib::tableint> candidates;
        candidates.reserve(entries.size() * (index_->M_ + 1));
        std::vector<unsigned char> seen(n, 0);

        for (size_t i = 0; i < entries.size(); ++i) {
            const hnswlib::tableint id = entries[i];
            if (id >= n || seen[id]) continue;
            seen[id] = 1;
            candidates.push_back(id);

            std::vector<hnswlib::tableint> neighbors =
                index_->getConnectionsWithLock(id, level);
            for (size_t j = 0; j < neighbors.size(); ++j) {
                const hnswlib::tableint neighbor = neighbors[j];
                if (neighbor >= n || seen[neighbor]) continue;
                seen[neighbor] = 1;
                candidates.push_back(neighbor);
            }
        }

        std::vector<std::pair<float, hnswlib::tableint>> scored;
        scored.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            const hnswlib::tableint id = candidates[i];
            const float dist = index_->fstdistfunc_(
                query, index_->getDataByInternalId(id), index_->dist_func_param_);
            scored.push_back(std::make_pair(dist, id));
        }
        std::sort(scored.begin(), scored.end());

        entries.clear();
        const size_t keep = std::min(beam_width, scored.size());
        for (size_t i = 0; i < keep; ++i) entries.push_back(scored[i].second);
        if (entries.empty()) entries.push_back(entry);
    }

    std::vector<std::pair<float, hnswlib::tableint>> scored;
    scored.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const hnswlib::tableint id = entries[i];
        const float dist = index_->fstdistfunc_(
            query, index_->getDataByInternalId(id), index_->dist_func_param_);
        scored.push_back(std::make_pair(dist, id));
    }
    std::sort(scored.begin(), scored.end());

    entries.clear();
    const size_t keep = std::min(std::max<size_t>(1, cfg.max_entries),
                                 scored.size());
    for (size_t i = 0; i < keep; ++i) entries.push_back(scored[i].second);
    if (entries.empty()) entries.push_back(entry);
    return entries;
}

inline std::priority_queue<HnswResultPair> HnswFloatIndex::search_multi_entry(
    const float* query, size_t k, const HnswMultiEntrySearchConfig& cfg,
    HnswSearchStats* stats) const {
    std::priority_queue<HnswResultPair> merged;
    if (index_.get() == nullptr || k == 0) return merged;

    const std::vector<hnswlib::tableint> entries =
        select_multi_entry_points(query, cfg);
    if (entries.empty()) return merged;

    const size_t ef =
        std::max(k, cfg.ef_per_entry > 0 ? cfg.ef_per_entry : index_->ef_);
    std::vector<std::priority_queue<
        std::pair<float, hnswlib::tableint>,
        std::vector<std::pair<float, hnswlib::tableint>>,
        hnswlib::HierarchicalNSW<float>::CompareByFirst>> local_candidates(
            entries.size());

    const int n_threads =
        cfg.parallel_base_layer
            ? std::min<int>(std::max(1, cfg.entry_search_threads),
                            static_cast<int>(entries.size()))
            : 1;

    if (n_threads <= 1) {
        for (size_t i = 0; i < entries.size(); ++i) {
            if (index_->num_deleted_.load() == 0) {
                local_candidates[i] =
                    index_->searchBaseLayerST<true>(entries[i], query, ef);
            } else {
                local_candidates[i] =
                    index_->searchBaseLayerST<false>(entries[i], query, ef);
            }
        }
    } else {
        omp_set_num_threads(n_threads);
        #pragma omp parallel
        {
            if (cfg.dynamic_schedule) {
                #pragma omp for schedule(dynamic, 1)
                for (size_t i = 0; i < entries.size(); ++i) {
                    if (index_->num_deleted_.load() == 0) {
                        local_candidates[i] =
                            index_->searchBaseLayerST<true>(entries[i], query, ef);
                    } else {
                        local_candidates[i] =
                            index_->searchBaseLayerST<false>(entries[i], query, ef);
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (size_t i = 0; i < entries.size(); ++i) {
                    if (index_->num_deleted_.load() == 0) {
                        local_candidates[i] =
                            index_->searchBaseLayerST<true>(entries[i], query, ef);
                    } else {
                        local_candidates[i] =
                            index_->searchBaseLayerST<false>(entries[i], query, ef);
                    }
                }
            }
        }
    }

    std::set<uint32_t> seen_labels;
    for (size_t i = 0; i < local_candidates.size(); ++i) {
        while (!local_candidates[i].empty()) {
            const std::pair<float, hnswlib::tableint> item =
                local_candidates[i].top();
            local_candidates[i].pop();
            const uint32_t label =
                static_cast<uint32_t>(index_->getExternalLabel(item.second));
            if (!seen_labels.insert(label).second) continue;
            hnsw_bounded_result_push(merged, k,
                                     HnswResultPair(item.first, label));
        }
    }

    if (stats != nullptr) {
        ++stats->queries;
        stats->result_items += merged.size();
    }
    return merged;
}

inline std::vector<std::priority_queue<HnswResultPair>>
HnswFloatIndex::search_batch_omp(const float* queries, size_t num_queries,
                                 size_t k, const HnswIndexConfig& cfg,
                                 HnswSearchStats* aggregate_stats) const {
    std::vector<std::priority_queue<HnswResultPair>> results(num_queries);
    if (aggregate_stats != nullptr) aggregate_stats->clear();
    if (num_queries == 0 || index_.get() == nullptr || k == 0) return results;

    const int n_threads = std::max(1, cfg.search_threads);
    if (n_threads == 1) {
        HnswSearchStats local_stats;
        for (size_t qi = 0; qi < num_queries; ++qi) {
            results[qi] = search(queries + qi * dim_, k);
            ++local_stats.queries;
            local_stats.result_items += results[qi].size();
        }
        if (aggregate_stats != nullptr) aggregate_stats->add(local_stats);
        return results;
    }

    std::vector<HnswSearchStats> stats_by_thread(static_cast<size_t>(n_threads));
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        HnswSearchStats& local_stats = stats_by_thread[static_cast<size_t>(tid)];

        if (cfg.dynamic_schedule) {
            #pragma omp for schedule(dynamic, 1)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                results[qi] = search(queries + qi * dim_, k);
                ++local_stats.queries;
                local_stats.result_items += results[qi].size();
            }
        } else {
            #pragma omp for schedule(static)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                results[qi] = search(queries + qi * dim_, k);
                ++local_stats.queries;
                local_stats.result_items += results[qi].size();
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

inline std::vector<std::priority_queue<HnswResultPair>>
HnswFloatIndex::search_batch_multi_entry_omp(
    const float* queries, size_t num_queries, size_t k,
    const HnswIndexConfig& batch_cfg,
    const HnswMultiEntrySearchConfig& entry_cfg,
    HnswSearchStats* aggregate_stats) const {
    std::vector<std::priority_queue<HnswResultPair>> results(num_queries);
    if (aggregate_stats != nullptr) aggregate_stats->clear();
    if (num_queries == 0 || index_.get() == nullptr || k == 0) return results;

    const int n_threads = std::max(1, batch_cfg.search_threads);
    if (n_threads == 1) {
        HnswSearchStats local_stats;
        for (size_t qi = 0; qi < num_queries; ++qi) {
            results[qi] =
                search_multi_entry(queries + qi * dim_, k, entry_cfg,
                                   &local_stats);
        }
        if (aggregate_stats != nullptr) aggregate_stats->add(local_stats);
        return results;
    }

    std::vector<HnswSearchStats> stats_by_thread(static_cast<size_t>(n_threads));
    HnswMultiEntrySearchConfig inner_entry_cfg = entry_cfg;
    inner_entry_cfg.parallel_base_layer = false;

    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        HnswSearchStats& local_stats = stats_by_thread[static_cast<size_t>(tid)];

        if (batch_cfg.dynamic_schedule) {
            #pragma omp for schedule(dynamic, 1)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                results[qi] =
                    search_multi_entry(queries + qi * dim_, k, inner_entry_cfg,
                                       &local_stats);
            }
        } else {
            #pragma omp for schedule(static)
            for (size_t qi = 0; qi < num_queries; ++qi) {
                results[qi] =
                    search_multi_entry(queries + qi * dim_, k, inner_entry_cfg,
                                       &local_stats);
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

inline bool HnswFloatIndex::empty() const {
    return index_.get() == nullptr || index_->getCurrentElementCount() == 0;
}

inline size_t HnswFloatIndex::dim() const {
    return dim_;
}

inline size_t HnswFloatIndex::size() const {
    if (index_.get() == nullptr) return 0;
    return index_->getCurrentElementCount();
}

inline HnswMetricKind HnswFloatIndex::metric() const {
    return metric_;
}

inline const hnswlib::HierarchicalNSW<float>* HnswFloatIndex::raw_index() const {
    return index_.get();
}


// ============================================================================
// MPI interfaces for Flat HNSW / Batch HNSW / Multi-entry HNSW
//
// This section intentionally does not use OpenMP batch interfaces.
// MPI policy:
//   - Flat / Batch: query-parallel, each rank searches a query range.
//   - Multi-entry: query-parallel, each rank performs local multi-entry search.
//   - Flat build: root-rank builds and saves a cached global HNSW index.
// ============================================================================

inline HnswIndexConfig hnsw_mpi_force_local_serial(HnswIndexConfig cfg) {
    cfg.build_threads = 1;
    cfg.search_threads = 1;
    cfg.build_mode = HnswBuildMode::Sequential;
    return cfg;
}

inline HnswMultiEntrySearchConfig hnsw_mpi_force_local_serial(
    HnswMultiEntrySearchConfig cfg) {
    cfg.entry_search_threads = 1;
    cfg.parallel_base_layer = false;
    cfg.dynamic_schedule = false;
    return cfg;
}

inline HnswMpiSummary hnsw_mpi_build_flat_index_root(
    const HnswAnnData& data,
    const std::string& index_path,
    const HnswIndexConfig& input_cfg,
    const HnswMpiContext& mpi) {
    HnswLocalEval local;

    if (mpi.rank == 0) {
        if (data.base == nullptr || data.base_number == 0 || data.vecdim == 0) {
            std::cerr << "[hnsw_mpi_build_flat_index_root] invalid base data\n";
            MPI_Abort(MPI_COMM_WORLD, 2);
        }

        HnswIndexConfig cfg = hnsw_mpi_force_local_serial(input_cfg);
        HnswFloatIndex index(data.vecdim, cfg.metric);

        const double begin = hnsw_get_time_sec();
        index.build(data.base, data.base_number, cfg);
        const double end = hnsw_get_time_sec();

        hnsw_ensure_dir_for_file(index_path);
        index.save(index_path);

        std::ifstream check_index(index_path.c_str(),
                                  std::ios::binary | std::ios::ate);
        if (!check_index.is_open() || check_index.tellg() <= 0) {
            std::cerr << "[hnsw_mpi_build_flat_index_root] ERROR: failed to save "
                      << index_path << "\n";
            MPI_Abort(MPI_COMM_WORLD, 3);
        }

        local.build_sec = end - begin;

        std::cout << "Build flat HNSW MPI-root"
                  << ": metric=" << hnsw_metric_name(cfg.metric)
                  << ", M=" << cfg.M
                  << ", efConstruction=" << cfg.ef_construction
                  << ", efSearch=" << cfg.ef_search
                  << ", index=" << index_path << "\n";
        std::cout << "Build time: " << std::fixed << std::setprecision(3)
                  << local.build_sec << " s\n";
        std::cout << "saved index to " << index_path << "\n";
    }

    MPI_Barrier(MPI_COMM_WORLD);
    return hnsw_reduce_local_eval(local, mpi);
}

inline HnswMpiSummary hnsw_mpi_search_flat_query_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    const std::string& index_path,
    size_t eval_queries,
    size_t k,
    const HnswIndexConfig& input_cfg,
    const HnswMpiContext& mpi) {
    HnswIndexConfig cfg = hnsw_mpi_force_local_serial(input_cfg);

    size_t local_begin = 0;
    size_t local_end = 0;
    hnsw_make_range(eval_queries, mpi.world_size, mpi.rank,
                    local_begin, local_end);

    HnswFloatIndex index(data.vecdim, cfg.metric);
    index.load(index_path, cfg.ef_search);

    MPI_Barrier(MPI_COMM_WORLD);

    HnswLocalEval local;
    local.queries = static_cast<unsigned long long>(local_end - local_begin);

    const double begin = hnsw_get_time_sec();

    for (size_t qi = local_begin; qi < local_end; ++qi) {
        std::priority_queue<HnswResultPair> result =
            index.search(data.test_query + qi * data.vecdim, k);

        local.recall_sum += hnsw_compute_recall_from_priority_queue(
            result, gt_sets[qi], k);
        local.result_items += static_cast<unsigned long long>(result.size());
    }

    const double end = hnsw_get_time_sec();
    local.elapsed_sec = end - begin;

    return hnsw_reduce_local_eval(local, mpi);
}

inline HnswMpiSummary hnsw_mpi_search_batch_query_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    const std::string& index_path,
    size_t eval_queries,
    size_t k,
    const HnswIndexConfig& input_cfg,
    const HnswMpiContext& mpi) {
    // Batch HNSW in the MPI driver means query-parallel batch execution.
    // It deliberately calls serial single-query HNSW inside each rank.
    return hnsw_mpi_search_flat_query_parallel(
        data, gt_sets, index_path, eval_queries, k, input_cfg, mpi);
}

inline HnswMpiSummary hnsw_mpi_search_multi_entry_query_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    const std::string& index_path,
    size_t eval_queries,
    size_t k,
    const HnswIndexConfig& input_hnsw_cfg,
    const HnswMultiEntrySearchConfig& input_mentry_cfg,
    const HnswMpiContext& mpi) {
    HnswIndexConfig hnsw_cfg = hnsw_mpi_force_local_serial(input_hnsw_cfg);
    HnswMultiEntrySearchConfig mentry_cfg =
        hnsw_mpi_force_local_serial(input_mentry_cfg);

    size_t local_begin = 0;
    size_t local_end = 0;
    hnsw_make_range(eval_queries, mpi.world_size, mpi.rank,
                    local_begin, local_end);

    HnswFloatIndex index(data.vecdim, hnsw_cfg.metric);
    index.load(index_path, hnsw_cfg.ef_search);

    MPI_Barrier(MPI_COMM_WORLD);

    HnswLocalEval local;
    local.queries = static_cast<unsigned long long>(local_end - local_begin);

    HnswSearchStats stats;

    const double begin = hnsw_get_time_sec();

    for (size_t qi = local_begin; qi < local_end; ++qi) {
        std::priority_queue<HnswResultPair> result =
            index.search_multi_entry(data.test_query + qi * data.vecdim,
                                     k, mentry_cfg, &stats);

        local.recall_sum += hnsw_compute_recall_from_priority_queue(
            result, gt_sets[qi], k);
        local.result_items += static_cast<unsigned long long>(result.size());
    }

    const double end = hnsw_get_time_sec();
    local.elapsed_sec = end - begin;

    return hnsw_reduce_local_eval(local, mpi);
}

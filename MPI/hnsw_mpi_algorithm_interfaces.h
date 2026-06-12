#pragma once

#include <set>
#include <string>
#include <vector>

#include "hnsw_mpi_benchmark_utils.h"
#include "hnsw_optimized_search.h"
#include "hnsw_ensemble.h"
#include "hnsw_light_partition.h"
#include "hnsw_ivf_hybrid.h"
#include "hnsw_ivf_coarse.h"

// ============================================================================
// 这些是 MPI 版本算法层接口。
// 当前 test_hnsw_mpi.cc 会假定这些接口已经在对应头文件中实现。
// 后续按顺序补：
//   1. hnsw_optimized_search.h: multi-entry query-parallel
//   2. hnsw_ensemble.h: index-parallel
//   3. hnsw_light_partition.h: partition-parallel
//   4. hnsw_ivf_hybrid.h: cluster-parallel
// ============================================================================

// ------------------------------
// Multi-entry HNSW
// MPI 路线：query-parallel。
// 每个 rank 搜自己的 query 区间；多入口搜索与候选合并在 rank 内本地完成。
// ------------------------------
HnswMpiSummary hnsw_mpi_search_multi_entry_query_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    const std::string& index_path,
    size_t eval_queries,
    size_t k,
    const HnswIndexConfig& hnsw_cfg,
    const HnswMultiEntrySearchConfig& mentry_cfg,
    const HnswMpiContext& mpi);

// ------------------------------
// HNSW Ensemble
// MPI 路线：index-parallel。
// rank 按 ensemble index id 划分；每个 rank 构建/搜索自己负责的图；
// 每个 query 的 local top-k 候选通过 MPI 合并得到 global top-k。
// ------------------------------
HnswMpiSummary hnsw_mpi_build_search_ensemble_index_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    size_t eval_queries,
    size_t k,
    const HnswEnsembleConfig& ensemble_cfg,
    const std::string& index_dir,
    const HnswMpiContext& mpi);

// ------------------------------
// Light Partition + HNSW
// MPI 路线：partition-parallel。
// rank 按 partition id 划分；每个 rank 构建/保存/加载自己负责的 local HNSW；
// 查询时只搜索本 rank 拥有且被 probe 的 partitions，最后合并候选。
// ------------------------------
HnswMpiSummary hnsw_mpi_build_search_light_partition_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    size_t eval_queries,
    size_t k,
    const HnswLightPartitionConfig& light_cfg,
    const std::string& index_dir,
    const HnswMpiContext& mpi);

// ------------------------------
// IVF + HNSW Hybrid
// MPI 路线：cluster/list-parallel。
// rank0 训练或加载 IVF metadata；rank 按 cluster id 划分并构建 local HNSW；
// 查询时每个 rank 只搜索自己拥有且被 nprobe 选中的 clusters，最后合并候选。
// ------------------------------
HnswMpiSummary hnsw_mpi_build_search_hybrid_cluster_parallel(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    size_t eval_queries,
    size_t k,
    const HnswIvfHybridConfig& hybrid_cfg,
    const std::string& index_dir,
    const HnswMpiContext& mpi);

// ------------------------------
// Optional sanity check: HNSW-routed IVF
// MPI 路线待定，当前不是主实验。
// ------------------------------
HnswMpiSummary hnsw_mpi_build_search_coarse_todo(
    const HnswAnnData& data,
    const std::vector<std::set<uint32_t>>& gt_sets,
    size_t eval_queries,
    size_t k,
    const HnswCoarseIvfConfig& coarse_cfg,
    const std::string& index_dir,
    const HnswMpiContext& mpi);

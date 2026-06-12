#pragma once

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

#include "ivf_test_utils.h"
#include "thread/IVF_simd.h"

struct IvfBaseShard {
    size_t dim;
    size_t global_base_count;
    size_t global_id_begin;
    std::vector<float> base;

    IvfBaseShard() : dim(0), global_base_count(0), global_id_begin(0) {}
};

inline void scatter_base_by_id_range(const float* full_base,
                                     size_t base_count,
                                     size_t dim,
                                     IvfBaseShard& shard,
                                     int root,
                                     MPI_Comm comm) {
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &world_size);

    size_t wire_base_count = (rank == root) ? base_count : 0;
    size_t wire_dim = (rank == root) ? dim : 0;
    mpi_bcast_size_value(wire_base_count, root, comm);
    mpi_bcast_size_value(wire_dim, root, comm);

    shard.dim = wire_dim;
    shard.global_base_count = wire_base_count;

    size_t local_begin = 0;
    size_t local_end = 0;
    make_query_partition(wire_base_count, world_size, rank, local_begin,
                         local_end);
    shard.global_id_begin = local_begin;

    const size_t local_count = local_end - local_begin;
    if (rank == root) {
        for (int r = 0; r < world_size; ++r) {
            size_t rank_begin = 0;
            size_t rank_end = 0;
            make_query_partition(wire_base_count, world_size, r, rank_begin,
                                 rank_end);
            const size_t rank_count = rank_end - rank_begin;
            if (r == root) {
                shard.base.assign(full_base + rank_begin * wire_dim,
                                  full_base + rank_end * wire_dim);
                continue;
            }

            const unsigned long long count =
                static_cast<unsigned long long>(rank_count * wire_dim);
            MPI_Send(&count, 1, MPI_UNSIGNED_LONG_LONG, r, 1000, comm);
            if (count > 0) {
                MPI_Send(full_base + rank_begin * wire_dim,
                         static_cast<int>(count), MPI_FLOAT, r, 1001, comm);
            }
        }
    } else {
        unsigned long long count = 0;
        MPI_Recv(&count, 1, MPI_UNSIGNED_LONG_LONG, root, 1000, comm,
                 MPI_STATUS_IGNORE);
        shard.base.resize(static_cast<size_t>(count));
        if (count > 0) {
            MPI_Recv(shard.base.data(), static_cast<int>(count), MPI_FLOAT,
                     root, 1001, comm, MPI_STATUS_IGNORE);
        }
    }

    if (shard.base.size() != local_count * wire_dim) {
        MPI_Abort(comm, 2);
    }
}

inline void add_global_id_offset(IVFDataSIMD& index, size_t global_id_begin) {
    for (size_t i = 0; i < index.rearranged_ids.size(); ++i) {
        index.rearranged_ids[i] += static_cast<uint32_t>(global_id_begin);
    }
}

inline size_t split_size_for_rank(size_t total, int world_size) {
    if (total == 0) return 0;
    const size_t split =
        (total + static_cast<size_t>(world_size) - 1) /
        static_cast<size_t>(world_size);
    return std::max<size_t>(1, split);
}

inline std::priority_queue<ScorePair> merge_score_pairs_to_top_k(
    const std::vector<ScorePair>& candidates, size_t k) {
    std::priority_queue<ScorePair> heap;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const ScorePair& item = candidates[i];
        if (item.second == std::numeric_limits<uint32_t>::max()) continue;
        if (heap.size() < k) {
            heap.push(item);
        } else if (item.first < heap.top().first) {
            heap.pop();
            heap.push(item);
        }
    }
    return heap;
}

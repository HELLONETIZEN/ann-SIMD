#pragma once

#include "ann_types.h"

#include <cstddef>

namespace ann {

constexpr int kMaxGpuK = 128;
constexpr int kMaxGpuNProbe = 64;

SearchResult gpu_flat_matrix_search(const float* base,
                                     const float* query,
                                     int nbase,
                                     int nquery,
                                     int dim,
                                     int k,
                                     int batch_size,
                                     bool profile_gpu = false);

SearchResult gpu_flat_cublas_topk_search(const float* base,
                                         const float* query,
                                         int nbase,
                                         int nquery,
                                         int dim,
                                         int k,
                                         int batch_size,
                                         bool profile_gpu = false);

SearchResult gpu_flat_streaming_topk_search(const float* base,
                                             const float* query,
                                             int nbase,
                                             int nquery,
                                             int dim,
                                             int k,
                                             int threads_per_query,
                                             bool profile_gpu = false);

IVFIndex build_ivf_cpu_ip(const float* base,
                          int nbase,
                          int dim,
                          int nlist,
                          int kmeans_iters);

SearchResult gpu_ivf_grouped_search(const IVFIndex& index,
                                    const float* query,
                                    int nquery,
                                    int k,
                                    int nprobe,
                                    int threads_per_pair,
                                    bool profile_gpu = false);

IVFPQIndex build_ivfpq_cpu_ip(const float* base,
                              int nbase,
                              int dim,
                              int nlist,
                              int coarse_iters,
                              int pq_m,
                              int pq_ks,
                              int pq_iters,
                              int pq_train_size);

SearchResult gpu_ivfpq_search(const IVFPQIndex& index,
                              const float* query,
                              int nquery,
                              int k,
                              int nprobe,
                              int threads_per_pair,
                              bool profile_gpu = false);

}  // namespace ann

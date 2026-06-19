#include "gpu_search.cuh"

#include "cuda_utils.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ann {
namespace {

const char* cublas_status_name(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:
            return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:
            return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:
            return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:
            return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:
            return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:
            return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED:
            return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:
            return "CUBLAS_STATUS_INTERNAL_ERROR";
        default:
            return "CUBLAS_STATUS_UNKNOWN";
    }
}

void cublas_check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cublas_status_name(status));
    }
}

class CublasHandle {
public:
    CublasHandle() {
        cublas_check(cublasCreate(&handle_), "cublasCreate");
    }

    ~CublasHandle() {
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    cublasHandle_t get() const {
        return handle_;
    }

private:
    cublasHandle_t handle_ = nullptr;
};

class CudaEventTimer {
public:
    explicit CudaEventTimer(bool enabled) : enabled_(enabled) {
        if (enabled_) {
            ANN_CUDA_CHECK(cudaEventCreate(&start_));
            ANN_CUDA_CHECK(cudaEventCreate(&stop_));
        }
    }

    ~CudaEventTimer() {
        if (enabled_) {
            cudaEventDestroy(start_);
            cudaEventDestroy(stop_);
        }
    }

    template <typename Fn>
    float measure(Fn&& fn) {
        if (!enabled_) {
            fn();
            return 0.0f;
        }
        ANN_CUDA_CHECK(cudaEventRecord(start_));
        fn();
        ANN_CUDA_CHECK(cudaEventRecord(stop_));
        ANN_CUDA_CHECK(cudaEventSynchronize(stop_));
        ANN_CUDA_CHECK(cudaGetLastError());
        float elapsed_ms = 0.0f;
        ANN_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
        return elapsed_ms;
    }

private:
    bool enabled_ = false;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};

void finalize_gpu_timing(SearchResult& result) {
    auto& timing = result.gpu_timing;
    timing.gpu_total_ms =
        timing.h2d_ms + timing.stage1_ms + timing.stage2_ms + timing.d2h_ms;
}

__device__ void insert_topk_device(float dist,
                                   int id,
                                   float* topk_dist,
                                   int* topk_id,
                                   int k) {
    int worst = 0;
    float worst_dist = topk_dist[0];
    for (int i = 1; i < k; ++i) {
        if (topk_dist[i] > worst_dist) {
            worst_dist = topk_dist[i];
            worst = i;
        }
    }

    if (dist < worst_dist) {
        topk_dist[worst] = dist;
        topk_id[worst] = id;
    }
}

void insert_topk_host(float dist,
                      int id,
                      std::vector<float>& topk_dist,
                      std::vector<int>& topk_id,
                      int offset,
                      int k) {
    int worst = offset;
    float worst_dist = topk_dist[offset];
    for (int i = 1; i < k; ++i) {
        const int pos = offset + i;
        if (topk_dist[pos] > worst_dist) {
            worst_dist = topk_dist[pos];
            worst = pos;
        }
    }

    if (dist < worst_dist) {
        topk_dist[worst] = dist;
        topk_id[worst] = id;
    }
}

float dot_host(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    for (int d = 0; d < dim; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

float l2_host(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sum;
}

void normalize(float* vector, int dim) {
    double norm2 = 0.0;
    for (int d = 0; d < dim; ++d) {
        norm2 += static_cast<double>(vector[d]) * static_cast<double>(vector[d]);
    }
    const double norm = std::sqrt(norm2);
    if (norm <= 0.0) {
        return;
    }
    for (int d = 0; d < dim; ++d) {
        vector[d] = static_cast<float>(vector[d] / norm);
    }
}

void validate_k_nprobe(int k, int nprobe = 1) {
    if (k <= 0 || k > kMaxGpuK) {
        throw std::runtime_error("k must be in [1, 128] for the current GPU kernels");
    }
    if (nprobe <= 0 || nprobe > kMaxGpuNProbe) {
        throw std::runtime_error("nprobe must be in [1, 64] for the current GPU kernels");
    }
}

int clamp_threads_for_shared_topk(int requested_threads, int k) {
    int threads = std::max(32, std::min(256, requested_threads));
    constexpr std::size_t kConservativeSharedLimit = 96 * 1024;
    while (threads > 32 &&
           static_cast<std::size_t>(threads) * k * (sizeof(float) + sizeof(int)) >
               kConservativeSharedLimit) {
        threads /= 2;
    }
    if (static_cast<std::size_t>(threads) * k * (sizeof(float) + sizeof(int)) >
        kConservativeSharedLimit) {
        throw std::runtime_error("k is too large for the shared-memory top-k kernels");
    }
    return threads;
}

int nearest_l2_centroid_host(const float* vector,
                             const float* centroids,
                             int k,
                             int dim) {
    int best = 0;
    float best_dist = l2_host(vector, centroids, dim);
    for (int c = 1; c < k; ++c) {
        const float dist = l2_host(vector, centroids + static_cast<std::size_t>(c) * dim, dim);
        if (dist < best_dist) {
            best_dist = dist;
            best = c;
        }
    }
    return best;
}

std::vector<float> train_l2_kmeans_host(const float* data,
                                        int n,
                                        int dim,
                                        int k,
                                        int iters,
                                        uint32_t seed) {
    if (n <= 0 || dim <= 0 || k <= 0) {
        throw std::runtime_error("invalid kmeans dimensions");
    }
    k = std::min(k, n);
    iters = std::max(1, iters);

    std::vector<float> centroids(static_cast<std::size_t>(k) * dim, 0.0f);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    for (int c = 0; c < k; ++c) {
        std::memcpy(centroids.data() + static_cast<std::size_t>(c) * dim,
                    data + static_cast<std::size_t>(order[c]) * dim,
                    static_cast<std::size_t>(dim) * sizeof(float));
    }

    std::vector<int> assignments(n, -1);
    std::vector<float> sums(static_cast<std::size_t>(k) * dim);
    std::vector<int> counts(k);
    for (int iter = 0; iter < iters; ++iter) {
        bool changed = false;
        std::fill(sums.begin(), sums.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        for (int i = 0; i < n; ++i) {
            const int best = nearest_l2_centroid_host(
                data + static_cast<std::size_t>(i) * dim, centroids.data(), k, dim);
            if (assignments[i] != best) {
                assignments[i] = best;
                changed = true;
            }
            ++counts[best];
            for (int d = 0; d < dim; ++d) {
                sums[static_cast<std::size_t>(best) * dim + d] +=
                    data[static_cast<std::size_t>(i) * dim + d];
            }
        }

        for (int c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                const int src = order[(iter + c) % n];
                std::memcpy(centroids.data() + static_cast<std::size_t>(c) * dim,
                            data + static_cast<std::size_t>(src) * dim,
                            static_cast<std::size_t>(dim) * sizeof(float));
                continue;
            }
            const float inv = 1.0f / static_cast<float>(counts[c]);
            for (int d = 0; d < dim; ++d) {
                centroids[static_cast<std::size_t>(c) * dim + d] =
                    sums[static_cast<std::size_t>(c) * dim + d] * inv;
            }
        }

        if (!changed) {
            break;
        }
    }

    return centroids;
}

__global__ void ip_distance_matrix_kernel(const float* __restrict__ base,
                                          const float* __restrict__ query,
                                          float* __restrict__ distances,
                                          int nbase,
                                          int nquery,
                                          int dim) {
    const int base_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int query_id = blockIdx.y * blockDim.y + threadIdx.y;
    if (base_id >= nbase || query_id >= nquery) {
        return;
    }

    float dot = 0.0f;
    for (int d = 0; d < dim; ++d) {
        dot += base[base_id * dim + d] * query[query_id * dim + d];
    }
    distances[query_id * nbase + base_id] = 1.0f - dot;
}

__global__ void matrix_topk_kernel(const float* __restrict__ distances,
                                   int* __restrict__ out_ids,
                                   float* __restrict__ out_dists,
                                   int nbase,
                                   int nquery,
                                   int k) {
    const int query_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_id >= nquery) {
        return;
    }

    float topk_dist[kMaxGpuK];
    int topk_id[kMaxGpuK];
    for (int i = 0; i < k; ++i) {
        topk_dist[i] = FLT_MAX;
        topk_id[i] = -1;
    }

    const float* query_dist = distances + query_id * nbase;
    for (int base_id = 0; base_id < nbase; ++base_id) {
        insert_topk_device(query_dist[base_id], base_id, topk_dist, topk_id, k);
    }

    for (int i = 0; i < k; ++i) {
        out_dists[query_id * k + i] = topk_dist[i];
        out_ids[query_id * k + i] = topk_id[i];
    }
}

__global__ void flat_streaming_topk_kernel(const float* __restrict__ base,
                                           const float* __restrict__ query,
                                           int* __restrict__ out_ids,
                                           float* __restrict__ out_dists,
                                           int nbase,
                                           int nquery,
                                           int dim,
                                           int k) {
    extern __shared__ unsigned char shared_raw[];
    float* shared_dists = reinterpret_cast<float*>(shared_raw);
    int* shared_ids = reinterpret_cast<int*>(shared_dists + blockDim.x * k);

    const int query_id = blockIdx.x;
    if (query_id >= nquery) {
        return;
    }

    float local_dists[kMaxGpuK];
    int local_ids[kMaxGpuK];
    for (int i = 0; i < k; ++i) {
        local_dists[i] = FLT_MAX;
        local_ids[i] = -1;
    }

    const float* q = query + query_id * dim;
    for (int base_id = threadIdx.x; base_id < nbase; base_id += blockDim.x) {
        const float* b = base + base_id * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) {
            dot += b[d] * q[d];
        }
        insert_topk_device(1.0f - dot, base_id, local_dists, local_ids, k);
    }

    for (int i = 0; i < k; ++i) {
        const int pos = threadIdx.x * k + i;
        shared_dists[pos] = local_dists[i];
        shared_ids[pos] = local_ids[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float final_dists[kMaxGpuK];
        int final_ids[kMaxGpuK];
        for (int i = 0; i < k; ++i) {
            final_dists[i] = FLT_MAX;
            final_ids[i] = -1;
        }

        for (int t = 0; t < blockDim.x; ++t) {
            for (int i = 0; i < k; ++i) {
                const int pos = t * k + i;
                if (shared_ids[pos] >= 0) {
                    insert_topk_device(shared_dists[pos], shared_ids[pos],
                                       final_dists, final_ids, k);
                }
            }
        }

        for (int i = 0; i < k; ++i) {
            out_dists[query_id * k + i] = final_dists[i];
            out_ids[query_id * k + i] = final_ids[i];
        }
    }
}

__global__ void find_top_lists_kernel(const float* __restrict__ centroids,
                                      const float* __restrict__ query,
                                      int* __restrict__ query_lists,
                                      int nlist,
                                      int nquery,
                                      int dim,
                                      int nprobe) {
    const int query_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_id >= nquery) {
        return;
    }

    float best_dists[kMaxGpuNProbe];
    int best_lists[kMaxGpuNProbe];
    for (int i = 0; i < nprobe; ++i) {
        best_dists[i] = FLT_MAX;
        best_lists[i] = -1;
    }

    const float* q = query + query_id * dim;
    for (int list_id = 0; list_id < nlist; ++list_id) {
        const float* c = centroids + list_id * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) {
            dot += c[d] * q[d];
        }
        insert_topk_device(1.0f - dot, list_id, best_dists, best_lists, nprobe);
    }

    for (int i = 0; i < nprobe; ++i) {
        query_lists[query_id * nprobe + i] = best_lists[i];
    }
}

__global__ void ivf_pair_topk_kernel(const float* __restrict__ list_vectors,
                                     const int* __restrict__ list_ids,
                                     const int* __restrict__ list_offsets,
                                     const int* __restrict__ pair_lists,
                                     const int* __restrict__ pair_queries,
                                     const float* __restrict__ query,
                                     int* __restrict__ partial_ids,
                                     float* __restrict__ partial_dists,
                                     int npairs,
                                     int dim,
                                     int k) {
    extern __shared__ unsigned char shared_raw[];
    float* shared_dists = reinterpret_cast<float*>(shared_raw);
    int* shared_ids = reinterpret_cast<int*>(shared_dists + blockDim.x * k);

    const int pair_id = blockIdx.x;
    if (pair_id >= npairs) {
        return;
    }

    const int list_id = pair_lists[pair_id];
    const int query_id = pair_queries[pair_id];
    const int start = list_offsets[list_id];
    const int end = list_offsets[list_id + 1];
    const float* q = query + query_id * dim;

    float local_dists[kMaxGpuK];
    int local_ids[kMaxGpuK];
    for (int i = 0; i < k; ++i) {
        local_dists[i] = FLT_MAX;
        local_ids[i] = -1;
    }

    for (int pos = start + threadIdx.x; pos < end; pos += blockDim.x) {
        const float* v = list_vectors + pos * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) {
            dot += v[d] * q[d];
        }
        insert_topk_device(1.0f - dot, list_ids[pos], local_dists, local_ids, k);
    }

    for (int i = 0; i < k; ++i) {
        const int out = threadIdx.x * k + i;
        shared_dists[out] = local_dists[i];
        shared_ids[out] = local_ids[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float final_dists[kMaxGpuK];
        int final_ids[kMaxGpuK];
        for (int i = 0; i < k; ++i) {
            final_dists[i] = FLT_MAX;
            final_ids[i] = -1;
        }

        for (int t = 0; t < blockDim.x; ++t) {
            for (int i = 0; i < k; ++i) {
                const int in = t * k + i;
                if (shared_ids[in] >= 0) {
                    insert_topk_device(shared_dists[in], shared_ids[in],
                                       final_dists, final_ids, k);
                }
            }
        }

        for (int i = 0; i < k; ++i) {
            partial_dists[pair_id * k + i] = final_dists[i];
            partial_ids[pair_id * k + i] = final_ids[i];
        }
    }
}

__global__ void ivfpq_pair_topk_kernel(const float* __restrict__ centroids,
                                       const float* __restrict__ pq_codebooks,
                                       const unsigned char* __restrict__ pq_codes,
                                       const int* __restrict__ list_ids,
                                       const int* __restrict__ list_offsets,
                                       const int* __restrict__ pair_lists,
                                       const int* __restrict__ pair_queries,
                                       const float* __restrict__ query,
                                       int* __restrict__ partial_ids,
                                       float* __restrict__ partial_dists,
                                       int npairs,
                                       int dim,
                                       int M,
                                       int Ks,
                                       int sub_dim,
                                       int k) {
    extern __shared__ unsigned char shared_raw[];
    float* lut = reinterpret_cast<float*>(shared_raw);
    float* shared_dists = lut + M * Ks;
    int* shared_ids = reinterpret_cast<int*>(shared_dists + blockDim.x * k);

    const int pair_id = blockIdx.x;
    if (pair_id >= npairs) {
        return;
    }

    const int list_id = pair_lists[pair_id];
    const int query_id = pair_queries[pair_id];
    const float* q = query + query_id * dim;
    const float* centroid = centroids + list_id * dim;

    float centroid_dot = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        centroid_dot += q[d] * centroid[d];
    }
    shared_dists[threadIdx.x * k] = centroid_dot;
    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int t = 0; t < blockDim.x; ++t) {
            sum += shared_dists[t * k];
        }
        shared_dists[0] = sum;
    }
    __syncthreads();
    centroid_dot = shared_dists[0];

    for (int idx = threadIdx.x; idx < M * Ks; idx += blockDim.x) {
        const int m = idx / Ks;
        const int code_id = idx - m * Ks;
        const float* q_sub = q + m * sub_dim;
        const float* codeword =
            pq_codebooks + (static_cast<long long>(m) * Ks + code_id) * sub_dim;
        float code_dot = 0.0f;
        for (int d = 0; d < sub_dim; ++d) {
            code_dot += q_sub[d] * codeword[d];
        }
        lut[idx] = code_dot;
    }
    __syncthreads();

    float local_dists[kMaxGpuK];
    int local_ids[kMaxGpuK];
    for (int i = 0; i < k; ++i) {
        local_dists[i] = FLT_MAX;
        local_ids[i] = -1;
    }

    const int start = list_offsets[list_id];
    const int end = list_offsets[list_id + 1];
    for (int pos = start + threadIdx.x; pos < end; pos += blockDim.x) {
        const unsigned char* code = pq_codes + static_cast<long long>(pos) * M;
        float approx_dot = centroid_dot;
        for (int m = 0; m < M; ++m) {
            approx_dot += lut[m * Ks + static_cast<int>(code[m])];
        }
        insert_topk_device(1.0f - approx_dot, list_ids[pos], local_dists, local_ids, k);
    }

    for (int i = 0; i < k; ++i) {
        const int out = threadIdx.x * k + i;
        shared_dists[out] = local_dists[i];
        shared_ids[out] = local_ids[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float final_dists[kMaxGpuK];
        int final_ids[kMaxGpuK];
        for (int i = 0; i < k; ++i) {
            final_dists[i] = FLT_MAX;
            final_ids[i] = -1;
        }

        for (int t = 0; t < blockDim.x; ++t) {
            for (int i = 0; i < k; ++i) {
                const int in = t * k + i;
                if (shared_ids[in] >= 0) {
                    insert_topk_device(shared_dists[in], shared_ids[in],
                                       final_dists, final_ids, k);
                }
            }
        }

        for (int i = 0; i < k; ++i) {
            partial_dists[pair_id * k + i] = final_dists[i];
            partial_ids[pair_id * k + i] = final_ids[i];
        }
    }
}

}  // namespace

SearchResult gpu_flat_matrix_search(const float* base,
                                     const float* query,
                                     int nbase,
                                     int nquery,
                                     int dim,
                                     int k,
                                     int batch_size,
                                     bool profile_gpu) {
    validate_k_nprobe(k);
    batch_size = std::max(1, std::min(batch_size, nquery));

    SearchResult result;
    result.nquery = nquery;
    result.k = k;
    result.ids.assign(static_cast<std::size_t>(nquery) * k, -1);
    result.dists.assign(static_cast<std::size_t>(nquery) * k, FLT_MAX);
    result.gpu_timing.measured = profile_gpu;
    result.gpu_timing.stage1_name = "distance";
    result.gpu_timing.stage2_name = "topk";
    CudaEventTimer event_timer(profile_gpu);

    float* d_base = nullptr;
    ANN_CUDA_CHECK(cudaMalloc(&d_base, static_cast<std::size_t>(nbase) * dim * sizeof(float)));
    result.gpu_timing.h2d_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            d_base, base, static_cast<std::size_t>(nbase) * dim * sizeof(float),
            cudaMemcpyHostToDevice));
    });

    for (int start = 0; start < nquery; start += batch_size) {
        const int cur = std::min(batch_size, nquery - start);
        float* d_query = nullptr;
        float* d_dist = nullptr;
        int* d_ids = nullptr;
        float* d_out_dists = nullptr;

        ANN_CUDA_CHECK(cudaMalloc(&d_query, static_cast<std::size_t>(cur) * dim * sizeof(float)));
        ANN_CUDA_CHECK(cudaMalloc(&d_dist, static_cast<std::size_t>(cur) * nbase * sizeof(float)));
        ANN_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(cur) * k * sizeof(int)));
        ANN_CUDA_CHECK(cudaMalloc(&d_out_dists, static_cast<std::size_t>(cur) * k * sizeof(float)));

        result.gpu_timing.h2d_ms += event_timer.measure([&] {
            ANN_CUDA_CHECK(cudaMemcpy(
                d_query, query + static_cast<std::size_t>(start) * dim,
                static_cast<std::size_t>(cur) * dim * sizeof(float),
                cudaMemcpyHostToDevice));
        });

        dim3 block_dist(16, 16);
        dim3 grid_dist((nbase + block_dist.x - 1) / block_dist.x,
                       (cur + block_dist.y - 1) / block_dist.y);
        result.gpu_timing.stage1_ms += event_timer.measure([&] {
            ip_distance_matrix_kernel<<<grid_dist, block_dist>>>(
                d_base, d_query, d_dist, nbase, cur, dim);
        });

        const int topk_block = 128;
        const int topk_grid = (cur + topk_block - 1) / topk_block;
        result.gpu_timing.stage2_ms += event_timer.measure([&] {
            matrix_topk_kernel<<<topk_grid, topk_block>>>(
                d_dist, d_ids, d_out_dists, nbase, cur, k);
        });
        if (!profile_gpu) {
            cuda_synchronize_checked();
        }

        result.gpu_timing.d2h_ms += event_timer.measure([&] {
            ANN_CUDA_CHECK(cudaMemcpy(
                result.ids.data() + static_cast<std::size_t>(start) * k,
                d_ids, static_cast<std::size_t>(cur) * k * sizeof(int),
                cudaMemcpyDeviceToHost));
            ANN_CUDA_CHECK(cudaMemcpy(
                result.dists.data() + static_cast<std::size_t>(start) * k,
                d_out_dists, static_cast<std::size_t>(cur) * k * sizeof(float),
                cudaMemcpyDeviceToHost));
        });

        cudaFree(d_query);
        cudaFree(d_dist);
        cudaFree(d_ids);
        cudaFree(d_out_dists);
    }

    cudaFree(d_base);
    finalize_gpu_timing(result);
    return result;
}

SearchResult gpu_flat_cublas_topk_search(const float* base,
                                         const float* query,
                                         int nbase,
                                         int nquery,
                                         int dim,
                                         int k,
                                         int batch_size,
                                         bool profile_gpu) {
    validate_k_nprobe(k);
    batch_size = std::max(1, std::min(batch_size, nquery));

    SearchResult result;
    result.nquery = nquery;
    result.k = k;
    result.ids.assign(static_cast<std::size_t>(nquery) * k, -1);
    result.dists.assign(static_cast<std::size_t>(nquery) * k, FLT_MAX);
    result.gpu_timing.measured = profile_gpu;
    result.gpu_timing.stage1_name = "gemm";
    result.gpu_timing.stage2_name = "topk";
    CudaEventTimer event_timer(profile_gpu);

    float* d_base = nullptr;
    ANN_CUDA_CHECK(cudaMalloc(
        &d_base, static_cast<std::size_t>(nbase) * dim * sizeof(float)));
    result.gpu_timing.h2d_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            d_base, base, static_cast<std::size_t>(nbase) * dim * sizeof(float),
            cudaMemcpyHostToDevice));
    });

    CublasHandle handle;
    const float alpha = -1.0f;
    const float beta = 0.0f;

    for (int start = 0; start < nquery; start += batch_size) {
        const int cur = std::min(batch_size, nquery - start);
        float* d_query = nullptr;
        float* d_scores = nullptr;
        int* d_ids = nullptr;
        float* d_out_dists = nullptr;

        ANN_CUDA_CHECK(cudaMalloc(
            &d_query, static_cast<std::size_t>(cur) * dim * sizeof(float)));
        ANN_CUDA_CHECK(cudaMalloc(
            &d_scores, static_cast<std::size_t>(cur) * nbase * sizeof(float)));
        ANN_CUDA_CHECK(cudaMalloc(
            &d_ids, static_cast<std::size_t>(cur) * k * sizeof(int)));
        ANN_CUDA_CHECK(cudaMalloc(
            &d_out_dists, static_cast<std::size_t>(cur) * k * sizeof(float)));

        result.gpu_timing.h2d_ms += event_timer.measure([&] {
            ANN_CUDA_CHECK(cudaMemcpy(
                d_query, query + static_cast<std::size_t>(start) * dim,
                static_cast<std::size_t>(cur) * dim * sizeof(float),
                cudaMemcpyHostToDevice));
        });

        // Row-major Q * B^T is column-major B * Q^T in the same memory.
        // Store -dot so the existing minimum-distance Top-K kernel can be reused.
        result.gpu_timing.stage1_ms += event_timer.measure([&] {
            cublas_check(
                cublasSgemm(handle.get(),
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            nbase,
                            cur,
                            dim,
                            &alpha,
                            d_base,
                            dim,
                            d_query,
                            dim,
                            &beta,
                            d_scores,
                            nbase),
                "cublasSgemm");
        });

        const int topk_block = 128;
        const int topk_grid = (cur + topk_block - 1) / topk_block;
        result.gpu_timing.stage2_ms += event_timer.measure([&] {
            matrix_topk_kernel<<<topk_grid, topk_block>>>(
                d_scores, d_ids, d_out_dists, nbase, cur, k);
        });
        if (!profile_gpu) {
            cuda_synchronize_checked();
        }

        result.gpu_timing.d2h_ms += event_timer.measure([&] {
            ANN_CUDA_CHECK(cudaMemcpy(
                result.ids.data() + static_cast<std::size_t>(start) * k,
                d_ids, static_cast<std::size_t>(cur) * k * sizeof(int),
                cudaMemcpyDeviceToHost));
            ANN_CUDA_CHECK(cudaMemcpy(
                result.dists.data() + static_cast<std::size_t>(start) * k,
                d_out_dists, static_cast<std::size_t>(cur) * k * sizeof(float),
                cudaMemcpyDeviceToHost));
        });
        for (int i = 0; i < cur * k; ++i) {
            result.dists[static_cast<std::size_t>(start) * k + i] += 1.0f;
        }

        cudaFree(d_query);
        cudaFree(d_scores);
        cudaFree(d_ids);
        cudaFree(d_out_dists);
    }

    cudaFree(d_base);
    finalize_gpu_timing(result);
    return result;
}

SearchResult gpu_flat_streaming_topk_search(const float* base,
                                             const float* query,
                                             int nbase,
                                             int nquery,
                                             int dim,
                                             int k,
                                             int threads_per_query,
                                             bool profile_gpu) {
    validate_k_nprobe(k);
    threads_per_query = clamp_threads_for_shared_topk(threads_per_query, k);

    SearchResult result;
    result.nquery = nquery;
    result.k = k;
    result.ids.assign(static_cast<std::size_t>(nquery) * k, -1);
    result.dists.assign(static_cast<std::size_t>(nquery) * k, FLT_MAX);
    result.gpu_timing.measured = profile_gpu;
    result.gpu_timing.stage1_name = "streaming_topk";
    CudaEventTimer event_timer(profile_gpu);

    float* d_base = nullptr;
    float* d_query = nullptr;
    int* d_ids = nullptr;
    float* d_dists = nullptr;
    ANN_CUDA_CHECK(cudaMalloc(&d_base, static_cast<std::size_t>(nbase) * dim * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_query, static_cast<std::size_t>(nquery) * dim * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(nquery) * k * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_dists, static_cast<std::size_t>(nquery) * k * sizeof(float)));

    result.gpu_timing.h2d_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            d_base, base, static_cast<std::size_t>(nbase) * dim * sizeof(float),
            cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_query, query, static_cast<std::size_t>(nquery) * dim * sizeof(float),
            cudaMemcpyHostToDevice));
    });

    const std::size_t shared_bytes =
        static_cast<std::size_t>(threads_per_query) * k * (sizeof(float) + sizeof(int));
    result.gpu_timing.stage1_ms += event_timer.measure([&] {
        flat_streaming_topk_kernel<<<nquery, threads_per_query, shared_bytes>>>(
            d_base, d_query, d_ids, d_dists, nbase, nquery, dim, k);
    });
    if (!profile_gpu) {
        cuda_synchronize_checked();
    }

    result.gpu_timing.d2h_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            result.ids.data(), d_ids,
            static_cast<std::size_t>(nquery) * k * sizeof(int),
            cudaMemcpyDeviceToHost));
        ANN_CUDA_CHECK(cudaMemcpy(
            result.dists.data(), d_dists,
            static_cast<std::size_t>(nquery) * k * sizeof(float),
            cudaMemcpyDeviceToHost));
    });

    cudaFree(d_base);
    cudaFree(d_query);
    cudaFree(d_ids);
    cudaFree(d_dists);
    finalize_gpu_timing(result);
    return result;
}

IVFIndex build_ivf_cpu_ip(const float* base,
                          int nbase,
                          int dim,
                          int nlist,
                          int kmeans_iters) {
    if (nlist <= 0 || nlist > nbase) {
        throw std::runtime_error("nlist must be positive and <= nbase");
    }

    IVFIndex index;
    index.nlist = nlist;
    index.dim = dim;
    index.centroids.assign(static_cast<std::size_t>(nlist) * dim, 0.0f);

    for (int c = 0; c < nlist; ++c) {
        const int src = (static_cast<long long>(c) * 9973 + 17) % nbase;
        std::copy(base + static_cast<std::size_t>(src) * dim,
                  base + static_cast<std::size_t>(src + 1) * dim,
                  index.centroids.begin() + static_cast<std::size_t>(c) * dim);
        normalize(index.centroids.data() + static_cast<std::size_t>(c) * dim, dim);
    }

    std::vector<int> assignment(nbase, 0);
    kmeans_iters = std::max(1, kmeans_iters);
    for (int iter = 0; iter < kmeans_iters; ++iter) {
        for (int i = 0; i < nbase; ++i) {
            const float* v = base + static_cast<std::size_t>(i) * dim;
            int best = 0;
            float best_dot = dot_host(v, index.centroids.data(), dim);
            for (int c = 1; c < nlist; ++c) {
                const float cur_dot = dot_host(v, index.centroids.data() + static_cast<std::size_t>(c) * dim, dim);
                if (cur_dot > best_dot) {
                    best_dot = cur_dot;
                    best = c;
                }
            }
            assignment[i] = best;
        }

        std::vector<float> sums(static_cast<std::size_t>(nlist) * dim, 0.0f);
        std::vector<int> counts(nlist, 0);
        for (int i = 0; i < nbase; ++i) {
            const int c = assignment[i];
            ++counts[c];
            for (int d = 0; d < dim; ++d) {
                sums[static_cast<std::size_t>(c) * dim + d] += base[static_cast<std::size_t>(i) * dim + d];
            }
        }

        for (int c = 0; c < nlist; ++c) {
            if (counts[c] == 0) {
                continue;
            }
            for (int d = 0; d < dim; ++d) {
                index.centroids[static_cast<std::size_t>(c) * dim + d] =
                    sums[static_cast<std::size_t>(c) * dim + d] / counts[c];
            }
            normalize(index.centroids.data() + static_cast<std::size_t>(c) * dim, dim);
        }
    }

    std::vector<int> counts(nlist, 0);
    for (int id : assignment) {
        ++counts[id];
    }

    index.list_offsets.assign(nlist + 1, 0);
    for (int c = 0; c < nlist; ++c) {
        index.list_offsets[c + 1] = index.list_offsets[c] + counts[c];
    }

    index.list_ids.assign(nbase, -1);
    index.list_vectors.assign(static_cast<std::size_t>(nbase) * dim, 0.0f);
    std::vector<int> cursor = index.list_offsets;
    for (int i = 0; i < nbase; ++i) {
        const int c = assignment[i];
        const int pos = cursor[c]++;
        index.list_ids[pos] = i;
        std::copy(base + static_cast<std::size_t>(i) * dim,
                  base + static_cast<std::size_t>(i + 1) * dim,
                  index.list_vectors.begin() + static_cast<std::size_t>(pos) * dim);
    }

    return index;
}

SearchResult gpu_ivf_grouped_search(const IVFIndex& index,
                                    const float* query,
                                    int nquery,
                                    int k,
                                    int nprobe,
                                    int threads_per_pair,
                                    bool profile_gpu) {
    validate_k_nprobe(k, nprobe);
    if (nprobe > index.nlist) {
        nprobe = index.nlist;
    }
    threads_per_pair = clamp_threads_for_shared_topk(threads_per_pair, k);
    SearchResult result;
    result.nquery = nquery;
    result.k = k;
    result.ids.assign(static_cast<std::size_t>(nquery) * k, -1);
    result.dists.assign(static_cast<std::size_t>(nquery) * k, FLT_MAX);
    result.gpu_timing.measured = profile_gpu;
    result.gpu_timing.stage1_name = "centroid";
    result.gpu_timing.stage2_name = "list_scan";
    CudaEventTimer event_timer(profile_gpu);

    const int nbase = static_cast<int>(index.list_ids.size());
    float* d_centroids = nullptr;
    float* d_vectors = nullptr;
    float* d_query = nullptr;
    int* d_offsets = nullptr;
    int* d_list_ids = nullptr;
    int* d_query_lists = nullptr;

    ANN_CUDA_CHECK(cudaMalloc(&d_centroids, index.centroids.size() * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_vectors, index.list_vectors.size() * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_query, static_cast<std::size_t>(nquery) * index.dim * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_offsets, index.list_offsets.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_list_ids, index.list_ids.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_query_lists, static_cast<std::size_t>(nquery) * nprobe * sizeof(int)));

    result.gpu_timing.h2d_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            d_centroids, index.centroids.data(),
            index.centroids.size() * sizeof(float), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_vectors, index.list_vectors.data(),
            index.list_vectors.size() * sizeof(float), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_query, query,
            static_cast<std::size_t>(nquery) * index.dim * sizeof(float),
            cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_offsets, index.list_offsets.data(),
            index.list_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_list_ids, index.list_ids.data(),
            index.list_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    });

    const int centroid_block = 128;
    const int centroid_grid = (nquery + centroid_block - 1) / centroid_block;
    result.gpu_timing.stage1_ms += event_timer.measure([&] {
        find_top_lists_kernel<<<centroid_grid, centroid_block>>>(
            d_centroids, d_query, d_query_lists,
            index.nlist, nquery, index.dim, nprobe);
    });
    if (!profile_gpu) {
        cuda_synchronize_checked();
    }

    std::vector<int> h_query_lists(static_cast<std::size_t>(nquery) * nprobe);
    result.gpu_timing.d2h_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            h_query_lists.data(), d_query_lists,
            h_query_lists.size() * sizeof(int), cudaMemcpyDeviceToHost));
    });

    struct Pair {
        int list = 0;
        int query = 0;
    };
    std::vector<Pair> pairs;
    pairs.reserve(static_cast<std::size_t>(nquery) * nprobe);
    for (int q = 0; q < nquery; ++q) {
        for (int p = 0; p < nprobe; ++p) {
            const int list = h_query_lists[static_cast<std::size_t>(q) * nprobe + p];
            if (list >= 0) {
                pairs.push_back({list, q});
            }
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        if (a.list != b.list) {
            return a.list < b.list;
        }
        return a.query < b.query;
    });

    std::vector<int> h_pair_lists(pairs.size());
    std::vector<int> h_pair_queries(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        h_pair_lists[i] = pairs[i].list;
        h_pair_queries[i] = pairs[i].query;
    }

    int* d_pair_lists = nullptr;
    int* d_pair_queries = nullptr;
    int* d_partial_ids = nullptr;
    float* d_partial_dists = nullptr;
    ANN_CUDA_CHECK(cudaMalloc(&d_pair_lists, h_pair_lists.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_pair_queries, h_pair_queries.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_partial_ids, h_pair_lists.size() * k * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_partial_dists, h_pair_lists.size() * k * sizeof(float)));
    result.gpu_timing.h2d_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            d_pair_lists, h_pair_lists.data(),
            h_pair_lists.size() * sizeof(int), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_pair_queries, h_pair_queries.data(),
            h_pair_queries.size() * sizeof(int), cudaMemcpyHostToDevice));
    });

    const std::size_t shared_bytes =
        static_cast<std::size_t>(threads_per_pair) * k * (sizeof(float) + sizeof(int));
    result.gpu_timing.stage2_ms += event_timer.measure([&] {
        ivf_pair_topk_kernel<<<static_cast<int>(pairs.size()),
                               threads_per_pair, shared_bytes>>>(
            d_vectors, d_list_ids, d_offsets, d_pair_lists, d_pair_queries, d_query,
            d_partial_ids, d_partial_dists,
            static_cast<int>(pairs.size()), index.dim, k);
    });
    if (!profile_gpu) {
        cuda_synchronize_checked();
    }

    std::vector<int> h_partial_ids(h_pair_lists.size() * k);
    std::vector<float> h_partial_dists(h_pair_lists.size() * k);
    result.gpu_timing.d2h_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            h_partial_ids.data(), d_partial_ids,
            h_partial_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        ANN_CUDA_CHECK(cudaMemcpy(
            h_partial_dists.data(), d_partial_dists,
            h_partial_dists.size() * sizeof(float), cudaMemcpyDeviceToHost));
    });
    for (std::size_t pair_id = 0; pair_id < pairs.size(); ++pair_id) {
        const int q = pairs[pair_id].query;
        const int out_offset = q * k;
        for (int i = 0; i < k; ++i) {
            const int id = h_partial_ids[pair_id * k + i];
            if (id >= 0) {
                insert_topk_host(h_partial_dists[pair_id * k + i], id,
                                 result.dists, result.ids, out_offset, k);
            }
        }
    }

    cudaFree(d_centroids);
    cudaFree(d_vectors);
    cudaFree(d_query);
    cudaFree(d_offsets);
    cudaFree(d_list_ids);
    cudaFree(d_query_lists);
    cudaFree(d_pair_lists);
    cudaFree(d_pair_queries);
    cudaFree(d_partial_ids);
    cudaFree(d_partial_dists);

    (void)nbase;
    finalize_gpu_timing(result);
    return result;
}

IVFPQIndex build_ivfpq_cpu_ip(const float* base,
                              int nbase,
                              int dim,
                              int nlist,
                              int coarse_iters,
                              int pq_m,
                              int pq_ks,
                              int pq_iters,
                              int pq_train_size) {
    if (pq_m <= 0 || dim % pq_m != 0) {
        throw std::runtime_error("pq_m must be positive and divide dim");
    }
    if (pq_ks <= 1 || pq_ks > 256) {
        throw std::runtime_error("pq_ks must be in [2, 256] because codes are uint8_t");
    }

    IVFIndex coarse = build_ivf_cpu_ip(base, nbase, dim, nlist, coarse_iters);

    IVFPQIndex index;
    index.nlist = coarse.nlist;
    index.dim = dim;
    index.M = pq_m;
    index.Ks = pq_ks;
    index.sub_dim = dim / pq_m;
    index.centroids = std::move(coarse.centroids);
    index.list_offsets = std::move(coarse.list_offsets);
    index.list_ids = std::move(coarse.list_ids);

    std::vector<int> assignments(nbase, 0);
    for (int list = 0; list < index.nlist; ++list) {
        for (int pos = index.list_offsets[list]; pos < index.list_offsets[list + 1]; ++pos) {
            assignments[index.list_ids[pos]] = list;
        }
    }

    std::vector<float> residuals(static_cast<std::size_t>(nbase) * dim);
    for (int i = 0; i < nbase; ++i) {
        const int list = assignments[i];
        const float* centroid = index.centroids.data() + static_cast<std::size_t>(list) * dim;
        for (int d = 0; d < dim; ++d) {
            residuals[static_cast<std::size_t>(i) * dim + d] =
                base[static_cast<std::size_t>(i) * dim + d] - centroid[d];
        }
    }

    if (pq_train_size <= 0) {
        pq_train_size = pq_ks * 256;
    }
    pq_train_size = std::min(pq_train_size, nbase);
    if (pq_train_size < pq_ks) {
        throw std::runtime_error("pq_train_size must be >= pq_ks");
    }

    std::vector<int> perm(nbase);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);

    index.pq_codebooks.assign(
        static_cast<std::size_t>(index.M) * index.Ks * index.sub_dim, 0.0f);
    std::vector<float> sub_train(static_cast<std::size_t>(pq_train_size) * index.sub_dim);

    for (int m = 0; m < index.M; ++m) {
        for (int i = 0; i < pq_train_size; ++i) {
            const int src = perm[i];
            std::memcpy(sub_train.data() + static_cast<std::size_t>(i) * index.sub_dim,
                        residuals.data() + static_cast<std::size_t>(src) * dim + m * index.sub_dim,
                        static_cast<std::size_t>(index.sub_dim) * sizeof(float));
        }

        std::vector<float> sub_centroids = train_l2_kmeans_host(
            sub_train.data(), pq_train_size, index.sub_dim, index.Ks, pq_iters,
            static_cast<uint32_t>(1009 + m));
        std::memcpy(index.pq_codebooks.data() +
                        (static_cast<std::size_t>(m) * index.Ks) * index.sub_dim,
                    sub_centroids.data(),
                    static_cast<std::size_t>(index.Ks) * index.sub_dim * sizeof(float));
    }

    index.pq_codes.assign(static_cast<std::size_t>(nbase) * index.M, 0);
    for (int pos = 0; pos < nbase; ++pos) {
        const int original_id = index.list_ids[pos];
        const float* residual = residuals.data() + static_cast<std::size_t>(original_id) * dim;
        for (int m = 0; m < index.M; ++m) {
            const float* sub_residual = residual + m * index.sub_dim;
            const float* codebook =
                index.pq_codebooks.data() +
                (static_cast<std::size_t>(m) * index.Ks) * index.sub_dim;
            const int code = nearest_l2_centroid_host(
                sub_residual, codebook, index.Ks, index.sub_dim);
            index.pq_codes[static_cast<std::size_t>(pos) * index.M + m] =
                static_cast<uint8_t>(code);
        }
    }

    return index;
}

SearchResult gpu_ivfpq_search(const IVFPQIndex& index,
                              const float* query,
                              int nquery,
                              int k,
                              int nprobe,
                              int threads_per_pair,
                              bool profile_gpu) {
    validate_k_nprobe(k, nprobe);
    if (nprobe > index.nlist) {
        nprobe = index.nlist;
    }
    threads_per_pair = clamp_threads_for_shared_topk(threads_per_pair, k);
    SearchResult result;
    result.nquery = nquery;
    result.k = k;
    result.ids.assign(static_cast<std::size_t>(nquery) * k, -1);
    result.dists.assign(static_cast<std::size_t>(nquery) * k, FLT_MAX);
    result.gpu_timing.measured = profile_gpu;
    result.gpu_timing.stage1_name = "centroid";
    result.gpu_timing.stage2_name = "pq_scan";
    CudaEventTimer event_timer(profile_gpu);
    const std::size_t shared_bytes =
        static_cast<std::size_t>(index.M) * index.Ks * sizeof(float) +
        static_cast<std::size_t>(threads_per_pair) * k * (sizeof(float) + sizeof(int));
    int max_optin_shared = 0;
    ANN_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_optin_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    if (shared_bytes > static_cast<std::size_t>(max_optin_shared)) {
        throw std::runtime_error(
            "IVF-PQ shared memory exceeds the device opt-in limit");
    }
    if (shared_bytes > 48 * 1024) {
        ANN_CUDA_CHECK(cudaFuncSetAttribute(
            ivfpq_pair_topk_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
    }

    float* d_centroids = nullptr;
    float* d_codebooks = nullptr;
    float* d_query = nullptr;
    unsigned char* d_codes = nullptr;
    int* d_offsets = nullptr;
    int* d_list_ids = nullptr;
    int* d_query_lists = nullptr;

    ANN_CUDA_CHECK(cudaMalloc(&d_centroids, index.centroids.size() * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_codebooks, index.pq_codebooks.size() * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_query, static_cast<std::size_t>(nquery) * index.dim * sizeof(float)));
    ANN_CUDA_CHECK(cudaMalloc(&d_codes, index.pq_codes.size() * sizeof(uint8_t)));
    ANN_CUDA_CHECK(cudaMalloc(&d_offsets, index.list_offsets.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_list_ids, index.list_ids.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_query_lists, static_cast<std::size_t>(nquery) * nprobe * sizeof(int)));

    result.gpu_timing.h2d_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            d_centroids, index.centroids.data(),
            index.centroids.size() * sizeof(float), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_codebooks, index.pq_codebooks.data(),
            index.pq_codebooks.size() * sizeof(float), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_query, query,
            static_cast<std::size_t>(nquery) * index.dim * sizeof(float),
            cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_codes, index.pq_codes.data(),
            index.pq_codes.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_offsets, index.list_offsets.data(),
            index.list_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_list_ids, index.list_ids.data(),
            index.list_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    });

    const int centroid_block = 128;
    const int centroid_grid = (nquery + centroid_block - 1) / centroid_block;
    result.gpu_timing.stage1_ms += event_timer.measure([&] {
        find_top_lists_kernel<<<centroid_grid, centroid_block>>>(
            d_centroids, d_query, d_query_lists,
            index.nlist, nquery, index.dim, nprobe);
    });
    if (!profile_gpu) {
        cuda_synchronize_checked();
    }

    std::vector<int> h_query_lists(static_cast<std::size_t>(nquery) * nprobe);
    result.gpu_timing.d2h_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            h_query_lists.data(), d_query_lists,
            h_query_lists.size() * sizeof(int), cudaMemcpyDeviceToHost));
    });

    struct Pair {
        int list = 0;
        int query = 0;
    };
    std::vector<Pair> pairs;
    pairs.reserve(static_cast<std::size_t>(nquery) * nprobe);
    for (int q = 0; q < nquery; ++q) {
        for (int p = 0; p < nprobe; ++p) {
            const int list = h_query_lists[static_cast<std::size_t>(q) * nprobe + p];
            if (list >= 0) {
                pairs.push_back({list, q});
            }
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        if (a.list != b.list) {
            return a.list < b.list;
        }
        return a.query < b.query;
    });

    std::vector<int> h_pair_lists(pairs.size());
    std::vector<int> h_pair_queries(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        h_pair_lists[i] = pairs[i].list;
        h_pair_queries[i] = pairs[i].query;
    }

    int* d_pair_lists = nullptr;
    int* d_pair_queries = nullptr;
    int* d_partial_ids = nullptr;
    float* d_partial_dists = nullptr;
    ANN_CUDA_CHECK(cudaMalloc(&d_pair_lists, h_pair_lists.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_pair_queries, h_pair_queries.size() * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_partial_ids, h_pair_lists.size() * k * sizeof(int)));
    ANN_CUDA_CHECK(cudaMalloc(&d_partial_dists, h_pair_lists.size() * k * sizeof(float)));
    result.gpu_timing.h2d_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            d_pair_lists, h_pair_lists.data(),
            h_pair_lists.size() * sizeof(int), cudaMemcpyHostToDevice));
        ANN_CUDA_CHECK(cudaMemcpy(
            d_pair_queries, h_pair_queries.data(),
            h_pair_queries.size() * sizeof(int), cudaMemcpyHostToDevice));
    });

    result.gpu_timing.stage2_ms += event_timer.measure([&] {
        ivfpq_pair_topk_kernel<<<static_cast<int>(pairs.size()),
                                 threads_per_pair, shared_bytes>>>(
            d_centroids, d_codebooks, d_codes, d_list_ids, d_offsets,
            d_pair_lists, d_pair_queries, d_query, d_partial_ids, d_partial_dists,
            static_cast<int>(pairs.size()), index.dim,
            index.M, index.Ks, index.sub_dim, k);
    });
    if (!profile_gpu) {
        cuda_synchronize_checked();
    }

    std::vector<int> h_partial_ids(h_pair_lists.size() * k);
    std::vector<float> h_partial_dists(h_pair_lists.size() * k);
    result.gpu_timing.d2h_ms += event_timer.measure([&] {
        ANN_CUDA_CHECK(cudaMemcpy(
            h_partial_ids.data(), d_partial_ids,
            h_partial_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        ANN_CUDA_CHECK(cudaMemcpy(
            h_partial_dists.data(), d_partial_dists,
            h_partial_dists.size() * sizeof(float), cudaMemcpyDeviceToHost));
    });
    for (std::size_t pair_id = 0; pair_id < pairs.size(); ++pair_id) {
        const int q = pairs[pair_id].query;
        const int out_offset = q * k;
        for (int i = 0; i < k; ++i) {
            const int id = h_partial_ids[pair_id * k + i];
            if (id >= 0) {
                insert_topk_host(h_partial_dists[pair_id * k + i], id,
                                 result.dists, result.ids, out_offset, k);
            }
        }
    }

    cudaFree(d_centroids);
    cudaFree(d_codebooks);
    cudaFree(d_query);
    cudaFree(d_codes);
    cudaFree(d_offsets);
    cudaFree(d_list_ids);
    cudaFree(d_query_lists);
    cudaFree(d_pair_lists);
    cudaFree(d_pair_queries);
    cudaFree(d_partial_ids);
    cudaFree(d_partial_dists);

    finalize_gpu_timing(result);
    return result;
}

}  // namespace ann

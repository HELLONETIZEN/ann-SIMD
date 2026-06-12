#pragma once

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <vector>

#include "ivf_config.h"
#include "thread/IVF_simd.h"

struct IvfKMeansTrainingResult {
    std::vector<float> centroids;
    std::vector<int> assignments;
    std::vector<size_t> counts;
};

inline size_t kmeanspp_pick_weighted(const std::vector<float>& weights,
                                     double total_weight,
                                     std::mt19937& rng) {
    if (weights.empty()) return 0;
    if (total_weight <= 0.0 || !std::isfinite(total_weight)) {
        return static_cast<size_t>(rng() % weights.size());
    }

    std::uniform_real_distribution<double> dist(0.0, total_weight);
    double target = dist(rng);
    double prefix = 0.0;
    for (size_t i = 0; i < weights.size(); ++i) {
        prefix += weights[i];
        if (prefix >= target) return i;
    }
    return weights.size() - 1;
}

inline std::vector<float> init_kmeanspp_centroids_omp(
    const float* base, size_t n, size_t dim, size_t nlist, int n_threads) {
    n_threads = std::max(1, n_threads);
    std::vector<float> centroids(nlist * dim, 0.0f);
    if (n == 0 || nlist == 0 || dim == 0) return centroids;

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> first_dist(0, n - 1);
    size_t first = first_dist(rng);
    std::memcpy(centroids.data(), base + first * dim, dim * sizeof(float));

    std::vector<float> min_sq_dist(n, std::numeric_limits<float>::max());
    omp_set_num_threads(n_threads);

    for (size_t c = 1; c < nlist; ++c) {
        const float* last_centroid = &centroids[(c - 1) * dim];
        double total = 0.0;

        #pragma omp parallel for reduction(+:total) schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float d = l2_distance_simd(base + i * dim, last_centroid, dim);
            if (d < min_sq_dist[i]) min_sq_dist[i] = d;
            total += min_sq_dist[i];
        }

        size_t picked = kmeanspp_pick_weighted(min_sq_dist, total, rng);
        std::memcpy(&centroids[c * dim], base + picked * dim, dim * sizeof(float));
    }

    return centroids;
}

inline void assign_points_to_centroids_omp(
    const float* base, size_t n, size_t dim, const std::vector<float>& centroids,
    size_t nlist, std::vector<int>& assignments, std::vector<size_t>& counts,
    int n_threads) {
    n_threads = std::max(1, n_threads);
    assignments.assign(n, 0);
    counts.assign(nlist, 0);
    if (n == 0 || nlist == 0) return;

    omp_set_num_threads(n_threads);
    int actual_threads = std::max(1, n_threads);
    std::vector<std::vector<size_t>> thread_counts(
        static_cast<size_t>(actual_threads), std::vector<size_t>(nlist, 0));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::vector<size_t>& local_counts = thread_counts[static_cast<size_t>(tid)];

        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float min_dist = std::numeric_limits<float>::max();
            int best_c = 0;
            for (size_t c = 0; c < nlist; ++c) {
                float dist = l2_distance_simd(base + i * dim, &centroids[c * dim], dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_c = static_cast<int>(c);
                }
            }
            assignments[i] = best_c;
            ++local_counts[static_cast<size_t>(best_c)];
        }
    }

    for (int t = 0; t < actual_threads; ++t) {
        for (size_t c = 0; c < nlist; ++c) {
            counts[c] += thread_counts[static_cast<size_t>(t)][c];
        }
    }
}

inline IvfKMeansTrainingResult train_ivf_kmeanspp_omp(
    const float* base, size_t n, size_t dim, size_t nlist, size_t max_iter,
    int n_threads = 4) {
    n_threads = std::max(1, n_threads);
    IvfKMeansTrainingResult result;
    result.centroids = init_kmeanspp_centroids_omp(base, n, dim, nlist, n_threads);
    result.assignments.assign(n, 0);
    result.counts.assign(nlist, 0);
    if (n == 0 || nlist == 0 || dim == 0) return result;

    omp_set_num_threads(n_threads);

    for (size_t iter = 0; iter < max_iter; ++iter) {
        std::vector<float> global_sums(nlist * dim, 0.0f);
        std::vector<size_t> global_counts(nlist, 0);
        std::vector<std::vector<float>> thread_sums(
            static_cast<size_t>(n_threads),
            std::vector<float>(nlist * dim, 0.0f));
        std::vector<std::vector<size_t>> thread_counts(
            static_cast<size_t>(n_threads), std::vector<size_t>(nlist, 0));

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            std::vector<float>& local_sums = thread_sums[static_cast<size_t>(tid)];
            std::vector<size_t>& local_counts = thread_counts[static_cast<size_t>(tid)];

            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                float min_dist = std::numeric_limits<float>::max();
                size_t best_c = 0;
                for (size_t c = 0; c < nlist; ++c) {
                    float dist = l2_distance_simd(base + i * dim,
                                                  &result.centroids[c * dim], dim);
                    if (dist < min_dist) {
                        min_dist = dist;
                        best_c = c;
                    }
                }

                result.assignments[i] = static_cast<int>(best_c);
                ++local_counts[best_c];
                const float* src = base + i * dim;
                float* dst = &local_sums[best_c * dim];
                for (size_t d = 0; d < dim; ++d) dst[d] += src[d];
            }
        }

        for (int t = 0; t < n_threads; ++t) {
            for (size_t c = 0; c < nlist; ++c) {
                global_counts[c] += thread_counts[static_cast<size_t>(t)][c];
                float* dst = &global_sums[c * dim];
                const float* src = &thread_sums[static_cast<size_t>(t)][c * dim];
                for (size_t d = 0; d < dim; ++d) dst[d] += src[d];
            }
        }

        for (size_t c = 0; c < nlist; ++c) {
            if (global_counts[c] == 0) continue;
            float inv_count = 1.0f / static_cast<float>(global_counts[c]);
            for (size_t d = 0; d < dim; ++d) {
                result.centroids[c * dim + d] = global_sums[c * dim + d] * inv_count;
            }
        }
        result.counts = global_counts;
    }

    if (max_iter == 0) {
        assign_points_to_centroids_omp(base, n, dim, result.centroids, nlist,
                                       result.assignments, result.counts,
                                       n_threads);
    }

    return result;
}

inline std::vector<float> train_ivf_centroids_kmeanspp_omp(
    const float* base, size_t n, size_t dim, size_t nlist, size_t max_iter,
    int n_threads = 4) {
    return train_ivf_kmeanspp_omp(base, n, dim, nlist, max_iter, n_threads)
        .centroids;
}

inline IVFDataSIMD build_ivf_simd_from_assignments(
    const float* base, size_t n, size_t dim, size_t nlist,
    const std::vector<float>& centroids, const std::vector<int>& assignments,
    const std::vector<size_t>& counts) {
    IVFDataSIMD index;
    index.dim = dim;
    index.nlist = nlist;
    index.centroids = centroids;

    index.list_offsets.resize(nlist + 1, 0);
    for (size_t c = 0; c < nlist; ++c) {
        index.list_offsets[c + 1] = index.list_offsets[c] + counts[c];
    }

    index.rearranged_base.resize(n * dim);
    index.rearranged_ids.resize(n);
    std::vector<size_t> write_cursors = index.list_offsets;
    for (size_t i = 0; i < n; ++i) {
        size_t c = static_cast<size_t>(assignments[i]);
        size_t cursor = write_cursors[c]++;
        std::memcpy(&index.rearranged_base[cursor * dim], base + i * dim,
                    dim * sizeof(float));
        index.rearranged_ids[cursor] = static_cast<uint32_t>(i);
    }

    return index;
}

inline IVFDataSIMD build_ivf_parallel(
    const float* base, size_t n, size_t dim, size_t nlist, size_t max_iter = 15,
    int n_threads = 4) {
    IvfKMeansTrainingResult trained =
        train_ivf_kmeanspp_omp(base, n, dim, nlist, max_iter, n_threads);
    return build_ivf_simd_from_assignments(base, n, dim, nlist, trained.centroids,
                                           trained.assignments, trained.counts);
}

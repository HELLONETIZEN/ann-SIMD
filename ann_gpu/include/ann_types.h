#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ann {

struct Dataset {
    std::size_t nbase = 0;
    std::size_t nquery = 0;
    std::size_t dim = 0;
    std::size_t gt_dim = 0;
    std::vector<float> base;
    std::vector<float> query;
    std::vector<int> gt;
};

struct SearchResult {
    std::size_t nquery = 0;
    std::size_t k = 0;
    std::vector<int> ids;
    std::vector<float> dists;
    struct GpuTiming {
        bool measured = false;
        std::string stage1_name;
        std::string stage2_name;
        float h2d_ms = 0.0f;
        float stage1_ms = 0.0f;
        float stage2_ms = 0.0f;
        float d2h_ms = 0.0f;
        float gpu_total_ms = 0.0f;
    } gpu_timing;
};

struct IVFIndex {
    int nlist = 0;
    int dim = 0;
    std::vector<float> centroids;
    std::vector<int> list_offsets;
    std::vector<int> list_ids;
    std::vector<float> list_vectors;
};

struct IVFPQIndex {
    int nlist = 0;
    int dim = 0;
    int M = 0;
    int Ks = 0;
    int sub_dim = 0;
    std::vector<float> centroids;
    std::vector<int> list_offsets;
    std::vector<int> list_ids;
    std::vector<uint8_t> pq_codes;
    std::vector<float> pq_codebooks;
};

struct ExperimentStats {
    std::string method;
    double build_ms = 0.0;
    double search_ms = 0.0;
    double recall = 0.0;
    double latency_us_per_query = 0.0;
    double qps = 0.0;
};

}  // namespace ann

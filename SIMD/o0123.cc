#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/time.h>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <queue>
#include <immintrin.h>
#include "../flat_scan.h"
#include "flat_PQ.h"

// ==================== 数据加载 ====================

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d) {
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    int sz = sizeof(T);
    for (size_t i = 0; i < n * d; ++i) {
        fin.read(((char*)data + i * sz), sz);
    }
    fin.close();
    return data;
}

// ==================== Recall 计算 ====================

float compute_recall(const std::priority_queue<std::pair<float, uint32_t>>& result,
                     const std::set<uint32_t>& gtset, size_t k) {
    auto tmp = result;
    size_t acc = 0;
    while (!tmp.empty()) {
        if (gtset.count(tmp.top().second)) ++acc;
        tmp.pop();
    }
    return (float)acc / k;
}

// ==================== Flat-串行 (标量，无 SIMD) ====================

inline std::priority_queue<std::pair<float, uint32_t>> flat_search_scalar(
    const float* base, const float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = 0.0f;
        for (size_t d = 0; d < vecdim; ++d)
            dis += base[i * vecdim + d] * query[d];
        dis = 1.0f - dis;
        if (q.size() < k) {
            q.push({dis, (uint32_t)i});
        } else if (dis < q.top().first) {
            q.push({dis, (uint32_t)i});
            q.pop();
        }
    }
    return q;
}

// ==================== Flat-SIMD (x86 AVX2+FMA) ====================

inline float InnerProductSIMD_x86(const float* a, const float* b, size_t dim) {
    __m256 sum = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        sum = _mm256_fmadd_ps(va, vb, sum);
    }
    __m128 low = _mm256_castps256_ps128(sum);
    __m128 high = _mm256_extractf128_ps(sum, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float dis = _mm_cvtss_f32(sums);
    for (; i < dim; ++i) dis += a[i] * b[i];
    return 1.0f - dis;
}

inline std::priority_queue<std::pair<float, uint32_t>> flat_search_simd(
    const float* base, const float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = InnerProductSIMD_x86(base + i * vecdim, query, vecdim);
        if (q.size() < k) {
            q.push({dis, (uint32_t)i});
        } else if (dis < q.top().first) {
            q.push({dis, (uint32_t)i});
            q.pop();
        }
    }
    return q;
}

// ==================== SQ-SIMD (x86 AVX2 int8) ====================

struct QuantizedData {
    std::vector<int8_t> codes;
    float global_scale;
    float inv_scale_sq;
    size_t n, dim;
};

inline void sq_compute_quant_params(const float* data, size_t total_elements,
                                    float& scale, float& inv_scale_sq) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < total_elements; ++i) {
        float v = fabsf(data[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs < 1e-6f) max_abs = 1.0f;
    scale = 127.0f / max_abs;
    inv_scale_sq = 1.0f / (scale * scale);
}

inline QuantizedData sq_build(const float* base, size_t n, size_t dim) {
    QuantizedData q;
    q.n = n;
    q.dim = dim;
    q.codes.resize(n * dim);
    sq_compute_quant_params(base, n * dim, q.global_scale, q.inv_scale_sq);
    for (size_t i = 0; i < n * dim; ++i) {
        int val = (int)roundf(base[i] * q.global_scale);
        if (val > 127) val = 127;
        if (val < -127) val = -127;
        q.codes[i] = (int8_t)val;
    }
    return q;
}

inline float sdc_dot_avx2(const int8_t* q, const int8_t* b, size_t dim, float inv_scale_sq) {
    __m256i sum = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256i qv = _mm256_loadu_si256((const __m256i*)(q + i));
        __m256i bv = _mm256_loadu_si256((const __m256i*)(b + i));
        __m256i q_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 0));
        __m256i b_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bv, 0));
        __m256i mul_lo = _mm256_mullo_epi16(q_lo, b_lo);
        __m256i q_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 1));
        __m256i b_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bv, 1));
        __m256i mul_hi = _mm256_mullo_epi16(q_hi, b_hi);
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_lo, 0)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_lo, 1)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_hi, 0)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_hi, 1)));
    }
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    int32_t total = _mm_cvtsi128_si32(sum128);
    for (; i < dim; ++i)
        total += (int32_t)q[i] * (int32_t)b[i];
    return (float)total * inv_scale_sq;
}

inline std::priority_queue<std::pair<float, uint32_t>> sq_search(
    const QuantizedData& qdata, const float* base, const float* query,
    size_t k, size_t p) {
    int8_t q_codes[256];
    for (size_t d = 0; d < qdata.dim; ++d) {
        int val = (int)roundf(query[d] * qdata.global_scale);
        if (val > 127) val = 127;
        if (val < -127) val = -127;
        q_codes[d] = (int8_t)val;
    }
    using ScorePair = std::pair<float, uint32_t>;
    auto cmp_min = [](const ScorePair& a, const ScorePair& b) { return a.first > b.first; };
    std::vector<ScorePair> heap;
    heap.reserve(p + 1);
    for (size_t i = 0; i < qdata.n; ++i) {
        float ip = sdc_dot_avx2(q_codes, qdata.codes.data() + i * qdata.dim,
                                qdata.dim, qdata.inv_scale_sq);
        if (heap.size() < p) {
            heap.push_back({ip, (uint32_t)i});
            if (heap.size() == p) std::make_heap(heap.begin(), heap.end(), cmp_min);
        } else if (ip > heap.front().first) {
            std::pop_heap(heap.begin(), heap.end(), cmp_min);
            heap.back() = {ip, (uint32_t)i};
            std::push_heap(heap.begin(), heap.end(), cmp_min);
        }
    }
    std::sort(heap.begin(), heap.end(), [](const ScorePair& a, const ScorePair& b) {
        return a.first > b.first;
    });
    std::priority_queue<ScorePair> result;
    for (const auto& cand : heap) {
        uint32_t idx = cand.second;
        float dis = InnerProductSIMD_x86(base + idx * qdata.dim, query, qdata.dim);
        if (result.size() < k) {
            result.push({dis, idx});
        } else if (dis < result.top().first) {
            result.pop();
            result.push({dis, idx});
        }
    }
    return result;
}

// ==================== 计时工具 ====================

using Clock = std::chrono::steady_clock;

double trimmed_mean(std::vector<double>& latencies) {
    std::sort(latencies.begin(), latencies.end());
    size_t trim = std::max((size_t)1, (size_t)(latencies.size() * 0.05));
    double sum = 0;
    for (size_t i = trim; i + trim < latencies.size(); ++i) sum += latencies[i];
    return sum / (latencies.size() - 2 * trim);
}

// ==================== 主测试函数 ====================

int main() {
    // 编译选项测试：参数全部固定，只变编译器优化级别
    const size_t test_n = 1000;     // query 数量
    const size_t test_k = 10;       // top-k
    const size_t sq_p = 200;        // SQ 粗排候选数
    const size_t pq_p = 200;        // PQ 粗排候选数
    const size_t warmup_rounds = 10;
    const size_t run_rounds = 5;    // 每个算法重复次数

    std::ofstream logfile("o0123_result.txt");
    if (!logfile.is_open()) {
        std::cerr << "Failed to open o0123_result.txt\n";
        return 1;
    }
    std::streambuf* old_cout = std::cout.rdbuf(logfile.rdbuf());

    std::cerr << "Running o0123 benchmark, results -> o0123_result.txt\n";

    size_t total_n = 0, dim = 0, gt_d = 0, total_query_n = 0;
    std::string data_path = "anndata/";
    auto base_all = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", total_n, dim);
    auto query_all = LoadData<float>(data_path + "DEEP100K.query.fbin", total_query_n, dim);
    auto gt_all = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", total_query_n, gt_d);
    const size_t base_n = total_n;

    std::cout << "================================================================\n";
    std::cout << "  Compiler Optimization Level Benchmark (x86 AVX2+FMA)\n";
    std::cout << "  dim=" << dim << "  base_n=" << base_n << "\n";
    std::cout << "  queries=" << test_n << "  k=" << test_k
              << "  sq_p=" << sq_p << "  pq_p=" << pq_p << "\n";
    std::cout << "  warmup=" << warmup_rounds << "  run_rounds=" << run_rounds << "\n";
    std::cout << "================================================================\n\n";

    // 构建索引
    std::cout << "  Building SQ index ..." << std::flush;
    auto t0 = Clock::now();
    QuantizedData qdata = sq_build(base_all, base_n, dim);
    std::cout << " " << std::chrono::duration<double, std::milli>(Clock::now() - t0).count()
              << " ms\n";

    std::cout << "  Training PQ index (M=8, Ks=256) ..." << std::flush;
    t0 = Clock::now();
    PQData pqdata = train_pq(base_all, base_n, dim, 8, 256, 20, 42);
    std::cout << " " << std::chrono::duration<double, std::milli>(Clock::now() - t0).count()
              << " ms\n\n";

    // 预建 GT
    std::vector<std::set<uint32_t>> gt_sets(test_n);
    for (size_t qi = 0; qi < test_n; ++qi)
        for (size_t j = 0; j < test_k && j < gt_d; ++j)
            gt_sets[qi].insert(gt_all[qi * gt_d + j]);

    // Warm-up
    std::cerr << "  -> Warming up (" << warmup_rounds << " rounds) ..." << std::flush;
    for (size_t i = 0; i < warmup_rounds; ++i) {
        const float* query = query_all + (i % test_n) * dim;
        flat_search_scalar(base_all, query, base_n, dim, test_k);
        flat_search_simd(base_all, query, base_n, dim, test_k);
        sq_search(qdata, base_all, query, test_k, sq_p);
        pq_search(pqdata, base_all, query, test_k, pq_p);
    }
    std::cerr << " Done!\n\n";

    // 算法列表
    const char* algo_names[] = {"Flat-Scalar", "Flat-SIMD", "SQ-SIMD", "PQ-SIMD"};
    const int num_algos = 4;

    std::vector<double> avg_latencies(num_algos, 0.0);
    std::vector<float> avg_recalls(num_algos, 0.0f);

    for (int algo = 0; algo < num_algos; ++algo) {
        std::vector<double> all_lats;
        float all_recall = 0.0f;
        size_t total_count = 0;

        std::cerr << "  -> Testing " << algo_names[algo] << " (" << run_rounds << " rounds) ..." << std::flush;
        for (size_t round = 0; round < run_rounds; ++round) {
            std::vector<double> latencies;
            float round_recall = 0.0f;
            for (size_t qi = 0; qi < test_n; ++qi) {
                const float* query = query_all + qi * dim;
                auto t_start = Clock::now();
                std::priority_queue<std::pair<float, uint32_t>> res;
                switch (algo) {
                    case 0: res = flat_search_scalar(base_all, query, base_n, dim, test_k); break;
                    case 1: res = flat_search_simd(base_all, query, base_n, dim, test_k); break;
                    case 2: res = sq_search(qdata, base_all, query, test_k, sq_p); break;
                    case 3: res = pq_search(pqdata, base_all, query, test_k, pq_p); break;
                }
                auto t_end = Clock::now();
                latencies.push_back(std::chrono::duration<double, std::milli>(t_end - t_start).count());
                round_recall += compute_recall(res, gt_sets[qi], test_k);
            }
            double rm = trimmed_mean(latencies);
            all_lats.push_back(rm);
            all_recall += round_recall / test_n;
            total_count++;
        }
        std::cerr << " Done!\n";

        avg_latencies[algo] = trimmed_mean(all_lats);
        avg_recalls[algo] = all_recall / total_count;
    }

    // 输出结果表格
    std::cout << "\n================================================================\n";
    std::cout << "  Results (avg over " << run_rounds << " rounds, trimmed mean)\n";
    std::cout << "================================================================\n";
    std::cout << std::left << std::setw(16) << "Algorithm"
              << std::setw(16) << "Latency(ms)"
              << std::setw(16) << "Recall@" << test_k << "\n";
    std::cout << std::string(48, '-') << "\n";

    for (int algo = 0; algo < num_algos; ++algo) {
        std::cout << std::left << std::setw(16) << algo_names[algo]
                  << std::fixed << std::setprecision(3) << std::setw(16) << avg_latencies[algo]
                  << std::setprecision(4) << avg_recalls[algo] << "\n";
    }

    std::cout << "\n================================================================\n";
    std::cout << "  Speedup vs Flat-Scalar\n";
    std::cout << "================================================================\n";
    std::cout << std::left << std::setw(16) << "Algorithm"
              << std::setw(16) << "Speedup\n";
    std::cout << std::string(32, '-') << "\n";
    for (int algo = 0; algo < num_algos; ++algo) {
        std::cout << std::left << std::setw(16) << algo_names[algo]
                  << std::fixed << std::setprecision(2) << std::setw(16)
                  << (avg_latencies[0] / avg_latencies[algo]) << "\n";
    }

    delete[] base_all;
    delete[] query_all;
    delete[] gt_all;

    std::cout.rdbuf(old_cout);
    std::cerr << "Results written to o0123_result.txt\n";
    return 0;
}

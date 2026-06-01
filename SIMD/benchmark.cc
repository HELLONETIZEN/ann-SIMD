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
    for (size_t i = 0; i < n; ++i) {
        fin.read(((char*)data + i * d * sz), d * sz);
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

// SDC int8 dot product (AVX2): 每次处理 32 个 int8
inline float sdc_dot_avx2(const int8_t* q, const int8_t* b, size_t dim, float inv_scale_sq) {
    __m256i sum = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256i qv = _mm256_loadu_si256((const __m256i*)(q + i));
        __m256i bv = _mm256_loadu_si256((const __m256i*)(b + i));
        // 低 16 个 int8 -> 8 个 int16
        __m256i q_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 0));
        __m256i b_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bv, 0));
        __m256i mul_lo = _mm256_mullo_epi16(q_lo, b_lo);
        // 高 16 个 int8 -> 8 个 int16
        __m256i q_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 1));
        __m256i b_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bv, 1));
        __m256i mul_hi = _mm256_mullo_epi16(q_hi, b_hi);
        // 16bit 结果加到 32bit 累加器
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_lo, 0)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_lo, 1)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_hi, 0)));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mul_hi, 1)));
    }
    // 水平求和 32-bit: 正确累加 4 个 lane
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    int32_t total = _mm_cvtsi128_si32(sum128);
    // 标量尾部
    for (; i < dim; ++i)
        total += (int32_t)q[i] * (int32_t)b[i];
    return (float)total * inv_scale_sq;
}

inline std::priority_queue<std::pair<float, uint32_t>> sq_search(
    const QuantizedData& qdata, const float* base, const float* query,
    size_t k, size_t p) {
    // 量化 query（栈分配，避免每次调用都 malloc）
    int8_t q_codes[256];  // dim=96 < 256，直接放栈上
    for (size_t d = 0; d < qdata.dim; ++d) {
        int val = (int)roundf(query[d] * qdata.global_scale);
        if (val > 127) val = 127;
        if (val < -127) val = -127;
        q_codes[d] = (int8_t)val;
    }

    // 粗排: SDC int8 全量扫描，用小顶堆维护 Top-p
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
    // 按内积从大到小排序
    std::sort(heap.begin(), heap.end(), [](const ScorePair& a, const ScorePair& b) {
        return a.first > b.first;
    });

    // 精排: float 原始内积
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

// ==================== Benchmark 结构 ====================

struct BenchResult {
    size_t n;
    double scalar_ms;
    double simd_ms;
    double sq_ms;
    double pq_ms;
    float scalar_recall;
    float simd_recall;
    float sq_recall;
    float pq_recall;
};

// ==================== 计时工具 ====================

using Clock = std::chrono::steady_clock;

// ==================== 延迟统计 ====================

double trimmed_mean(std::vector<double>& latencies) {
    std::sort(latencies.begin(), latencies.end());
    size_t trim = std::max((size_t)1, (size_t)(latencies.size() * 0.05));
    double sum = 0;
    for (size_t i = trim; i + trim < latencies.size(); ++i) sum += latencies[i];
    return sum / (latencies.size() - 2 * trim);
}

// ==================== 主测试函数 ====================

int main() {
    std::ofstream logfile("tradeoff_result.txt");
    if (!logfile.is_open()) {
        std::cerr << "Failed to open tradeoff_result.txt for writing\n";
        return 1;
    }
    std::streambuf* old_cout = std::cout.rdbuf(logfile.rdbuf());

    std::cerr << "Running tradeoff benchmark, results will be saved to tradeoff_result.txt ...\n";

    size_t total_n = 0, dim = 0;
    size_t gt_d = 0, total_query_n = 0;

    std::string data_path = "anndata/";
    auto base_all = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", total_n, dim);
    auto query_all = LoadData<float>(data_path + "DEEP100K.query.fbin", total_query_n, dim);
    auto gt_all = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", total_query_n, gt_d);

    // test_sizes: 已跑过，注释掉，本轮只跑 p/M trade-off
    // std::vector<size_t> test_sizes = {2000, 100000};
    // std::vector<size_t> k_values = {10, 50, 100};
    const size_t base_n = total_n;  // base 始终使用完整数据集

    // ==================== SQ/PQ p值 trade-off 配置 ====================
    // 固定 n=1000, k=10，测试不同 p 对 latency 和 recall 的影响
    std::vector<size_t> tradeoff_p_values = {50, 100, 200, 300};

    // ==================== PQ 子空间数 M 测试配置 ====================
    // 固定 n=1000, k=10, p=200，测试不同 M 对 recall 和 latency 的影响
    std::vector<size_t> tradeoff_M_values = {4, 6, 8, 12, 16};

    std::cout << "=============================================================\n";
    std::cout << "  SQ/PQ p/M Trade-off Benchmark (x86 AVX2+FMA)\n";
    std::cout << "  dim=" << dim << "  base_n=" << base_n << "\n";
    std::cout << "  p_values=50/100/200/300  M_values=4/6/8/12/16\n";
    std::cout << "  fixed: n=1000 queries, k=10\n";
    std::cout << "=============================================================\n\n";

    // ============ 预构建 SQ 和 PQ 索引（只做一次）============
    std::cout << "  Building SQ index ..." << std::flush;
    auto t0_build = Clock::now();
    QuantizedData qdata = sq_build(base_all, base_n, dim);
    auto t1_build = Clock::now();
    double sq_build_ms = std::chrono::duration<double, std::milli>(t1_build - t0_build).count();
    std::cout << " " << std::fixed << std::setprecision(0) << sq_build_ms << " ms\n";

    std::cout << "  Training PQ index ..." << std::flush;
    auto t0_train = Clock::now();
    PQData pqdata = train_pq(base_all, base_n, dim, 8, 256, 20, 42);
    auto t1_train = Clock::now();
    double pq_train_ms = std::chrono::duration<double, std::milli>(t1_train - t0_train).count();
    std::cout << " " << std::setprecision(0) << pq_train_ms << " ms\n\n";

    // ============ Warm-up: 预热 L1/L2 缓存和分支预测器 ============
    std::cerr << "  -> Warming up (10 rounds) ..." << std::flush;
    {
        const size_t warmup_n = 10;
        const size_t warmup_k = 10;
        for (size_t qi = 0; qi < warmup_n; ++qi) {
            const float* query = query_all + qi * dim;
            flat_search_simd(base_all, query, base_n, dim, warmup_k);
            sq_search(qdata, base_all, query, warmup_k, 200);
            pq_search(pqdata, base_all, query, warmup_k, 200);
        }
    }
    std::cerr << " Done!\n\n";

    // ==================== 主测试循环（已跑完，本轮注释掉）====================
    // std::vector<BenchResult> results;
    //
    // for (size_t num_queries : test_sizes) {
    //     if (num_queries > total_query_n) {
    //         std::cout << "[SKIP] num_queries=" << num_queries << " > total queries\n";
    //         continue;
    //     }
    //
    //     for (size_t k : k_values) {
    //         BenchResult br;
    //         br.n = num_queries;
    //
    //         std::cout << "-------------------------------------------------------------\n";
    //         std::cout << "  Query Count = " << num_queries << "  k = " << k << "\n";
    //         std::cout << "-------------------------------------------------------------\n";
    //
    //         const float* base = base_all;
    //
    //         // ============ 1. Flat-串行 ============
    //         if (num_queries <= 10000) {
    //             std::vector<double> latencies;
    //             float total_recall = 0.0f;
    //             size_t progress_step = num_queries / 10 > 0 ? num_queries / 10 : 1;
    //             std::cerr << "  -> Running Flat-Scalar (Q=" << num_queries << ", k=" << k << ")... " << std::flush;
    //             for (size_t qi = 0; qi < num_queries; ++qi) {
    //                 const float* query = query_all + qi * dim;
    //                 std::set<uint32_t> gtset;
    //                 for (size_t j = 0; j < k && j < gt_d; ++j)
    //                     gtset.insert(gt_all[qi * gt_d + j]);
    //                 auto t0 = Clock::now();
    //                 auto res = flat_search_scalar(base, query, base_n, dim, k);
    //                 auto t1 = Clock::now();
    //                 latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    //                 total_recall += compute_recall(res, gtset, k);
    //                 if ((qi + 1) % progress_step == 0) std::cerr << "." << std::flush;
    //             }
    //             std::cerr << " Done!\n";
    //             br.scalar_ms = trimmed_mean(latencies);
    //             br.scalar_recall = total_recall / num_queries;
    //             std::cout << "  Flat-Scalar : " << std::fixed << std::setprecision(2)
    //                       << br.scalar_ms << " ms  (recall@" << k << " = " << br.scalar_recall << ")\n" << std::flush;
    //         } else {
    //             br.scalar_ms = -1; br.scalar_recall = -1;
    //             std::cout << "  Flat-Scalar : skipped (too slow for this many queries)\n";
    //         }
    //
    //         // ============ 2. Flat-SIMD ============
    //         {
    //             std::vector<double> latencies;
    //             float total_recall = 0.0f;
    //             size_t progress_step = num_queries / 10 > 0 ? num_queries / 10 : 1;
    //             std::cerr << "  -> Running Flat-SIMD (Q=" << num_queries << ", k=" << k << ")... " << std::flush;
    //             for (size_t qi = 0; qi < num_queries; ++qi) {
    //                 const float* query = query_all + qi * dim;
    //                 std::set<uint32_t> gtset;
    //                 for (size_t j = 0; j < k && j < gt_d; ++j)
    //                     gtset.insert(gt_all[qi * gt_d + j]);
    //                 auto t0 = Clock::now();
    //                 auto res = flat_search_simd(base, query, base_n, dim, k);
    //                 auto t1 = Clock::now();
    //                 latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    //                 total_recall += compute_recall(res, gtset, k);
    //                 if ((qi + 1) % progress_step == 0) std::cerr << "." << std::flush;
    //             }
    //             std::cerr << " Done!\n";
    //             br.simd_ms = trimmed_mean(latencies);
    //             br.simd_recall = total_recall / num_queries;
    //             std::cout << "  Flat-SIMD  : " << std::fixed << std::setprecision(2)
    //                       << br.simd_ms << " ms  (recall@" << k << " = " << br.simd_recall << ")\n" << std::flush;
    //         }
    //
    //         // ============ 3. SQ-SIMD ============
    //         {
    //             std::vector<double> latencies;
    //             float total_recall = 0.0f;
    //             size_t progress_step = num_queries / 10 > 0 ? num_queries / 10 : 1;
    //             std::cerr << "  -> Running SQ-SIMD (Q=" << num_queries << ", k=" << k << ")... " << std::flush;
    //             for (size_t qi = 0; qi < num_queries; ++qi) {
    //                 const float* query = query_all + qi * dim;
    //                 std::set<uint32_t> gtset;
    //                 for (size_t j = 0; j < k && j < gt_d; ++j)
    //                     gtset.insert(gt_all[qi * gt_d + j]);
    //                 auto t0 = Clock::now();
    //                 auto res = sq_search(qdata, base, query, k, 200);
    //                 auto t1 = Clock::now();
    //                 latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    //                 total_recall += compute_recall(res, gtset, k);
    //                 if ((qi + 1) % progress_step == 0) std::cerr << "." << std::flush;
    //             }
    //             std::cerr << " Done!\n";
    //             br.sq_ms = trimmed_mean(latencies);
    //             br.sq_recall = total_recall / num_queries;
    //             std::cout << "  SQ-SIMD   : " << std::fixed << std::setprecision(2)
    //                       << br.sq_ms << " ms  (recall@" << k << " = " << br.sq_recall << ")"
    //                       << "  [build: " << std::setprecision(0) << sq_build_ms << " ms]\n" << std::flush;
    //         }
    //
    //         // ============ 4. PQ-SIMD ============
    //         {
    //             std::vector<double> latencies;
    //             float total_recall = 0.0f;
    //             size_t progress_step = num_queries / 10 > 0 ? num_queries / 10 : 1;
    //             std::cerr << "  -> Running PQ-SIMD (Q=" << num_queries << ", k=" << k << ")... " << std::flush;
    //             for (size_t qi = 0; qi < num_queries; ++qi) {
    //                 const float* query = query_all + qi * dim;
    //                 std::set<uint32_t> gtset;
    //                 for (size_t j = 0; j < k && j < gt_d; ++j)
    //                     gtset.insert(gt_all[qi * gt_d + j]);
    //                 auto t0 = Clock::now();
    //                 auto res = pq_search(pqdata, base, query, k, 200);
    //                 auto t1 = Clock::now();
    //                 latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    //                 total_recall += compute_recall(res, gtset, k);
    //                 if ((qi + 1) % progress_step == 0) std::cerr << "." << std::flush;
    //             }
    //             std::cerr << " Done!\n";
    //             br.pq_ms = trimmed_mean(latencies);
    //             br.pq_recall = total_recall / num_queries;
    //             std::cout << "  PQ-SIMD   : " << std::fixed << std::setprecision(2)
    //                       << br.pq_ms << " ms  (recall@" << k << " = " << br.pq_recall << ")"
    //                       << "  [train: " << std::setprecision(0) << pq_train_ms << " ms]\n" << std::flush;
    //         }
    //
    //         results.push_back(br);
    //         std::cout << "\n";
    //     }
    // }

    // ==================== SQ/PQ p值 trade-off 测试（固定 n=1000, k=10）====================
    {
        const size_t trade_n = 1000;
        const size_t trade_k = 10;
        const float* base = base_all;

        std::cout << "\n=============================================================\n";
        std::cout << "  SQ/PQ p-value Trade-off (n=" << trade_n << ", k=" << trade_k << ")\n";
        std::cout << "=============================================================\n";

        // 建立 GT 集合（只做一次）
        std::vector<std::set<uint32_t>> gt_sets(trade_n);
        for (size_t qi = 0; qi < trade_n; ++qi) {
            for (size_t j = 0; j < trade_k && j < gt_d; ++j)
                gt_sets[qi].insert(gt_all[qi * gt_d + j]);
        }

        // --- SQ p值 sweep ---
        std::cout << "\n  SQ p-value sweep:\n";
        std::cout << std::left << std::setw(10) << "p"
                  << std::setw(18) << "latency(ms)"
                  << std::setw(18) << "recall@" << trade_k << "\n"
                  << std::string(46, '-') << "\n";

        for (size_t p : tradeoff_p_values) {
            std::vector<double> latencies;
            float total_recall = 0.0f;
            std::cerr << "  -> Running SQ p=" << p << "... " << std::flush;
            for (size_t qi = 0; qi < trade_n; ++qi) {
                auto t0 = Clock::now();
                auto res = sq_search(qdata, base, query_all + qi * dim, trade_k, p);
                auto t1 = Clock::now();
                latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                total_recall += compute_recall(res, gt_sets[qi], trade_k);
            }
            std::cerr << " Done!\n";
            double avg_ms = trimmed_mean(latencies);
            float avg_recall = total_recall / trade_n;
            std::cout << std::left << std::setw(10) << p
                      << std::fixed << std::setprecision(2) << std::setw(18) << avg_ms
                      << std::setw(18) << avg_recall << "\n";
        }

        // --- PQ p值 sweep ---
        std::cout << "\n  PQ p-value sweep:\n";
        std::cout << std::left << std::setw(10) << "p"
                  << std::setw(18) << "latency(ms)"
                  << std::setw(18) << "recall@" << trade_k << "\n"
                  << std::string(46, '-') << "\n";

        for (size_t p : tradeoff_p_values) {
            std::vector<double> latencies;
            float total_recall = 0.0f;
            std::cerr << "  -> Running PQ p=" << p << "... " << std::flush;
            for (size_t qi = 0; qi < trade_n; ++qi) {
                auto t0 = Clock::now();
                auto res = pq_search(pqdata, base, query_all + qi * dim, trade_k, p);
                auto t1 = Clock::now();
                latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                total_recall += compute_recall(res, gt_sets[qi], trade_k);
            }
            std::cerr << " Done!\n";
            double avg_ms = trimmed_mean(latencies);
            float avg_recall = total_recall / trade_n;
            std::cout << std::left << std::setw(10) << p
                      << std::fixed << std::setprecision(2) << std::setw(18) << avg_ms
                      << std::setw(18) << avg_recall << "\n";
        }

        // --- PQ M (子空间数) sweep ---
        std::cout << "\n  PQ M (subspace count) sweep:\n";
        std::cout << std::left << std::setw(10) << "M"
                  << std::setw(18) << "latency(ms)"
                  << std::setw(18) << "recall@" << trade_k << "\n"
                  << std::string(46, '-') << "\n";

        for (size_t M_test : tradeoff_M_values) {
            // 重新训练 M 对应的 PQ 索引
            PQData pqdata_m = train_pq(base_all, base_n, dim, M_test, 256, 20, 42);

            std::vector<double> latencies;
            float total_recall = 0.0f;
            std::cerr << "  -> Running PQ M=" << M_test << "... " << std::flush;
            for (size_t qi = 0; qi < trade_n; ++qi) {
                auto t0 = Clock::now();
                auto res = pq_search(pqdata_m, base, query_all + qi * dim, trade_k, 200);
                auto t1 = Clock::now();
                latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                total_recall += compute_recall(res, gt_sets[qi], trade_k);
            }
            std::cerr << " Done!\n";
            double avg_ms = trimmed_mean(latencies);
            float avg_recall = total_recall / trade_n;
            std::cout << std::left << std::setw(10) << M_test
                      << std::fixed << std::setprecision(2) << std::setw(18) << avg_ms
                      << std::setw(18) << avg_recall << "\n";
        }
    }

    // ==================== 旧汇总表格（本轮注释掉）====================
    /*
    std::cout << "\n=============================================================\n";
    std::cout << "  Summary Table: Avg Latency (ms) & Recall\n";
    std::cout << "=============================================================\n";

    // Header
    std::cout << std::left << std::setw(14) << "Q/k"
              << std::setw(18) << "Flat-Scalar"
              << std::setw(18) << "Flat-SIMD"
              << std::setw(18) << "SQ-SIMD"
              << std::setw(18) << "PQ-SIMD"
              << "\n" << std::string(86, '-') << "\n";

    for (auto& br : results) {
        std::cout << std::left << std::setw(8) << br.n;
        if (br.scalar_ms > 0)
            std::cout << std::fixed << std::setprecision(2) << std::setw(8) << br.scalar_ms
                      << "ms(r=" << br.scalar_recall << ") ";
        else
            std::cout << std::setw(18) << "N/A         ";
        std::cout << std::fixed << std::setprecision(2) << std::setw(8) << br.simd_ms
                  << "ms(r=" << br.simd_recall << ") ";
        std::cout << std::fixed << std::setprecision(2) << std::setw(8) << br.sq_ms
                  << "ms(r=" << br.sq_recall << ") ";
        std::cout << std::fixed << std::setprecision(2) << std::setw(8) << br.pq_ms
                  << "ms(r=" << br.pq_recall << ")\n";
    }

    // 加速比表格
    std::cout << "\n=============================================================\n";
    std::cout << "  Speedup vs Flat-Scalar (where scalar is available)\n";
    std::cout << "=============================================================\n";
    std::cout << std::left << std::setw(14) << "Q/k"
              << std::setw(14) << "SIMD Speedup"
              << std::setw(14) << "SQ Speedup"
              << std::setw(14) << "PQ Speedup"
              << "\n" << std::string(56, '-') << "\n";

    for (auto& br : results) {
        std::cout << std::left << std::setw(14) << br.n;
        if (br.scalar_ms > 0) {
            std::cout << std::fixed << std::setprecision(1)
                      << std::setw(14) << (br.scalar_ms / br.simd_ms)
                      << std::setw(14) << (br.scalar_ms / br.sq_ms)
                      << std::setw(14) << (br.scalar_ms / br.pq_ms) << "\n";
        } else {
            std::cout << std::setw(14) << "N/A"
                      << std::setw(14) << "N/A"
                      << std::setw(14) << "N/A" << "\n";
        }
    }

    std::cout << "\n=============================================================\n";
    std::cout << "  Trade-off Analysis\n";
    std::cout << "=============================================================\n";
    std::cout << "  Flat-Scalar : recall=1.0, latency O(N*dim), no overhead\n";
    std::cout << "  Flat-SIMD  : recall=1.0, ~4-8x faster via AVX2+FMA\n";
    std::cout << "  SQ-SIMD    : int8 symmetric quantization + SDC, two-stage\n";
    std::cout << "  PQ-SIMD    : 8-bit PQ, M=8 Ks=256, lowest latency, recall trade-off\n";
    */

    delete[] base_all;
    delete[] query_all;
    delete[] gt_all;

    std::cout.rdbuf(old_cout);
    std::cerr << "Results written to tradeoff_result.txt\n";
    return 0;
}

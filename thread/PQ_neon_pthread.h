#include <pthread.h>
#include "flat_PQ.h"
// ==============================================================================
// 1. PQ 离线训练：多线程版 (维度级切分)
// ==============================================================================

struct pq_train_param_t {
    const float* base;
    size_t n;
    size_t dim;
    size_t Ks;
    size_t max_iter;
    uint64_t seed;
    PQData* pdata;
    size_t m_start;
    size_t m_end;
};

static void* train_pq_thread_func(void* arg) {
    pq_train_param_t* p = (pq_train_param_t*)arg;
    size_t M = p->pdata->config.M;
    size_t sub_dim = p->pdata->sub_dim;

    std::vector<float> sub_vectors(p->n * sub_dim);
    std::vector<float> centroids_aos(p->Ks * sub_dim);
    std::vector<int> assignments(p->n);

    for (size_t m = p->m_start; m < p->m_end; ++m) {
        size_t sub_offset = m * sub_dim;
        float* centroids_soa_m = p->pdata->centroids_soa.data() + m * sub_dim * p->Ks;

        // 提取子空间数据
        for (size_t i = 0; i < p->n; ++i) {
            memcpy(sub_vectors.data() + i * sub_dim,
                   p->base + i * p->dim + sub_offset,
                   sub_dim * sizeof(float));
        }

        // KMeans++ 初始化
        kmeanspp_init(sub_vectors.data(), p->n, sub_dim, centroids_aos.data(), p->Ks, p->seed + m);
        convert_centroids_aos_to_soa(centroids_aos.data(), centroids_soa_m, p->Ks, sub_dim);

        // KMeans 迭代
        for (size_t iter = 0; iter < p->max_iter; ++iter) {
            bool changed = kmeans_iteration_soa(sub_vectors.data(), p->n, sub_dim,
                                                centroids_aos.data(), centroids_soa_m,
                                                p->Ks, assignments);
            if (!changed) break;
        }

        // 最终编码分配
        batch_assign_centroids(sub_vectors.data(), p->n, sub_dim, centroids_soa_m, p->Ks,
                               assignments, p->pdata->codes.data(), M, m);
    }
    pthread_exit(NULL);
}

inline PQData train_pq_pthread(const float* base, size_t n, size_t dim,
                               size_t M = 8, size_t Ks = 256,
                               size_t max_iter = 20, uint64_t seed = 42, int n_threads = 4) {
    PQData pdata;
    pdata.config = PQConfig(M, Ks, dim);
    pdata.n = n;
    pdata.sub_dim = dim / M;
    
    pdata.codes.resize(n * M);
    pdata.centroids_soa.resize(M * pdata.sub_dim * Ks);

    if (n_threads <= 1) {
        return train_pq(base, n, dim, M, Ks, max_iter, seed);
    }

    if ((size_t)n_threads > M) n_threads = M; // 线程数不需要超过子空间数
    std::vector<pthread_t> handles(n_threads);
    std::vector<pq_train_param_t> params(n_threads);

    size_t chunk = (M + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(s + chunk, M);
        if (s >= M) break;

        params[t] = {base, n, dim, Ks, max_iter, seed, &pdata, s, e};
        pthread_create(&handles[t], NULL, train_pq_thread_func, &params[t]);
    }

    for (int t = 0; t < n_threads; ++t) {
        if (params[t].m_start < M) {
            pthread_join(handles[t], NULL);
        }
    }
    return pdata;
}

// ==============================================================================
// 2. PQ 在线粗排：多线程版 (Base-level 动态切西瓜)
// ==============================================================================

struct pq_coarse_param_t {
    const PQData* pdata;
    const float* lut;
    size_t p;
    size_t start;
    size_t end;
    std::vector<ScorePair> local_heap; // 每个线程专属的局部 Top-P 堆
};

static void* coarse_search_thread_func(void* arg) {
    pq_coarse_param_t* param = (pq_coarse_param_t*)arg;
    size_t M = param->pdata->config.M;
    size_t Ks = param->pdata->config.Ks;
    const uint8_t* codes_ptr = param->pdata->codes.data();
    
    auto cmp = [](const ScorePair& a, const ScorePair& b) { return a.first < b.first; };
    param->local_heap.reserve(param->p + 1);

    for (size_t i = param->start; i < param->end; ++i) {
        const uint8_t* code = codes_ptr + i * M;
        float dist = 0.0f;
        
        // LUT 查表计算距离
        for (size_t m = 0; m < M; ++m) {
            dist += param->lut[m * Ks + code[m]];
        }

        // 维护局部堆
        if (param->local_heap.size() < param->p) {
            param->local_heap.push_back({dist, static_cast<uint32_t>(i)});
            if (param->local_heap.size() == param->p) {
                std::make_heap(param->local_heap.begin(), param->local_heap.end(), cmp);
            }
        } else if (dist < param->local_heap.front().first) {
            std::pop_heap(param->local_heap.begin(), param->local_heap.end(), cmp);
            param->local_heap.back() = {dist, static_cast<uint32_t>(i)};
            std::push_heap(param->local_heap.begin(), param->local_heap.end(), cmp);
        }
    }
    pthread_exit(NULL);
}

inline std::vector<ScorePair> coarse_search_pq_pthread_dynamic(
    const PQData& pdata, const float* query, size_t p, int n_threads) 
{
    if (n_threads <= 1) {
        return coarse_search_pq(pdata, query, p);
    }

    // 主线程统一计算 LUT，开销极小且避免重复计算
    std::vector<float> lut = compute_pq_lut(pdata, query);

    std::vector<pthread_t> handles(n_threads);
    std::vector<pq_coarse_param_t> params(n_threads);
    size_t chunk = (pdata.n + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(s + chunk, pdata.n);
        params[t] = {&pdata, lut.data(), p, s, e, {}};
        pthread_create(&handles[t], NULL, coarse_search_thread_func, &params[t]);
    }

    std::vector<ScorePair> global_heap;
    auto cmp = [](const ScorePair& a, const ScorePair& b) { return a.first < b.first; };
    global_heap.reserve(p + 1);

    // 回收线程并合并局部堆
    for (int t = 0; t < n_threads; ++t) {
        pthread_join(handles[t], NULL);
        
        for (const auto& item : params[t].local_heap) {
            if (global_heap.size() < p) {
                global_heap.push_back(item);
                if (global_heap.size() == p) {
                    std::make_heap(global_heap.begin(), global_heap.end(), cmp);
                }
            } else if (item.first < global_heap.front().first) {
                std::pop_heap(global_heap.begin(), global_heap.end(), cmp);
                global_heap.back() = item;
                std::push_heap(global_heap.begin(), global_heap.end(), cmp);
            }
        }
    }

    std::sort(global_heap.begin(), global_heap.end(), cmp);
    return global_heap;
}

// ==============================================================================
// 3. 多线程完整搜索接口
// ==============================================================================

inline std::priority_queue<ScorePair> pq_search_pthread(
    const PQData& pdata, const float* base, const float* query,
    size_t k, size_t p, int n_threads) 
{
    // 粗排使用 Base-level 并行扫描
    auto coarse_results = coarse_search_pq_pthread_dynamic(pdata, query, p, n_threads);
    
    // 精排由于只处理 p 个候选点（p通常很小，如1000），使用单线程计算点积即可
    return rerank_pq(base, query, coarse_results, pdata.config.dim, k);
}
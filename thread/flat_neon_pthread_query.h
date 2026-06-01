#pragma once

#include "flat_SIMD_neon.h" // 确保你的 flat_search 定义在这里
#include <cstdint>
#include <pthread.h>
#include <semaphore.h>
#include <vector>
#include <queue>
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <algorithm>
#include <cassert>

// ================================================================
// 公共结构与辅助函数
// ================================================================

typedef struct {
    float* dists;
    uint32_t* ids;
    int       cnt;
} query_result_t;

// [优化] 抽取大顶堆反转逻辑，直接写入目标内存，消除 std::vector 的中转开销
inline void extract_heap_to_arrays(std::priority_queue<std::pair<float, uint32_t>>& heap, float* dists, uint32_t* ids) {
    int cnt = heap.size();
    // 堆弹出是从大到小，我们从数组尾部向前填，得到从小到大
    for (int i = cnt - 1; i >= 0; --i) {
        dists[i] = heap.top().first;
        ids[i]   = heap.top().second;
        heap.pop();
    }
}

// ================================================================
// 版本 1：动态线程 (Dynamic Threading)
// ================================================================

typedef struct {
    float* base;
    float* queries;
    size_t       base_number;
    size_t       vecdim;
    size_t       k;
    size_t       query_idx;
    size_t       query_end;
    query_result_t* results;
} query_dynamic_param_t;

static void* query_dynamic_thread_func(void* arg) {
    query_dynamic_param_t* p = (query_dynamic_param_t*)arg;
    size_t cap = p->k + 1; // 保持你原有的容量设计

    for (size_t qi = p->query_idx; qi < p->query_end; ++qi) {
        float* query = p->queries + qi * p->vecdim;
        auto heap = flat_search(p->base, query, p->base_number, p->vecdim, p->k);

        // 动态版本：每个 query 独立 malloc
        float* dists = (float*)    malloc(cap * sizeof(float));
        uint32_t* ids   = (uint32_t*) malloc(cap * sizeof(uint32_t));
        
        extract_heap_to_arrays(heap, dists, ids);

        p->results[qi].dists = dists;
        p->results[qi].ids   = ids;
        p->results[qi].cnt   = heap.size();
    }
    pthread_exit(NULL);
}

std::vector<query_result_t> flat_search_query_pthread_dynamic(
    float* base, float* queries, size_t base_number, size_t vecdim,
    size_t k, size_t n_queries, int n_threads)
{
    std::vector<query_result_t> results(n_queries);
    
    // 单线程退化
    if (n_threads <= 1 || n_queries <= 1) {
        query_dynamic_param_t param = {base, queries, base_number, vecdim, k, 0, n_queries, results.data()};
        query_dynamic_thread_func(&param); // 直接在主线程跑工作函数，复用逻辑
        return results;
    }

    if ((size_t)n_threads > n_queries) n_threads = (int)n_queries;

    std::vector<pthread_t> handles(n_threads);
    std::vector<query_dynamic_param_t> params(n_threads);
    size_t chunk = (n_queries + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(s + chunk, n_queries);
        params[t] = {base, queries, base_number, vecdim, k, s, e, results.data()};
        pthread_create(&handles[t], NULL, query_dynamic_thread_func, &params[t]);
    }

    for (int t = 0; t < n_threads; ++t) {
        pthread_join(handles[t], NULL);
    }
    return results;
}

// ================================================================
// 版本 2：静态线程 + 信号量同步 (Static Pool with Load Balancing)
// ================================================================

typedef struct {
    float* base;
    float* queries;
    size_t             base_number;
    size_t             vecdim;
    size_t             k;
    size_t             n_queries;
    query_result_t* results;
    sem_t* sem_start;
    sem_t* sem_done;
    int                shutdown;
    std::atomic<int>* next_query; // [优化] 使用 C++11 atomic 保证内存模型
} query_static_param_t;

static void* query_static_thread_func(void* arg) {
    query_static_param_t* p = (query_static_param_t*)arg;

    // [优化] 批处理大小：每次原子抢占多个任务，减少 CPU 缓存行伪共享问题
    const int BATCH_SIZE = 8; 

    while (1) {
        sem_wait(p->sem_start);
        if (p->shutdown) break;

        while (true) {
            // 获取任务批次
            int start_idx = p->next_query->fetch_add(BATCH_SIZE, std::memory_order_relaxed);
            if (start_idx >= (int)p->n_queries) break;

            int end_idx = std::min(start_idx + BATCH_SIZE, (int)p->n_queries);
            
            for (int idx = start_idx; idx < end_idx; ++idx) {
                float* query = p->queries + idx * p->vecdim;
                auto heap = flat_search(p->base, query, p->base_number, p->vecdim, p->k);

                extract_heap_to_arrays(heap, p->results[idx].dists, p->results[idx].ids);
                p->results[idx].cnt = heap.size();
            }
        }
        sem_post(p->sem_done);
    }
    return NULL;
}

struct query_pthread_pool_t {
    std::vector<pthread_t>            handles;
    std::vector<query_static_param_t> params;
    std::vector<sem_t>                sem_starts;
    std::vector<sem_t>                sem_dones;
    int                               n_threads;
    std::atomic<int>                  global_next_query; 
};

static query_pthread_pool_t* g_query_pool = NULL;
static std::mutex g_pool_mutex; // [优化] 保证全局池初始化的线程安全

static query_pthread_pool_t* get_or_create_query_pool(int n_threads) {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    
    if (g_query_pool) {
        // 防止由于重复调用且线程数不一致导致的逻辑混乱
        assert(g_query_pool->n_threads == n_threads && "Thread pool size cannot be changed once initialized");
        return g_query_pool;
    }

    g_query_pool = new query_pthread_pool_t();
    g_query_pool->n_threads = n_threads;
    g_query_pool->handles.resize(n_threads);
    g_query_pool->params.resize(n_threads);
    g_query_pool->sem_starts.resize(n_threads);
    g_query_pool->sem_dones.resize(n_threads);

    for (int t = 0; t < n_threads; ++t) {
        sem_init(&g_query_pool->sem_starts[t], 0, 0);
        sem_init(&g_query_pool->sem_dones[t],  0, 0);
        
        g_query_pool->params[t] = {};
        g_query_pool->params[t].sem_start  = &g_query_pool->sem_starts[t];
        g_query_pool->params[t].sem_done   = &g_query_pool->sem_dones[t];
        g_query_pool->params[t].next_query = &g_query_pool->global_next_query;
        g_query_pool->params[t].shutdown   = 0;
        
        pthread_create(&g_query_pool->handles[t], NULL, query_static_thread_func, &g_query_pool->params[t]);
    }
    return g_query_pool;
}

std::vector<query_result_t> flat_search_query_pthread_static_with_pool(
    float* base, float* queries, size_t base_number, size_t vecdim,
    size_t k, size_t n_queries, int n_threads,
    float** out_all_dists, uint32_t** out_all_ids)
{
    // [优化] 一次性预分配内存：无论是单线程还是多线程都走这个逻辑，彻底修复单线程下 out_all_dists 为空导致的泄漏
    size_t cap = k + 1;
    float* all_dists = (float*)    malloc(n_queries * cap * sizeof(float));
    uint32_t* all_ids   = (uint32_t*) malloc(n_queries * cap * sizeof(uint32_t));
    
    if (out_all_dists) *out_all_dists = all_dists;
    if (out_all_ids)   *out_all_ids   = all_ids;

    std::vector<query_result_t> results(n_queries);
    for (size_t qi = 0; qi < n_queries; ++qi) {
        results[qi].dists = all_dists + qi * cap;
        results[qi].ids   = all_ids   + qi * cap;
        results[qi].cnt   = 0;
    }

    if (n_threads <= 1 || n_queries <= 1) {
        for (size_t qi = 0; qi < n_queries; ++qi) {
            auto heap = flat_search(base, queries + qi * vecdim, base_number, vecdim, k);
            extract_heap_to_arrays(heap, results[qi].dists, results[qi].ids);
            results[qi].cnt = heap.size();
        }
        return results;
    }

    if ((size_t)n_threads > n_queries) n_threads = (int)n_queries;
    query_pthread_pool_t* pool = get_or_create_query_pool(n_threads);

    pool->global_next_query.store(0, std::memory_order_relaxed);
    
    for (int t = 0; t < pool->n_threads; ++t) {
        pool->params[t].base        = base;
        pool->params[t].queries     = queries;
        pool->params[t].base_number = base_number;
        pool->params[t].vecdim      = vecdim;
        pool->params[t].k           = k;
        pool->params[t].n_queries   = n_queries;
        pool->params[t].results     = results.data();
    }

    for (int t = 0; t < pool->n_threads; ++t) sem_post(&pool->sem_starts[t]);
    for (int t = 0; t < pool->n_threads; ++t) sem_wait(&pool->sem_dones[t]);

    return results;
}

void flat_search_query_pthread_static_destroy() {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    if (!g_query_pool) return;

    for (int t = 0; t < g_query_pool->n_threads; ++t) g_query_pool->params[t].shutdown = 1;
    for (int t = 0; t < g_query_pool->n_threads; ++t) sem_post(&g_query_pool->sem_starts[t]);
    for (int t = 0; t < g_query_pool->n_threads; ++t) pthread_join(g_query_pool->handles[t], NULL);

    for (int t = 0; t < g_query_pool->n_threads; ++t) {
        sem_destroy(&g_query_pool->sem_starts[t]);
        sem_destroy(&g_query_pool->sem_dones[t]);
    }
    
    delete g_query_pool;
    g_query_pool = NULL;
}
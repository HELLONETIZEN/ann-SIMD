#pragma once

#include "SIMD/flat_SIMD_x86.h"
#include <cstdint>
#include <pthread.h>
#include <semaphore.h>
#include <vector>
#include <queue>
#include <cstdlib>

// ==================== Flat-SIMD Pthread 多线程版 ====================
//
// 提供两种线程管理范式：
//   1. 动态线程：每次调用创建/销毁线程
//   2. 静态线程 + 信号量：线程池复用，sem 同步
//
// 两种范式都使用 base-level 并行：将 base 向量均分给各线程，
// 每个线程维护局部 top-k，主线程合并。

// ================================================================
// 公共：局部 top-k 堆操作 + 结果合并
// ================================================================

// 大顶堆向下调整（覆盖堆顶后调用，统一处理插入和替换）
static void heap_push_down(float* dists, uint32_t* ids, int n, int pos) {
    while (true) {
        int largest = pos;
        int l = 2 * pos + 1, r = 2 * pos + 2;
        if (l < n && dists[l] > dists[largest]) largest = l;
        if (r < n && dists[r] > dists[largest]) largest = r;
        if (largest == pos) break;
        float  td = dists[pos]; dists[pos] = dists[largest]; dists[largest] = td;
        uint32_t ti = ids[pos]; ids[pos] = ids[largest];     ids[largest] = ti;
        pos = largest;
    }
}

// 线程共享：局部堆结果
typedef struct {
    float*    dists;
    uint32_t* ids;
    int       cnt;
} local_heap_t;

// 将 base[start..end) 遍历的结果写入 local heap
static void compute_local_heap(
    float* base, float* query, size_t vecdim, size_t k,
    size_t start, size_t end, local_heap_t* out)
{
    size_t cap = k + 1;
    float*    dists = (float*)    malloc(cap * sizeof(float));
    uint32_t* ids   = (uint32_t*) malloc(cap * sizeof(uint32_t));
    int cnt = 0;

    for (size_t i = start; i < end; ++i) {
        float dis = InnerProductSIMD_x86(base + i * vecdim, query, vecdim);

        if (cnt < (int)k) {
            dists[cnt] = dis;
            ids[cnt]   = (uint32_t)i;
            ++cnt;
            if (cnt == (int)k) {
                // 已满 k 个，建堆
                for (int j = k / 2 - 1; j >= 0; --j)
                    heap_push_down(dists, ids, (int)k, j);
            }
        } else if (dis < dists[0]) {
            dists[0] = dis;
            ids[0]   = (uint32_t)i;
            heap_push_down(dists, ids, (int)k, 0);
        }
    }

    out->dists = dists;
    out->ids   = ids;
    out->cnt   = cnt;
}

// 合并多个线程的局部堆 -> 全局 top-k
static std::priority_queue<std::pair<float, uint32_t>>
merge_local_heaps(local_heap_t* heaps, int n, size_t k) {
    std::vector<std::pair<float,uint32_t>> top_k;
    top_k.reserve(k);

    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < heaps[t].cnt; ++j) {
            float d = heaps[t].dists[j];
            uint32_t id = heaps[t].ids[j];
            if ((int)top_k.size() < (int)k) {
                top_k.push_back({d, id});
                if ((int)top_k.size() == (int)k)
                    std::make_heap(top_k.begin(), top_k.end(),
                        [](auto& a, auto& b){ return a.first < b.first; });
            } else if (d < top_k.front().first) {
                std::pop_heap(top_k.begin(), top_k.end(),
                    [](auto& a, auto& b){ return a.first < b.first; });
                top_k.back() = {d, id};
                std::push_heap(top_k.begin(), top_k.end(),
                    [](auto& a, auto& b){ return a.first < b.first; });
            }
        }
    }

    std::priority_queue<std::pair<float, uint32_t>> result;
    for (auto& pr : top_k) result.push(pr);
    return result;
}

// ================================================================
// 版本 1：动态线程
// 每次调用创建 n_threads 个 pthread，join 后销毁
// ================================================================

typedef struct {
    float*    base;
    float*    query;
    size_t    vecdim;
    size_t    k;
    size_t    start;
    size_t    end;
    local_heap_t result;   // 输出
} dynamic_param_t;

static void* dynamic_thread_func(void* arg) {
    dynamic_param_t* p = (dynamic_param_t*)arg;
    compute_local_heap(p->base, p->query, p->vecdim, p->k,
                       p->start, p->end, &p->result);
    pthread_exit(NULL);
}

std::priority_queue<std::pair<float, uint32_t>>
flat_search_pthread_dynamic(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int n_threads)
{
    if (n_threads <= 1)
        return flat_search(base, query, base_number, vecdim, k);

    size_t chunk = (base_number + n_threads - 1) / n_threads;

    pthread_t*      handles = (pthread_t*)      malloc(n_threads * sizeof(pthread_t));
    dynamic_param_t* params = (dynamic_param_t*) malloc(n_threads * sizeof(dynamic_param_t));

    for (int t = 0; t < n_threads; ++t) {
        size_t s = t * chunk;
        size_t e = (s + chunk > base_number) ? base_number : s + chunk;
        params[t] = {base, query, vecdim, k, s, e, {NULL, NULL, 0}};
        pthread_create(&handles[t], NULL, dynamic_thread_func, &params[t]);
    }

    for (int t = 0; t < n_threads; ++t)
        pthread_join(handles[t], NULL);

    auto result = merge_local_heaps(&params[0].result, n_threads, k);

    for (int t = 0; t < n_threads; ++t) {
        free(params[t].result.dists);
        free(params[t].result.ids);
    }
    free(handles);
    free(params);
    return result;
}

// ================================================================
// 版本 2：静态线程 + 信号量同步
// 线程池在首次调用时创建，通过 sem 同步多轮 query
// ================================================================

typedef struct {
    int          t_id;
    float*       base;
    float*       query;       // 主线程设置，线程读取
    size_t       vecdim;
    size_t       k;
    size_t       start;
    size_t       end;
    local_heap_t result;      // 输出
    sem_t*       sem_start;   // 主线程 post，worker wait
    sem_t*       sem_done;    // worker post，主线程 wait
    int          shutdown;    // 1 = 退出
} static_param_t;

static void* static_thread_func(void* arg) {
    static_param_t* p = (static_param_t*)arg;

    while (1) {
        sem_wait(p->sem_start);
        if (p->shutdown) break;

        // 释放上一轮的内存
        free(p->result.dists);
        free(p->result.ids);
        p->result.dists = NULL;
        p->result.ids   = NULL;
        p->result.cnt   = 0;

        compute_local_heap(p->base, p->query, p->vecdim, p->k,
                           p->start, p->end, &p->result);

        sem_post(p->sem_done);
    }
    return NULL;
}

// 静态线程的上下文（跨多轮 query 复用）
struct pthread_pool_t {
    pthread_t*      handles;
    static_param_t* params;
    int             n_threads;
    sem_t           sem_start;
    sem_t           sem_done;
};

static pthread_pool_t* g_pool = NULL;

static pthread_pool_t* get_or_create_pool(
    float* base, size_t base_number, size_t vecdim, size_t k, int n_threads)
{
    if (g_pool) return g_pool;

    g_pool = (pthread_pool_t*) malloc(sizeof(pthread_pool_t));
    g_pool->n_threads = n_threads;
    g_pool->handles   = (pthread_t*)      malloc(n_threads * sizeof(pthread_t));
    g_pool->params    = (static_param_t*) malloc(n_threads * sizeof(static_param_t));
    sem_init(&g_pool->sem_start, 0, 0);
    sem_init(&g_pool->sem_done,  0, 0);

    size_t chunk = (base_number + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        size_t s = t * chunk;
        size_t e = (s + chunk > base_number) ? base_number : s + chunk;
        g_pool->params[t] = {t, base, NULL, vecdim, k, s, e,
                             {NULL, NULL, 0},
                             &g_pool->sem_start, &g_pool->sem_done, 0};
        pthread_create(&g_pool->handles[t], NULL,
                       static_thread_func, &g_pool->params[t]);
    }
    return g_pool;
}

std::priority_queue<std::pair<float, uint32_t>>
flat_search_pthread_static(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int n_threads)
{
    if (n_threads <= 1)
        return flat_search(base, query, base_number, vecdim, k);

    pthread_pool_t* pool = get_or_create_pool(base, base_number, vecdim, k, n_threads);

    // 设置 query，唤醒所有 worker
    for (int t = 0; t < pool->n_threads; ++t)
        pool->params[t].query = query;

    for (int t = 0; t < pool->n_threads; ++t)
        sem_post(&pool->sem_start);

    // 等待所有 worker 完成
    for (int t = 0; t < pool->n_threads; ++t)
        sem_wait(&pool->sem_done);

    return merge_local_heaps(&pool->params[0].result, pool->n_threads, k);
}

// 销毁线程池（程序结束时调用）
void flat_search_pthread_static_destroy() {
    if (!g_pool) return;

    for (int t = 0; t < g_pool->n_threads; ++t)
        g_pool->params[t].shutdown = 1;

    for (int t = 0; t < g_pool->n_threads; ++t)
        sem_post(&g_pool->sem_start);

    for (int t = 0; t < g_pool->n_threads; ++t)
        pthread_join(g_pool->handles[t], NULL);

    for (int t = 0; t < g_pool->n_threads; ++t) {
        free(g_pool->params[t].result.dists);
        free(g_pool->params[t].result.ids);
    }
    sem_destroy(&g_pool->sem_start);
    sem_destroy(&g_pool->sem_done);
    free(g_pool->handles);
    free(g_pool->params);
    free(g_pool);
    g_pool = NULL;
}

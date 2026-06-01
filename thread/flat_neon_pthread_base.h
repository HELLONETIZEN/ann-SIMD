#pragma once

#include "flat_SIMD_neon.h"
#include <cstdint>
#include <pthread.h>
#include <semaphore.h>
#include <vector>
#include <queue>
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <cassert>

// 前置声明
void flat_search_pthread_static_destroy();

// ================================================================
// 公共：局部 top-k 堆操作 + 结果合并
// ================================================================

// 大顶堆向下调整（内联以提升性能）
inline void heap_push_down(float* dists, uint32_t* ids, int n, int pos) {
    while (true) {
        int largest = pos;
        int l = 2 * pos + 1, r = 2 * pos + 2;
        if (l < n && dists[l] > dists[largest]) largest = l;
        if (r < n && dists[r] > dists[largest]) largest = r;
        if (largest == pos) break;
        
        std::swap(dists[pos], dists[largest]);
        std::swap(ids[pos], ids[largest]);
        pos = largest;
    }
}

typedef struct {
    float* dists;
    uint32_t* ids;
    int       cnt;
} local_heap_t;

// 将 base[start..end) 遍历的结果写入 local heap
static void compute_local_heap(
    float* base, float* query, size_t vecdim, size_t k,
    size_t start, size_t end, local_heap_t* out)
{
    float* dists = out->dists;
    uint32_t* ids   = out->ids;
    int cnt = 0;

    for (size_t i = start; i < end; ++i) {
        float dis = InnerProductSIMDNeon(base + i * vecdim, query, vecdim);

        if (cnt < (int)k) {
            dists[cnt] = dis;
            ids[cnt]   = (uint32_t)i;
            ++cnt;
            if (cnt == (int)k) {
                for (int j = k / 2 - 1; j >= 0; --j) {
                    heap_push_down(dists, ids, (int)k, j);
                }
            }
        } else if (dis < dists[0]) {
            dists[0] = dis;
            ids[0]   = (uint32_t)i;
            heap_push_down(dists, ids, (int)k, 0);
        }
    }
    out->cnt = cnt;
}

// 合并多个线程的局部堆
static std::priority_queue<std::pair<float, uint32_t>>
merge_local_heaps(const std::vector<local_heap_t>& heaps, size_t k) {
    std::vector<std::pair<float, uint32_t>> top_k;
    top_k.reserve(k);

    for (const auto& heap : heaps) {
        for (int j = 0; j < heap.cnt; ++j) {
            float d = heap.dists[j];
            uint32_t id = heap.ids[j];
            
            if (top_k.size() < k) {
                top_k.push_back({d, id});
                if (top_k.size() == k) {
                    std::make_heap(top_k.begin(), top_k.end());
                }
            } else if (d < top_k.front().first) {
                std::pop_heap(top_k.begin(), top_k.end());
                top_k.back() = {d, id};
                std::push_heap(top_k.begin(), top_k.end());
            }
        }
    }

    std::priority_queue<std::pair<float, uint32_t>> result;
    for (auto& pr : top_k) result.push(pr);
    return result;
}

// ================================================================
// 版本 1：动态线程
// ================================================================

typedef struct {
    float* base;
    float* query;
    size_t    vecdim;
    size_t    k;
    size_t    start;
    size_t    end;
    local_heap_t result;
} dynamic_param_t;

static void* dynamic_thread_func(void* arg) {
    dynamic_param_t* p = (dynamic_param_t*)arg;
    compute_local_heap(p->base, p->query, p->vecdim, p->k, p->start, p->end, &p->result);
    pthread_exit(NULL);
}

std::priority_queue<std::pair<float, uint32_t>>
flat_search_pthread_dynamic(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int n_threads)
{
    if (n_threads <= 1) return flat_search(base, query, base_number, vecdim, k);

    size_t chunk = (base_number + n_threads - 1) / n_threads;
    std::vector<pthread_t> handles(n_threads);
    std::vector<dynamic_param_t> params(n_threads);
    
    // 使用 std::vector 管理生命周期，防止异常时的内存泄漏
    std::vector<std::vector<float>>    buffer_dists(n_threads, std::vector<float>(k + 1));
    std::vector<std::vector<uint32_t>> buffer_ids(n_threads, std::vector<uint32_t>(k + 1));

    for (int t = 0; t < n_threads; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(s + chunk, base_number);
        params[t] = {base, query, vecdim, k, s, e, 
                     {buffer_dists[t].data(), buffer_ids[t].data(), 0}};
        pthread_create(&handles[t], NULL, dynamic_thread_func, &params[t]);
    }

    std::vector<local_heap_t> temp_heaps(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        pthread_join(handles[t], NULL);
        temp_heaps[t] = params[t].result;
    }

    return merge_local_heaps(temp_heaps, k);
}

// ================================================================
// 版本 2：静态线程 + 信号量同步
// ================================================================

typedef struct {
    int          t_id;
    float* base;      // 【修复】每次查询由主线程动态更新
    float* query;     
    size_t       vecdim;
    size_t       k;
    size_t       start;     // 【修复】每次查询由主线程动态更新
    size_t       end;
    local_heap_t result;
    sem_t* sem_start;
    sem_t* sem_done;
    int          shutdown;
} static_param_t;

static void* static_thread_func(void* arg) {
    static_param_t* p = (static_param_t*)arg;
    while (1) {
        sem_wait(p->sem_start);
        if (p->shutdown) break;
        // 此时 base, query, start, end 均已被主线程更新完毕
        compute_local_heap(p->base, p->query, p->vecdim, p->k, p->start, p->end, &p->result);
        sem_post(p->sem_done);
    }
    return NULL;
}

struct pthread_pool_t {
    std::vector<pthread_t>      handles;
    std::vector<static_param_t> params;
    std::vector<sem_t>          sem_starts;
    std::vector<sem_t>          sem_dones;
    
    // 内存池：为所有线程统一管理堆内存
    std::vector<float>          all_dists_buffer;
    std::vector<uint32_t>       all_ids_buffer;
    
    int    n_threads;
    size_t k;
};

static pthread_pool_t* g_pool = NULL;
static std::mutex g_pool_mutex; // 确保单例安全

static pthread_pool_t* get_or_create_pool(size_t vecdim, size_t k, int n_threads) {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    
    if (g_pool) {
        if (g_pool->k != k || g_pool->n_threads != n_threads) {
            flat_search_pthread_static_destroy(); // 参数变更，销毁重建
        } else {
            return g_pool;
        }
    }

    g_pool = new pthread_pool_t();
    g_pool->n_threads = n_threads;
    g_pool->k = k;
    
    g_pool->handles.resize(n_threads);
    g_pool->params.resize(n_threads);
    g_pool->sem_starts.resize(n_threads);
    g_pool->sem_dones.resize(n_threads);
    
    size_t cap = k + 1;
    g_pool->all_dists_buffer.resize(n_threads * cap);
    g_pool->all_ids_buffer.resize(n_threads * cap);

    for (int t = 0; t < n_threads; ++t) {
        sem_init(&g_pool->sem_starts[t], 0, 0);
        sem_init(&g_pool->sem_dones[t],  0, 0);
        
        g_pool->params[t] = {};
        g_pool->params[t].t_id = t;
        g_pool->params[t].vecdim = vecdim;
        g_pool->params[t].k = k;
        g_pool->params[t].result = {
            g_pool->all_dists_buffer.data() + t * cap,
            g_pool->all_ids_buffer.data()   + t * cap,
            0
        };
        g_pool->params[t].sem_start = &g_pool->sem_starts[t];
        g_pool->params[t].sem_done  = &g_pool->sem_dones[t];
        g_pool->params[t].shutdown  = 0;
        
        pthread_create(&g_pool->handles[t], NULL, static_thread_func, &g_pool->params[t]);
    }
    return g_pool;
}

std::priority_queue<std::pair<float, uint32_t>>
flat_search_pthread_static(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, int n_threads)
{
    if (n_threads <= 1) return flat_search(base, query, base_number, vecdim, k);

    // 获取或创建线程池（去除了对 base 强绑定的依赖）
    pthread_pool_t* pool = get_or_create_pool(vecdim, k, n_threads);

    size_t chunk = (base_number + n_threads - 1) / n_threads;

    // 【核心修复】每次查询都必须重新分发任务上下文
    for (int t = 0; t < pool->n_threads; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(s + chunk, base_number);
        pool->params[t].base  = base;
        pool->params[t].query = query;
        pool->params[t].start = s;
        pool->params[t].end   = e;
        sem_post(&pool->sem_starts[t]); // 唤醒
    }

    for (int t = 0; t < pool->n_threads; ++t) {
        sem_wait(&pool->sem_dones[t]); // 同步等待
    }

    std::vector<local_heap_t> temp_heaps(pool->n_threads);
    for (int t = 0; t < pool->n_threads; ++t) {
        temp_heaps[t] = pool->params[t].result;
    }
    return merge_local_heaps(temp_heaps, k);
}

void flat_search_pthread_static_destroy() {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    if (!g_pool) return;

    for (int t = 0; t < g_pool->n_threads; ++t) g_pool->params[t].shutdown = 1;
    for (int t = 0; t < g_pool->n_threads; ++t) sem_post(&g_pool->sem_starts[t]);
    for (int t = 0; t < g_pool->n_threads; ++t) pthread_join(g_pool->handles[t], NULL);

    for (int t = 0; t < g_pool->n_threads; ++t) {
        sem_destroy(&g_pool->sem_starts[t]);
        sem_destroy(&g_pool->sem_dones[t]);
    }

    delete g_pool;
    g_pool = NULL;
}
#pragma once

#include <pthread.h>
#include <atomic>
#include <vector>
#include <queue>
#include <algorithm> 
#include "IVF_simd.h" 

// ==============================================================================
// 1. Query 级并行 (适合 Batch 批量查询)
// ==============================================================================

struct ivf_query_param_t {
    const IVFDataSIMD* index;
    const float* queries;
    size_t k;
    size_t nprobe;
    
    // Static 专用
    size_t start_q;
    size_t end_q;
    
    // Dynamic 专用
    std::atomic<size_t>* next_q;
    size_t total_q;

    std::vector<std::priority_queue<ScorePair>>* results;
};

// --- Thread Func: Query Static ---
static void* ivf_query_static_thread(void* arg) {
    auto* p = (ivf_query_param_t*)arg;
    size_t dim = p->index->dim;
    // 如果 start_q >= end_q，循环直接不会执行，线程安全退出
    for (size_t qi = p->start_q; qi < p->end_q; ++qi) {
        (*p->results)[qi] = search_ivf_simd(*p->index, p->queries + qi * dim, p->k, p->nprobe);
    }
    pthread_exit(NULL);
}

// --- Thread Func: Query Dynamic ---
static void* ivf_query_dynamic_thread(void* arg) {
    auto* p = (ivf_query_param_t*)arg;
    size_t dim = p->index->dim;
    while (true) {
        size_t qi = p->next_q->fetch_add(1); 
        if (qi >= p->total_q) break;
        (*p->results)[qi] = search_ivf_simd(*p->index, p->queries + qi * dim, p->k, p->nprobe);
    }
    pthread_exit(NULL);
}

// === 接口: Query 级并行 ===
inline std::vector<std::priority_queue<ScorePair>> search_ivf_batch_pthread_query(
    const IVFDataSIMD& index, const float* queries, size_t num_queries, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    std::vector<std::priority_queue<ScorePair>> results(num_queries);
    if (n_threads <= 1) {
        for (size_t i = 0; i < num_queries; ++i) {
            results[i] = search_ivf_simd(index, queries + i * index.dim, k, nprobe);
        }
        return results;
    }

    std::vector<pthread_t> handles(n_threads);
    std::vector<ivf_query_param_t> params(n_threads);
    std::atomic<size_t> next_q(0);
    size_t chunk = (num_queries + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        params[t].index = &index;
        params[t].queries = queries;
        params[t].k = k;
        params[t].nprobe = nprobe;
        params[t].results = &results;
        
        if (use_dynamic) {
            params[t].next_q = &next_q;
            params[t].total_q = num_queries;
            pthread_create(&handles[t], NULL, ivf_query_dynamic_thread, &params[t]);
        } else {
            params[t].start_q = t * chunk;
            params[t].end_q = std::min((t + 1) * chunk, num_queries);
            pthread_create(&handles[t], NULL, ivf_query_static_thread, &params[t]);
        }
    }

    for (int t = 0; t < n_threads; ++t) {
        // 【核心修复】：无论该线程是否分到了任务，只要它被 create 出来了，就必须无条件 join！
        // 否则会造成悬空指针（Use-After-Free）引发 Segfault！
        pthread_join(handles[t], NULL);
    }
    return results;
}

// ==============================================================================
// 2. 簇级并行 (Cluster-Level, Map-Reduce 架构)
// ==============================================================================

struct ivf_cluster_param_t {
    const IVFDataSIMD* index;
    const float* query;
    const std::vector<uint32_t>* selected_clusters;
    size_t k;
    
    // Static 专用
    size_t start_c;
    size_t end_c;
    
    // Dynamic 专用
    std::atomic<size_t>* next_c;
    
    // Map-Reduce 的 Local Heap
    std::vector<ScorePair> local_heap; 
};

// 扫簇逻辑
inline void scan_cluster(const IVFDataSIMD* index, const float* query, uint32_t c, 
                         size_t k, std::vector<ScorePair>& heap) {
    size_t start = index->list_offsets[c];
    size_t end   = index->list_offsets[c + 1];
    
    for (size_t i = start; i < end; ++i) {
        float dist = l2_distance_simd(query, &index->rearranged_base[i * index->dim], index->dim);
        if (heap.size() < k) {
            heap.push_back({dist, index->rearranged_ids[i]});
            if (heap.size() == k) std::make_heap(heap.begin(), heap.end());
        } else if (dist < heap.front().first) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {dist, index->rearranged_ids[i]};
            std::push_heap(heap.begin(), heap.end());
        }
    }
}

// --- Thread Func: Cluster Static ---
static void* ivf_cluster_static_thread(void* arg) {
    auto* p = (ivf_cluster_param_t*)arg;
    p->local_heap.reserve(p->k + 1);
    
    for (size_t idx = p->start_c; idx < p->end_c; ++idx) {
        uint32_t c = (*p->selected_clusters)[idx];
        scan_cluster(p->index, p->query, c, p->k, p->local_heap);
    }
    pthread_exit(NULL);
}

// --- Thread Func: Cluster Dynamic ---
static void* ivf_cluster_dynamic_thread(void* arg) {
    auto* p = (ivf_cluster_param_t*)arg;
    p->local_heap.reserve(p->k + 1);
    size_t total_c = p->selected_clusters->size();
    
    while (true) {
        size_t idx = p->next_c->fetch_add(1); 
        if (idx >= total_c) break;
        uint32_t c = (*p->selected_clusters)[idx];
        scan_cluster(p->index, p->query, c, p->k, p->local_heap);
    }
    pthread_exit(NULL);
}

// === 接口: 簇级并行 ===
inline std::priority_queue<ScorePair> search_ivf_single_pthread_cluster(
    const IVFDataSIMD& index, const float* query, 
    size_t k, size_t nprobe, int n_threads, bool use_dynamic) 
{
    std::priority_queue<ScorePair> coarse_heap; 
    for (size_t c = 0; c < index.nlist; ++c) {
        float dist = l2_distance_simd(query, &index.centroids[c * index.dim], index.dim);
        if (coarse_heap.size() < nprobe) coarse_heap.push({dist, static_cast<uint32_t>(c)});
        else if (dist < coarse_heap.top().first) {
            coarse_heap.pop(); coarse_heap.push({dist, static_cast<uint32_t>(c)});
        }
    }

    std::vector<uint32_t> selected_clusters;
    selected_clusters.reserve(nprobe);
    while (!coarse_heap.empty()) {
        selected_clusters.push_back(coarse_heap.top().second);
        coarse_heap.pop();
    }

    if (n_threads <= 1) {
        return search_ivf_simd(index, query, k, nprobe);
    }

    std::vector<pthread_t> handles(n_threads);
    std::vector<ivf_cluster_param_t> params(n_threads);
    std::atomic<size_t> next_c(0);
    size_t chunk = (nprobe + n_threads - 1) / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        params[t].index = &index;
        params[t].query = query;
        params[t].selected_clusters = &selected_clusters;
        params[t].k = k;
        
        if (use_dynamic) {
            params[t].next_c = &next_c;
            pthread_create(&handles[t], NULL, ivf_cluster_dynamic_thread, &params[t]);
        } else {
            params[t].start_c = t * chunk;
            params[t].end_c = std::min((t + 1) * chunk, nprobe);
            pthread_create(&handles[t], NULL, ivf_cluster_static_thread, &params[t]);
        }
    }

    std::priority_queue<ScorePair> global_heap; 
    for (int t = 0; t < n_threads; ++t) {
        // 【核心修复】：必须先无条件 Join 等待线程物理结束！
        pthread_join(handles[t], NULL);
        
        // 线程结束后，安全地将其维护的局部堆合并进入全局堆
        // (如果该线程没分到任务，它的 local_heap 就是空的，合并也是安全的跳过)
        for (const auto& item : params[t].local_heap) {
            if (global_heap.size() < k) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.pop();
                global_heap.push(item);
            }
        }
    }
    return global_heap;
}
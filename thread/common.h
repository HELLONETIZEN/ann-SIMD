// ========================================================================
// common.h — 共享的数据加载、recall 计时工具
// ========================================================================

#ifndef COMMON_H
#define COMMON_H

#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <algorithm>
#include <queue>
#include <sys/time.h>

// ========================================================================
// 数据加载
// ========================================================================

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d)
{
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n,4);
    fin.read((char*)&d,4);
    T* data = new T[n*d];
    int sz = sizeof(T);
    for(int i = 0; i < n; ++i){
        fin.read(((char*)data + i*d*sz), d*sz);
    }
    fin.close();

    std::cerr<<"load data "<<data_path<<"\n";
    std::cerr<<"dimension: "<<d<<"  number:"<<n<<"  size_per_element:"<<sizeof(T)<<"\n";

    return data;
}

// ========================================================================
// 计时辅助宏
// ========================================================================

#define TIMER_DEFINE() struct timeval tv_s, tv_e
#define TIMER_START() gettimeofday(&tv_s, NULL)
#define TIMER_END_MS() ( ((tv_e.tv_sec * 1000000ULL + tv_e.tv_usec) \
                        - (tv_s.tv_sec * 1000000ULL + tv_s.tv_usec)) / 1000.0 )
#define TIMER_STOP()  gettimeofday(&tv_e, NULL)

// ========================================================================
// Recall 计算
// ========================================================================

float compute_recall(const std::priority_queue<std::pair<float, uint32_t>>& result,
                     const std::set<uint32_t>& gtset, size_t k) {
    auto tmp = result;
    size_t acc = 0;
    while (!tmp.empty()) { if (gtset.count(tmp.top().second)) ++acc; tmp.pop(); }
    return (float)acc / k;
}

// ========================================================================
// 预构建 GT 集合
// ========================================================================

std::vector<std::set<uint32_t>> build_gt_sets(const int* gt_all, size_t n, size_t k, size_t gt_d) {
    std::vector<std::set<uint32_t>> gt_sets(n);
    for (size_t qi = 0; qi < n; ++qi)
        for (size_t j = 0; j < k && j < gt_d; ++j)
            gt_sets[qi].insert(gt_all[qi * gt_d + j]);
    return gt_sets;
}

#endif // COMMON_H

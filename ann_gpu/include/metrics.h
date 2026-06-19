#pragma once

#include "ann_types.h"

#include <algorithm>
#include <cstddef>
#include <unordered_set>

namespace ann {

inline double recall_at_k(const SearchResult& result,
                          const std::vector<int>& groundtruth,
                          std::size_t gt_dim) {
    if (result.k == 0 || result.nquery == 0 || gt_dim == 0) {
        return 0.0;
    }

    double total = 0.0;
    for (std::size_t q = 0; q < result.nquery; ++q) {
        std::unordered_set<int> gt_set;
        const std::size_t gt_take = std::min(result.k, gt_dim);
        gt_set.reserve(gt_take * 2 + 1);
        for (std::size_t i = 0; i < gt_take; ++i) {
            const int id = groundtruth[q * gt_dim + i];
            if (id >= 0) {
                gt_set.insert(id);
            }
        }

        std::size_t hit = 0;
        for (std::size_t i = 0; i < result.k; ++i) {
            const int id = result.ids[q * result.k + i];
            if (gt_set.find(id) != gt_set.end()) {
                ++hit;
            }
        }
        total += static_cast<double>(hit) / static_cast<double>(result.k);
    }
    return total / static_cast<double>(result.nquery);
}

}  // namespace ann

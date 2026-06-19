#pragma once

#include "ann_types.h"

#include <string>

namespace ann {

bool index_file_exists(const std::string& path);

void save_ivf_index(const IVFIndex& index, const std::string& path);
IVFIndex load_ivf_index(const std::string& path);

void save_ivfpq_index(const IVFPQIndex& index, const std::string& path);
IVFPQIndex load_ivfpq_index(const std::string& path);

}  // namespace ann

#pragma once

#include "ann_types.h"

#include <cstddef>
#include <string>
#include <vector>

namespace ann {

Dataset load_deep100k(const std::string& data_dir,
                      std::size_t max_base,
                      std::size_t max_query);

std::string default_data_dir();

}  // namespace ann

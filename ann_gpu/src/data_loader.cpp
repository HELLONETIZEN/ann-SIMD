#include "data_loader.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ann {
namespace {

std::string join_path(const std::string& dir, const std::string& file) {
    if (dir.empty() || dir == ".") {
        return file;
    }
    if (dir.back() == '/') {
        return dir + file;
    }
    return dir + "/" + file;
}

bool file_exists(const std::string& path) {
    std::ifstream fin(path, std::ios::binary);
    return static_cast<bool>(fin);
}

template <typename T>
std::vector<T> load_bin_matrix(const std::string& path,
                               std::size_t& n_out,
                               std::size_t& d_out,
                               std::size_t max_rows) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        throw std::runtime_error("failed to open " + path);
    }

    uint32_t n_file = 0;
    uint32_t d_file = 0;
    fin.read(reinterpret_cast<char*>(&n_file), sizeof(uint32_t));
    fin.read(reinterpret_cast<char*>(&d_file), sizeof(uint32_t));
    if (!fin) {
        throw std::runtime_error("failed to read matrix header from " + path);
    }

    n_out = max_rows == 0 ? n_file : std::min<std::size_t>(n_file, max_rows);
    d_out = d_file;
    std::vector<T> data(n_out * d_out);

    const std::size_t row_bytes = d_out * sizeof(T);
    for (std::size_t i = 0; i < n_out; ++i) {
        fin.read(reinterpret_cast<char*>(data.data() + i * d_out),
                 static_cast<std::streamsize>(row_bytes));
        if (!fin) {
            throw std::runtime_error("short read in " + path);
        }
    }

    std::cerr << "load data " << path << " rows=" << n_out
              << " dim=" << d_out << " sizeof(T)=" << sizeof(T) << "\n";
    return data;
}

}  // namespace

std::string default_data_dir() {
    if (file_exists("../anndata/DEEP100K.base.100k.fbin")) {
        return "../anndata";
    }
    return "anndata";
}

Dataset load_deep100k(const std::string& data_dir,
                      std::size_t max_base,
                      std::size_t max_query) {
    Dataset dataset;
    std::size_t query_dim = 0;
    std::size_t base_dim = 0;

    dataset.query = load_bin_matrix<float>(
        join_path(data_dir, "DEEP100K.query.fbin"),
        dataset.nquery,
        query_dim,
        max_query);

    dataset.base = load_bin_matrix<float>(
        join_path(data_dir, "DEEP100K.base.100k.fbin"),
        dataset.nbase,
        base_dim,
        max_base);

    if (query_dim != base_dim) {
        throw std::runtime_error("base/query dimension mismatch");
    }
    dataset.dim = base_dim;

    std::size_t gt_n = 0;
    dataset.gt = load_bin_matrix<int>(
        join_path(data_dir, "DEEP100K.gt.query.100k.top100.bin"),
        gt_n,
        dataset.gt_dim,
        dataset.nquery);
    if (gt_n != dataset.nquery) {
        throw std::runtime_error("query/groundtruth row count mismatch");
    }

    return dataset;
}

}  // namespace ann

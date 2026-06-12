#pragma once

#include <cstdlib>
#include <sstream>
#include <string>

inline std::string hnsw_join_path(const std::string& dir,
                                  const std::string& name) {
    if (name.empty()) return dir;
    if (!name.empty() && name[0] == '/') return name;
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

inline std::string hnsw_fixed_index_dir() {
    const char* env_path = std::getenv("HNSW_INDEX_DIR");
    if (env_path != nullptr && env_path[0] != '\0') {
        std::string path(env_path);
        if (path.back() != '/') path += "/";
        return path;
    }

    const char* user = std::getenv("USER");
    if (user != nullptr && user[0] != '\0') {
        return std::string("/home/") + user + "/file/indices/";
    }

    return "./file/indices/";
}

inline void hnsw_ensure_dir_for_file(const std::string& file_path) {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos) return;

    const std::string dir = file_path.substr(0, slash);
    if (!dir.empty()) {
        std::system(("mkdir -p '" + dir + "'").c_str());
    }
}

inline std::string hnsw_make_flat_index_name(size_t M, size_t ef_construction) {
    std::ostringstream oss;
    oss << "hnsw_M" << M << "_efC" << ef_construction << ".index";
    return oss.str();
}

inline std::string hnsw_make_ensemble_prefix(size_t num_indexes,
                                             size_t M,
                                             size_t ef_construction) {
    std::ostringstream oss;
    oss << "ensemble_N" << num_indexes
        << "_M" << M
        << "_efC" << ef_construction;
    return oss.str();
}

inline std::string hnsw_make_ensemble_index_name(size_t num_indexes,
                                                 size_t M,
                                                 size_t ef_construction,
                                                 size_t local_index_id) {
    std::ostringstream oss;
    oss << hnsw_make_ensemble_prefix(num_indexes, M, ef_construction)
        << "_idx" << local_index_id << ".index";
    return oss.str();
}

inline std::string hnsw_make_light_prefix(size_t partitions,
                                          size_t probes,
                                          size_t M,
                                          size_t ef_construction) {
    std::ostringstream oss;
    oss << "light_P" << partitions
        << "_probe" << probes
        << "_M" << M
        << "_efC" << ef_construction;
    return oss.str();
}

inline std::string hnsw_make_light_partition_index_name(size_t partitions,
                                                        size_t probes,
                                                        size_t M,
                                                        size_t ef_construction,
                                                        size_t partition_id) {
    std::ostringstream oss;
    oss << hnsw_make_light_prefix(partitions, probes, M, ef_construction)
        << "_part" << partition_id << ".index";
    return oss.str();
}

inline std::string hnsw_make_hybrid_prefix(size_t nlist,
                                           size_t M,
                                           size_t ef_construction) {
    std::ostringstream oss;
    oss << "hybrid_nlist" << nlist
        << "_M" << M
        << "_efC" << ef_construction;
    return oss.str();
}

inline std::string hnsw_make_hybrid_cluster_index_name(size_t nlist,
                                                       size_t M,
                                                       size_t ef_construction,
                                                       size_t cluster_id) {
    std::ostringstream oss;
    oss << hnsw_make_hybrid_prefix(nlist, M, ef_construction)
        << "_cluster" << cluster_id << ".index";
    return oss.str();
}

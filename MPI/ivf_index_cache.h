#pragma once

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

#include "ivf_parallel_build.h"
#include "ivf_test_utils.h"

// Generate cache filename based on dataset and parameters
inline std::string generate_cache_filename(
    const std::string& dataset,
    size_t base_number,
    size_t dim,
    size_t nlist,
    int max_iter) {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "%s_n%zu_d%zu_nlist%zu_maxiter%d.ivf_cache",
             dataset.c_str(), base_number, dim, nlist, max_iter);
    return std::string(buf);
}

// Serialize IVFDataSIMD to binary file
inline bool serialize_ivf_index(
    const IVFDataSIMD& index,
    const std::string& filepath) {
    FILE* f = std::fopen(filepath.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "Failed to open cache file for writing: %s\n", filepath.c_str());
        return false;
    }

    // Write metadata
    size_t dim = index.dim;
    size_t nlist = index.nlist;
    size_t base_count = (index.rearranged_base.size() + dim - 1) / dim;
    
    if (std::fwrite(&dim, sizeof(size_t), 1, f) != 1 ||
        std::fwrite(&nlist, sizeof(size_t), 1, f) != 1 ||
        std::fwrite(&base_count, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to write metadata\n");
        std::fclose(f);
        return false;
    }

    // Write centroids
    size_t centroids_size = index.centroids.size();
    if (std::fwrite(&centroids_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to write centroids size\n");
        std::fclose(f);
        return false;
    }
    if (!index.centroids.empty() &&
        std::fwrite(index.centroids.data(), sizeof(float), 
                   index.centroids.size(), f) != index.centroids.size()) {
        std::fprintf(stderr, "Failed to write centroids data\n");
        std::fclose(f);
        return false;
    }

    // Write list_offsets
    size_t offsets_size = index.list_offsets.size();
    if (std::fwrite(&offsets_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to write offsets size\n");
        std::fclose(f);
        return false;
    }
    if (!index.list_offsets.empty() &&
        std::fwrite(index.list_offsets.data(), sizeof(size_t),
                   index.list_offsets.size(), f) != index.list_offsets.size()) {
        std::fprintf(stderr, "Failed to write offsets data\n");
        std::fclose(f);
        return false;
    }

    // Write rearranged_base
    size_t base_size = index.rearranged_base.size();
    if (std::fwrite(&base_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to write base size\n");
        std::fclose(f);
        return false;
    }
    if (!index.rearranged_base.empty() &&
        std::fwrite(index.rearranged_base.data(), sizeof(float),
                   index.rearranged_base.size(), f) != index.rearranged_base.size()) {
        std::fprintf(stderr, "Failed to write base data\n");
        std::fclose(f);
        return false;
    }

    // Write rearranged_ids
    size_t ids_size = index.rearranged_ids.size();
    if (std::fwrite(&ids_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to write ids size\n");
        std::fclose(f);
        return false;
    }
    if (!index.rearranged_ids.empty() &&
        std::fwrite(index.rearranged_ids.data(), sizeof(uint32_t),
                   index.rearranged_ids.size(), f) != index.rearranged_ids.size()) {
        std::fprintf(stderr, "Failed to write ids data\n");
        std::fclose(f);
        return false;
    }

    std::fclose(f);
    return true;
}

// Deserialize IVFDataSIMD from binary file
inline bool deserialize_ivf_index(
    const std::string& filepath,
    IVFDataSIMD& index) {
    FILE* f = std::fopen(filepath.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "Failed to open cache file for reading: %s\n", filepath.c_str());
        return false;
    }

    // Read metadata
    size_t dim, nlist, base_count;
    if (std::fread(&dim, sizeof(size_t), 1, f) != 1 ||
        std::fread(&nlist, sizeof(size_t), 1, f) != 1 ||
        std::fread(&base_count, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to read metadata\n");
        std::fclose(f);
        return false;
    }

    index.dim = dim;
    index.nlist = nlist;

    // Read centroids
    size_t centroids_size;
    if (std::fread(&centroids_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to read centroids size\n");
        std::fclose(f);
        return false;
    }
    index.centroids.resize(centroids_size);
    if (centroids_size > 0 &&
        std::fread(index.centroids.data(), sizeof(float), 
                  centroids_size, f) != centroids_size) {
        std::fprintf(stderr, "Failed to read centroids data\n");
        std::fclose(f);
        return false;
    }

    // Read list_offsets
    size_t offsets_size;
    if (std::fread(&offsets_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to read offsets size\n");
        std::fclose(f);
        return false;
    }
    index.list_offsets.resize(offsets_size);
    if (offsets_size > 0 &&
        std::fread(index.list_offsets.data(), sizeof(size_t),
                  offsets_size, f) != offsets_size) {
        std::fprintf(stderr, "Failed to read offsets data\n");
        std::fclose(f);
        return false;
    }

    // Read rearranged_base
    size_t base_size;
    if (std::fread(&base_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to read base size\n");
        std::fclose(f);
        return false;
    }
    index.rearranged_base.resize(base_size);
    if (base_size > 0 &&
        std::fread(index.rearranged_base.data(), sizeof(float),
                  base_size, f) != base_size) {
        std::fprintf(stderr, "Failed to read base data\n");
        std::fclose(f);
        return false;
    }

    // Read rearranged_ids
    size_t ids_size;
    if (std::fread(&ids_size, sizeof(size_t), 1, f) != 1) {
        std::fprintf(stderr, "Failed to read ids size\n");
        std::fclose(f);
        return false;
    }
    index.rearranged_ids.resize(ids_size);
    if (ids_size > 0 &&
        std::fread(index.rearranged_ids.data(), sizeof(uint32_t),
                  ids_size, f) != ids_size) {
        std::fprintf(stderr, "Failed to read ids data\n");
        std::fclose(f);
        return false;
    }

    std::fclose(f);
    return true;
}

// Check if cache file exists
inline bool cache_file_exists(const std::string& filepath) {
    struct stat buffer;
    return (stat(filepath.c_str(), &buffer) == 0);
}

// Load or build IVF index with caching
inline IVFDataSIMD load_or_build_ivf_index(
    const float* base_data,
    size_t base_number,
    size_t vecdim,
    size_t nlist,
    int max_iter,
    int build_threads,
    const std::string& cache_dir,
    const std::string& dataset_name) {
    
    // Generate cache filename
    std::string cache_file = cache_dir + "/" + 
        generate_cache_filename(dataset_name, base_number, vecdim, nlist, max_iter);

    IVFDataSIMD index;

    // Try to load from cache
    if (cache_file_exists(cache_file)) {
        std::fprintf(stderr, "[Cache] Loading index from: %s\n", cache_file.c_str());
        if (deserialize_ivf_index(cache_file, index)) {
            std::fprintf(stderr, "[Cache] Index loaded successfully\n");
            return index;
        } else {
            std::fprintf(stderr, "[Cache] Failed to load index, will rebuild\n");
        }
    }

    // Build index if not cached
    std::fprintf(stderr, "[Cache] Index not found, building new index...\n");
    index = build_ivf_parallel(base_data, base_number, vecdim, nlist, max_iter, 
                               build_threads);

    // Try to save to cache
    if (serialize_ivf_index(index, cache_file)) {
        std::fprintf(stderr, "[Cache] Index cached to: %s\n", cache_file.c_str());
    } else {
        std::fprintf(stderr, "[Cache] Warning: Failed to cache index\n");
    }

    return index;
}

// Create cache directory if it doesn't exist
inline bool ensure_cache_dir(const std::string& cache_dir) {
    struct stat st;
    if (stat(cache_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        return true;
    }
    
    // Try to create directory
    if (mkdir(cache_dir.c_str(), 0755) == 0 || 
        (stat(cache_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode))) {
        return true;
    }
    
    std::fprintf(stderr, "Failed to create cache directory: %s\n", cache_dir.c_str());
    return false;
}

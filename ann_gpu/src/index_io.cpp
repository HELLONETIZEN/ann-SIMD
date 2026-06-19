#include "index_io.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ann {
namespace {

constexpr char kIndexMagic[8] = {'A', 'N', 'N', 'G', 'P', 'U', '0', '1'};
constexpr uint32_t kIndexVersion = 1;
constexpr uint32_t kIndexTypeIVF = 1;
constexpr uint32_t kIndexTypeIVFPQ = 2;

struct IndexHeader {
    char magic[8];
    uint32_t version;
    uint32_t type;
    uint32_t dim;
    uint32_t nbase;
    uint32_t nlist;
    uint32_t M;
    uint32_t Ks;
    uint32_t sub_dim;
};

static_assert(std::is_trivially_copyable<IndexHeader>::value,
              "index header must be binary serializable");

template <typename T>
void write_value(std::ofstream& out, const T& value, const std::string& path) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!out) {
        throw std::runtime_error("failed to write index file: " + path);
    }
}

template <typename T>
void read_value(std::ifstream& in, T& value, const std::string& path) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw std::runtime_error("truncated index file: " + path);
    }
}

template <typename T>
void write_vector(std::ofstream& out,
                  const std::vector<T>& values,
                  const std::string& path) {
    const uint64_t size = static_cast<uint64_t>(values.size());
    write_value(out, size, path);
    if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(T)));
        if (!out) {
            throw std::runtime_error("failed to write index array: " + path);
        }
    }
}

template <typename T>
std::vector<T> read_vector(std::ifstream& in,
                           uint64_t expected_size,
                           const std::string& path) {
    uint64_t size = 0;
    read_value(in, size, path);
    if (size != expected_size) {
        throw std::runtime_error("invalid index array length in " + path);
    }
    if (size > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(T))) {
        throw std::runtime_error("index array is too large: " + path);
    }

    std::vector<T> values(static_cast<std::size_t>(size));
    if (!values.empty()) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(T)));
        if (!in) {
            throw std::runtime_error("truncated index array in " + path);
        }
    }
    return values;
}

IndexHeader make_header(uint32_t type,
                        int dim,
                        std::size_t nbase,
                        int nlist,
                        int M,
                        int Ks,
                        int sub_dim) {
    if (dim <= 0 || nlist <= 0 || nbase == 0 ||
        static_cast<std::size_t>(nlist) > nbase ||
        nbase > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("index dimensions cannot be serialized");
    }

    IndexHeader header{};
    std::memcpy(header.magic, kIndexMagic, sizeof(kIndexMagic));
    header.version = kIndexVersion;
    header.type = type;
    header.dim = static_cast<uint32_t>(dim);
    header.nbase = static_cast<uint32_t>(nbase);
    header.nlist = static_cast<uint32_t>(nlist);
    header.M = static_cast<uint32_t>(M);
    header.Ks = static_cast<uint32_t>(Ks);
    header.sub_dim = static_cast<uint32_t>(sub_dim);
    return header;
}

IndexHeader read_header(std::ifstream& in,
                        uint32_t expected_type,
                        const std::string& path) {
    IndexHeader header{};
    read_value(in, header, path);
    if (std::memcmp(header.magic, kIndexMagic, sizeof(kIndexMagic)) != 0) {
        throw std::runtime_error("invalid index magic: " + path);
    }
    if (header.version != kIndexVersion) {
        throw std::runtime_error("unsupported index version: " + path);
    }
    if (header.type != expected_type) {
        throw std::runtime_error("index type does not match requested algorithm: " + path);
    }
    if (header.dim == 0 || header.nbase == 0 || header.nlist == 0 ||
        header.nlist > header.nbase) {
        throw std::runtime_error("invalid index dimensions: " + path);
    }
    return header;
}

void ensure_no_trailing_error(std::ifstream& in, const std::string& path) {
    char extra = 0;
    if (in.read(&extra, 1)) {
        throw std::runtime_error("unexpected trailing data in index file: " + path);
    }
    if (!in.eof()) {
        throw std::runtime_error("failed while validating index file: " + path);
    }
}

}  // namespace

bool index_file_exists(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    return static_cast<bool>(in);
}

void save_ivf_index(const IVFIndex& index, const std::string& path) {
    const std::size_t nbase = index.list_ids.size();
    if (index.centroids.size() != static_cast<std::size_t>(index.nlist) * index.dim ||
        index.list_offsets.size() != static_cast<std::size_t>(index.nlist + 1) ||
        index.list_vectors.size() != nbase * index.dim) {
        throw std::runtime_error("cannot save inconsistent IVF index");
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("failed to create index file: " + path);
    }

    const IndexHeader header =
        make_header(kIndexTypeIVF, index.dim, nbase, index.nlist, 0, 0, 0);
    write_value(out, header, path);
    write_vector(out, index.centroids, path);
    write_vector(out, index.list_offsets, path);
    write_vector(out, index.list_ids, path);
    write_vector(out, index.list_vectors, path);
}

IVFIndex load_ivf_index(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open index file: " + path);
    }

    const IndexHeader header = read_header(in, kIndexTypeIVF, path);
    IVFIndex index;
    index.dim = static_cast<int>(header.dim);
    index.nlist = static_cast<int>(header.nlist);
    index.centroids = read_vector<float>(
        in, static_cast<uint64_t>(header.nlist) * header.dim, path);
    index.list_offsets = read_vector<int>(in, header.nlist + 1, path);
    index.list_ids = read_vector<int>(in, header.nbase, path);
    index.list_vectors = read_vector<float>(
        in, static_cast<uint64_t>(header.nbase) * header.dim, path);
    ensure_no_trailing_error(in, path);

    if (index.list_offsets.front() != 0 ||
        index.list_offsets.back() != static_cast<int>(header.nbase)) {
        throw std::runtime_error("invalid IVF list offsets: " + path);
    }
    for (int list = 0; list < index.nlist; ++list) {
        if (index.list_offsets[list] > index.list_offsets[list + 1]) {
            throw std::runtime_error("non-monotonic IVF list offsets: " + path);
        }
    }
    return index;
}

void save_ivfpq_index(const IVFPQIndex& index, const std::string& path) {
    const std::size_t nbase = index.list_ids.size();
    if (index.M <= 0 || index.Ks <= 1 || index.Ks > 256 ||
        index.sub_dim <= 0 || index.M * index.sub_dim != index.dim ||
        index.centroids.size() != static_cast<std::size_t>(index.nlist) * index.dim ||
        index.list_offsets.size() != static_cast<std::size_t>(index.nlist + 1) ||
        index.pq_codes.size() != nbase * index.M ||
        index.pq_codebooks.size() !=
            static_cast<std::size_t>(index.M) * index.Ks * index.sub_dim) {
        throw std::runtime_error("cannot save inconsistent IVF-PQ index");
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("failed to create index file: " + path);
    }

    const IndexHeader header = make_header(
        kIndexTypeIVFPQ, index.dim, nbase, index.nlist,
        index.M, index.Ks, index.sub_dim);
    write_value(out, header, path);
    write_vector(out, index.centroids, path);
    write_vector(out, index.list_offsets, path);
    write_vector(out, index.list_ids, path);
    write_vector(out, index.pq_codebooks, path);
    write_vector(out, index.pq_codes, path);
}

IVFPQIndex load_ivfpq_index(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open index file: " + path);
    }

    const IndexHeader header = read_header(in, kIndexTypeIVFPQ, path);
    if (header.M == 0 || header.Ks <= 1 || header.Ks > 256 ||
        header.sub_dim == 0 ||
        static_cast<uint64_t>(header.M) * header.sub_dim != header.dim) {
        throw std::runtime_error("invalid IVF-PQ parameters: " + path);
    }

    IVFPQIndex index;
    index.dim = static_cast<int>(header.dim);
    index.nlist = static_cast<int>(header.nlist);
    index.M = static_cast<int>(header.M);
    index.Ks = static_cast<int>(header.Ks);
    index.sub_dim = static_cast<int>(header.sub_dim);
    index.centroids = read_vector<float>(
        in, static_cast<uint64_t>(header.nlist) * header.dim, path);
    index.list_offsets = read_vector<int>(in, header.nlist + 1, path);
    index.list_ids = read_vector<int>(in, header.nbase, path);
    index.pq_codebooks = read_vector<float>(
        in, static_cast<uint64_t>(header.M) * header.Ks * header.sub_dim, path);
    index.pq_codes = read_vector<uint8_t>(
        in, static_cast<uint64_t>(header.nbase) * header.M, path);
    ensure_no_trailing_error(in, path);

    if (index.list_offsets.front() != 0 ||
        index.list_offsets.back() != static_cast<int>(header.nbase)) {
        throw std::runtime_error("invalid IVF-PQ list offsets: " + path);
    }
    for (int list = 0; list < index.nlist; ++list) {
        if (index.list_offsets[list] > index.list_offsets[list + 1]) {
            throw std::runtime_error("non-monotonic IVF-PQ list offsets: " + path);
        }
    }
    return index;
}

}  // namespace ann

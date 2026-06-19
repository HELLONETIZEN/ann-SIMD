#include "ann_types.h"
#include "data_loader.h"
#include "gpu_search.cuh"
#include "index_io.h"
#include "metrics.h"
#include "timer.h"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string level = "all";
    std::string data_dir = ann::default_data_dir();
    int k = 10;
    int batch_size = 128;
    int threads_per_query = 128;
    int nlist = 256;
    int nprobe = 8;
    int kmeans_iters = 5;
    int pq_m = 8;
    int pq_ks = 256;
    int pq_iters = 12;
    int pq_train_size = 65536;
    std::string ivf_index_path;
    std::string ivfpq_index_path;
    bool profile_gpu = false;
    std::size_t max_base = 0;
    std::size_t max_query = 1000;
};

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "  --level 1|2|3|4|all      Experiment level to run\n"
        << "  --data-dir PATH          Directory containing DEEP100K *.fbin/*.bin\n"
        << "  --k K                    top-k, max 128 (default 10)\n"
        << "  --batch-size N           Level 1 matrix batch size (default 128)\n"
        << "  --threads N              Level 2/3 threads per query/list block (default 128)\n"
        << "  --nlist N                IVF list count (default 256)\n"
        << "  --nprobe N               IVF probes, max 64 (default 8)\n"
        << "  --kmeans-iters N         CPU IVF training iterations (default 5)\n"
        << "  --pq-m N                 IVF-PQ subspace count (default 8)\n"
        << "  --pq-ks N                IVF-PQ codewords per subspace, max 256 (default 256)\n"
        << "  --pq-iters N             IVF-PQ codebook kmeans iterations (default 12)\n"
        << "  --pq-train-size N        IVF-PQ residual samples for codebook training (default 65536)\n"
        << "  --ivf-index PATH         Load IVF index if present, otherwise build and save it\n"
        << "  --ivfpq-index PATH       Load IVF-PQ index if present, otherwise build and save it\n"
        << "  --profile-gpu            Measure CUDA stages with CUDA Events\n"
        << "  --max-base N             Limit base rows, 0 means all\n"
        << "  --max-query N            Limit query rows (default 1000)\n";
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(name + " needs a value");
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--level") {
            opt.level = need_value(arg);
        } else if (arg == "--data-dir") {
            opt.data_dir = need_value(arg);
        } else if (arg == "--k") {
            opt.k = std::stoi(need_value(arg));
        } else if (arg == "--batch-size") {
            opt.batch_size = std::stoi(need_value(arg));
        } else if (arg == "--threads") {
            opt.threads_per_query = std::stoi(need_value(arg));
        } else if (arg == "--nlist") {
            opt.nlist = std::stoi(need_value(arg));
        } else if (arg == "--nprobe") {
            opt.nprobe = std::stoi(need_value(arg));
        } else if (arg == "--kmeans-iters") {
            opt.kmeans_iters = std::stoi(need_value(arg));
        } else if (arg == "--pq-m") {
            opt.pq_m = std::stoi(need_value(arg));
        } else if (arg == "--pq-ks") {
            opt.pq_ks = std::stoi(need_value(arg));
        } else if (arg == "--pq-iters") {
            opt.pq_iters = std::stoi(need_value(arg));
        } else if (arg == "--pq-train-size") {
            opt.pq_train_size = std::stoi(need_value(arg));
        } else if (arg == "--ivf-index") {
            opt.ivf_index_path = need_value(arg);
        } else if (arg == "--ivfpq-index") {
            opt.ivfpq_index_path = need_value(arg);
        } else if (arg == "--profile-gpu") {
            opt.profile_gpu = true;
        } else if (arg == "--max-base") {
            opt.max_base = static_cast<std::size_t>(std::stoull(need_value(arg)));
        } else if (arg == "--max-query") {
            opt.max_query = static_cast<std::size_t>(std::stoull(need_value(arg)));
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    if (opt.level != "1" && opt.level != "2" && opt.level != "3" &&
        opt.level != "4" && opt.level != "all") {
        throw std::runtime_error("--level must be one of: 1, 2, 3, 4, all");
    }
    return opt;
}

bool should_run(const std::string& requested, const std::string& level) {
    return requested == "all" || requested == level;
}

void print_header() {
    std::cout << std::left << std::setw(28) << "Method"
              << std::right << std::setw(12) << "Build(ms)"
              << std::setw(12) << "Search(ms)"
              << std::setw(14) << "Latency(us)"
              << std::setw(12) << "QPS"
              << std::setw(12) << "Recall"
              << "\n";
    std::cout << std::string(90, '-') << "\n";
}

void print_stats(const ann::ExperimentStats& stats) {
    std::cout << std::left << std::setw(28) << stats.method
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(12) << stats.build_ms
              << std::setw(12) << stats.search_ms
              << std::setw(14) << stats.latency_us_per_query
              << std::setw(12) << stats.qps
              << std::setw(12) << std::setprecision(4) << stats.recall
              << "\n";
}

void print_gpu_timing(const std::string& method,
                      const ann::SearchResult& result) {
    const auto& timing = result.gpu_timing;
    if (!timing.measured) {
        return;
    }
    std::cout << "GPU_TIMING"
              << ",method=" << method
              << ",h2d_ms=" << std::fixed << std::setprecision(4) << timing.h2d_ms
              << ",stage1_name=" << timing.stage1_name
              << ",stage1_ms=" << timing.stage1_ms
              << ",stage2_name=" << timing.stage2_name
              << ",stage2_ms=" << timing.stage2_ms
              << ",d2h_ms=" << timing.d2h_ms
              << ",gpu_total_ms=" << timing.gpu_total_ms
              << "\n";
}

ann::ExperimentStats make_stats(const std::string& method,
                                double build_ms,
                                double search_ms,
                                const ann::SearchResult& result,
                                const ann::Dataset& dataset) {
    ann::ExperimentStats stats;
    stats.method = method;
    stats.build_ms = build_ms;
    stats.search_ms = search_ms;
    stats.recall = ann::recall_at_k(result, dataset.gt, dataset.gt_dim);
    stats.latency_us_per_query = search_ms * 1000.0 / static_cast<double>(result.nquery);
    stats.qps = static_cast<double>(result.nquery) / (search_ms / 1000.0);
    return stats;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_args(argc, argv);
        ann::Dataset dataset = ann::load_deep100k(opt.data_dir, opt.max_base, opt.max_query);

        std::cout << "Dataset: base=" << dataset.nbase
                  << " query=" << dataset.nquery
                  << " dim=" << dataset.dim
                  << " gt_dim=" << dataset.gt_dim << "\n";
        std::cout << "Params: k=" << opt.k
                  << " batch=" << opt.batch_size
                  << " threads=" << opt.threads_per_query
                  << " nlist=" << opt.nlist
                  << " nprobe=" << opt.nprobe
                  << " kmeans_iters=" << opt.kmeans_iters
                  << " pq_m=" << opt.pq_m
                  << " pq_ks=" << opt.pq_ks
                  << " pq_iters=" << opt.pq_iters
                  << " pq_train_size=" << opt.pq_train_size << "\n\n";

        print_header();

        if (should_run(opt.level, "1")) {
            ann::WallTimer timer;
            ann::SearchResult result = ann::gpu_flat_matrix_search(
                dataset.base.data(), dataset.query.data(),
                static_cast<int>(dataset.nbase), static_cast<int>(dataset.nquery),
                static_cast<int>(dataset.dim), opt.k, opt.batch_size,
                opt.profile_gpu);
            const double search_ms = timer.elapsed_ms();
            print_stats(make_stats("L1 GPU Flat Matrix", 0.0, search_ms, result, dataset));
            print_gpu_timing("L1 GPU Flat Matrix", result);

            ann::WallTimer cublas_timer;
            ann::SearchResult cublas_result = ann::gpu_flat_cublas_topk_search(
                dataset.base.data(), dataset.query.data(),
                static_cast<int>(dataset.nbase), static_cast<int>(dataset.nquery),
                static_cast<int>(dataset.dim), opt.k, opt.batch_size,
                opt.profile_gpu);
            const double cublas_ms = cublas_timer.elapsed_ms();
            print_stats(make_stats(
                "L1 GPU cuBLAS + TopK", 0.0, cublas_ms, cublas_result, dataset));
            print_gpu_timing("L1 GPU cuBLAS + TopK", cublas_result);
        }

        if (should_run(opt.level, "2")) {
            ann::WallTimer timer;
            ann::SearchResult result = ann::gpu_flat_streaming_topk_search(
                dataset.base.data(), dataset.query.data(),
                static_cast<int>(dataset.nbase), static_cast<int>(dataset.nquery),
                static_cast<int>(dataset.dim), opt.k, opt.threads_per_query,
                opt.profile_gpu);
            const double search_ms = timer.elapsed_ms();
            print_stats(make_stats("L2 GPU Flat Streaming", 0.0, search_ms, result, dataset));
            print_gpu_timing("L2 GPU Flat Streaming", result);
        }

        if (should_run(opt.level, "3")) {
            ann::WallTimer build_timer;
            ann::IVFIndex index;
            if (!opt.ivf_index_path.empty() &&
                ann::index_file_exists(opt.ivf_index_path)) {
                index = ann::load_ivf_index(opt.ivf_index_path);
                std::cerr << "Loaded IVF index: " << opt.ivf_index_path << "\n";
            } else {
                index = ann::build_ivf_cpu_ip(
                    dataset.base.data(), static_cast<int>(dataset.nbase),
                    static_cast<int>(dataset.dim), opt.nlist, opt.kmeans_iters);
                if (!opt.ivf_index_path.empty()) {
                    ann::save_ivf_index(index, opt.ivf_index_path);
                    std::cerr << "Saved IVF index: " << opt.ivf_index_path << "\n";
                }
            }
            if (index.dim != static_cast<int>(dataset.dim) ||
                index.list_ids.size() != dataset.nbase ||
                index.nlist != opt.nlist) {
                throw std::runtime_error(
                    "IVF index does not match current base dimensions or --nlist");
            }
            const double build_ms = build_timer.elapsed_ms();

            ann::WallTimer search_timer;
            ann::SearchResult result = ann::gpu_ivf_grouped_search(
                index, dataset.query.data(), static_cast<int>(dataset.nquery),
                opt.k, opt.nprobe, opt.threads_per_query, opt.profile_gpu);
            const double search_ms = search_timer.elapsed_ms();
            print_stats(make_stats("L3 GPU IVF Grouped", build_ms, search_ms, result, dataset));
            print_gpu_timing("L3 GPU IVF Grouped", result);
        }

        if (should_run(opt.level, "4")) {
            ann::WallTimer build_timer;
            ann::IVFPQIndex index;
            if (!opt.ivfpq_index_path.empty() &&
                ann::index_file_exists(opt.ivfpq_index_path)) {
                index = ann::load_ivfpq_index(opt.ivfpq_index_path);
                std::cerr << "Loaded IVF-PQ index: " << opt.ivfpq_index_path << "\n";
            } else {
                index = ann::build_ivfpq_cpu_ip(
                    dataset.base.data(), static_cast<int>(dataset.nbase),
                    static_cast<int>(dataset.dim), opt.nlist, opt.kmeans_iters,
                    opt.pq_m, opt.pq_ks, opt.pq_iters, opt.pq_train_size);
                if (!opt.ivfpq_index_path.empty()) {
                    ann::save_ivfpq_index(index, opt.ivfpq_index_path);
                    std::cerr << "Saved IVF-PQ index: " << opt.ivfpq_index_path << "\n";
                }
            }
            if (index.dim != static_cast<int>(dataset.dim) ||
                index.list_ids.size() != dataset.nbase ||
                index.nlist != opt.nlist ||
                index.M != opt.pq_m ||
                index.Ks != opt.pq_ks) {
                throw std::runtime_error(
                    "IVF-PQ index does not match base dimensions, --nlist, --pq-m, or --pq-ks");
            }
            const double build_ms = build_timer.elapsed_ms();

            ann::WallTimer search_timer;
            ann::SearchResult result = ann::gpu_ivfpq_search(
                index, dataset.query.data(), static_cast<int>(dataset.nquery),
                opt.k, opt.nprobe, opt.threads_per_query, opt.profile_gpu);
            const double search_ms = search_timer.elapsed_ms();
            print_stats(make_stats("L4 GPU IVF-PQ", build_ms, search_ms, result, dataset));
            print_gpu_timing("L4 GPU IVF-PQ", result);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}

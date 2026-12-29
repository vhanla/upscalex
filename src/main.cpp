// upscalex -- CLI front-end for libupscalex (WinkyUpscaler 2 x4).
// Consumes only the public C ABI in include/upscalex.h.
#include "upscalex.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <cctype>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

namespace {

constexpr int kScale = 4;

struct Config {
    std::vector<std::string> inputs;
    std::string output;
    std::string model = "detailed";  // fast | detailed (reference default)
    std::string model_path;          // optional explicit override
    std::string algo_search = "exhaustive";
    int tile = 256;
    int overlap = 32;                // context pixels per side, cropped away (reference pad)
    int gpu_mem_mb = 1024;
    int device_id = 0;
};

void print_usage(std::ostream& os) {
    os << "Usage: upscalex -i <input.png|jpg> [<input2> ...] -o <output.png> [--model fast|detailed] "
          "[--tile 256] [--overlap 32] [--gpu-mem-mb 1024] [--model-path <path>] [--device-id 0] "
          "[--algo-search heuristic|exhaustive]\n"
       << "  -i, --input       One image file, several files, or a directory (batch mode).\n"
       << "  -o, --output      Single file: output PNG (default <stem>-x4.png beside input).\n"
       << "                    Batch: output directory (default <dir>-x4 beside a directory\n"
       << "                    input, or ./upscalex_x4 for multiple files).\n"
       << "  --model           fast | detailed (default: detailed, like upscale.py)\n"
       << "  --tile N          Core tile size in pixels (default: 256)\n"
       << "  --overlap N       Context pixels around each core tile, discarded after\n"
       << "                    inference (no blending); default 32 = reference pad\n"
       << "  --gpu-mem-mb N    CUDA EP gpu_mem_limit in MiB (default: 1024)\n"
       << "  --model-path P    Explicit .onnx path (overrides everything below)\n"
       << "  --device-id N     CUDA device id (default: 0)\n"
       << "  --algo-search M   cuDNN algo search: heuristic | exhaustive (default: exhaustive)\n"
       << "Environment: UPSCALEX_MODELS_DIR=<dir> with WinkyUpscaler2-*_dynamic.onnx\n"
       << "Notes: batch mode pays the cuDNN warmup once for all images; alpha dropped, x4 RGB PNG out.\n";
}

int parse_int_arg(const std::string& value, const char* name) {
    try {
        std::size_t pos = 0;
        const int v = std::stoi(value, &pos);
        if (pos != value.size()) {
            throw std::runtime_error(std::string("invalid integer for ") + name + ": " + value);
        }
        return v;
    } catch (const std::runtime_error&) {
        throw;
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("invalid integer for ") + name + ": " + value);
    }
}

Config parse_args(int argc, char* argv[]) {
    Config cfg;
    const auto need_value = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::runtime_error(std::string("missing value for ") + flag);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-i" || arg == "--input") {
            bool consumed = false;
            while (i + 1 < argc) {
                const std::string next_arg = argv[i + 1];
                if (next_arg.empty() || next_arg.rfind("-", 0) == 0) {
                    break;
                }
                cfg.inputs.push_back(next_arg);
                ++i;
                consumed = true;
            }
            if (!consumed) {
                throw std::runtime_error("missing value for -i");
            }
        } else if (arg == "-o" || arg == "--output") {
            cfg.output = need_value(i, "-o");
        } else if (arg == "--model") {
            cfg.model = need_value(i, "--model");
        } else if (arg == "--model-path") {
            cfg.model_path = need_value(i, "--model-path");
        } else if (arg == "--algo-search") {
            cfg.algo_search = need_value(i, "--algo-search");
        } else if (arg == "--tile") {
            cfg.tile = parse_int_arg(need_value(i, "--tile"), "--tile");
        } else if (arg == "--overlap") {
            cfg.overlap = parse_int_arg(need_value(i, "--overlap"), "--overlap");
        } else if (arg == "--gpu-mem-mb") {
            cfg.gpu_mem_mb = parse_int_arg(need_value(i, "--gpu-mem-mb"), "--gpu-mem-mb");
        } else if (arg == "--device-id") {
            cfg.device_id = parse_int_arg(need_value(i, "--device-id"), "--device-id");
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (cfg.inputs.empty()) {
        throw std::runtime_error("missing required -i <input>");
    }
    if (cfg.model != "fast" && cfg.model != "detailed") {
        throw std::runtime_error("--model must be fast or detailed, got: " + cfg.model);
    }
    if (cfg.algo_search != "heuristic" && cfg.algo_search != "exhaustive") {
        throw std::runtime_error("--algo-search must be heuristic or exhaustive, got: " +
                                 cfg.algo_search);
    }
    if (cfg.tile < 2) {
        throw std::runtime_error("--tile must be >= 2");
    }
    if (cfg.overlap < 0 || cfg.overlap >= cfg.tile) {
        throw std::runtime_error("--overlap must be >= 0 and < --tile");
    }
    if (cfg.gpu_mem_mb <= 0) {
        throw std::runtime_error("--gpu-mem-mb must be > 0");
    }
    if (cfg.device_id < 0) {
        throw std::runtime_error("--device-id must be >= 0");
    }
    return cfg;
}

#ifndef UPSCALEX_DEFAULT_MODELS_DIR
#define UPSCALEX_DEFAULT_MODELS_DIR ""
#endif

std::string resolve_model_path(const Config& cfg) {
    const std::string file_name = cfg.model == "fast"
                                  ? "WinkyUpscaler2-Fast_x4_dynamic.onnx"
                                  : "WinkyUpscaler2-Detailed_x4_dynamic.onnx";
    if (!cfg.model_path.empty()) {
        return cfg.model_path;
    }
    std::vector<std::filesystem::path> candidates;
    if (const char* env_dir = std::getenv("UPSCALEX_MODELS_DIR");
        env_dir != nullptr && env_dir[0] != 0) {
        const std::filesystem::path env_path(env_dir);
        candidates.push_back(env_path.extension() == ".onnx" ? env_path
                                                            : env_path / file_name);
    }
    const std::string baked_dir = UPSCALEX_DEFAULT_MODELS_DIR;
    if (!baked_dir.empty()) {
        candidates.push_back(std::filesystem::path(baked_dir) / file_name);
    }
    std::filesystem::path exe_dir = std::filesystem::current_path();
    std::error_code ec;
    const std::filesystem::path exe_link = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        exe_dir = exe_link.parent_path();
    }
    candidates.push_back(exe_dir.parent_path() / "WinkyUpscaler-2" / "weights" / file_name);
    candidates.push_back(std::filesystem::current_path() / "WinkyUpscaler-2" / "weights" / file_name);
    candidates.push_back(exe_dir / "WinkyUpscaler-2" / "weights" / file_name);
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != 0) {
        candidates.push_back(std::filesystem::path(home) / "projects" / "upscalex" /
                             "WinkyUpscaler-2" / "weights" / file_name);
    }
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate)) {
            return candidate.string();
        }
    }
    return candidates.front().string();
}

// Batch input expansion: files as given, directories scanned (top level)
// for stb-supported image extensions in sorted order.
std::vector<std::filesystem::path> expand_inputs(const std::vector<std::string>& inputs,
                                                 bool& saw_directory) {
    saw_directory = false;
    const std::set<std::string> extensions = {".png", ".jpg", ".jpeg", ".bmp",
                                              ".gif", ".ppm", ".pgm", ".tga"};
    std::vector<std::filesystem::path> result;
    for (const std::string& name : inputs) {
        const std::filesystem::path p(name);
        std::error_code ec;
        if (std::filesystem::is_directory(p, ec)) {
            saw_directory = true;
            std::vector<std::filesystem::path> entries;
            for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
                std::error_code entry_ec;
                if (!entry.is_regular_file(entry_ec)) {
                    continue;
                }
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                if (extensions.count(ext) != 0) {
                    entries.push_back(entry.path());
                }
            }
            std::sort(entries.begin(), entries.end());
            result.insert(result.end(), entries.begin(), entries.end());
        } else {
            result.push_back(p);
        }
    }
    return result;
}

int even_up(int v) { return (v % 2 == 0) ? v : v + 1; }

struct TileTimer {
    std::chrono::steady_clock::time_point prev;
    double ms_total = 0.0;
    int count = 0;
};

int tile_progress(int tile_idx, int /*total_tiles*/, void* user_data) {
    TileTimer* t = static_cast<TileTimer*>(user_data);
    const auto now = std::chrono::steady_clock::now();
    if (tile_idx > 0) {
        t->ms_total +=
            std::chrono::duration<double, std::milli>(now - t->prev).count();
    }
    t->prev = now;
    t->count += 1;
    return 0;
}

struct CtxDeleter {
    void operator()(upscalex_ctx_t* ctx) const { upscalex_destroy(ctx); }
};

}  // namespace

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(std::cout);
            return 0;
        }
    }

    try {
        const Config cfg = parse_args(argc, argv);
        const std::string model_path = resolve_model_path(cfg);

        bool saw_directory = false;
        const std::vector<std::filesystem::path> expanded =
            expand_inputs(cfg.inputs, saw_directory);
        if (expanded.empty()) {
            throw std::runtime_error(
                "no supported input images found (empty directory or missing -i)");
        }
        const bool output_is_dir =
            !cfg.output.empty() && std::filesystem::is_directory(cfg.output);
        const bool batch_mode = saw_directory || expanded.size() != 1 || output_is_dir;

        std::filesystem::path output_dir;
        if (batch_mode) {
            if (cfg.output.empty()) {
                if (cfg.inputs.size() == 1 && saw_directory) {
                    const std::filesystem::path in_dir =
                        std::filesystem::path(cfg.inputs[0]).lexically_normal();
                    output_dir = in_dir.parent_path() / (in_dir.filename().string() + "-x4");
                } else {
                    output_dir = std::filesystem::current_path() / "upscalex_x4";
                }
            } else {
                const std::filesystem::path out_path(cfg.output);
                const bool out_is_regular = std::filesystem::is_regular_file(out_path);
                const bool out_looks_like_file =
                    !std::filesystem::is_directory(out_path) &&
                    out_path.extension() == ".png";
                if (out_is_regular || out_looks_like_file) {
                    throw std::runtime_error(
                        "-o must be a directory in batch mode: " + cfg.output);
                }
                output_dir = out_path;
            }
            std::error_code ec;
            std::filesystem::create_directories(output_dir, ec);
            if (ec) {
                throw std::runtime_error(
                    "cannot create output directory: " + output_dir.string());
            }
        }

        struct Job {
            std::filesystem::path input;
            std::filesystem::path output;
        };
        std::vector<Job> jobs;
        int failed = 0;
        std::set<std::string> used_names;
        for (const std::filesystem::path& in_path : expanded) {
            if (!std::filesystem::is_regular_file(in_path)) {
                std::cerr << "error: input image not found: " << in_path << "\n";
                ++failed;
                continue;
            }
            std::string stem = in_path.stem().string();
            if (stem.empty()) {
                stem = "image";
            }
            std::filesystem::path out_path;
            if (batch_mode) {
                std::string candidate = stem + "-x4.png";
                int suffix = 2;
                while (used_names.count(candidate) != 0) {
                    candidate = stem + "-x4_" + std::to_string(suffix++) + ".png";
                }
                used_names.insert(candidate);
                out_path = output_dir / candidate;
            } else if (cfg.output.empty()) {
                out_path = in_path.parent_path() / (stem + "-x4.png");
            } else {
                out_path = cfg.output;
            }
            jobs.push_back(Job{in_path, out_path});
        }
        if (jobs.empty()) {
            return 1;
        }

        upscalex_options_t opts;
        upscalex_options_default(&opts);
        opts.model_path = model_path.c_str();
        opts.device_id = cfg.device_id;
        opts.gpu_mem_limit_bytes = static_cast<size_t>(cfg.gpu_mem_mb) * 1024u * 1024u;
        opts.tile_size = cfg.tile;
        opts.overlap = cfg.overlap;
        opts.algo_search = cfg.algo_search == "exhaustive"
                               ? UPSCALEX_ALGO_EXHAUSTIVE
                               : UPSCALEX_ALGO_HEURISTIC;
        opts.external_ort_env = nullptr;
        char err_msg[1024] = {0};
        std::unique_ptr<upscalex_ctx_t, CtxDeleter> ctx(
            upscalex_create(&opts, err_msg, sizeof(err_msg)));
        if (!ctx) {
            throw std::runtime_error(err_msg[0] ? err_msg
                                                : "failed to create upscalex context");
        }

        const char* const algo_label = cfg.algo_search == "exhaustive" ? "EXHAUSTIVE" : "HEURISTIC";
        std::cout << "model: " << model_path << " (" << cfg.model << ", x" << kScale << ")\n";
        std::cout << "provider: CUDAExecutionProvider (device " << cfg.device_id
                  << ", gpu_mem_limit " << cfg.gpu_mem_mb << " MiB, cuDNN " << algo_label
                  << ")\n";
        std::cout << "io: input [" << upscalex_input_shape(ctx.get()) << "] -> output ["
                  << upscalex_output_shape(ctx.get()) << "]\n";
        std::cout << "tile: core " << cfg.tile << ", context-overlap " << cfg.overlap
                  << " (cropped, no blend)\n";
        if (batch_mode) {
            std::cout << "batch: " << jobs.size() << " image(s) -> " << output_dir << "\n";
        }

        const int fixed_part = even_up(cfg.tile + 2 * cfg.overlap);
        const auto warmup_start = std::chrono::steady_clock::now();
        const int warmup_rc = upscalex_warmup(ctx.get());
        const auto warmup_end = std::chrono::steady_clock::now();
        if (warmup_rc != UPSCALEX_OK) {
            throw std::runtime_error(upscalex_last_error(ctx.get()));
        }
        const double warmup_ms =
            std::chrono::duration<double, std::milli>(warmup_end - warmup_start).count();
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "warmup: " << warmup_ms << " ms (fixed-shape dummy " << fixed_part << "x"
                  << fixed_part << ", paid once, excluded from tile timing)\n";

        std::int64_t total_tiles = 0;
        double total_loop_ms = 0.0;
        int succeeded = 0;

        for (std::size_t job_index = 0; job_index < jobs.size(); ++job_index) {
            const Job& job = jobs[job_index];
            try {
                int img_w = 0;
                int img_h = 0;
                int img_comp = 0;
                // Desired channels = 3: alpha dropped by the load itself,
                // matching the reference convert("RGB"). Output always RGB.
                std::unique_ptr<unsigned char, void (*)(void*)> image(
                    stbi_load(job.input.string().c_str(), &img_w, &img_h, &img_comp, 3),
                    &stbi_image_free);
                if (image == nullptr) {
                    const char* reason = stbi_failure_reason();
                    throw std::runtime_error(
                        "failed to load input image: " + job.input.string() +
                        (reason != nullptr ? std::string(" (") + reason + ")" : ""));
                }
                const int out_w = img_w * kScale;
                const int out_h = img_h * kScale;
                std::vector<unsigned char> out_image(
                    static_cast<std::size_t>(out_w) * out_h * 3);

                std::cout << "[" << (job_index + 1) << "/" << jobs.size() << "] " << job.input
                          << " -> " << job.output << "\n";
                std::cout << "resolution: " << img_w << "x" << img_h << " -> " << out_w << "x"
                          << out_h << "\n";

                TileTimer timer;
                const auto total_start = std::chrono::steady_clock::now();
                const int rc = upscalex_run_rgb(
                    ctx.get(), image.get(), img_w, img_h, img_w * 3, out_image.data(),
                    out_w * 3, &tile_progress, &timer);
                const auto total_end = std::chrono::steady_clock::now();
                if (rc != UPSCALEX_OK) {
                    throw std::runtime_error(upscalex_last_error(ctx.get()));
                }
                if (timer.count > 0) {
                    timer.ms_total += std::chrono::duration<double, std::milli>(
                                          total_end - timer.prev)
                                          .count();
                }
                const std::int64_t tile_count = timer.count;
                const double tile_time_ms_total = timer.ms_total;
                const double total_ms =
                    std::chrono::duration<double, std::milli>(total_end - total_start).count();
                const double avg_tile_ms =
                    tile_count > 0 ? tile_time_ms_total / static_cast<double>(tile_count) : 0.0;

                if (!job.output.parent_path().empty()) {
                    std::error_code ec;
                    std::filesystem::create_directories(job.output.parent_path(), ec);
                }
                if (stbi_write_png(job.output.string().c_str(), out_w, out_h, 3,
                                   out_image.data(), out_w * 3) == 0) {
                    throw std::runtime_error(
                        "failed to write output PNG: " + job.output.string());
                }

                std::cout << "tiles: " << tile_count << "\n";
                std::cout << "avg tile latency: " << avg_tile_ms
                          << " ms (preprocess+inference+postprocess)\n";
                std::cout << "total time: " << total_ms
                          << " ms (tiling loop, warmup excluded)\n";
                total_tiles += tile_count;
                total_loop_ms += total_ms;
                ++succeeded;
            } catch (const std::exception& e) {
                std::cerr << "error: " << job.input << ": " << e.what() << "\n";
                ++failed;
            }
        }

        if (batch_mode) {
            std::cout << std::fixed << std::setprecision(2);
            std::cout << "batch summary: " << succeeded << " ok, " << failed
                      << " failed, " << total_tiles << " tiles, " << total_loop_ms
                      << " ms total inference+assembly (warmup paid once: " << warmup_ms
                      << " ms)\n";
        }
        return failed == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

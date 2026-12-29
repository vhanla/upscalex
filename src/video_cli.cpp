// upscalex-video -- high-throughput video upscaler (WinkyUpscaler 2).
//
// Three-stage in-memory pipeline over raw BGR24 pipes to the system ffmpeg:
//   decode (ffmpeg) -> GPU inference (libupscalex) -> encode (ffmpeg)
// Audio is stream-copied from the source (-c:a copy). Both inter-thread
// queues are bounded (4 frames) so RAM stays flat at any resolution, even
// for full-frame 4x processing on 16 GB cards (Tesla T4 / L4 class).
#include "upscalex.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>

namespace {

std::atomic<bool> g_stop{false};
void on_sigint(int) { g_stop.store(true, std::memory_order_release); }

std::mutex g_error_mu;
std::string g_error;
void set_error_once(const std::string& msg) {
    std::lock_guard<std::mutex> lk(g_error_mu);
    if (g_error.empty()) g_error = msg;
}
std::string get_error() {
    std::lock_guard<std::mutex> lk(g_error_mu);
    return g_error;
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

std::string run_capture(const std::string& cmd) {
    std::string out;
    FILE* p = popen((cmd + " 2>/dev/null").c_str(), "r");
    if (!p) return out;
    char buf[1024];
    while (std::fgets(buf, sizeof(buf), p) != nullptr) out += buf;
    pclose(p);
    return out;
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string fmt_g(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

struct VideoInfo {
    int width = 0;
    int height = 0;
    double fps = 25.0;
    int64_t frames = 0;
    double duration = 0.0;
    bool has_audio = false;
};

bool probe_video(const std::string& path, VideoInfo& info) {
    const std::string cmd =
        "ffprobe -v error -show_entries "
        "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration "
        "-show_entries format=duration -of default=noprint_wrappers=1:nokey=0 " +
        shell_quote(path);
    const std::string text = run_capture(cmd);
    if (text.empty()) return false;

    bool is_video = false;
    bool video_done = false;
    std::string fps_str;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string line =
            trim(text.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos));
        pos = nl == std::string::npos ? text.size() : nl + 1;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = trim(line.substr(0, eq));
        const std::string val = trim(line.substr(eq + 1));
        try {
            if (key == "codec_type") {
                if (is_video) video_done = true;
                is_video = (val == "video");
                if (val == "audio") info.has_audio = true;
            } else if (is_video && !video_done) {
                if (key == "width") info.width = std::stoi(val);
                else if (key == "height") info.height = std::stoi(val);
                else if (key == "avg_frame_rate" || key == "r_frame_rate") {
                    if (fps_str.empty()) fps_str = val;
                } else if (key == "nb_frames") {
                    info.frames = std::stoll(val);
                } else if (key == "duration") {
                    info.duration = std::stod(val);
                }
            } else if (key == "duration") {
                info.duration = std::stod(val);  // format duration (last wins)
            }
        } catch (const std::exception&) {
            // N/A fields: keep defaults.
        }
    }
    if (!fps_str.empty()) {
        const size_t slash = fps_str.find('/');
        try {
            if (slash != std::string::npos) {
                const double num = std::stod(fps_str.substr(0, slash));
                const double den = std::stod(fps_str.substr(slash + 1));
                if (den > 0 && num > 0) info.fps = num / den;
            } else {
                info.fps = std::stod(fps_str);
            }
        } catch (const std::exception&) {
        }
    }
    if (!(info.fps > 0) || info.fps > 1000) info.fps = 25.0;
    return info.width > 0 && info.height > 0;
}

template <typename T>
struct BoundedQueue {
    explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}

    bool push(T&& item) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            not_full_.wait(lk, [&] { return q_.size() < capacity_ || done_ || abort_; });
            if (abort_) return false;
            q_.push(std::move(item));
        }
        not_empty_.notify_one();
        return true;
    }

    bool pop(T& out) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            not_empty_.wait(lk, [&] { return !q_.empty() || done_ || abort_; });
            if (q_.empty()) return false;
            out = std::move(q_.front());
            q_.pop();
        }
        not_full_.notify_one();
        return true;
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_ = true;
        }
        not_empty_.notify_all();
    }

    void abortAll() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            abort_ = true;
        }
        not_full_.notify_all();
        not_empty_.notify_all();
    }

    size_t capacity_;
    std::mutex mu_;
    std::condition_variable not_full_;
    std::condition_variable not_empty_;
    std::queue<T> q_;
    bool done_ = false;
    bool abort_ = false;
};

struct FrameItem {
    uint64_t index = 0;
    std::vector<uint8_t> data;
};

struct Config {
    std::string input;
    std::string output;
    std::string model = "detailed";  // fast | detailed
    std::string model_path;          // optional explicit override
    int scale = 4;
    int tile = 256;  // 0 = full-frame single pass
    bool tensorrt = false;
    bool fp16 = false;
    std::string codec = "libx264";
    int crf = 18;
    int cq = -1;  // -1 -> fall back to the crf value
    std::string preset;  // empty -> per-codec default
    std::string start;   // ffmpeg -ss value (HH:MM:SS or seconds)
    double duration = 0.0;  // <= 0 = to EOF
    int gpu_mem_mb = 8192;
    int backup_cq = 0;  // >0: also encode a smaller HEVC backup at this CQ
    bool verbose = false;
};

void print_usage(std::ostream& os) {
    os << "Usage: upscalex-video -i <in.mp4> -o <out.mp4> [--model fast|detailed] "
          "[--scale 2|4] [--tile 0|256|512] [--tensorrt] [--fp16] [--codec libx264|h264_nvenc|hevc_nvenc] "
          "[--crf 18] [--cq 19] [--preset medium] [--backup-cq 28] [--start HH:MM:SS] [--duration SECS] [--verbose]\n"
       << "  -i, --input       Source video (decoded/raw BGR24 via ffmpeg pipe)\n"
       << "  -o, --output      Destination video (encoded via ffmpeg pipe, audio copied)\n"
       << "  --model           fast | detailed (default: detailed)\n"
       << "  --model-path P    Explicit .onnx path (skips model resolution)\n"
       << "  --scale N         Output scale 2 or 4 (default: 4)\n"
       << "  --tile N          0 = full-frame single pass, else core tile pixels (default: 256)\n"
       << "  --tensorrt        Prefer TensorRT EP (falls back to CUDA cleanly)\n"
       << "  --fp16            FP16 TensorRT engines (needs --tensorrt)\n"
       << "  --codec NAME      libx264 | h264_nvenc | hevc_nvenc (default: libx264)\n"
       << "  --crf N           x264 constant-rate factor (default: 18); default for nvenc -cq\n"
       << "  --cq N            NVENC constant-quality value\n"
       << "  --preset NAME     Encoder preset (default: medium for x264, p5 for nvenc)\n"
       << "  --backup-cq N     Also write <output>.backup.mp4 (HEVC NVENC at this CQ,\n"
       << "                    e.g. 28 = ~4-6x smaller than a crf18 master; 0 = off)\n"
       << "  --start T         Start offset HH:MM:SS or seconds (default: 0)\n"
       << "  --duration SECS   Process at most this many seconds\n"
       << "  --gpu-mem-mb N    CUDA EP gpu_mem_limit in MiB (default: 8192)\n"
       << "  --verbose         GPU/provider info, live progress (FPS, realtime, ETA), summary\n"
       << "Environment: UPSCALEX_MODELS_DIR=<dir> with WinkyUpscaler2-*_dynamic.onnx\n";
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
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-i" || arg == "--input") cfg.input = need_value(i, "-i");
        else if (arg == "-o" || arg == "--output") cfg.output = need_value(i, "-o");
        else if (arg == "--model") cfg.model = need_value(i, "--model");
        else if (arg == "--model-path") cfg.model_path = need_value(i, "--model-path");
        else if (arg == "--scale") cfg.scale = parse_int_arg(need_value(i, "--scale"), "--scale");
        else if (arg == "--tile") cfg.tile = parse_int_arg(need_value(i, "--tile"), "--tile");
        else if (arg == "--tensorrt") cfg.tensorrt = true;
        else if (arg == "--fp16") cfg.fp16 = true;
        else if (arg == "--codec") cfg.codec = need_value(i, "--codec");
        else if (arg == "--crf") cfg.crf = parse_int_arg(need_value(i, "--crf"), "--crf");
        else if (arg == "--cq") cfg.cq = parse_int_arg(need_value(i, "--cq"), "--cq");
        else if (arg == "--preset") cfg.preset = need_value(i, "--preset");
        else if (arg == "--backup-cq") cfg.backup_cq = parse_int_arg(need_value(i, "--backup-cq"), "--backup-cq");
        else if (arg == "--start") cfg.start = need_value(i, "--start");
        else if (arg == "--duration") cfg.duration = std::stod(need_value(i, "--duration"));
        else if (arg == "--gpu-mem-mb") cfg.gpu_mem_mb = parse_int_arg(need_value(i, "--gpu-mem-mb"), "--gpu-mem-mb");
        else if (arg == "--verbose") cfg.verbose = true;
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (cfg.input.empty()) throw std::runtime_error("missing required -i <input>");
    if (cfg.output.empty()) throw std::runtime_error("missing required -o <output>");
    if (cfg.model != "fast" && cfg.model != "detailed") {
        throw std::runtime_error("--model must be fast or detailed, got: " + cfg.model);
    }
    if (cfg.scale != 2 && cfg.scale != 4) throw std::runtime_error("--scale must be 2 or 4");
    if (cfg.tile == 1 || cfg.tile < 0) throw std::runtime_error("--tile must be 0 (full-frame) or >= 2");
    if (cfg.codec != "libx264" && cfg.codec != "h264_nvenc" && cfg.codec != "hevc_nvenc") {
        throw std::runtime_error("--codec must be libx264, h264_nvenc or hevc_nvenc, got: " + cfg.codec);
    }
    if (cfg.crf < 0 || cfg.crf > 63) throw std::runtime_error("--crf must be in 0..63");
    if (cfg.cq != -1 && (cfg.cq < 0 || cfg.cq > 63)) throw std::runtime_error("--cq must be in 0..63");
    if (cfg.backup_cq < 0 || cfg.backup_cq > 63) throw std::runtime_error("--backup-cq must be in 0..63");
    if (cfg.gpu_mem_mb <= 0) throw std::runtime_error("--gpu-mem-mb must be > 0");
    if (cfg.duration < 0) throw std::runtime_error("--duration must be >= 0");
    return cfg;
}

#ifndef UPSCALEX_DEFAULT_MODELS_DIR
#define UPSCALEX_DEFAULT_MODELS_DIR ""
#endif

std::string resolve_model_path(const Config& cfg) {
    const std::string file_name = cfg.model == "fast"
                                      ? "WinkyUpscaler2-Fast_x4_dynamic.onnx"
                                      : "WinkyUpscaler2-Detailed_x4_dynamic.onnx";
    if (!cfg.model_path.empty()) return cfg.model_path;
    std::vector<std::filesystem::path> candidates;
    if (const char* env_dir = std::getenv("UPSCALEX_MODELS_DIR");
        env_dir != nullptr && env_dir[0] != 0) {
        const std::filesystem::path env_path(env_dir);
        candidates.push_back(env_path.extension() == ".onnx" ? env_path : env_path / file_name);
    }
    const std::string baked_dir = UPSCALEX_DEFAULT_MODELS_DIR;
    if (!baked_dir.empty()) candidates.push_back(std::filesystem::path(baked_dir) / file_name);
    candidates.push_back(std::filesystem::current_path() / "WinkyUpscaler-2" / "weights" / file_name);
    std::error_code ec;
    const std::filesystem::path exe_link = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        candidates.push_back(exe_link.parent_path().parent_path() / "WinkyUpscaler-2" / "weights" / file_name);
        candidates.push_back(exe_link.parent_path() / "WinkyUpscaler-2" / "weights" / file_name);
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != 0) {
        candidates.push_back(std::filesystem::path(home) / "projects" / "upscalex" /
                             "WinkyUpscaler-2" / "weights" / file_name);
    }
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c)) return c.string();
    }
    return candidates.empty() ? file_name : candidates.front().string();
}

std::string gpu_info_line() {
    const std::string text = run_capture(
        "nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits");
    const std::string line = trim(text.substr(0, text.find('\n')));
    return line.empty() ? std::string("unknown") : line;
}

bool pipe_write_all(FILE* f, const uint8_t* data, size_t bytes) {
    size_t done = 0;
    while (done < bytes) {
        const size_t n = std::fwrite(data + done, 1, bytes - done, f);
        if (n == 0) return false;
        done += n;
    }
    return true;
}

bool pipe_close_ok(FILE* f) {
    const int st = pclose(f);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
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

        VideoInfo info;
        if (!probe_video(cfg.input, info)) {
            std::cerr << "error: cannot probe input video: " << cfg.input << "\n";
            return 1;
        }
        const int in_w = info.width;
        const int in_h = info.height;
        const int out_w = in_w * cfg.scale;
        const int out_h = in_h * cfg.scale;
        // NVENC on Turing-class GPUs (T4) caps frames at 4096 px per side;
        // larger outputs would fail mid-encode. Fall back to libx264 with a
        // loud warning instead (override with UPSCALEX_NVENC_MAX_PX).
        std::string eff_codec = cfg.codec;
        if (cfg.codec == "h264_nvenc" || cfg.codec == "hevc_nvenc") {
            int nvenc_max_px = 4096;
            if (const char* e = std::getenv("UPSCALEX_NVENC_MAX_PX")) {
                const int v = std::atoi(e);
                if (v > 0) nvenc_max_px = v;
            }
            if (out_w > nvenc_max_px || out_h > nvenc_max_px) {
                std::fprintf(stderr,
                             "warning: %s output %dx%d exceeds the %dpx NVENC limit "
                             "of Turing-class GPUs; falling back to libx264 "
                             "(set UPSCALEX_NVENC_MAX_PX to override)\n",
                             cfg.codec.c_str(), out_w, out_h, nvenc_max_px);
                eff_codec = "libx264";
            }
        }
        const size_t in_bytes = static_cast<size_t>(in_w) * in_h * 3;
        const size_t out_bytes = static_cast<size_t>(out_w) * out_h * 3;

        // Context (created before the pipeline so provider/perf setup and the
        // optional warmup stay out of the realtime measurement).
        upscalex_options_t opts;
        upscalex_options_default(&opts);
        opts.model_path = model_path.c_str();
        opts.device_id = 0;
        opts.gpu_mem_limit_bytes = static_cast<size_t>(cfg.gpu_mem_mb) * 1024 * 1024;
        opts.tile_size = cfg.tile;
        opts.overlap = 32;
        // Batch throughput mode: EXHAUSTIVE cuDNN search paid once in warmup
        // (ignored when the TensorRT EP takes over the graph).
        opts.algo_search = UPSCALEX_ALGO_EXHAUSTIVE;
        opts.external_ort_env = nullptr;
        opts.scale = cfg.scale;
        opts.use_tensorrt = cfg.tensorrt ? 1 : 0;
        opts.enable_fp16 = cfg.fp16 ? 1 : 0;
        char err_msg[1024] = {0};
        std::unique_ptr<upscalex_ctx_t, CtxDeleter> ctx(
            upscalex_create(&opts, err_msg, sizeof(err_msg)));
        if (!ctx) {
            std::cerr << "error: " << (err_msg[0] ? err_msg : "failed to create upscalex context")
                      << "\n";
            return 1;
        }
        const std::string provider = upscalex_provider_name(ctx.get());
        (void)upscalex_warmup(ctx.get());

        if (cfg.verbose) {
            std::cout << "model: " << model_path << " (" << cfg.model << ", x4 model -> x"
                      << cfg.scale << ")\n";
            std::cout << "gpu: " << gpu_info_line() << "\n";
            std::cout << "provider: " << provider;
            if (cfg.tensorrt) std::cout << " (fp16 " << (cfg.fp16 ? "on" : "off") << ")";
            std::cout << "\n";
            std::cout << "io: " << in_w << "x" << in_h << "@" << fmt_g(info.fps) << " -> "
                      << out_w << "x" << out_h << " (tile "
                      << (cfg.tile == 0 ? std::string("full-frame") : std::to_string(cfg.tile))
                      << ", codec " << eff_codec << ")\n";
        }

        // ffmpeg pipelines.
        std::string decode_cmd = "ffmpeg -v error";
        if (!cfg.start.empty()) decode_cmd += " -ss " + shell_quote(cfg.start);
        if (cfg.duration > 0) decode_cmd += " -t " + fmt_g(cfg.duration);
        decode_cmd += " -i " + shell_quote(cfg.input) + " -an -f rawvideo -pix_fmt bgr24 -";

        auto build_encode_cmd = [&](const std::string& codec, const std::string& out_path,
                                  int cq_override, const std::string& preset_override) {
            std::string cmd = "ffmpeg -y -v error -f rawvideo -pix_fmt bgr24 -s " +
                              std::to_string(out_w) + "x" + std::to_string(out_h) + " -r " +
                              fmt_g(info.fps) + " -i -";
            if (!cfg.start.empty()) cmd += " -ss " + shell_quote(cfg.start);
            // Bound the audio INPUT by duration instead of using output -t: an
            // output -t makes ffmpeg exit while the inference thread may still
            // deliver trailing frames, racing the pipe write at chunk ends.
            if (cfg.duration > 0) cmd += " -t " + fmt_g(cfg.duration);
            cmd += " -i " + shell_quote(cfg.input);
            cmd += " -map 0:v:0 -map 1:a?";
            cmd += " -c:v " + codec;
            if (codec == "libx264") {
                cmd += " -preset " +
                       shell_quote(preset_override.empty()
                                       ? (cfg.preset.empty() ? "medium" : cfg.preset)
                                       : preset_override);
                cmd += " -crf " + std::to_string(cfg.crf);
            } else {
                cmd += " -preset " +
                       shell_quote(preset_override.empty()
                                       ? (cfg.preset.empty() ? "p5" : cfg.preset)
                                       : preset_override);
                cmd += " -cq " +
                       std::to_string(cq_override >= 0 ? cq_override
                                                       : (cfg.cq >= 0 ? cfg.cq : cfg.crf));
            }
            cmd += " -pix_fmt yuv420p -c:a copy";
            cmd += " " + shell_quote(out_path);
            return cmd;
        };
        const std::string encode_cmd = build_encode_cmd(eff_codec, cfg.output, -1, "");

        // Optional smaller backup encode (HEVC) written in parallel by the
        // consumer thread: a crf18 master of noisy upscaled content can pass
        // 15 GB (whole Drive quota), while cq28 HEVC is ~4-6x smaller.
        std::string backup_path;
        if (cfg.backup_cq > 0) {
            const size_t dot = cfg.output.find_last_of('.');
            backup_path = (dot == std::string::npos)
                              ? cfg.output + ".backup.mp4"
                              : cfg.output.substr(0, dot) + ".backup" + cfg.output.substr(dot);
        }

        std::signal(SIGINT, on_sigint);
        std::signal(SIGPIPE, SIG_IGN);

        FILE* dec = popen(decode_cmd.c_str(), "r");
        if (!dec) {
            std::cerr << "error: cannot start decoder ffmpeg\n";
            return 1;
        }
        FILE* enc = popen(encode_cmd.c_str(), "w");
        if (!enc) {
            std::cerr << "error: cannot start encoder ffmpeg\n";
            pclose(dec);
            return 1;
        }
        FILE* enc2 = nullptr;
        bool backup_failed = false;
        if (!backup_path.empty()) {
            enc2 = popen(build_encode_cmd("hevc_nvenc", backup_path, cfg.backup_cq, "p5")
                             .c_str(),
                         "w");
            if (!enc2) {
                std::fprintf(stderr,
                             "warning: could not start backup encoder; continuing "
                             "without backup\n");
                backup_failed = true;
            }
        }

        BoundedQueue<FrameItem> decode_q(4);
        BoundedQueue<FrameItem> infer_q(4);
        std::atomic<uint64_t> frames_decoded{0};
        std::atomic<uint64_t> frames_done{0};

        const auto t0_wall = std::chrono::steady_clock::now();

        // Stage 1: decode.
        std::thread t_decode([&] {
            std::vector<uint8_t> buf(in_bytes);
            uint64_t idx = 0;
            for (;;) {
                size_t got = 0;
                while (got < in_bytes) {
                    const size_t n = std::fread(buf.data() + got, 1, in_bytes - got, dec);
                    if (n == 0) break;
                    got += n;
                }
                if (got < in_bytes) break;  // EOF (or truncated tail frame)
                frames_decoded.fetch_add(1, std::memory_order_relaxed);
                if (g_stop.load(std::memory_order_acquire)) continue;  // drain pipe
                FrameItem item;
                item.index = idx++;
                item.data = std::move(buf);
                buf.assign(in_bytes, 0);
                if (!decode_q.push(std::move(item))) break;
            }
            decode_q.finish();
        });

        // Stage 2: GPU inference.
        std::thread t_infer([&] {
            FrameItem item;
            while (decode_q.pop(item)) {
                if (g_stop.load(std::memory_order_acquire)) continue;  // drain
                std::vector<uint8_t> out(out_bytes);
                const int rc = upscalex_run_bgr(ctx.get(), item.data.data(), in_w, in_h,
                                                in_w * 3, out.data(), out_w * 3, nullptr,
                                                nullptr);
                if (rc != UPSCALEX_OK) {
                    set_error_once(std::string("inference failed: ") +
                                   upscalex_last_error(ctx.get()));
                    g_stop.store(true, std::memory_order_release);
                    decode_q.abortAll();
                    break;
                }
                FrameItem done_item;
                done_item.index = item.index;
                done_item.data = std::move(out);
                if (!infer_q.push(std::move(done_item))) break;
            }
            infer_q.finish();
        });

        // Stage 3: encode (this thread).
        int64_t total_est = info.frames;
        if (cfg.duration > 0) {
            const int64_t by_duration = static_cast<int64_t>(cfg.duration * info.fps) + 1;
            if (total_est <= 0 || by_duration < total_est) total_est = by_duration;
        }
        if (!cfg.start.empty() && info.frames > 0 && cfg.duration <= 0) {
            total_est = info.frames;  // start offset unknown to ffprobe totals: keep estimate
        }
        auto last_print = std::chrono::steady_clock::now();
        FrameItem item;
        bool encode_failed = false;
        while (infer_q.pop(item)) {
            if (g_stop.load(std::memory_order_acquire)) continue;  // drain without writing
            if (!pipe_write_all(enc, item.data.data(), item.data.size())) {
                set_error_once("encoder ffmpeg rejected a frame (pipe broken)");
                encode_failed = true;
                g_stop.store(true, std::memory_order_release);
                decode_q.abortAll();
                infer_q.abortAll();
                break;
            }
            if (enc2 && !pipe_write_all(enc2, item.data.data(), item.data.size())) {
                std::fprintf(stderr,
                             "warning: backup encoder died; continuing without backup\n");
                pclose(enc2);
                enc2 = nullptr;
                backup_failed = true;
            }
            const uint64_t done = frames_done.fetch_add(1, std::memory_order_relaxed) + 1;
            if (cfg.verbose) {
                const auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_print)
                        .count() >= 250) {
                    last_print = now;
                    const double elapsed =
                        std::chrono::duration<double>(now - t0_wall).count();
                    const double fps_proc = elapsed > 0 ? done / elapsed : 0.0;
                    const double realtime =
                        elapsed > 0 ? (static_cast<double>(done) / info.fps) / elapsed : 0.0;
                    std::string bar;
                    if (total_est > 0) {
                        const int filled = static_cast<int>(
                            30.0 * std::min<double>(1.0, static_cast<double>(done) / total_est));
                        bar = "[" + std::string(filled, '#') +
                              std::string(30 - filled, '-') + "] ";
                    }
                    std::printf("\r%s%llu frames  %.1f fps  %.2fx realtime",
                                bar.c_str(), (unsigned long long)done, fps_proc, realtime);
                    if (total_est > 0 && fps_proc > 0) {
                        const double eta =
                            static_cast<double>(total_est - static_cast<int64_t>(done)) / fps_proc;
                        std::printf("  ETA %.0fs", eta > 0 ? eta : 0.0);
                    }
                    std::fflush(stdout);
                }
            }
        }

        t_decode.join();
        t_infer.join();
        const bool dec_ok = pipe_close_ok(dec);
        const bool enc_ok = pipe_close_ok(enc);
        if (enc2 && !pipe_close_ok(enc2)) backup_failed = true;
        enc2 = nullptr;

        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_wall).count();
        const uint64_t done = frames_done.load(std::memory_order_relaxed);
        const double fps_proc = elapsed > 0 ? static_cast<double>(done) / elapsed : 0.0;
        const double realtime =
            elapsed > 0 ? (static_cast<double>(done) / info.fps) / elapsed : 0.0;

        if (cfg.verbose && done > 0) std::printf("\n");
        std::printf("done: %llu frames in %.1f s (%.1f fps, %.2fx realtime)\n",
                    (unsigned long long)done, elapsed, fps_proc, realtime);
        std::printf("io: %dx%d@%s -> %dx%d (scale %d, tile %s, provider %s, codec %s)\n",
                    in_w, in_h, fmt_g(info.fps).c_str(), out_w, out_h, cfg.scale,
                    cfg.tile == 0 ? "full-frame" : std::to_string(cfg.tile).c_str(),
                    provider.c_str(), eff_codec.c_str());
        if (!backup_path.empty()) {
            std::printf("backup: %s (hevc_nvenc cq %d%s)\n", backup_path.c_str(),
                        cfg.backup_cq, backup_failed ? ", FAILED - see warning above" : "");
        }

        const std::string err = get_error();
        if (!err.empty()) {
            std::cerr << "error: " << err << "\n";
            return 1;
        }
        if (g_stop.load(std::memory_order_acquire) && frames_decoded.load() > 0 &&
            done == 0) {
            std::cerr << "error: pipeline stopped before any frame was encoded\n";
            return 1;
        }
        if (g_stop.load(std::memory_order_acquire)) {
            std::cerr << "cancelled by user\n";
            return 130;
        }
        if (!dec_ok || !enc_ok) {
            std::cerr << "error: ffmpeg pipeline failed (decode ok=" << (dec_ok ? 1 : 0)
                      << ", encode ok=" << (enc_ok ? 1 : 0) << ")\n";
            return 1;
        }
        if (done == 0) {
            std::cerr << "error: no frames processed\n";
            return 1;
        }
        (void)encode_failed;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

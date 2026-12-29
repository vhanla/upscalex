// upscalex_core -- C ABI implementation of the WinkyUpscaler 2 x4 engine.
//
// Fixed-shape tiling scheme (mirrors WinkyUpscaler-2/upscale.py):
//   * Core tiles of tile_size pixels are fed with overlap context pixels on
//     each side; the upscaled context is cropped away (no blending).
//   * Normalization is uint8 / 255 only; the model folds centring/gain into
//     its weights.
//   * One fixed input shape (even_up(tile + 2*overlap)) lets cuDNN search
//     kernels once and reuses one pair of bound GPU buffers for every tile.
//   * RGB/BGR conversion happens directly in AVX2 into/out of the planar
//     float buffers, with no intermediate interleaved copy.
#include "upscalex.h"

#include <onnxruntime_cxx_api.h>  // flat form: works with both the system
// (/usr/include/onnxruntime/) and SDK tarball (include/) header layouts

#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int kScale = 4;
constexpr float kInv255 = 1.0f / 255.0f;

struct Config {
    std::string model_path;
    int device_id = UPSCALEX_DEFAULT_DEVICE_ID;
    size_t gpu_mem_limit_bytes = UPSCALEX_DEFAULT_GPU_MEM_LIMIT_BYTES;
    int tile_size = UPSCALEX_DEFAULT_TILE_SIZE;
    int overlap = UPSCALEX_DEFAULT_OVERLAP;
    upscalex_algo_search_t algo_search = UPSCALEX_ALGO_HEURISTIC;
    void* external_ort_env = nullptr;
    int scale = 4;
    bool use_tensorrt = false;
    bool enable_fp16 = false;
    bool full_frame = false;
};

int even_up(int v) { return (v % 2 == 0) ? v : v + 1; }

std::string shape_to_string(const std::vector<std::int64_t>& shape) {
    std::string out;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) out += ",";
        out += std::to_string(shape[i]);
    }
    return out.empty() ? std::string("[]") : out;
}

struct AlignedBuffer {
    float* data = nullptr;
    std::size_t capacity = 0;

    AlignedBuffer() = default;
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    ~AlignedBuffer() { release(); }

    void release() noexcept {
        if (data != nullptr) {
            ::operator delete[](data, std::align_val_t(32));
            data = nullptr;
            capacity = 0;
        }
    }

    void ensure(std::size_t count) {
        if (count <= capacity) return;
        release();
        const std::size_t rounded = ((count + 7) / 8) * 8;
        data = static_cast<float*>(
            ::operator new[](rounded * sizeof(float), std::align_val_t(32)));
        capacity = rounded;
    }
};

struct CudaFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw CudaFailure(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Mirror index for reflect padding (repeats without duplicating the edge
// pixel, period 2*(n-1)); folds repeatedly for images smaller than the pad.
inline int reflect_index(int i, int n) {
    if (n <= 1) return 0;
    const int period = 2 * (n - 1);
    int m = i % period;
    if (m < 0) m += period;
    return m < n ? m : period - m;
}

// HWC uint8 (RGB when !bgr, BGR when bgr) -> planar float RGB in [0, 1],
// reflect-padded outside image borders. Direct RGB/BGR->planar conversion.
void preprocess_tile(const uint8_t* __restrict__ img, int img_w, int img_h,
                     int stride, int ctx_x0, int ctx_y0, int part_w, int part_h,
                     float* __restrict__ dst, bool bgr) {
    const std::size_t plane_size = static_cast<std::size_t>(part_w) * part_h;
    float* const out_r = dst;
    float* const out_g = dst + plane_size;
    float* const out_b = dst + 2 * plane_size;

    const int ch_r = bgr ? 2 : 0;
    const int ch_g = 1;
    const int ch_b = bgr ? 0 : 2;

#if defined(__AVX2__)
    // 8 RGB pixels = 24 bytes loaded as 16 + 8 bytes. Masks below extract each
    // source channel byte (c0 = byte 0, c1 = byte 1, c2 = byte 2) into 8 bytes.
    const __m128i m0_lo = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m0_hi = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m1_lo = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m1_hi = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m2_lo = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m2_hi = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256 vscale = _mm256_set1_ps(kInv255);
#endif

    for (int y = 0; y < part_h; ++y) {
        const int sy = reflect_index(ctx_y0 + y, img_h);
        const uint8_t* const row = img + static_cast<std::size_t>(sy) * stride;
        float* const row_r = out_r + static_cast<std::size_t>(y) * part_w;
        float* const row_g = out_g + static_cast<std::size_t>(y) * part_w;
        float* const row_b = out_b + static_cast<std::size_t>(y) * part_w;

        int x = 0;
#if defined(__AVX2__)
        while (x < part_w) {
            const int sx = ctx_x0 + x;
            if (sx >= 0 && sx + 8 <= img_w && x + 8 <= part_w) {
                const uint8_t* const p = row + static_cast<std::size_t>(sx) * 3;
                const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 16));
                const __m128i c0 = _mm_or_si128(_mm_shuffle_epi8(lo, m0_lo),
                                                _mm_shuffle_epi8(hi, m0_hi));
                const __m128i c1 = _mm_or_si128(_mm_shuffle_epi8(lo, m1_lo),
                                                _mm_shuffle_epi8(hi, m1_hi));
                const __m128i c2 = _mm_or_si128(_mm_shuffle_epi8(lo, m2_lo),
                                                _mm_shuffle_epi8(hi, m2_hi));
                const __m256 f0 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c0)), vscale);
                const __m256 f1 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c1)), vscale);
                const __m256 f2 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c2)), vscale);
                if (bgr) {
                    // c0 = B, c1 = G, c2 = R -> planes R, G, B.
                    _mm256_storeu_ps(row_b + x, f0);
                    _mm256_storeu_ps(row_g + x, f1);
                    _mm256_storeu_ps(row_r + x, f2);
                } else {
                    _mm256_storeu_ps(row_r + x, f0);
                    _mm256_storeu_ps(row_g + x, f1);
                    _mm256_storeu_ps(row_b + x, f2);
                }
                x += 8;
                continue;
            }
            const int px = reflect_index(sx, img_w);
            const uint8_t* const p = row + static_cast<std::size_t>(px) * 3;
            row_r[x] = static_cast<float>(p[ch_r]) * kInv255;
            row_g[x] = static_cast<float>(p[ch_g]) * kInv255;
            row_b[x] = static_cast<float>(p[ch_b]) * kInv255;
            ++x;
        }
#else
        for (; x < part_w; ++x) {
            const int px = reflect_index(ctx_x0 + x, img_w);
            const uint8_t* const p = row + static_cast<std::size_t>(px) * 3;
            row_r[x] = static_cast<float>(p[ch_r]) * kInv255;
            row_g[x] = static_cast<float>(p[ch_g]) * kInv255;
            row_b[x] = static_cast<float>(p[ch_b]) * kInv255;
        }
#endif
    }
}

inline uint8_t to_byte(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8_t>(std::nearbyint(v * 255.0f));
}

// Planar float RGB output -> interleaved HWC uint8 (RGB when !bgr, BGR when
// bgr), writing only the tile core region into dst at its destination offset.
void postprocess_tile(const float* __restrict__ src, int part_w, int part_h,
                      int off_x, int off_y, int core_w, int core_h,
                      int core_x0, int core_y0, int out_w, int dst_stride,
                      uint8_t* __restrict__ dst, bool bgr) {
    const int out_part_w = kScale * part_w;
    const int out_part_h = kScale * part_h;
    const std::size_t plane_size = static_cast<std::size_t>(out_part_w) * out_part_h;
    const float* const plane_r = src;
    const float* const plane_g = src + plane_size;
    const float* const plane_b = src + 2 * plane_size;

    // Destination channel order: channel 0 is R (RGB) or B (BGR).
    const float* const p0 = bgr ? plane_b : plane_r;
    const float* const p1 = plane_g;
    const float* const p2 = bgr ? plane_r : plane_b;

    const int core_out_w = kScale * core_w;
    const int core_out_h = kScale * core_h;

#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 v255 = _mm256_set1_ps(255.0f);
    // 8 pixels = 24 bytes: low 16 bytes cover pixels 0..4 plus byte 0 of
    // pixel 5; high 8 bytes cover the rest of pixel 5 and pixels 6..7.
    const __m128i lo_m0 = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
    const __m128i lo_m1 = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
    const __m128i lo_m2 = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
    const __m128i hi_m0 = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i hi_m1 = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i hi_m2 = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1);
#endif

    for (int oy = 0; oy < core_out_h; ++oy) {
        const int sy = off_y * kScale + oy;
        const int dy = core_y0 * kScale + oy;
        const std::size_t src_off =
            static_cast<std::size_t>(sy) * out_part_w + off_x * kScale;
        const float* const row0 = p0 + src_off;
        const float* const row1 = p1 + src_off;
        const float* const row2 = p2 + src_off;
        uint8_t* const drow = dst + static_cast<std::size_t>(dy) * dst_stride +
                              static_cast<std::size_t>(core_x0) * kScale * 3;

        int ox = 0;
#if defined(__AVX2__)
        for (; ox + 8 <= core_out_w; ox += 8) {
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(row0 + ox), vzero), vone),
                v255));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(row1 + ox), vzero), vone),
                v255));
            const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(row2 + ox), vzero), vone),
                v255));
            const __m128i p16_0 = _mm_packus_epi32(_mm256_castsi256_si128(i0),
                                                   _mm256_extracti128_si256(i0, 1));
            const __m128i p16_1 = _mm_packus_epi32(_mm256_castsi256_si128(i1),
                                                   _mm256_extracti128_si256(i1, 1));
            const __m128i p16_2 = _mm_packus_epi32(_mm256_castsi256_si128(i2),
                                                   _mm256_extracti128_si256(i2, 1));
            const __m128i b0 = _mm_packus_epi16(p16_0, p16_0);
            const __m128i b1 = _mm_packus_epi16(p16_1, p16_1);
            const __m128i b2 = _mm_packus_epi16(p16_2, p16_2);
            __m128i out_lo = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(b0, lo_m0),
                                                       _mm_shuffle_epi8(b1, lo_m1)),
                                          _mm_shuffle_epi8(b2, lo_m2));
            __m128i out_hi = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(b0, hi_m0),
                                                       _mm_shuffle_epi8(b1, hi_m1)),
                                          _mm_shuffle_epi8(b2, hi_m2));
            uint8_t* const d = drow + static_cast<std::size_t>(ox) * 3;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d), out_lo);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d + 16), out_hi);
        }
#endif
        for (; ox < core_out_w; ++ox) {
            uint8_t* const d = drow + static_cast<std::size_t>(ox) * 3;
            d[0] = to_byte(row0[ox]);
            d[1] = to_byte(row1[ox]);
            d[2] = to_byte(row2[ox]);
        }
    }
    (void)out_w;
}

// Float planes (model 4x output) -> uint8 HWC at 2x via exact 2x2 area
// averaging of the clamped/rounded 4x samples ((a+b+c+d+2)/4), so the 2x
// result is exactly a box downscale of the 4x image. Model floats can
// overshoot [0,1], so clamping must happen per-sample before averaging.
// Only the tile core region is written.
void postprocess_tile_x2(const float* __restrict__ src, int part_w, int part_h,
                         int off_x, int off_y, int core_w, int core_h,
                         int core_x0, int core_y0, int dst_stride,
                         uint8_t* __restrict__ dst, bool bgr) {
    const int out_part_w = kScale * part_w;
    const int out_part_h = kScale * part_h;
    const std::size_t plane_size = static_cast<std::size_t>(out_part_w) * out_part_h;
    const float* const plane_r = src;
    const float* const plane_g = src + plane_size;
    const float* const plane_b = src + 2 * plane_size;
    const float* const p0 = bgr ? plane_b : plane_r;
    const float* const p1 = plane_g;
    const float* const p2 = bgr ? plane_r : plane_b;

    const int core_out_w = 2 * core_w;
    const int core_out_h = 2 * core_h;
    const int src_x0 = off_x * kScale;
    const int src_y0 = off_y * kScale;

#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 v255 = _mm256_set1_ps(255.0f);
    const __m256i idx_even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i idx_odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    const __m128i lo_m0 = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
    const __m128i lo_m1 = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
    const __m128i lo_m2 = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
    const __m128i hi_m0 = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i hi_m1 = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i hi_m2 = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1);
#endif

    for (int oy = 0; oy < core_out_h; ++oy) {
        const int sy0 = src_y0 + 2 * oy;
        const int dy = core_y0 * 2 + oy;
        const std::size_t off0 = static_cast<std::size_t>(sy0) * out_part_w + src_x0;
        const std::size_t off1 = static_cast<std::size_t>(sy0 + 1) * out_part_w + src_x0;
        const float* const r0_0 = p0 + off0;
        const float* const r0_1 = p0 + off1;
        const float* const r1_0 = p1 + off0;
        const float* const r1_1 = p1 + off1;
        const float* const r2_0 = p2 + off0;
        const float* const r2_1 = p2 + off1;
        uint8_t* const drow = dst + static_cast<std::size_t>(dy) * dst_stride +
                              static_cast<std::size_t>(core_x0) * 2 * 3;

        int ox = 0;
#if defined(__AVX2__)
        for (; ox + 8 <= core_out_w; ox += 8) {
            const int bx = 2 * ox;
            // Quantize each of the 4 samples (clamp + round, exactly like
            // the 4x path) and sum them in epi16; averaged below.
            const auto sum8 = [&](const float* ra, const float* rb) -> __m128i {
                const __m256 a0 = _mm256_loadu_ps(ra + bx);
                const __m256 a1 = _mm256_loadu_ps(ra + bx + 8);
                const __m256 b0 = _mm256_loadu_ps(rb + bx);
                const __m256 b1 = _mm256_loadu_ps(rb + bx + 8);
                const auto quant = [&](__m256 f) -> __m128i {
                    const __m256i qv = _mm256_cvtps_epi32(_mm256_mul_ps(
                        _mm256_min_ps(_mm256_max_ps(f, vzero), vone), v255));
                    return _mm_packus_epi32(_mm256_castsi256_si128(qv),
                                            _mm256_extracti128_si256(qv, 1));
                };
                const __m256 ev_a = _mm256_blend_ps(
                    _mm256_permutevar8x32_ps(a0, idx_even),
                    _mm256_permutevar8x32_ps(a1, idx_even), 0xF0);
                const __m256 od_a = _mm256_blend_ps(
                    _mm256_permutevar8x32_ps(a0, idx_odd),
                    _mm256_permutevar8x32_ps(a1, idx_odd), 0xF0);
                const __m256 ev_b = _mm256_blend_ps(
                    _mm256_permutevar8x32_ps(b0, idx_even),
                    _mm256_permutevar8x32_ps(b1, idx_even), 0xF0);
                const __m256 od_b = _mm256_blend_ps(
                    _mm256_permutevar8x32_ps(b0, idx_odd),
                    _mm256_permutevar8x32_ps(b1, idx_odd), 0xF0);
                return _mm_add_epi16(_mm_add_epi16(quant(ev_a), quant(od_a)),
                                     _mm_add_epi16(quant(ev_b), quant(od_b)));
            };
            const __m128i s0 = sum8(r0_0, r0_1);
            const __m128i s1 = sum8(r1_0, r1_1);
            const __m128i s2 = sum8(r2_0, r2_1);
            const __m128i two = _mm_set1_epi16(2);
            const __m128i b0 = _mm_packus_epi16(
                _mm_srli_epi16(_mm_add_epi16(s0, two), 2),
                _mm_srli_epi16(_mm_add_epi16(s0, two), 2));
            const __m128i b1 = _mm_packus_epi16(
                _mm_srli_epi16(_mm_add_epi16(s1, two), 2),
                _mm_srli_epi16(_mm_add_epi16(s1, two), 2));
            const __m128i b2 = _mm_packus_epi16(
                _mm_srli_epi16(_mm_add_epi16(s2, two), 2),
                _mm_srli_epi16(_mm_add_epi16(s2, two), 2));
            __m128i out_lo = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(b0, lo_m0),
                                                       _mm_shuffle_epi8(b1, lo_m1)),
                                          _mm_shuffle_epi8(b2, lo_m2));
            __m128i out_hi = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(b0, hi_m0),
                                                       _mm_shuffle_epi8(b1, hi_m1)),
                                          _mm_shuffle_epi8(b2, hi_m2));
            uint8_t* const d = drow + static_cast<std::size_t>(ox) * 3;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d), out_lo);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d + 16), out_hi);
        }
#endif
        for (; ox < core_out_w; ++ox) {
            const int bx = 2 * ox;
            uint8_t* const d = drow + static_cast<std::size_t>(ox) * 3;
            const auto avg = [&](const float* ra, const float* rb) {
                const int s = to_byte(ra[bx]) + to_byte(ra[bx + 1]) +
                              to_byte(rb[bx]) + to_byte(rb[bx + 1]);
                return static_cast<uint8_t>((s + 2) >> 2);
            };
            d[0] = avg(r0_0, r0_1);
            d[1] = avg(r1_0, r1_1);
            d[2] = avg(r2_0, r2_1);
        }
    }
    (void)out_part_h;
}

class UpscalerImpl {
  public:
    UpscalerImpl(const Config& cfg)
        : cfg_(cfg),
          part_(cfg.tile_size > 0 ? even_up(cfg.tile_size + 2 * cfg.overlap) : 0) {
        const std::string& model_path = cfg_.model_path;
        if (!std::filesystem::exists(model_path)) {
            throw std::runtime_error("ONNX model not found: " + model_path);
        }

        if (cfg_.external_ort_env != nullptr) {
            env_ptr_ = static_cast<const OrtEnv*>(cfg_.external_ort_env);
        } else {
            owned_env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "upscalex");
            env_ptr_ = *owned_env_;
        }

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        struct CudaOptsDeleter {
            void operator()(OrtCUDAProviderOptionsV2* p) const {
                if (p) Ort::GetApi().ReleaseCUDAProviderOptions(p);
            }
        };
        auto append_cuda = [&](Ort::SessionOptions& target) {
            OrtCUDAProviderOptionsV2* raw_cuda = nullptr;
            Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&raw_cuda));
            std::unique_ptr<OrtCUDAProviderOptionsV2, CudaOptsDeleter> cuda_opts(raw_cuda);

            const std::string device_id_str = std::to_string(cfg_.device_id);
            const std::string gpu_mem_str = std::to_string(
                static_cast<std::int64_t>(cfg_.gpu_mem_limit_bytes));
            const char* const algo = (cfg_.algo_search == UPSCALEX_ALGO_EXHAUSTIVE)
                                         ? "EXHAUSTIVE"
                                         : "HEURISTIC";
            const char* const keys[] = {"device_id", "gpu_mem_limit", "cudnn_conv_algo_search",
                                        "do_copy_in_default_stream", "arena_extend_strategy"};
            const char* const values[] = {device_id_str.c_str(), gpu_mem_str.c_str(), algo, "1",
                                          "kSameAsRequested"};
            Ort::ThrowOnError(
                Ort::GetApi().UpdateCUDAProviderOptions(raw_cuda, keys, values, 5));
            target.AppendExecutionProvider_CUDA_V2(*raw_cuda);
        };

        // TensorRT first (highest priority) when requested; a missing provider
        // in this ORT build is a clean fallthrough to CUDA below.
        bool trt_appended = false;
        std::string trt_fail_reason;
        if (cfg_.use_tensorrt) {
            try {
                // Engine cache directory: UPSCALEX_TRT_CACHE_DIR when set (on
                // Colab this can point at Drive to persist FP16 engines
                // across sessions), /tmp otherwise.
                const char* cache_env = std::getenv("UPSCALEX_TRT_CACHE_DIR");
                const std::string cache_dir =
                    (cache_env != nullptr && cache_env[0] != '\0')
                        ? cache_env
                        : "/tmp/upscalex_trt_cache";
                std::error_code ec;
                std::filesystem::create_directories(cache_dir, ec);
                OrtTensorRTProviderOptions trt{};
                trt.device_id = cfg_.device_id;
                trt.trt_max_workspace_size = static_cast<size_t>(1) << 30;
                trt.trt_fp16_enable = cfg_.enable_fp16 ? 1 : 0;
                trt.trt_engine_cache_enable = 1;
                trt.trt_engine_cache_path = cache_dir.c_str();
                opts.AppendExecutionProvider_TensorRT(trt);
                trt_appended = true;
            } catch (const std::exception& ex) {
                trt_appended = false;
                trt_fail_reason = ex.what();
            }
        }
        append_cuda(opts);

        // No CPU provider is ever appended: success guarantees a GPU provider
        // is active. If session creation fails with TensorRT registered,
        // retry once with CUDA only (clean fallback).
        OrtSession* raw_session = nullptr;
        auto try_create = [&](Ort::SessionOptions& o) -> bool {
            OrtStatus* st = Ort::GetApi().CreateSession(env_ptr_, model_path.c_str(), o,
                                                        &raw_session);
            if (st != nullptr) {
                Ort::GetApi().ReleaseStatus(st);
                return false;
            }
            return true;
        };
        if (!try_create(opts)) {
            if (trt_appended) {
                std::fprintf(stderr,
                             "[upscalex] TensorRT session creation failed; "
                             "falling back to CUDA\n");
                Ort::SessionOptions o2;
                o2.SetIntraOpNumThreads(4);
                o2.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
                append_cuda(o2);
                if (!try_create(o2)) {
                    throw std::runtime_error("failed to create ONNX session: " + model_path);
                }
                trt_appended = false;
            } else {
                throw std::runtime_error("failed to create ONNX session: " + model_path);
            }
        }
        if (cfg_.use_tensorrt && !trt_appended) {
            std::fprintf(stderr,
                         "[upscalex] TensorRT unavailable (%s); using CUDA\n",
                         trt_fail_reason.empty() ? "provider not registered"
                                                 : trt_fail_reason.c_str());
        }
        provider_label_ = trt_appended ? "TensorRT+CUDA" : "CUDA";
        session_.emplace(raw_session);

        binding_.emplace(session_.value());
        const Ort::MemoryInfo cuda_mem("Cuda", OrtDeviceAllocator, cfg_.device_id,
                                       OrtMemTypeDefault);
        cuda_allocator_.emplace(session_.value(), cuda_mem);

        if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1) {
            throw std::runtime_error("expected exactly 1 model input and 1 model output");
        }
        Ort::AllocatorWithDefaultOptions alloc;
        input_name_ = session_->GetInputNameAllocated(0, alloc).get();
        output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
        input_shape_ = shape_to_string(
            session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape());
        output_shape_ = shape_to_string(
            session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape());

        if (!cfg_.full_frame) {
            // Eagerly allocate the fixed-shape buffers (and host staging) so
            // steady-state tiles never allocate. Full-frame mode allocates
            // per shape on first use instead.
            (void)buffers_for(part_, part_);
            host_in_.ensure(static_cast<std::size_t>(3) * part_ * part_);
            host_out_.ensure(static_cast<std::size_t>(3) * (kScale * part_) * (kScale * part_));
        }
    }

    int part() const { return part_; }
    const std::string& input_shape() const { return input_shape_; }
    const std::string& output_shape() const { return output_shape_; }
    float* host_in_for(std::size_t count) {
        host_in_.ensure(count);
        return host_in_.data;
    }
    float* host_out_for(std::size_t count) {
        host_out_.ensure(count);
        return host_out_.data;
    }
    const std::string& provider_name() const { return provider_label_; }

    void warmup() {
        if (cfg_.full_frame) return;  // shape unknown until the first frame
        float* in = host_in_for(static_cast<std::size_t>(3) * part_ * part_);
        float* out = host_out_for(static_cast<std::size_t>(3) * (kScale * part_) *
                                  (kScale * part_));
        const std::size_t in_count = static_cast<std::size_t>(3) * part_ * part_;
        for (std::size_t i = 0; i < in_count; ++i) in[i] = 0.45f;
        run_part(in, part_, part_, out);
    }

    void run_part(const float* host_in, int part_h, int part_w, float* host_out) {
        TileBuffers& bufs = buffers_for(part_h, part_w);
        const std::size_t in_count = static_cast<std::size_t>(3) * part_h * part_w;
        const std::size_t out_count =
            static_cast<std::size_t>(3) * (kScale * part_h) * (kScale * part_w);

        float* const dev_in = bufs.input.GetTensorMutableData<float>();
        if (bufs.input.GetTensorMemoryInfo().GetDeviceType() ==
            OrtMemoryInfoDeviceType_GPU) {
            check_cuda(cudaMemcpy(dev_in, host_in, in_count * sizeof(float),
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy H2D input");
        } else {
            std::memcpy(dev_in, host_in, in_count * sizeof(float));
        }

        binding_->BindInput(input_name_.c_str(), bufs.input);
        binding_->BindOutput(output_name_.c_str(), bufs.output);
        session_->Run(Ort::RunOptions{nullptr}, *binding_);
        binding_->SynchronizeOutputs();

        const std::vector<std::int64_t> shape =
            bufs.output.GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 ||
            shape[2] != static_cast<std::int64_t>(kScale * part_h) ||
            shape[3] != static_cast<std::int64_t>(kScale * part_w)) {
            throw std::runtime_error("unexpected model output shape [" +
                                     shape_to_string(shape) + "] for part " +
                                     std::to_string(part_w) + "x" + std::to_string(part_h));
        }

        const float* const out_ptr = bufs.output.GetTensorMutableData<float>();
        if (bufs.output.GetTensorMemoryInfo().GetDeviceType() ==
            OrtMemoryInfoDeviceType_GPU) {
            check_cuda(cudaMemcpy(host_out, out_ptr, out_count * sizeof(float),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy D2H output");
        } else {
            std::memcpy(host_out, out_ptr, out_count * sizeof(float));
        }
    }

  private:
    struct TileBuffers {
        Ort::Value input{nullptr};
        Ort::Value output{nullptr};
    };

    TileBuffers& buffers_for(int part_h, int part_w) {
        const std::int64_t key =
            (static_cast<std::int64_t>(part_h) << 32) | static_cast<std::uint32_t>(part_w);
        const auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;
        TileBuffers bufs;
        const std::int64_t in_dims[4] = {1, 3, part_h, part_w};
        const std::int64_t out_dims[4] = {1, 3, kScale * part_h, kScale * part_w};
        bufs.input = Ort::Value::CreateTensor(cuda_allocator_.value(), in_dims, 4,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        bufs.output = Ort::Value::CreateTensor(cuda_allocator_.value(), out_dims, 4,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        const auto inserted = cache_.emplace(key, std::move(bufs));
        return inserted.first->second;
    }

    Config cfg_;
    int part_;
    std::unique_ptr<Ort::Env> owned_env_;
    const OrtEnv* env_ptr_ = nullptr;
    std::optional<Ort::Session> session_;
    std::optional<Ort::Allocator> cuda_allocator_;
    std::unordered_map<std::int64_t, TileBuffers> cache_;
    std::string provider_label_ = "CUDA";
    std::optional<Ort::IoBinding> binding_;
    std::string input_name_;
    std::string output_name_;
    std::string input_shape_;
    std::string output_shape_;
    AlignedBuffer host_in_;
    AlignedBuffer host_out_;
};

}  // namespace

struct upscalex_ctx {
    Config cfg;
    mutable std::mutex mu;
    std::unique_ptr<UpscalerImpl> impl;
    std::string last_error;
};

namespace {

int set_error(upscalex_ctx_t* ctx, int code, const std::string& msg) {
    if (ctx != nullptr) ctx->last_error = msg;
    return code;
}

bool ensure_loaded(upscalex_ctx_t* ctx, std::string& err) {
    if (ctx->impl) return true;
    try {
        ctx->impl = std::make_unique<UpscalerImpl>(ctx->cfg);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

int run_impl(upscalex_ctx_t* ctx, const uint8_t* src, int w, int h, int src_stride,
             uint8_t* dst, int dst_stride, upscalex_progress_fn cb, void* user_data,
             bool bgr) {
    if (ctx == nullptr) return UPSCALEX_ERR_INVALID;
    std::lock_guard<std::mutex> lock(ctx->mu);
    ctx->last_error.clear();
    if (src == nullptr || dst == nullptr || w <= 0 || h <= 0) {
        return set_error(ctx, UPSCALEX_ERR_INVALID, "invalid source/destination or dimensions");
    }
    if (w > INT32_MAX / kScale || h > INT32_MAX / kScale) {
        return set_error(ctx, UPSCALEX_ERR_INVALID, "image dimensions overflow output size");
    }
    const int src_min_stride = w * 3;
    const int out_factor = ctx->cfg.scale;
    const int out_w = w * out_factor;
    const int out_h = h * out_factor;
    const int dst_min_stride = out_w * 3;
    if (src_stride <= 0) src_stride = src_min_stride;
    if (dst_stride <= 0) dst_stride = dst_min_stride;
    if (src_stride < src_min_stride) {
        return set_error(ctx, UPSCALEX_ERR_INVALID, "src_stride too small");
    }
    if (dst_stride < dst_min_stride) {
        return set_error(ctx, UPSCALEX_ERR_INVALID, "dst_stride too small");
    }

    std::string err;
    if (!ensure_loaded(ctx, err)) {
        return set_error(ctx, UPSCALEX_ERR_MODEL, err);
    }

    UpscalerImpl& impl = *ctx->impl;
    const bool full_frame = ctx->cfg.full_frame;
    const int tile = ctx->cfg.tile_size;
    const int overlap = ctx->cfg.overlap;
    try {
        if (full_frame) {
            if (cb != nullptr && cb(0, 1, user_data) != 0) {
                return set_error(ctx, UPSCALEX_ERR_ABORTED,
                                 "aborted by progress callback");
            }
            // One pass over the whole frame. Odd dimensions are reflect-padded
            // to even (WinkyNet requires even H/W); the pad is cropped away by
            // writing only the w x h core. For 16 GB cards this skips the
            // overlap re-computation entirely.
            const int part_w = even_up(w);
            const int part_h = even_up(h);
            float* const host_in =
                impl.host_in_for(static_cast<std::size_t>(3) * part_w * part_h);
            float* const host_out = impl.host_out_for(
                static_cast<std::size_t>(3) * (kScale * part_w) * (kScale * part_h));
            preprocess_tile(src, w, h, src_stride, 0, 0, part_w, part_h, host_in, bgr);
            impl.run_part(host_in, part_h, part_w, host_out);
            if (out_factor == 2) {
                postprocess_tile_x2(host_out, part_w, part_h, 0, 0, w, h, 0, 0,
                                    dst_stride, dst, bgr);
            } else {
                postprocess_tile(host_out, part_w, part_h, 0, 0, w, h, 0, 0, out_w,
                                 dst_stride, dst, bgr);
            }
        } else {
            const int part = impl.part();
            float* const host_in =
                impl.host_in_for(static_cast<std::size_t>(3) * part * part);
            float* const host_out = impl.host_out_for(
                static_cast<std::size_t>(3) * (kScale * part) * (kScale * part));
            const int tiles_x = (w + tile - 1) / tile;
            const int tiles_y = (h + tile - 1) / tile;
            const int total_tiles = tiles_x * tiles_y;
            int tile_idx = 0;
            for (int core_y0 = 0; core_y0 < h; core_y0 += tile) {
                const int core_y1 = std::min(core_y0 + tile, h);
                const int ctx_y0 = core_y0 - overlap;
                for (int core_x0 = 0; core_x0 < w; core_x0 += tile) {
                    const int core_x1 = std::min(core_x0 + tile, w);
                    const int ctx_x0 = core_x0 - overlap;
                    if (cb != nullptr && cb(tile_idx, total_tiles, user_data) != 0) {
                        return set_error(ctx, UPSCALEX_ERR_ABORTED,
                                         "aborted by progress callback");
                    }
                    preprocess_tile(src, w, h, src_stride, ctx_x0, ctx_y0, part, part,
                                    host_in, bgr);
                    impl.run_part(host_in, part, part, host_out);
                    if (out_factor == 2) {
                        postprocess_tile_x2(host_out, part, part, overlap, overlap,
                                            core_x1 - core_x0, core_y1 - core_y0, core_x0,
                                            core_y0, dst_stride, dst, bgr);
                    } else {
                        postprocess_tile(host_out, part, part, overlap, overlap,
                                         core_x1 - core_x0, core_y1 - core_y0, core_x0,
                                         core_y0, out_w, dst_stride, dst, bgr);
                    }
                    ++tile_idx;
                }
            }
        }
    } catch (const CudaFailure& e) {
        return set_error(ctx, UPSCALEX_ERR_CUDA, e.what());
    } catch (const Ort::Exception& e) {
        return set_error(ctx, UPSCALEX_ERR_RUNTIME, e.what());
    } catch (const std::exception& e) {
        return set_error(ctx, UPSCALEX_ERR_RUNTIME, e.what());
    }
    return UPSCALEX_OK;
}

}  // namespace

extern "C" {

void upscalex_options_default(upscalex_options_t* opts) {
    if (opts == nullptr) return;
    opts->model_path = nullptr;
    opts->device_id = UPSCALEX_DEFAULT_DEVICE_ID;
    opts->gpu_mem_limit_bytes = UPSCALEX_DEFAULT_GPU_MEM_LIMIT_BYTES;
    opts->tile_size = UPSCALEX_DEFAULT_TILE_SIZE;
    opts->overlap = UPSCALEX_DEFAULT_OVERLAP;
    opts->algo_search = UPSCALEX_ALGO_HEURISTIC;
    opts->external_ort_env = nullptr;
    opts->scale = 4;
    opts->use_tensorrt = 0;
    opts->enable_fp16 = 0;
}

upscalex_ctx_t* upscalex_create(const upscalex_options_t* opts, char* err_buf,
                                size_t err_len) {
    if (err_buf != nullptr && err_len > 0) err_buf[0] = '\0';
    auto fail = [&](const std::string& msg) -> upscalex_ctx_t* {
        if (err_buf != nullptr && err_len > 0) {
            std::snprintf(err_buf, err_len, "%s", msg.c_str());
        }
        return nullptr;
    };

    upscalex_options_t defaults;
    upscalex_options_default(&defaults);
    const upscalex_options_t& o = opts != nullptr ? *opts : defaults;

    if (o.model_path == nullptr || o.model_path[0] == '\0') {
        return fail("model_path is required");
    }
    Config cfg;
    cfg.model_path = o.model_path;
    cfg.device_id = o.device_id < 0 ? 0 : o.device_id;
    cfg.gpu_mem_limit_bytes = o.gpu_mem_limit_bytes == 0
                                  ? UPSCALEX_DEFAULT_GPU_MEM_LIMIT_BYTES
                                  : o.gpu_mem_limit_bytes;
    cfg.scale = o.scale == 0 ? 4 : o.scale;
    cfg.use_tensorrt = o.use_tensorrt != 0;
    cfg.enable_fp16 = o.enable_fp16 != 0;
    cfg.tile_size = o.tile_size;  // <= 0 selects the full-frame single pass
    cfg.full_frame = o.tile_size <= 0;
    cfg.overlap = o.overlap;
    cfg.algo_search = o.algo_search;
    cfg.external_ort_env = o.external_ort_env;

    if (cfg.scale != 2 && cfg.scale != 4) return fail("scale must be 2 or 4");
    if (cfg.overlap < 0) return fail("overlap must be >= 0");
    if (!cfg.full_frame && cfg.tile_size < 2) {
        return fail("tile_size must be 0 (full-frame) or >= 2");
    }
    if (!cfg.full_frame && cfg.overlap >= cfg.tile_size) {
        return fail("overlap must be >= 0 and < tile_size");
    }
    if (cfg.algo_search != UPSCALEX_ALGO_HEURISTIC &&
        cfg.algo_search != UPSCALEX_ALGO_EXHAUSTIVE) {
        return fail("invalid algo_search value");
    }

    auto ctx = std::make_unique<upscalex_ctx_t>();
    ctx->cfg = cfg;
    std::string err;
    if (!ensure_loaded(ctx.get(), err)) {
        return fail(err.empty() ? "failed to load model" : err);
    }
    return ctx.release();
}

int upscalex_warmup(upscalex_ctx_t* ctx) {
    if (ctx == nullptr) return UPSCALEX_ERR_INVALID;
    std::lock_guard<std::mutex> lock(ctx->mu);
    ctx->last_error.clear();
    std::string err;
    if (!ensure_loaded(ctx, err)) {
        return set_error(ctx, UPSCALEX_ERR_MODEL, err);
    }
    try {
        ctx->impl->warmup();
    } catch (const CudaFailure& e) {
        return set_error(ctx, UPSCALEX_ERR_CUDA, e.what());
    } catch (const Ort::Exception& e) {
        return set_error(ctx, UPSCALEX_ERR_RUNTIME, e.what());
    } catch (const std::exception& e) {
        return set_error(ctx, UPSCALEX_ERR_RUNTIME, e.what());
    }
    return UPSCALEX_OK;
}

int upscalex_run_rgb(upscalex_ctx_t* ctx, const uint8_t* src, int w, int h,
                     int src_stride, uint8_t* dst, int dst_stride,
                     upscalex_progress_fn cb, void* user_data) {
    return run_impl(ctx, src, w, h, src_stride, dst, dst_stride, cb, user_data, false);
}

int upscalex_run_bgr(upscalex_ctx_t* ctx, const uint8_t* src, int w, int h,
                     int src_stride, uint8_t* dst, int dst_stride,
                     upscalex_progress_fn cb, void* user_data) {
    return run_impl(ctx, src, w, h, src_stride, dst, dst_stride, cb, user_data, true);
}

void upscalex_unload(upscalex_ctx_t* ctx) {
    if (ctx == nullptr) return;
    std::lock_guard<std::mutex> lock(ctx->mu);
    ctx->impl.reset();
}

void upscalex_destroy(upscalex_ctx_t* ctx) { delete ctx; }

const char* upscalex_last_error(const upscalex_ctx_t* ctx) {
    if (ctx == nullptr) return "null context";
    std::lock_guard<std::mutex> lock(ctx->mu);
    return ctx->last_error.c_str();
}

const char* upscalex_input_shape(const upscalex_ctx_t* ctx) {
    if (ctx == nullptr) return "";
    std::lock_guard<std::mutex> lock(ctx->mu);
    return ctx->impl ? ctx->impl->input_shape().c_str() : "";
}

const char* upscalex_output_shape(const upscalex_ctx_t* ctx) {
    if (ctx == nullptr) return "";
    std::lock_guard<std::mutex> lock(ctx->mu);
    return ctx->impl ? ctx->impl->output_shape().c_str() : "";
}

const char* upscalex_provider_name(const upscalex_ctx_t* ctx) {
    if (ctx == nullptr) return "";
    std::lock_guard<std::mutex> lock(ctx->mu);
    return ctx->impl ? ctx->impl->provider_name().c_str() : "";
}

}  // extern "C"

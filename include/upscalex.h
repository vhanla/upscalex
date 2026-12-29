/*
 * upscalex - C ABI for the WinkyUpscaler 2 super-resolution engine (x4
 * model, optionally delivered at 2x via area downscale).
 *
 * All functions are synchronous. Calls on the same context are serialized
 * internally. Inputs and outputs are interleaved 8-bit RGB or BGR buffers;
 * strides are in bytes (0 means tightly packed).
 */
#ifndef UPSCALEX_H
#define UPSCALEX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UPSCALEX_ABI_VERSION 2

#define UPSCALEX_DEFAULT_DEVICE_ID 0
#define UPSCALEX_DEFAULT_TILE_SIZE 256
#define UPSCALEX_DEFAULT_OVERLAP 32
#define UPSCALEX_DEFAULT_GPU_MEM_LIMIT_BYTES ((size_t)1024 * 1024 * 1024)

/* Result codes */
#define UPSCALEX_OK 0
#define UPSCALEX_ERR_INVALID -1
#define UPSCALEX_ERR_ABORTED -2
#define UPSCALEX_ERR_RUNTIME -3
#define UPSCALEX_ERR_MODEL -4
#define UPSCALEX_ERR_CUDA -5

typedef struct upscalex_ctx upscalex_ctx_t;

typedef enum upscalex_algo_search {
    /* cuDNN heuristic: fast first run / GUI startup. */
    UPSCALEX_ALGO_HEURISTIC = 0,
    /* cuDNN exhaustive: maximum steady-state throughput, slower warmup. */
    UPSCALEX_ALGO_EXHAUSTIVE = 1
} upscalex_algo_search_t;

typedef struct upscalex_options {
    const char* model_path;             /* Required: WinkyUpscaler2-*_x4_dynamic.onnx */
    int device_id;                      /* CUDA device id (default 0) */
    size_t gpu_mem_limit_bytes;         /* CUDA EP gpu_mem_limit (default 1024 MiB) */
    int tile_size;                      /* Core tile in pixels (default 256);
                                           <= 0 = full-frame single pass */
    int overlap;                        /* Context pixels per side, discarded (default 32) */
    upscalex_algo_search_t algo_search; /* default HEURISTIC */
    void* external_ort_env;             /* Optional OrtEnv* to share; NOT owned */
    int scale;                        /* Output scale: 2 or 4 (default 4) */
    int use_tensorrt;                 /* Non-zero: try TensorRT EP before CUDA */
    int enable_fp16;                  /* Non-zero: FP16 TensorRT engines (needs use_tensorrt) */
} upscalex_options_t;

/*
 * Progress callback, invoked once before each tile with the zero-based tile
 * index and the total tile count. Return 0 to continue; any non-zero value
 * aborts the run immediately with UPSCALEX_ERR_ABORTED.
 */
typedef int (*upscalex_progress_fn)(int tile_idx, int total_tiles, void* user_data);

/* Fills opts with the documented defaults (model_path is left NULL). */
void upscalex_options_default(upscalex_options_t* opts);

/*
 * Creates the context and eagerly loads the ONNX session plus fixed IoBinding
 * buffers. On failure returns NULL and writes a message to err_buf (if given).
 */
upscalex_ctx_t* upscalex_create(const upscalex_options_t* opts,
                                char* err_buf, size_t err_len);

/* Runs one fixed-shape dummy pass so cuDNN kernel search happens once here. */
int upscalex_warmup(upscalex_ctx_t* ctx);

/*
 * Super-resolution at the context scale (options.scale, 2 or 4; the model
 * always runs at 4x and scale 2 area-downscales its output):
 *   src: w x h interleaved RGB (run_rgb) or BGR (run_bgr), 3 bytes/pixel.
 *   dst: (scale*w) x (scale*h) with the same channel order as src, 3 bytes/pixel.
 * src_stride / dst_stride are bytes per row (<= 0 means tightly packed).
 * cb may be NULL. Returns UPSCALEX_OK or a negative error code.
 */
int upscalex_run_rgb(upscalex_ctx_t* ctx, const uint8_t* src, int w, int h,
                     int src_stride, uint8_t* dst, int dst_stride,
                     upscalex_progress_fn cb, void* user_data);
int upscalex_run_bgr(upscalex_ctx_t* ctx, const uint8_t* src, int w, int h,
                     int src_stride, uint8_t* dst, int dst_stride,
                     upscalex_progress_fn cb, void* user_data);

/* Releases the ORT session and VRAM buffers; next run/warmup reloads them. */
void upscalex_unload(upscalex_ctx_t* ctx);

/* Destroys the context and all resources; safe with NULL. */
void upscalex_destroy(upscalex_ctx_t* ctx);

/* Diagnostics. Returned strings are owned by ctx; unload invalidates shapes. */
const char* upscalex_last_error(const upscalex_ctx_t* ctx);
const char* upscalex_input_shape(const upscalex_ctx_t* ctx);
const char* upscalex_output_shape(const upscalex_ctx_t* ctx);
/* Active provider label: "TensorRT+CUDA" or "CUDA" ("" when unloaded). */
const char* upscalex_provider_name(const upscalex_ctx_t* ctx);

#ifdef __cplusplus
}
#endif

#endif /* UPSCALEX_H */

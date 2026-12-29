# upscalex

Native C++20 / ONNX Runtime (CUDA) 4x super-resolution engine for **WinkyUpscaler 2**.
The repository builds:

- **`upscalex_core`** — static library with PIC (`libupscalex_core.a`) exposing a pure C ABI in [`include/upscalex.h`](include/upscalex.h), designed to be linked directly into `libfaceforge.so` without subprocesses or extra copies.
- **`upscalex`** — CLI front-end (single image and batch mode) that consumes only the public C ABI.

## Inference scheme

Reference behavior from `WinkyUpscaler-2/upscale.py`:

- Core tiles of `tile_size` (default 256) are inferred with `overlap` context pixels per side (default 32), then the upscaled context is cropped away. There is **no blending**: every output pixel comes from exactly one tile.
- Normalization is just `uint8 / 255`; centring/gain (`(x - 0.45) * 4.0`) is folded into the ONNX weights.
- Every tile uses one fixed input shape `even_up(tile_size + 2 * overlap)` (320x320 by default), so cuDNN searches kernels once and a single pair of fixed GPU buffers bound with `Ort::IoBinding` is reused across tiles and images.
- `upscalex_run_rgb` and `upscalex_run_bgr` convert interleaved HWC to planar float RGB (and back) directly with AVX2, reflect-padding outer borders on the fly. BGR needs no intermediate buffer; output keeps the input channel order.
- CUDA EP only (`gpu_mem_limit`, `arena_extend_strategy=kSameAsRequested`, `do_copy_in_default_stream=1`). No CPU execution provider is appended.

## Layout

```
include/upscalex.h       Public C ABI (options, create, warmup, run_rgb/bgr, unload, destroy)
src/upscalex_core.cpp    Library implementation (CUDA EP + fixed IoBinding + AVX2 kernels)
src/main.cpp             CLI (stb_image load/save, batch mode, telemetry)
third_party/stb/         Vendored stb_image.h and stb_image_write.h
CMakeLists.txt           upscalex_core (STATIC + PIC) and upscalex executable
```

## Requirements

- CMake >= 3.20, C++20 compiler (GCC/Clang; AVX2 compile flags are set in CMake).
- ONNX Runtime with CUDA EP: Arch package `onnxruntime-opt-cuda` (`/usr/include/onnxruntime`, `/usr/lib/libonnxruntime.so` and `libonnxruntime_providers_cuda.so`).
- CUDA toolkit (`/opt/cuda`, `cudart`).
- Model weights (not tracked in Git) in `WinkyUpscaler-2/weights/`:
  `WinkyUpscaler2-Detailed_x4_dynamic.onnx` (39 MiB) and/or `WinkyUpscaler2-Fast_x4_dynamic.onnx` (6.2 MiB).

## Build and install

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix "$HOME/.local"   # installs ~/.local/bin/upscalex
```

## Library API

```c
#include "upscalex.h"

upscalex_options_t opts;
upscalex_options_default(&opts);          // tile 256, overlap 32, 1024 MiB, HEURISTIC, device 0
opts.model_path = "/path/to/WinkyUpscaler2-Detailed_x4_dynamic.onnx";
// Optional for GUI startup: opts.algo_search = UPSCALEX_ALGO_EXHAUSTIVE; // CLI/export
// Optional sharing: opts.external_ort_env = existing_OrtEnv_pointer;   // not owned

char err[512];
upscalex_ctx_t* ctx = upscalex_create(&opts, err, sizeof(err));
if (!ctx) { /* err */ }

upscalex_warmup(ctx);                     // optional: pays cuDNN kernel search once

// src: w x h BGR uint8, 3 bytes/px, row stride in bytes (0 = packed)
// dst: 4*w x 4*h BGR uint8, dst_stride in bytes
int rc = upscalex_run_bgr(ctx, src, w, h, src_stride, dst, dst_stride,
                          progress_cb, user_data); // cb may be NULL

upscalex_unload(ctx);                     // frees session + VRAM; next run reloads
upscalex_destroy(ctx);
```

- `upscalex_progress_fn(int tile_idx, int total_tiles, void* user_data)` is called before each tile (zero-based index). Returning non-zero aborts immediately between tiles with `UPSCALEX_ERR_ABORTED`.
- All `upscalex_run_*` calls are synchronous and serialized per context with a mutex.
- Error codes: `UPSCALEX_OK`, `UPSCALEX_ERR_INVALID`, `UPSCALEX_ERR_ABORTED`, `UPSCALEX_ERR_RUNTIME`, `UPSCALEX_ERR_MODEL`, `UPSCALEX_ERR_CUDA`. Details via `upscalex_last_error(ctx)`.
- `upscalex_unload` releases the ORT session and GPU buffers while preserving the context/options; `upscalex_warmup` or `upscalex_run_*` reloads automatically.
- `upscalex_core` is built with `POSITION_INDEPENDENT_CODE` and links ONNX Runtime/CUDA runtime publicly, so it can be embedded into `libfaceforge.so`.

## CLI

```bash
upscalex -i input.png -o output.png --model detailed
upscalex -i dir/ -o out-dir/ --model fast --tile 256 --overlap 32
upscalex -i a.png b.png -o out-dir/ --algo-search heuristic
```

Flags:

- `-i, --input`: one or more images, or a directory (batch mode, top-level supported extensions in sorted order).
- `-o, --output`: PNG file for single input; directory in batch mode (defaults: `<stem>-x4.png` beside input, `<dir>-x4`, or `./upscalex_x4`).
- `--model fast|detailed` (default `detailed`).
- `--model-path <path>` explicit `.onnx` override; otherwise `UPSCALEX_MODELS_DIR` or the baked `WinkyUpscaler-2/weights` directory is searched.
- `--tile N` (default 256), `--overlap N` (default 32), `--gpu-mem-mb N` (default 1024), `--device-id N` (default 0).
- `--algo-search heuristic|exhaustive`: CLI defaults to `exhaustive` for maximum throughput.

Alpha is dropped on load; output is always 3-channel RGB PNG. Batch mode pays the warmup once for all images.

## Video CLI (upscalex-video)

High-throughput video mode for 16 GB Tensor-Core GPUs (Tesla T4 / L4 on Colab):
three threads (ffmpeg decode -> GPU inference -> ffmpeg encode) over raw BGR24
pipes with bounded queues (4 frames), audio stream-copied.

```bash
upscalex-video -i in.mp4 -o out.mp4 --model detailed --tile 0 --scale 4 \
  --tensorrt --fp16 --codec h264_nvenc --crf 18 --verbose
```

- `--tile 0` runs the full frame in one pass (odd sizes reflect-padded to even);
  on a 640x360x50 test clip this measured 10.7 s vs 19.8 s tiled on a GTX 1650
  (PSNR 50.2 dB between the two outputs; differences are tile-context seams).
- `--scale 2|4` (default 4): the model always runs 4x; scale 2 delivers an exact
  2x2 area box-downscale of the clamped 4x samples ((a+b+c+d+2)/4, AVX2).
- `--tensorrt` registers the TensorRT EP first (engine cache enabled) with
  `--fp16` for FP16 engines; if the provider is unavailable it falls back to
  CUDA cleanly (bit-identical output). `--verbose` reports GPU, provider,
  live FPS/realtime factor and ETA.
- `scripts/colab_setup_and_bench.sh` inspects the instance, installs the ORT
  GPU SDK + TensorRT runtime, downloads the models, builds with
  `-march=native` (`-DUPSCALEX_CPU_ARCH=native`) and benchmarks.

## Benchmarks (GTX 1650, TU116 4 GiB)

Measured with CLI defaults (tile 256, overlap 32, fixed part 320x320, cuDNN `EXHAUSTIVE`, warmup excluded from tile/total timing):

| Input -> output | Model | Tiles | Avg tile latency | Total (excl. warmup) | Warmup |
| --- | --- | ---: | ---: | ---: | ---: |
| 512x512 -> 2048x2048 | detailed | 4 | 258-263 ms | 1.03-1.05 s | ~4.1-4.2 s |
| 512x512 -> 2048x2048 | fast | 4 | 86-88 ms | 0.34-0.35 s | ~1.54 s |
| 1920x1080 -> 7680x4320 | detailed | 40 | 257.3 ms | 10.29 s | 4.27 s |
| 1920x1080 -> 7680x4320 | fast | 40 | 61.5 ms | 2.46 s | 1.54 s |

Regression checks after the library split: outputs for both models and both input sizes are byte-identical (MD5 match) to the pre-split monolithic CLI. API tests cover RGB/BGR parity, padded and packed strides, callback abort, unload/reload, shared external `OrtEnv`, and invalid arguments.

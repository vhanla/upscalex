#!/usr/bin/env bash
# upscalex -- Google Colab setup + benchmark (Tesla T4 / L4, 16 GB VRAM).
#
# Run from a checkout of this repository synced to /content/upscalex, e.g.:
#   colab-cli run -f scripts/colab_setup_and_bench.sh   (or paste into a cell)
# Optional argument: repo root (default /content/upscalex).
#
# Steps: inspect the instance, install ONNX Runtime GPU (pip version + the
# matching official SDK tarball for headers/libs), fetch TensorRT runtime
# libs and the WinkyUpscaler 2 models, build upscalex-video in Release with
# -march=native, then benchmark detailed/full-frame with TensorRT FP16
# (falling back to CUDA, then to libx264, if anything in that chain is
# unavailable on the instance).
set -uo pipefail

# Subcommand: "drive <input-on-Drive> <output-on-Drive> [extra args]" runs the
# setup (idempotent) and then processes one Drive video (see function below).
RUN_DRIVE=0
DRIVE_ARGS=()
if [ "${1:-}" = "drive" ]; then
  shift
  RUN_DRIVE=1
  DRIVE_ARGS=("$@")
  set --
  ROOT="${UPSCALEX_ROOT:-/content/upscalex}"
else
  ROOT="${1:-/content/upscalex}"
fi
cd "$ROOT" || { echo "error: repo not found at $ROOT (sync this repo to Colab first)"; exit 1; }
echo "==> upscalex Colab setup in $ROOT"

# TensorRT engine cache: persist FP16 engines on Drive when it is mounted so
# they survive across Colab sessions; override with UPSCALEX_TRT_CACHE_DIR.
if [ -z "${UPSCALEX_TRT_CACHE_DIR:-}" ]; then
  if [ -d /content/drive/MyDrive ]; then
    UPSCALEX_TRT_CACHE_DIR="/content/drive/MyDrive/.upscalex_trt_cache"
  else
    UPSCALEX_TRT_CACHE_DIR="/tmp/upscalex_trt_cache"
  fi
fi
export UPSCALEX_TRT_CACHE_DIR
mkdir -p "$UPSCALEX_TRT_CACHE_DIR"
echo "TRT engine cache: $UPSCALEX_TRT_CACHE_DIR"

# ---------------------------------------------------------------- hardware ---
echo
echo "=====[nvidia-smi]====="
nvidia-smi || echo "nvidia-smi not found"
echo
echo "===== nvcc ====="
nvcc --version 2>/dev/null | tail -2 || echo "nvcc not found (runtime libs may still come from pip wheels)"
echo
echo "===== python / ML stack ====="
python3 - <<'PY' 2>/dev/null || echo "torch not importable"
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu:", p.name, "cc", p.major, p.minor, "vram %.1f GiB" % (p.total_memory / 2**30))
PY
pip list 2>/dev/null | grep -iE 'onnxruntime|tensorrt|^torch' || true
echo
echo "===== disk / cpu / ram ====="
df -h /content | tail -1
free -g | head -2
echo "cpus: $(nproc)"

# ------------------------------------------------------------------- ffmpeg --
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "==> installing ffmpeg"
  (apt-get update -qq && apt-get install -y -qq ffmpeg) || echo "warning: ffmpeg install failed"
fi
ffmpeg -hide_banner -encoders 2>/dev/null | grep -E 'libx264|h264_nvenc|hevc_nvenc' | head -5 || true

# ------------------------------------------------------------ ONNX Runtime ---
echo
echo "===== ONNX Runtime GPU ====="
ORT_VER="$(python3 -c 'import onnxruntime; print(onnxruntime.__version__)' 2>/dev/null || true)"
if [ -z "$ORT_VER" ]; then
  pip install --quiet onnxruntime-gpu
  ORT_VER="$(python3 -c 'import onnxruntime; print(onnxruntime.__version__)' 2>/dev/null || true)"
fi
echo "onnxruntime-gpu version: ${ORT_VER:-unknown}"

# The pip version may not have a same-named GitHub SDK asset (1.32 renamed
# flavors to onnxruntime-linux-x64-gpu_cuda13-<ver>.tgz), so pick the asset
# by CUDA major from the latest release API, with versioned fallbacks.
CUDA_MAJOR="$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -1)"
[ -z "$CUDA_MAJOR" ] && CUDA_MAJOR=13
echo "CUDA major for SDK flavor: $CUDA_MAJOR"

LATEST_JSON="$(curl -fsSL --max-time 30 https://api.github.com/repos/microsoft/onnxruntime/releases/latest 2>/dev/null || true)"
pick_asset() {
  printf '%s' "$LATEST_JSON" | grep -o ""browser_download_url": \"[^\"]*$1[^\"]*\"" | head -1 | sed 's/.*: "//; s/"$//'
}
CANDIDATES=()
U1="$(pick_asset "onnxruntime-linux-x64-gpu_cuda${CUDA_MAJOR}-")"; [ -n "$U1" ] && CANDIDATES+=("$U1")
U2="$(pick_asset "onnxruntime-linux-x64-gpu-[0-9]")";        [ -n "$U2" ] && CANDIDATES+=("$U2")
if [ -n "$ORT_VER" ]; then
  CANDIDATES+=("https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu_cuda${CUDA_MAJOR}-${ORT_VER}.tgz")
  CANDIDATES+=("https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu-${ORT_VER}.tgz")
fi
for ver in 1.31.1 1.30.0 1.29.0; do
  CANDIDATES+=("https://github.com/microsoft/onnxruntime/releases/download/v${ver}/onnxruntime-linux-x64-gpu_cuda${CUDA_MAJOR}-${ver}.tgz")
  CANDIDATES+=("https://github.com/microsoft/onnxruntime/releases/download/v${ver}/onnxruntime-linux-x64-gpu-${ver}.tgz")
done

SDK_DIR=""
for url in "${CANDIDATES[@]}"; do
  cand_dir="/content/ort-sdk-$(basename "$url" .tgz | sed 's/onnxruntime-linux-x64-//')"
  if [ -f "$cand_dir/lib/libonnxruntime.so" ]; then SDK_DIR="$cand_dir"; break; fi
  echo "==> trying ORT SDK: $url"
  if curl -L --fail --retry 2 -o /tmp/ort.tgz "$url"; then
    mkdir -p "$cand_dir"
    if tar xzf /tmp/ort.tgz -C "$cand_dir" --strip-components=1 && [ -f "$cand_dir/include/onnxruntime_cxx_api.h" ]; then
      SDK_DIR="$cand_dir"
      break
    fi
    echo "warning: asset downloaded but SDK layout incomplete, trying next candidate"
  fi
done
if [ -z "$SDK_DIR" ] || [ ! -f "$SDK_DIR/include/onnxruntime_cxx_api.h" ] || [ ! -f "$SDK_DIR/lib/libonnxruntime.so" ] || [ ! -f "$SDK_DIR/lib/libonnxruntime_providers_cuda.so" ]; then
  echo "error: could not obtain a usable ONNX Runtime SDK (tried: ${CANDIDATES[*]})"
  exit 1
fi
echo "ORT SDK ready: $SDK_DIR"
echo "SDK providers:"
ls "$SDK_DIR/lib" | grep providers || true
if [ -f "$SDK_DIR/lib/libonnxruntime_providers_tensorrt.so" ]; then
  echo "TensorRT provider: present in SDK"
else
  echo "TensorRT provider: NOT in SDK (upscalex-video will fall back to CUDA)"
fi

# TensorRT runtime libraries via pip (needed by the TRT EP at runtime).
# ORT 1.32's TensorRT EP links libnvinfer.so.10, so TensorRT must be the
# 10.x line (latest pip defaults to 11.x, which fails to load and silently
# falls back to CUDA). Pin the newest 10.16 patch release.
echo "==> installing TensorRT 10.16 runtime (pip)"
pip install --quiet "tensorrt==10.16.1.11" "tensorrt-cu13==10.16.1.11" \
  "tensorrt-cu13-libs==10.16.1.11" "tensorrt-cu13-bindings==10.16.1.11" 2>/dev/null \
  || pip install --quiet "tensorrt>=10,<11" \
  || echo "warning: TensorRT 10.x install failed (CUDA fallback will be used)"
TRT_LIB="$(python3 -c 'import tensorrt, os; print(os.path.join(os.path.dirname(tensorrt.__file__), "lib"))' 2>/dev/null || true)"
if ! ls "${TRT_LIB:-/nonexistent}"/libnvinfer.so.10* >/dev/null 2>&1; then
  PURELIB="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
  found_lib="$(find "${PURELIB:-/usr/local/lib/python3.13/dist-packages}" -name 'libnvinfer.so.10*' 2>/dev/null | head -1)"
  [ -n "$found_lib" ] && TRT_LIB="$(dirname "$found_lib")"
fi
python3 -c 'import tensorrt; print("tensorrt python version:", tensorrt.__version__)' 2>/dev/null || true
echo "tensorrt lib dir: ${TRT_LIB:-none}"
if [ -n "${TRT_LIB:-}" ] && ls "$TRT_LIB"/libnvinfer.so.10* >/dev/null 2>&1; then
  echo "libnvinfer.so.10 present (ORT TRT EP requirement satisfied)"
else
  echo "warning: libnvinfer.so.10 not found in TRT lib dir; TensorRT EP will fall back to CUDA"
fi

export LD_LIBRARY_PATH="$SDK_DIR/lib:${TRT_LIB}:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

# ------------------------------------------------------------------ models ---
echo
echo "===== models ====="
mkdir -p WinkyUpscaler-2/weights
WINKY_BASE="https://github.com/zyromay/WinkyUpscaler-2/releases/download/v2.0"
for f in WinkyUpscaler2-Fast_x4_dynamic.onnx WinkyUpscaler2-Detailed_x4_dynamic.onnx; do
  if [ ! -s "WinkyUpscaler-2/weights/$f" ]; then
    echo "get $f"
    curl -L --fail --retry 3 -o "WinkyUpscaler-2/weights/$f.part" "$WINKY_BASE/$f"
    mv "WinkyUpscaler-2/weights/$f.part" "WinkyUpscaler-2/weights/$f"
  else
    echo "ok $f"
  fi
done
ls -lh WinkyUpscaler-2/weights/*.onnx
mkdir -p "$ROOT/models"
cp -f WinkyUpscaler-2/weights/*.onnx "$ROOT/models/" 2>/dev/null || true
export UPSCALEX_MODELS_DIR="$ROOT/models"
echo "UPSCALEX_MODELS_DIR=$UPSCALEX_MODELS_DIR"
grep -q "UPSCALEX_MODELS_DIR" ~/.bashrc 2>/dev/null || echo "export UPSCALEX_MODELS_DIR=$ROOT/models" >> ~/.bashrc

# ------------------------------------------------------------------- build ---
echo
echo "===== build (Release, -march=native) ====="
CUDA_LIB="/usr/local/cuda/lib64/libcudart.so"
if [ ! -f "$CUDA_LIB" ]; then
  CUDA_LIB="$(ldconfig -p | awk '/libcudart.so/{print $NF; exit}')"
fi
echo "cudart: $CUDA_LIB"
# Reuse binaries cached on Drive from a previous session when the git commit
# and ORT SDK match (their RUNPATH points at this SDK path), else rebuild.
BIN_CACHE="/content/drive/MyDrive/upscalex-bin"
SKIP_BUILD=0
HEAD_SHA="$(git rev-parse HEAD 2>/dev/null || true)"
if [ -f "$BIN_CACHE/.commit" ] && [ -n "$HEAD_SHA" ] && [ -x "$BIN_CACHE/upscalex-video" ]; then
  cached_sha="$(sed -n '1p' "$BIN_CACHE/.commit")"
  cached_sdk="$(sed -n '2p' "$BIN_CACHE/.commit")"
  if [ "$cached_sha" = "$HEAD_SHA" ] && [ "$cached_sdk" = "$(basename "$SDK_DIR")" ]; then
    echo "==> reusing cached binaries from Drive ($BIN_CACHE, commit $HEAD_SHA), skipping build"
    cp -f "$BIN_CACHE/upscalex" "$BIN_CACHE/upscalex-video" /usr/local/bin/
    SKIP_BUILD=1
  fi
fi

RPATH_DIRS="/usr/local/nvidia/lib64;/usr/local/cuda/lib64;$SDK_DIR/lib"
[ -n "${TRT_LIB:-}" ] && RPATH_DIRS="$TRT_LIB;$RPATH_DIRS"
if [ "$SKIP_BUILD" -eq 0 ]; then
cmake -S . -B build-colab -DCMAKE_BUILD_TYPE=Release \
  -DUPSCALEX_CPU_ARCH=native \
  -DUPSCALEX_EXTRA_RPATH="$RPATH_DIRS" \
  -DONNXRUNTIME_INCLUDE_DIR="$SDK_DIR/include" \
  -DONNXRUNTIME_LIBRARY="$SDK_DIR/lib/libonnxruntime.so" \
  -DONNXRUNTIME_CUDA_PROVIDER_LIBRARY="$SDK_DIR/lib/libonnxruntime_providers_cuda.so" \
  -DCUDART_INCLUDE_DIR=/usr/local/cuda/include \
  -DCUDART_LIBRARY="$CUDA_LIB"
cmake --build build-colab -j "$(nproc)" || { echo "error: build failed"; exit 1; }
ls -lh build-colab/upscalex build-colab/upscalex-video
cmake --install build-colab --prefix /usr/local || { echo "error: install failed"; exit 1; }
fi
echo "installed: $(command -v upscalex || true) $(command -v upscalex-video || true)"
command -v upscalex-video >/dev/null || { echo "error: upscalex-video not on PATH after install"; exit 1; }

# Cache the just-built binaries on Drive for the next session (best effort).
if [ -d /content/drive/MyDrive ]; then
  mkdir -p "$BIN_CACHE" 2>/dev/null || true
  if cp -f /usr/local/bin/upscalex /usr/local/bin/upscalex-video "$BIN_CACHE/" 2>/dev/null; then
    { git rev-parse HEAD 2>/dev/null; basename "$SDK_DIR"; } > "$BIN_CACHE/.commit" 2>/dev/null || true
    echo "cached binaries on Drive: $BIN_CACHE (commit $(git rev-parse --short HEAD 2>/dev/null))"
  fi
fi

# ------------------------------------------------------------- Drive helper --
# upscalex_drive_video <input-on-Drive> <output-on-Drive> [extra args...]
# Copies the source to fast local storage (/content/work), upscales there with
# TensorRT FP16 full-frame (fxcodec fallback chain: hevc_nvenc -> h264_nvenc
# -> libx264), then copies the result back to Drive.
upscalex_drive_video() {
  local in_drive="$1" out_drive="$2"; shift 2
  local local_in="/content/work/$(basename "$in_drive")"
  local local_out="/content/work/$(basename "$out_drive")"
  mkdir -p /content/work "$(dirname "$out_drive")"
  echo "==> copy Drive -> local: $in_drive -> $local_in"
  cp "$in_drive" "$local_in"
  echo "==> upscaling (tile 0, TensorRT FP16, hevc_nvenc; fallbacks automatic)"
  if ! upscalex-video -i "$local_in" -o "$local_out" --model detailed --tile 0 --scale 4 \
      --codec hevc_nvenc --tensorrt --fp16 --verbose "$@"; then
    echo "HEVC/NVENC path failed; retrying h264_nvenc + TensorRT"
    upscalex-video -i "$local_in" -o "$local_out" --model detailed --tile 0 --scale 4 \
        --codec h264_nvenc --tensorrt --fp16 --verbose "$@" || \
    upscalex-video -i "$local_in" -o "$local_out" --model detailed --tile 0 --scale 4 \
        --codec libx264 --crf 18 --verbose "$@"
  fi
  echo "==> copy local -> Drive: $local_out -> $out_drive"
  cp "$local_out" "$out_drive"
  echo "done: $out_drive"
  ffprobe -v error -show_entries stream=codec_type,width,height -of csv "$out_drive" || true
}

# ------------------------------------------------------------------- bench ---
echo
echo "===== benchmark ====="
if [ "$RUN_DRIVE" -eq 0 ] && [ "${SKIP_BENCH:-0}" != "1" ]; then
rm -f /content/out_trt_fp16.mp4 /content/out_cuda_nvenc.mp4 /content/out_cuda_x264.mp4 /content/out_tiled_x264.mp4
SAMPLE="/content/sample_720p.mp4"
if [ ! -f "$SAMPLE" ]; then
  ffmpeg -y -v error -f lavfi -i testsrc2=size=1280x720:rate=25:duration=4 \
    -f lavfi -i sine=frequency=440:sample_rate=44100:duration=4 \
    -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$SAMPLE"
fi
ffprobe -v error -show_entries stream=codec_type,width,height,nb_frames -of csv "$SAMPLE"

run_bench() {
  local label="$1"; shift
  echo "--- bench: $label ---"
  "$@" 2>&1 | tail -25
}

# Preferred path: TensorRT FP16 + NVENC. Fallbacks shrink gracefully.
if ! run_bench "detailed tile0 TRT-FP16 NVENC" \
      upscalex-video -i "$SAMPLE" -o /content/out_trt_fp16.mp4 \
      --model detailed --tile 0 --scale 4 --tensorrt --fp16 \
      --codec h264_nvenc --crf 18 --duration 2 --verbose; then
  echo "TensorRT/NVENC path failed; retrying CUDA + NVENC"
  run_bench "detailed tile0 CUDA NVENC" \
      upscalex-video -i "$SAMPLE" -o /content/out_cuda_nvenc.mp4 \
      --model detailed --tile 0 --scale 4 \
      --codec h264_nvenc --crf 18 --duration 2 --verbose || \
  run_bench "detailed tile0 CUDA libx264" \
      upscalex-video -i "$SAMPLE" -o /content/out_cuda_x264.mp4 \
      --model detailed --tile 0 --scale 4 \
      --codec libx264 --crf 18 --duration 2 --verbose
fi

# Steady-state comparison: tiled CUDA, same 2 s window.
run_bench "detailed tile256 CUDA libx264 (comparison)" \
    upscalex-video -i "$SAMPLE" -o /content/out_tiled_x264.mp4 \
    --model detailed --tile 256 --scale 4 \
    --codec libx264 --crf 18 --duration 2 --verbose || true

echo
echo "===== outputs ====="
for f in /content/out_*.mp4; do
  [ -f "$f" ] || continue
  echo "-- $f"
  ffprobe -v error -show_entries stream=codec_type,width,height,nb_frames -of csv "$f"
done
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
fi

if [ "$RUN_DRIVE" -eq 1 ]; then
  upscalex_drive_video "${DRIVE_ARGS[@]}"
fi

echo "==> done"
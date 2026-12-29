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

ROOT="${1:-/content/upscalex}"
cd "$ROOT" || { echo "error: repo not found at $ROOT (sync this repo to Colab first)"; exit 1; }
echo "==> upscalex Colab setup in $ROOT"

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
SDK_DIR="/content/ort-sdk-${ORT_VER:-latest}"
if [ ! -f "$SDK_DIR/lib/libonnxruntime.so" ]; then
  echo "==> downloading official SDK onnxruntime-linux-x64-gpu-${ORT_VER}.tgz"
  curl -L --fail --retry 3 -o /tmp/ort.tgz \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu-${ORT_VER}.tgz"
  mkdir -p "$SDK_DIR"
  tar xzf /tmp/ort.tgz -C "$SDK_DIR" --strip-components=1
fi
echo "SDK providers:"
ls "$SDK_DIR/lib" | grep providers || true
if [ -f "$SDK_DIR/lib/libonnxruntime_providers_tensorrt.so" ]; then
  echo "TensorRT provider: present in SDK"
else
  echo "TensorRT provider: NOT in SDK (upscalex-video will fall back to CUDA)"
fi

# TensorRT runtime libraries via pip (needed by the TRT EP at runtime).
echo "==> installing TensorRT runtime (pip)"
pip install --quiet tensorrt || echo "warning: pip tensorrt install failed (CUDA fallback will be used)"
TRT_LIB="$(python3 -c 'import tensorrt, os; print(os.path.join(os.path.dirname(tensorrt.__file__), "lib"))' 2>/dev/null || true)"
echo "tensorrt lib dir: ${TRT_LIB:-none}"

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

# ------------------------------------------------------------------- build ---
echo
echo "===== build (Release, -march=native) ====="
CUDA_LIB="/usr/local/cuda/lib64/libcudart.so"
if [ ! -f "$CUDA_LIB" ]; then
  CUDA_LIB="$(ldconfig -p | awk '/libcudart.so/{print $NF; exit}')"
fi
echo "cudart: $CUDA_LIB"
cmake -S . -B build-colab -DCMAKE_BUILD_TYPE=Release \
  -DUPSCALEX_CPU_ARCH=native \
  -DONNXRUNTIME_INCLUDE_DIR="$SDK_DIR/include" \
  -DONNXRUNTIME_LIBRARY="$SDK_DIR/lib/libonnxruntime.so" \
  -DONNXRUNTIME_CUDA_PROVIDER_LIBRARY="$SDK_DIR/lib/libonnxruntime_providers_cuda.so" \
  -DCUDART_INCLUDE_DIR=/usr/local/cuda/include \
  -DCUDART_LIBRARY="$CUDA_LIB"
cmake --build build-colab -j "$(nproc)"
ls -lh build-colab/upscalex build-colab/upscalex-video

# ------------------------------------------------------------------- bench ---
echo
echo "===== benchmark ====="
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
  "$@" 2>&1 | tail -5
}

# Preferred path: TensorRT FP16 + NVENC. Fallbacks shrink gracefully.
if ! run_bench "detailed tile0 TRT-FP16 NVENC" \
      ./build-colab/upscalex-video -i "$SAMPLE" -o /content/out_trt_fp16.mp4 \
      --model detailed --tile 0 --scale 4 --tensorrt --fp16 \
      --codec h264_nvenc --crf 18 --duration 2 --verbose; then
  echo "TensorRT/NVENC path failed; retrying CUDA + NVENC"
  run_bench "detailed tile0 CUDA NVENC" \
      ./build-colab/upscalex-video -i "$SAMPLE" -o /content/out_cuda_nvenc.mp4 \
      --model detailed --tile 0 --scale 4 \
      --codec h264_nvenc --crf 18 --duration 2 --verbose || \
  run_bench "detailed tile0 CUDA libx264" \
      ./build-colab/upscalex-video -i "$SAMPLE" -o /content/out_cuda_x264.mp4 \
      --model detailed --tile 0 --scale 4 \
      --codec libx264 --crf 18 --duration 2 --verbose
fi

# Steady-state comparison: tiled CUDA, same 2 s window.
run_bench "detailed tile256 CUDA libx264 (comparison)" \
    ./build-colab/upscalex-video -i "$SAMPLE" -o /content/out_tiled_x264.mp4 \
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
echo "==> done"
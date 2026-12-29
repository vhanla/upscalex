cmake_minimum_required(VERSION 3.20)
project(upscalex VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# CPU optimizations (Haswell default for the shipped binaries; pass
# -DUPSCALEX_CPU_ARCH=native on build hosts like Google Colab).
set(UPSCALEX_CPU_ARCH "haswell" CACHE STRING "CPU -march target for x86_64 builds")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-O3 -march=${UPSCALEX_CPU_ARCH} -mtune=${UPSCALEX_CPU_ARCH} -ffast-math)
endif()

# --- ONNX Runtime (native Arch package: onnxruntime-opt-cuda) ---
# Provides /usr/include/onnxruntime/onnxruntime_cxx_api.h
# and /usr/lib/libonnxruntime.so + libonnxruntime_providers_cuda.so
find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  PATH_SUFFIXES onnxruntime
  PATHS /usr/include /usr/local/include
  NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  PATHS /usr/lib /usr/local/lib
  NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_CUDA_PROVIDER_LIBRARY
  NAMES onnxruntime_providers_cuda
  PATHS /usr/lib /usr/local/lib
  NO_DEFAULT_PATH)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR
    "ONNX Runtime not found. Install the native Arch package first:\n"
    "  sudo pacman -S onnxruntime-opt-cuda\n"
    "(provides /usr/include/onnxruntime/onnxruntime_cxx_api.h and /usr/lib/libonnxruntime.so)")
endif()
if(NOT ONNXRUNTIME_CUDA_PROVIDER_LIBRARY)
  message(FATAL_ERROR
    "libonnxruntime_providers_cuda.so not found. The CPU-only package is not enough: "
    "install onnxruntime-opt-cuda (or onnxruntime-cuda).")
endif()
get_filename_component(ONNXRUNTIME_INCLUDE_PARENT "${ONNXRUNTIME_INCLUDE_DIR}" DIRECTORY)
# Preset cache paths (e.g. from the Colab script) are trusted blindly by
# find_path/find_library, so verify the files really exist.
if(NOT EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNX Runtime headers not found under ${ONNXRUNTIME_INCLUDE_DIR}. If this came from a preset cache variable, the SDK download probably failed.")
endif()
if(NOT EXISTS "${ONNXRUNTIME_LIBRARY}")
  message(FATAL_ERROR "ONNX Runtime library not found: ${ONNXRUNTIME_LIBRARY}")
endif()

# --- CUDA toolkit (native Arch package: cuda, headers under /opt/cuda) ---
find_path(CUDART_INCLUDE_DIR
  NAMES cuda_runtime.h
  PATHS /opt/cuda/include /usr/include
  NO_DEFAULT_PATH)
find_library(CUDART_LIBRARY
  NAMES cudart
  PATHS /opt/cuda/lib64 /opt/cuda/lib /usr/lib
  NO_DEFAULT_PATH)
if(NOT CUDART_INCLUDE_DIR OR NOT CUDART_LIBRARY)
  message(FATAL_ERROR "CUDA toolkit not found (expected /opt/cuda from Arch package cuda).")
endif()

# --- stb headers (vendored in third_party/stb) ---
set(STB_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
if(NOT EXISTS "${STB_INCLUDE_DIR}/stb/stb_image.h" OR NOT EXISTS "${STB_INCLUDE_DIR}/stb/stb_image_write.h")
  message(FATAL_ERROR "stb headers not found under third_party/stb (stb_image.h, stb_image_write.h).")
endif()

message(STATUS "ONNX Runtime include dir : ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library    : ${ONNXRUNTIME_LIBRARY}")
message(STATUS "ONNX Runtime CUDA prov. : ${ONNXRUNTIME_CUDA_PROVIDER_LIBRARY}")
message(STATUS "CUDA include dir        : ${CUDART_INCLUDE_DIR}")
message(STATUS "CUDA runtime library    : ${CUDART_LIBRARY}")
message(STATUS "stb include dir         : ${STB_INCLUDE_DIR}")

# --- Library: libupscalex_core (static archive with PIC for embedding) ---
add_library(upscalex_core STATIC src/upscalex_core.cpp)
set_target_properties(upscalex_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(upscalex_core
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${ONNXRUNTIME_INCLUDE_DIR}"
    "${ONNXRUNTIME_INCLUDE_PARENT}"
    "${CUDART_INCLUDE_DIR}")
# NOTE: libonnxruntime_providers_cuda.so is a runtime-loaded provider plugin
# (expects host symbols such as Provider_GetHost from libonnxruntime.so).
# Linking it directly fails with undefined Provider_GetHost, so only
# libonnxruntime.so (which loads the CUDA provider) is linked here. The
# provider library is still located above as an install-time check.
target_link_libraries(upscalex_core PUBLIC
  "${ONNXRUNTIME_LIBRARY}"
  "${CUDART_LIBRARY}")

# --- CLI executable ---
add_executable(upscalex src/main.cpp)
# Absolute default location of the ONNX models, so an installed binary
# finds them from any working directory (env UPSCALEX_MODELS_DIR overrides).
target_compile_definitions(upscalex PRIVATE
  UPSCALEX_DEFAULT_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/WinkyUpscaler-2/weights")
target_include_directories(upscalex PRIVATE "${STB_INCLUDE_DIR}")
target_link_libraries(upscalex PRIVATE upscalex_core)

# --- Video CLI (ffmpeg pipes + 3-thread pipeline) ---
add_executable(upscalex-video src/video_cli.cpp)
target_compile_definitions(upscalex-video PRIVATE
  UPSCALEX_DEFAULT_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/WinkyUpscaler-2/weights")
target_link_libraries(upscalex-video PRIVATE upscalex_core)
# Optional embedded RUNPATH (e.g. the Colab script passes the ORT SDK and
# TensorRT lib dirs so installed binaries run in shells without
# LD_LIBRARY_PATH, which does not persist across colab ssh invocations).
set(UPSCALEX_EXTRA_RPATH "" CACHE STRING "Extra RUNPATH entries for the CLI binaries")
if(UPSCALEX_EXTRA_RPATH)
  set_target_properties(upscalex upscalex-video PROPERTIES
    BUILD_RPATH "${UPSCALEX_EXTRA_RPATH}"
    INSTALL_RPATH "${UPSCALEX_EXTRA_RPATH}")
endif()

install(TARGETS upscalex upscalex-video RUNTIME DESTINATION bin)

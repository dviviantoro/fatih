#!/usr/bin/env bash
# One-time (or "after a fresh flash") build of a CUDA-enabled ONNX Runtime
# for this Jetson, since the `ort` crate (used by the tts/rag/wakeword
# crates) cannot provide one itself: its prebuilt-binary download service
# only offers a CPU-only build for aarch64-unknown-linux-gnu, for any `ort`
# version — see ORT_LIB_LOCATION's comment in ../.cargo/config.toml for how
# the resulting library gets wired into the actual cargo build.
#
# Builds ONNX Runtime v1.28.0 specifically (not "latest") because that's the
# exact version pyke's prebuilt-binary manifest lists for `ort` v2.0.0-rc.13
# (see the "ms@1.28.0" version segment in its download URLs) — matching it
# avoids any ORT C API drift between the Rust bindings and the library.
#
# This is offline/one-time tooling (a build step, not a runtime dependency),
# consistent with CLAUDE.md's Python-for-training-only rule — this script
# itself is bash, no Python involved.
#
# What this works around (all three are genuine upstream bugs in ONNX
# Runtime v1.28.0 on this exact CUDA 13.2 / GCC 13 stack, not something a
# flag alone fixes):
#
# 1. CUDA 13.2's own bundled CCCL headers (cub/device/device_transform.cuh)
#    fail to parse under GCC (12 and 13 both — confirmed with a minimal
#    reproduction outside of nvcc entirely) whenever CUTLASS's vendored
#    CCCL copy is also on the include path, which happens for anything
#    under onnxruntime's contrib_ops/cuda/{llm,math}/ (fpA_intB GEMM,
#    flash-attention-adjacent kernels). We don't need those ops for our
#    small TTS/embedding/wakeword models, so --disable_contrib_ops sidesteps
#    the conflict rather than chasing a CCCL/CUTLASS version bump.
# 2. --disable_contrib_ops alone doesn't fully build: two places in
#    onnxruntime's own CMake/source assume contrib ops are always available
#    even when explicitly told otherwise (a *core*, non-contrib kernel
#    calling a contrib-only function; a *hard* `set(... OFF)` that stomps
#    the exact macros a different file's own DISABLE_CONTRIB_OPS branch
#    needs). See onnxruntime-jetson-cuda13.patch, applied below, for both.
# 3. --disable_contrib_ops implies excluding onnx_test_runner and friends
#    too (they don't build cleanly either) — this script only ever builds
#    the `onnxruntime` and `onnxruntime_providers_cuda` targets specifically,
#    never `--target all`.
#
# Safe to re-run: skips the clone if the source is already present, and the
# underlying cmake/make invocations are incremental.
set -euo pipefail

ONNXRUNTIME_TAG="v1.28.0"
ONNXRUNTIME_DIR="${ONNXRUNTIME_DIR:-/home/nvidia/Project/onnxruntime}"
INSTALL_DIR="${INSTALL_DIR:-/usr/local/lib}"
CUDA_ARCH="${CUDA_ARCH:-87}"   # Jetson Orin (Nano/NX/AGX) = compute capability 8.7
PARALLEL="${PARALLEL:-2}"      # keep low: this board has 7.4GB unified RAM, and
                                # CUDA compilation is RAM-hungry per job
NVCC_THREADS="${NVCC_THREADS:-1}"  # nvcc's own --threads multiplies parallelism
                                    # again on top of --parallel; 1 keeps peak
                                    # memory predictable, at the cost of a
                                    # slower (but far less crash-prone) build

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==================================================================="
echo " Building CUDA-enabled ONNX Runtime ${ONNXRUNTIME_TAG} for Jetson"
echo " (compute capability ${CUDA_ARCH}) — this takes a while (1-3+ hours"
echo " on Orin Nano), most of it single-threaded CUDA kernel compilation."
echo "==================================================================="

if pgrep -x robot-server >/dev/null 2>&1; then
    echo "robot-server is running — stop it first (frees ~6GB+ RAM this" >&2
    echo "build needs): pkill -x robot-server" >&2
    exit 1
fi

# Combined RAM+swap headroom, same methodology as check_available_memory() in
# crates/api/src/main.rs — MemAvailable alone is too strict on a desktop
# session (VSCode/gnome-shell/etc. legitimately holding several GB) when there
# is real swap capacity backing it; a plain MemAvailable-only check rejected a
# build with 2.8GB of untouched swap sitting right there.
mem_avail_mib=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
swap_free_mib=$(awk '/SwapFree/ {print int($2/1024)}' /proc/meminfo)
free_mib=$((mem_avail_mib + swap_free_mib))
if [ "$free_mib" -lt 4000 ]; then
    echo "Only ${mem_avail_mib}MiB RAM + ${swap_free_mib}MiB swap available — this build wants" >&2
    echo "real headroom. Consider a temporary swapfile if you don't already have one, e.g.:" >&2
    echo "  sudo fallocate -l 12G /swapfile_ortbuild && sudo chmod 600 /swapfile_ortbuild \\" >&2
    echo "    && sudo mkswap /swapfile_ortbuild && sudo swapon /swapfile_ortbuild" >&2
    exit 1
fi

if [ ! -d "$ONNXRUNTIME_DIR" ]; then
    echo "--- cloning onnxruntime ${ONNXRUNTIME_TAG} ---"
    git clone --branch "$ONNXRUNTIME_TAG" --depth 1 \
        --recurse-submodules --shallow-submodules \
        https://github.com/microsoft/onnxruntime.git "$ONNXRUNTIME_DIR"
fi

cd "$ONNXRUNTIME_DIR"

if ! git diff --quiet -- cmake/CMakeLists.txt onnxruntime/core/providers/cpu/fp16/fp16_conv.cc 2>/dev/null \
    || ! grep -q "NOTE(fatih)" cmake/CMakeLists.txt 2>/dev/null; then
    echo "--- applying Jetson/CUDA-13.2 compatibility patch ---"
    git apply --check "$SCRIPT_DIR/onnxruntime-jetson-cuda13.patch" 2>/dev/null \
        && git apply "$SCRIPT_DIR/onnxruntime-jetson-cuda13.patch" \
        || echo "  (patch already applied or doesn't cleanly apply — continuing; if this" \
            "   is a fresh clone and the actual build fails, check the patch by hand)"
fi

# Python deps build.py itself needs (not a runtime dependency — see CLAUDE.md).
python3 -c "import flatbuffers, numpy, packaging, google.protobuf" 2>/dev/null \
    || pip3 install --break-system-packages -q flatbuffers numpy packaging protobuf

command -v ninja >/dev/null 2>&1 || sudo apt-get install -y ninja-build

echo "--- building onnxruntime + onnxruntime_providers_cuda ---"
for target in onnxruntime onnxruntime_providers_cuda; do
    ./build.sh \
        --config Release \
        --update --build --skip_tests \
        --build_shared_lib \
        --parallel "$PARALLEL" \
        --nvcc_threads "$NVCC_THREADS" \
        --target "$target" \
        --disable_contrib_ops \
        --use_cuda \
        --cuda_home /usr/local/cuda \
        --cudnn_home /usr \
        --cmake_extra_defines "CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"
done

BUILD_OUT="$ONNXRUNTIME_DIR/build/Linux/Release"
echo "--- installing to ${INSTALL_DIR} ---"
sudo cp -P \
    "$BUILD_OUT/libonnxruntime.so" \
    "$BUILD_OUT/libonnxruntime.so.1" \
    "$BUILD_OUT/libonnxruntime.so.1.28.0" \
    "$BUILD_OUT/libonnxruntime_providers_shared.so" \
    "$BUILD_OUT/libonnxruntime_providers_cuda.so" \
    "$INSTALL_DIR/"
sudo ldconfig

echo "==================================================================="
echo " Done. ${INSTALL_DIR}/libonnxruntime*.so installed."
echo " ../.cargo/config.toml already points ORT_LIB_LOCATION at ${INSTALL_DIR}"
echo " — a normal 'cargo build --release --workspace' will pick this up."
echo "==================================================================="

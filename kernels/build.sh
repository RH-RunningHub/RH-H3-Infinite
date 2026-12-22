#!/usr/bin/env bash
# Unified Blackwell SM120 CUDA & C++ kernel build for RH-H3-Infinite.
# Compiles all 22 active shared libraries (19 H3 Infinite + 3 SenseNova-Realita SM120)
# into <repo_root>/build/ from pure open-source sources under kernels/.
#
# Usage:
#   bash kernels/build.sh [--all | --h3 | --realita]
# Environment overrides:
#   CUDA_HOME=/usr/local/cuda-13.0  CUDA_ARCH=sm_120  JOBS=8  RH_KERNEL_BUILD_DIR=./build
set -euo pipefail

MODE="all"
for arg in "$@"; do
  case "$arg" in
    --all)     MODE="all" ;;
    --h3)      MODE="h3" ;;
    --realita) MODE="realita" ;;
    -h|--help)
      echo "Usage: $0 [--all | --h3 | --realita]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $arg (expected --all, --h3, or --realita)" >&2
      exit 1
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${RH_KERNEL_BUILD_DIR:-${H3_KERNEL_BUILD_DIR:-$REPO_ROOT/build}}"
CUDA_ARCH="${CUDA_ARCH:-sm_120}"
JOBS="${JOBS:-8}"

if [[ -n "${NVCC:-}" ]]; then
  NVCC_BIN="$NVCC"
elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
  NVCC_BIN="${CUDA_HOME}/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda-13.0/bin/nvcc" ]]; then
  NVCC_BIN="/usr/local/cuda-13.0/bin/nvcc"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
else
  echo "[ERROR] nvcc not found! Set CUDA_HOME or NVCC (CUDA 13.0+ required for Blackwell sm_120)." >&2
  exit 1
fi

mkdir -p "$BUILD_DIR"
K_H3="$REPO_ROOT/kernels/h3_native"
K_FP4="$REPO_ROOT/kernels/nvfp4_linear"
K_QWEN="$REPO_ROOT/kernels/qwen_tp"
K_REALITA="$REPO_ROOT/kernels/realita_sm120"
K_CPU="$REPO_ROOT/kernels/cpu_deflicker"

echo "[RH-BUILD] MODE      : $MODE"
echo "[RH-BUILD] NVCC      : $NVCC_BIN"
echo "[RH-BUILD] CUDA_ARCH : $CUDA_ARCH"
echo "[RH-BUILD] BUILD_DIR : $BUILD_DIR"
echo "[RH-BUILD] JOBS      : $JOBS"

COMMON=(-O3 -std=c++17 -lineinfo "-arch=${CUDA_ARCH}" --shared -Xcompiler=-fPIC)

PIDS=()
NAMES=()
run_bg() {
  local label="$1"; shift
  while (( ${#PIDS[@]} >= JOBS )); do
    wait "${PIDS[0]}"
    PIDS=("${PIDS[@]:1}")
    NAMES=("${NAMES[@]:1}")
  done
  echo "  [CC] $label"
  "$@" &
  PIDS+=("$!")
  NAMES+=("$label")
}

wait_all() {
  local rc=0
  for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
      echo "[ERROR] Build failed for ${NAMES[$i]}" >&2
      rc=1
    fi
  done
  PIDS=()
  NAMES=()
  return "$rc"
}

build_h3_stage1() {
  # 1. NVFP4-RHT16 cuBLASLt TensorCore Engine (supports 4-GPU TP4xCP1 and 8-GPU TP4xCP2)
  run_bg "libnvfp4_engine.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_FP4/nvfp4_engine.cu" -lcublasLt -o "$BUILD_DIR/libnvfp4_engine.so"

  # 2. 8-GPU TP Qwen3-VL Hierarchical P2P AllReduce Kernel
  run_bg "libqwen_tp_comm.so" \
    "$NVCC_BIN" -O3 "-arch=${CUDA_ARCH}" --shared -Xcompiler=-fPIC -cudart static \
    "$K_QWEN/qwen_tp_comm.cu" -o "$BUILD_DIR/libqwen_tp_comm.so"

  # 3. Core H3 Fused Ops, GEMM, LoRA & Attention
  run_bg "libh3_fused_ops.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_H3/h3_fused_ops.cu" -o "$BUILD_DIR/libh3_fused_ops.so"

  run_bg "libh3_chain_gemm.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_H3/h3_chain_gemm.cu" -o "$BUILD_DIR/libh3_chain_gemm.so"

  run_bg "libh3_lora_int8c.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_H3/h3_lora_int8c.cu" -o "$BUILD_DIR/libh3_lora_int8c.so"

  run_bg "libh3_exact_gemm_m128n128.so" \
    "$NVCC_BIN" "${COMMON[@]}" -DEXACT_M=128 -DEXACT_N=128 \
    -DBASE_SYMBOL=h3_exact_base_m128n128 -DLORA_SYMBOL=h3_exact_lora_m128n128 \
    "$K_H3/h3_exact_gemm.cu" -o "$BUILD_DIR/libh3_exact_gemm_m128n128.so"

  run_bg "libh3_gemm_64_128_64.so" \
    "$NVCC_BIN" "${COMMON[@]}" -DH3_GEMM_BM=64 -DH3_GEMM_BN=128 -DH3_GEMM_BK=64 \
    "$K_H3/gemm_bf16.cu" -o "$BUILD_DIR/libh3_gemm_64_128_64.so"

  run_bg "libh3_gemm_bk32.so" \
    "$NVCC_BIN" "${COMMON[@]}" -DH3_GEMM_BK=32 \
    "$K_H3/gemm_bf16.cu" -o "$BUILD_DIR/libh3_gemm_bk32.so"

  run_bg "libh3_attention.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_H3/online_attention.cu" "$K_H3/p2p_transfer.cu" -o "$BUILD_DIR/libh3_attention.so"

  run_bg "libh3_attention_v2h.so" \
    "$NVCC_BIN" "${COMMON[@]}" \
    -DH3_V2_BQ=128 -DH3_V2_Q_REGISTERS=1 -DH3_V2_ASYNC=1 -DH3_V2_FAST_EXP=1 -DH3_V2_LDMATRIX=1 \
    "$K_H3/attention_sm120_v2.cu" -o "$BUILD_DIR/libh3_attention_v2h.so"

  run_bg "libh3_attention_preg128.so" \
    "$NVCC_BIN" "${COMMON[@]}" \
    -DH3_V2_BQ=128 -DH3_V2_Q_REGISTERS=1 -DH3_V2_ASYNC=1 -DH3_V2_FAST_EXP=1 -DH3_V2_LDMATRIX=1 -DH3_V2_P_REGISTERS=1 \
    "$K_H3/attention_sm120_v2.cu" -o "$BUILD_DIR/libh3_attention_preg128.so"

  run_bg "libh3_attention_768_q192.so" \
    "$NVCC_BIN" "${COMMON[@]}" \
    -DH3_V2_BQ=192 -DH3_V2_Q_REGISTERS=1 -DH3_V2_ASYNC=1 -DH3_V2_FAST_EXP=1 -DH3_V2_LDMATRIX=1 \
    -DH3_V2_P_REGISTERS=1 -DH3_V2_SKIP_UNIT_RESCALE=1 -DH3_V2_PACK_PROB=1 -DH3_V2_ONE_BARRIER=1 \
    "$K_H3/attention_sm120_v2.cu" -o "$BUILD_DIR/libh3_attention_768_q192.so"

  # 4. Tiled Video VAE Native Decode Kernels (100% dynamic geometry)
  run_bg "libh3_decode_io.so" \
    "$NVCC_BIN" "${COMMON[@]}" --fmad=false "$K_H3/h3_decode_io.cu" -o "$BUILD_DIR/libh3_decode_io.so"

  run_bg "libh3_decode_geom.so" \
    "$NVCC_BIN" "${COMMON[@]}" --fmad=false "$K_H3/h3_decode_geom.cu" -o "$BUILD_DIR/libh3_decode_geom.so"

  run_bg "libh3_decode_duration.so" \
    "$NVCC_BIN" "${COMMON[@]}" --fmad=false "$K_H3/h3_decode_duration.cu" -o "$BUILD_DIR/libh3_decode_duration.so"

  run_bg "libh3_decode_post.so" \
    "$NVCC_BIN" "${COMMON[@]}" --fmad=false "$K_H3/h3_decode_post.cu" -o "$BUILD_DIR/libh3_decode_post.so"

  # 5. OpenMP C++17 Zero-GPU-Contention Spatio-Temporal Deflicker
  run_bg "libh3_deflicker_cpu.so" \
    g++ -O3 -std=c++17 -march=native -fopenmp -shared -fPIC \
    "$K_CPU/h3_deflicker_cpu.cpp" -o "$BUILD_DIR/libh3_deflicker_cpu.so"

  # 6. Zero-SM-Contention RTX 5090 Hardware OFA ASIC + OpenMP CPU 24->30fps Interpolator
  CUDA_ROOT_DIR="$(cd "$(dirname "$NVCC_BIN")/.." && pwd)"
  run_bg "libh3_ofa_interp.so" \
    g++ -O3 -std=c++17 -march=native -ffast-math -fopenmp -shared -fPIC \
    -I"$CUDA_ROOT_DIR/include" -I"$K_H3" "$K_H3/h3_ofa_interp.cpp" \
    -lcuda -ldl -o "$BUILD_DIR/libh3_ofa_interp.so"
}

build_h3_stage2() {
  run_bg "libh3_int8_pipeline.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_H3/h3_int8_pipeline.cu" \
    -L"$BUILD_DIR" -lh3_chain_gemm -lh3_fused_ops \
    -Xlinker=-rpath -Xlinker='$ORIGIN' -o "$BUILD_DIR/libh3_int8_pipeline.so"

  run_bg "libh3_int8_pipeline_m128n128.so" \
    "$NVCC_BIN" "${COMMON[@]}" \
    -Dh3_chain_gemm=h3_exact_base_m128n128 -Dh3_lora_gemm=h3_exact_lora_m128n128 \
    "$K_H3/h3_int8_pipeline.cu" \
    -L"$BUILD_DIR" -lh3_exact_gemm_m128n128 -lh3_fused_ops -lh3_lora_int8c \
    -Xlinker=-rpath -Xlinker='$ORIGIN' -o "$BUILD_DIR/libh3_int8_pipeline_m128n128.so"
}

build_realita_stage1() {
  # 6. SenseNova-Realita SM120 NVFP4-RHT16 & Fused Block Operators
  run_bg "librealita_nvfp4.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_REALITA/realita_nvfp4.cu" \
    -lcublasLt -lpthread -o "$BUILD_DIR/librealita_nvfp4.so"

  run_bg "librealita_fused_ops.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_REALITA/realita_fused_ops.cu" \
    -o "$BUILD_DIR/librealita_fused_ops.so"
}

build_realita_stage2() {
  # 7. Shared Qwen3-VL 50-layer NVFP4 TP4 Operators (links against librealita_nvfp4.so via $ORIGIN)
  run_bg "libqwen_tp4_ops.so" \
    "$NVCC_BIN" "${COMMON[@]}" "$K_QWEN/qwen_tp4_ops.cu" \
    -L"$BUILD_DIR" -lrealita_nvfp4 \
    -Xlinker=-rpath -Xlinker='$ORIGIN' -o "$BUILD_DIR/libqwen_tp4_ops.so"
}

echo "[RH-BUILD] Stage 1/2: Compiling independent SM120 CUDA & CPU kernels..."
if [[ "$MODE" == "all" || "$MODE" == "h3" ]]; then
  build_h3_stage1
fi
if [[ "$MODE" == "all" || "$MODE" == "realita" ]]; then
  build_realita_stage1
fi
wait_all

echo "[RH-BUILD] Stage 2/2: Linking composite pipeline kernels..."
if [[ "$MODE" == "all" || "$MODE" == "h3" ]]; then
  build_h3_stage2
fi
if [[ "$MODE" == "all" || "$MODE" == "realita" ]]; then
  build_realita_stage2
fi
wait_all

if [[ "$MODE" == "all" || "$MODE" == "h3" ]]; then
  : > "$BUILD_DIR/libqwen_tp_comm.flags"
fi

BUILT_COUNT="$(find "$BUILD_DIR" -maxdepth 1 -name '*.so' | wc -l | tr -d ' ')"
echo "[RH-BUILD] DONE! Built $BUILT_COUNT shared libraries in $BUILD_DIR (mode=$MODE)"

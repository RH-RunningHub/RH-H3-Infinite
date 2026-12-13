# RH-H3-Infinite — Unified Blackwell SM120 Kernels

All custom CUDA C++, CuTe-DSL, Triton, and OpenMP C++17 kernels powering **RH-H3 Infinite** (`8/4/1 GPU`) and **SenseNova-Realita SM120** (`8/4/1 GPU`) on NVIDIA Blackwell (`sm_120`, CUDA 13.0+) live in `kernels/` (with vendored Apache-2.0 NVIDIA CuTe-DSL primitives under `third_party/deco_attention/`).

`kernels/` is a strictly acyclic leaf package: it has **zero imports** from `rh_infinite`. Every Python binding resolves compiled shared libraries via `kernels._lib_resolver.resolve_kernel_so()`.

## Build From Source

```bash
# Build all 22 SM120 shared libraries (19 H3 Infinite + 3 SenseNova-Realita)
CUDA_HOME=/usr/local/cuda-13.0 CUDA_ARCH=sm_120 bash kernels/build.sh --all

# Or build only one engine's kernels
bash kernels/build.sh --h3       # 19 shared libraries
bash kernels/build.sh --realita  #  3 shared libraries
```

All `.so` binaries are emitted into `<repo_root>/build/` (override with `RH_KERNEL_BUILD_DIR` or `H3_KERNEL_BUILD_DIR`). Composite libraries (`libh3_int8_pipeline*.so`, `libqwen_tp4_ops.so`) embed `-Wl,-rpath,$ORIGIN` so `./build/` is 100% relocatable with zero hardcoded host paths.

## Complete 22-Library Inventory

### RH-H3 Infinite (19 `.so` targets)

| Library | Source | Role |
|---|---|---|
| `libnvfp4_engine.so` | `kernels/nvfp4_linear/nvfp4_engine.cu` | cuBLASLt FP4 E2M1 + fused RHT16 TP4 linear pipeline (`n_gpus` in `{4, 8}`) |
| `libqwen_tp_comm.so` | `kernels/qwen_tp/qwen_tp_comm.cu` | 8-GPU TP Qwen3-VL hierarchical P2P push AllReduce + native graph launcher |
| `libh3_fused_ops.so` | `kernels/h3_native/h3_fused_ops.cu` | Fused RMSNorm, AdaLN, RoPE, SwiGLU, residual block ops |
| `libh3_chain_gemm.so` | `kernels/h3_native/h3_chain_gemm.cu` | INT8/BF16 chain GEMM primitive |
| `libh3_lora_int8c.so` | `kernels/h3_native/h3_lora_int8c.cu` | INT8 ConvRot LoRA projection kernel |
| `libh3_exact_gemm_m128n128.so` | `kernels/h3_native/h3_exact_gemm.cu` | 128×128 tiled exact base + LoRA GEMM |
| `libh3_gemm_64_128_64.so` | `kernels/h3_native/gemm_bf16.cu` | BF16 GEMM (BM=64, BN=128, BK=64) |
| `libh3_gemm_bk32.so` | `kernels/h3_native/gemm_bf16.cu` | BF16 GEMM (BK=32) |
| `libh3_attention.so` | `kernels/h3_native/online_attention.cu`, `p2p_transfer.cu` | Online Flash/P2P attention |
| `libh3_attention_v2h.so` | `kernels/h3_native/attention_sm120_v2.cu` | SM120 v2 attention (`BQ=128`) |
| `libh3_attention_preg128.so` | `kernels/h3_native/attention_sm120_v2.cu` | SM120 v2 attention (`BQ=128`, P-register variant) |
| `libh3_attention_768_q192.so` | `kernels/h3_native/attention_sm120_v2.cu` | SM120 v2 attention (`BQ=192`, 768p variant) |
| `libh3_decode_io.so` | `kernels/h3_native/h3_decode_io.cu` | Dynamic tiled Video VAE IO & normalize |
| `libh3_decode_geom.so` | `kernels/h3_native/h3_decode_geom.cu` | Dynamic geometry tile extraction & stitch |
| `libh3_decode_duration.so` | `kernels/h3_native/h3_decode_duration.cu` | Variable-length VAE duration slicing |
| `libh3_decode_post.so` | `kernels/h3_native/h3_decode_post.cu` | Tiled Video VAE post-processing |
| `libh3_int8_pipeline.so` | `kernels/h3_native/h3_int8_pipeline.cu` | Composite INT8 pipeline (links `libh3_chain_gemm`, `libh3_fused_ops`) |
| `libh3_int8_pipeline_m128n128.so` | `kernels/h3_native/h3_int8_pipeline.cu` | Composite exact 128×128 INT8+LoRA pipeline |
| `libh3_deflicker_cpu.so` | `kernels/cpu_deflicker/h3_deflicker_cpu.cpp` | OpenMP C++17 zero-GPU-contention causal spatio-temporal deflicker |

### SenseNova-Realita SM120 & Shared Qwen3-VL TP4 (3 `.so` targets)

| Library | Source | Role |
|---|---|---|
| `librealita_nvfp4.so` | `kernels/realita_sm120/realita_nvfp4.cu` | Dynamic-M Blackwell NVFP4-RHT16 GEMM + PIX P2P TP4 engine (`tp_size` in `{1, 4}`) |
| `librealita_fused_ops.so` | `kernels/realita_sm120/realita_fused_ops.cu` | Fused RMSNorm+AdaLN, QKV+QKNorm+96-dim RoPE, cached-K RoPE, SwiGLU |
| `libqwen_tp4_ops.so` | `kernels/qwen_tp/qwen_tp4_ops.cu` | Shared 4-GPU TP4 NVFP4 Qwen3-VL 50-layer ops (links `librealita_nvfp4.so` via `$ORIGIN`) |

### Pure-Python CuTe-DSL & Triton Subsystems

- `kernels/cp2_deco_fp8/`: CP2 Ring DeCo-FP8 Attention (Dense & Block-Sparse) built on `third_party/deco_attention/` (NVIDIA TensorRT-LLM SM120 FP8-PV, Apache-2.0).
- `kernels/nvfp4_linear/{fused_rht16_triton.py,quant_nvfp4.py,tp4_nvfp4_pipeline.py}`: Triton RHT16 quantization & ctypes TP4/CP1-2 linear pipeline bindings.
- `kernels/qwen_tp/qwen_tp.py`: 8-GPU CUDA-Graph Qwen3-VL text+multimodal prefill conditioner.

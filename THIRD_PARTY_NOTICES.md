# Third-Party Notices & Model Weight License Separation

## Code & Kernels vs. Model Weights

- **Repository Source Code & Custom SM120 Kernels (`rh_infinite/`, `kernels/`, `configs/`, `examples/`, `docs/`)**: Licensed under the **Apache License 2.0** (see root `LICENSE`).
- **Upstream Foundation Model Weights**: **NOT distributed** in this repository. All base checkpoints, adapters, and upscaler weights must be downloaded separately and remain governed exclusively by their respective upstream model licenses.

---

## Bundled & Integrated Open-Source Software Components

1. **NVIDIA TensorRT-LLM `deco_attention` (Blackwell SM120 / tcgen05 CuTe-DSL Kernels)**
   - Location: `third_party/deco_attention/`
   - License: Apache License 2.0 (see `third_party/deco_attention/LICENSE`, Copyright NVIDIA Corporation & Affiliates)
   - Usage: Low-level SM120 FP8-PV MMA, TMA, and softmax primitives used by `kernels/cp2_deco_fp8/` and `rh_infinite/realita/core/deco_asym_kv.py`.

2. **SenseNova-Realita (`sensenova-realita`)**
   - Optional Python dependency installed via `pip install -e ".[realita]"` (not vendored).
   - Code License: Apache License 2.0 (SenseTime / SenseNova).
   - Model Weights (`SenseNova-Realita V1.0`): Governed by the upstream SenseNova-Realita Model License.

3. **MiniMax-H3 Foundation Model & Hugging Face `diffusers` / `transformers`**
   - `diffusers` (`>=0.42.0`) and `transformers` (`>=5.0.0`): Apache License 2.0.
   - `MiniMax-H3` base weights, INT8c/LoRA checkpoints, and LBH-2D upscaler weights: Governed by their respective upstream model licenses; not included in this repository.

4. **NVIDIA CUTLASS / CuTe-DSL & OpenAI Triton**
   - `nvidia-cutlass-dsl`: BSD-3-Clause / Apache-2.0.
   - `triton`: MIT License.

5. **hls.js**
   - Location: `rh_infinite/demo_web/static/vendor/hls.min.js`
   - License: Apache License 2.0 (Copyright video-dev / hls.js contributors).

6. **Web, Packaging & Media Tooling**
   - `FastAPI`, `Uvicorn`, `Pydantic`, `PyYAML`, `einops`: MIT License.
   - `FFmpeg` (external system binary invoked for NVENC H.264 / 48 kHz AAC / fMP4 / RTMP / SRT / HLS muxing): LGPL / GPL depending on system build.

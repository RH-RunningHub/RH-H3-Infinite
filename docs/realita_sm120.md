# SenseNova-Realita SM120 Guide: 8/4-GPU Real-Time Live & Single-GPU 5s–60s Output

**SenseNova-Realita SM120** (`rh_infinite/realita/`) brings native Blackwell `sm_120` acceleration (`NVFP4-RHT16`, fused QKV+RoPE+AdaLN ops, `b4_4fwd`, `deco_compact`, and Switch-Aware 4/8-GPU Parallel NVFP4+FP8 VAE) to the Apache-2.0 causal chunked-streaming `SenseNova-Realita V1.0` audio-video foundation model.

- **4× RTX 5090 (`TP4×CP1` @ `500 W`)**: **`24.90–26.25 fps`** (`RTF 0.914–0.964`) across all 6 portrait/landscape true 768p (`768×1344` / `1344×768`) × driving-mode (`Ref2VA / RefA2V / RefA2VA`) combinations, **`TTFF_warm 726–758 ms`**, full-stack co-resident VRAM **`≤ 21.00 GiB/GPU`** — matching and surpassing official 8-GPU `LightX2V` (`24.78–25.34 fps`) at **half the GPU cost**.
- **8× RTX 5090 (`TP4×CP2` + Switch-Aware 8-GPU Parallel VAE)**: **`32.83–34.95 fps`** (`RTF 0.687–0.731`) at `768×1344`, **`TTFF_warm 577–608 ms`**, holding **`32.62 fps`** even with 9 reference images (budget ON) and **`25.65 fps`** even in lossless uncompressed `5fwd + deco_dense`.
- **1× RTX 5090 (`TP1×CP1`)**: Continuous `5s / 15s / 30s / 60s` offline generation with strict **`ΔVRAM = 0.000 GiB`** (`28.96 GiB` @ 768p): **`82.64 s`** for 15 s, **`141.31 s`** for 30 s, **`258.79 s`** for 60 s (`768×1344`), and only **`137.37 s`** (2.29 min) for 60 s at `544×960`.

---

## 1. Installation & SM120 NVFP4 Weight Quantization

### 1.1 Install Optional Realita Dependency & Build Kernels

```bash
# 1. Install RH-H3-Infinite with Blackwell + SenseNova-Realita extras
pip install -e ".[blackwell,realita]"

# 2. Compile the 3 Realita + Qwen-TP4 SM120 shared libraries (or --all for all 22)
CUDA_HOME=/usr/local/cuda-13.0 CUDA_ARCH=sm_120 bash kernels/build.sh --realita
```

This builds `librealita_nvfp4.so`, `librealita_fused_ops.so`, and `libqwen_tp4_ops.so` into `./build/` (resolved cleanly via `kernels._lib_resolver.resolve_kernel_so`).

### 1.2 Universal Single-File NVFP4-RHT16 Weights (`REALITA_NVFP4_PATH`)

**SenseNova-Realita SM120** now uses a single topology-agnostic Blackwell SM120 NVFP4-RHT16 checkpoint (`sensenova_realita_v1_nvfp4.safetensors`) that supersedes the legacy 6-file TP4 shards and eliminates the 135 GB BF16 `REALITA_MODEL_DIR` requirement at inference time:

- **Hugging Face Repo**: [https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights) ([direct file](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/sensenova_realita_v1_nvfp4.safetensors))
- **Artifact**: `sensenova_realita_v1_nvfp4.safetensors` — **`11.91 GiB`** (`12.79 GB`, `12,785,500,428 B`, `844` tensors, format `sensenova_realita_nvfp4_rht16_v1`)
- **Verified SHA-256**: `fd7891f55c82dc2f99ddecadb407620797efd420da0c5b73da6a5a07acb31e5b`
- **Self-Contained Metadata & Embedded AdaLN**: Packs `transformer_config_json`, all 38 `non_block.*` tensors (including `time_embedder.*` and `norm_out.linear.*`), per-layer norms, 50 layers of `[N//128, K//64, 512]` NVFP4-RHT16 tiles (`1 / 2 / 4 / 8`-GPU compatible, bit-exact `max_diff = 0.000000` vs. online BF16 NVFP4), and precomputed `adaln_b4` / `adaln_std` tables (`36.2 ms` load).
- **Verified Isolated Single-File DiT Cold-Load**: **`2.38 s`** on 1-GPU (`10.16 GiB` base VRAM), **`2.94 s`** on 4-GPU (`4.87–4.90 GiB/GPU`), and **`4.38 s`** on 8-GPU (`TP4×CP2`).
- **Shared Multimodal Backbone**: VAE + Qwen3-VL load cleanly from `H3_MODEL_DIR` (`./models/MiniMax-H3`). Optionally configure `REALITA_QWEN_NVFP4_DIR` for pre-quantized 4-GPU Qwen3-VL PP4 shards (if unset, falls back cleanly to `H3_MODEL_DIR/text_encoder` in `~0.94 s`).

```bash
# Option A (Recommended): Download the universal single-file NVFP4 checkpoint + shared MiniMax-H3 VAE/Qwen
rh-infinite download --target realita-fp4 --source hf
rh-infinite download --target h3 --source hf

# Option B: Reproduce the exact single-file NVFP4 checkpoint from upstream SenseNova-Realita V1.0 BF16
rh-infinite quantize --engine realita \
  --bf16-dir "${REALITA_MODEL_DIR:-./models/SenseNova-Realita}/transformer_realita" \
  --output "${REALITA_NVFP4_PATH:-./models/sensenova_realita_v1_nvfp4.safetensors}"

# Optional: Quantize 50-layer Qwen3-VL encoder for ultra-low-latency 4/8-GPU live prefill (REALITA_QWEN_NVFP4_DIR)
python -m rh_infinite.realita.core.quantize qwen-pp4 \
  --src "${H3_MODEL_DIR:-./models/MiniMax-H3}" \
  --dst ./models/qwen3vl_50l_nvfp4_pp4

# Verify single-file-only readiness (passes even when REALITA_MODEL_DIR & REALITA_NVFP4_DIR are unset!)
rh-infinite doctor --strict
```

---

## 2. 4-GPU & 8-GPU Real-Time Interactive Live Streaming

### 2.1 Recommended Topology Selection

| Hardware | Topology | Power Cap | `768×1344` Steady FPS (RTF) | `TTFF_warm` / `TTFF_cold` | Co-Resident Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4× RTX 5090`** *(Single PCIe Switch)* | **`TP4×CP1`** | `500 W` *(recommended)* | **`25.07–26.25 fps`** (`0.914–0.957`) | **`729–758 ms`** / `2.20–2.25 s` | `15.61 GiB` DiT (`21.00 GiB` full stack) |
| **`4× RTX 5090`** *(Single PCIe Switch)* | `TP4×CP1` | `450 W` *(power-limited)* | `23.22–24.70 fps` (`0.972–1.033`) | `790–820 ms` | `16.09 GiB` DiT |
| **`8× RTX 5090`** *(Dual PCIe Switch)* | **`TP4×CP2`** | `450 W` *(optimal efficiency)* | **`32.60–34.50 fps`** (`0.696–0.736`) | **`582–614 ms`** / `2.29–2.35 s` | `15.69–18.16 GiB/GPU` |
| **`8× RTX 5090`** *(Dual PCIe Switch)* | **`TP4×CP2`** | `500 W` *(peak throughput)* | **`32.83–34.95 fps`** (`0.687–0.731`) | **`577–608 ms`** / `2.31–2.34 s` | `15.69–18.16 GiB/GPU` |

> [!TIP]
> **Power-Cap Scaling Law**:
> - On **4× RTX 5090 (`TP4×CP1`)**, GPUs are power-bound at 450 W; raising the limit to `500 W` (still `75 W` below RTX 5090's `575 W` nominal TDP) boosts throughput by **`+8.0%`** and pushes all 6 portrait/landscape 768p configurations cleanly past the `24 fps` real-time bar (`24.90–26.25 fps`).
> - On **8× RTX 5090 (`TP4×CP2`)**, per-GPU draw sits at only `270–310 W`, so `450 W` and `500 W` differ by just `0.6%` — `450 W` is already optimal.
> - **Never use `TP8×CP1` on dual PCIe Switch nodes**: cross-switch AllReduces slow DiT by **`+16.7%–+19.4%`** (`28.71 fps` vs. `32.60 fps` @ 450 W). Always use `TP4×CP2` for 8 GPUs.

### 2.2 Launch Commands (4-GPU & 8-GPU Real-Time Live + Demo Web Studio)

`rh-infinite live --engine realita` runs `RealitaLiveDriver` directly on the target GPUs (no separate `serve` daemon required — **do not** run `serve --engine realita` and `live --engine realita` simultaneously on the same GPUs).

```bash
# Option A: 4-GPU TP4xCP1 True 768p Real-Time Live (25.1-26.3 fps @ 500 W!)
# Terminal 1 (Live Engine -> writes live_studio stream + telemetry)
CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine realita --gpus 4 \
  --host-id chloe_neon_en_female --profile 768p_9x16_rt --task-mode RefA2VA

# Terminal 2 (Optional Bilingual Demo Web Studio -> http://localhost:8000)
rh-infinite web --engine realita --gpus 4 --host 0.0.0.0 --port 8000

# Option B: 8-GPU TP4xCP2 + Switch-Aware 8-GPU Parallel VAE (32.8-35.0 fps @ 768x1344!)
# Terminal 1 (Live Engine)
rh-infinite live --engine realita --gpus 8 \
  --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt --task-mode RefA2VA

# Terminal 2 (Optional Demo Web Studio -> http://localhost:8000)
rh-infinite web --engine realita --gpus 8 --host 0.0.0.0 --port 8000
```

> If you want a standalone HTTP `/v1/*` + `/dev/shm` model server for programmatic API clients instead of the live broadcast driver, launch `rh-infinite serve --engine realita --gpus 4 --port 7870` (or `--gpus 8`) on its own dedicated GPUs — see [api_reference.md](./api_reference.md).

All three SenseNova-Realita driving modes are supported out-of-the-box:
- **`Ref2VA`**: Reference image(s) + text prompt → joint video + audio generation.
- **`RefA2V`**: Reference image(s) + driving audio → lip-synced video (skips audio VAE decode, reaching `26.25 fps` on 4-GPU and `34.95 fps` on 8-GPU).
- **`RefA2VA`**: Reference image(s) + voice reference audio + text prompt → voice-cloned joint video + audio.

---

## 3. Single-GPU (`1× RTX 5090`) Continuous `5s–60s` Output

Run `rh-infinite generate --engine realita --gpus 1` directly on a single 32 GiB GPU (no model server required):

```bash
# 15s 768x1344 portrait output (82.64s E2E, 28.96 GiB constant VRAM)
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine realita --gpus 1 \
  --duration 15 --res 768x1344 --mode refa2va \
  --ref-image examples/assets/chloe_neon_en_768x1344.jpg \
  --ref-audio examples/assets/chloe_en.wav \
  --prompt "A charismatic host smiles warmly on a rainy neon street and greets viewers" \
  --out ./outputs/realita_15s_768p.mp4

# 60s 544x960 fast talking-head output (137.37s = 2.29 min E2E, 10.40 fps E2E!)
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine realita --gpus 1 \
  --duration 60 --res 544x960 --mode ref2va \
  --ref-image examples/assets/xiaoman_beach_9x16.jpg \
  --prompt "A relaxed beachside vlog host shares stories with warm natural gestures" \
  --out ./outputs/realita_60s_544p.mp4
```

### Multi-Reference Adaptive Budgeter (Critical for 1-GPU & 4/8-GPU)

On a single 32 GiB GPU, Realita's resident `deco_compact` KV cache hits a hard ceiling at `10,752` tokens. Without adaptive reference resolution budgeting, adding even a **2nd reference image** pushes total tokens to `11,808 > 10,752` and overflows single-GPU compact KV.

With the built-in **Adaptive Reference Budgeter** enabled (default when `n_refs >= 2`):
- **1-GPU (`768×1344`)**: Smoothly runs **`1` to `6` reference images** at **`6.05–6.25 fps`** (`28.95–28.97 GiB` VRAM); at `9` reference images, automatically falls back cleanly to CPU-streamed layer execution (`14.91 GiB` VRAM) without crashing.
- **4-GPU (`768×1344`, 9-Img)**: Cuts DiT latency by **`-143.6 ms/chunk`** (`584.1 ms` vs. `727.7 ms`), lifting throughput **`+19.2%`** (`22.75 fps` vs. `19.08 fps`) and saving **`-2.54 GiB/GPU`**.
- **8-GPU (`768×1344`, 9-Img @ 500 W)**: Adds only **`+3.4 ms/chunk` (`+0.8%`)** over 1-Ref, sustaining **`32.62 fps`**.

---

## 4. Why 1-Pass (`b4_4fwd + deco_compact`) Beats 2-Pass on Causal KV Models

A common question is whether `RH-H3 Infinite`'s `2+2` / `3+3` LBH-2D two-pass upscaling also speeds up `SenseNova-Realita`. Controlled ablations across 29 single-GPU videos prove **1-Pass is strictly superior for causal KV-cache forcing models**:

1. **Dual-Resolution KV Cache Memory Wall (`44.8 GiB > 32 GiB` OOM)**: Unlike stateless bidirectional `RH-H3 Infinite` (`0.00 GiB` extra KV), causal `Realita` maintains a 50-layer persistent spatial-RoPE KV cache (`15.9 GiB` at 768p). Running Pass-1 (`512×896`) and Pass-2 (`768×1344`) simultaneously requires two orthogonal spatial-RoPE KV caches (`15.9 + 15.9 + 13.0 ≈ 44.8 GiB`), exceeding 32 GiB VRAM and forcing costly cache swaps or recomputation.
2. **End-to-End Speed & Quality Regression (`+17.8%–+28.7%` Slower)**: Across all four Suite 7 benchmark prompts (`h3-0014`, `h3-0020`, `h3-0211`, `h3-0158`), `Realita 2-Pass 4+2` ran **`+17.8%` to `+28.7%` slower** than `Realita 1-Pass b4` (`52.1–56.8 s` vs. `44.0–46.3 s`), degraded temporal stability (`T-L1` jumped from `10.22 → 12.13` and `13.01 → 16.24`), and introduced high-frequency oversharpening ringing (`Lap = 220.9` on `h3-0014`).
3. **Why `1-Pass NVFP4 + b4_4fwd + deco_compact` Wins**:
   - `deco_compact` trims effective 768p KV length by **`-55.5%`** (`12,708 → 5,220`), saving `3.75 GiB/GPU` and accelerating DiT `+17.7%`.
   - `b4_4fwd` reuses the final clean denoised state directly for KV writeback, cutting DiT latency another **`-22.5%`**.
   - Together with `NVFP4 15-tile` VAE (`-43.4%` decode time), 1-Pass lifts 4-GPU throughput by **`+71.6%`** (`14.61 → 25.07 fps`) with clean stereo audio (`StCr = 0.873–0.960`, ensured by per-chunk `unpack_audio_tokens` before concatenation).

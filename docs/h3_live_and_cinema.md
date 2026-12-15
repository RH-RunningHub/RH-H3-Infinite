# RH-H3 Infinite Guide: 8/4/1-GPU Live Studio & Single-GPU Seam-Zero Cinema

This guide covers end-to-end deployment and tuning for **RH-H3 Infinite** (`rh_infinite/h3_infinite/`), covering:
- **8-GPU (`TP4×CP2`)** true `768×1344` real-time interactive livestreaming (`RTF 0.966`)
- **4-GPU (`TP4×CP1`)** single-switch live streaming
- **1-GPU (`Buffered Streaming`)** 24–32 GiB streaming mode
- **1-GPU Seam-Zero Two-Pass Cinema (`2+2` / `3+3` / `4+4` + true 1080p `1056×1920`)** & **MasterDirector v4.1 (`9+3`)**

---

## 1. Hardware Topologies & PCIe Switch Tuning

| Mode | GPUs | Topology | Peak VRAM / GPU | Real-Time Status | Recommended Use |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **8-GPU Live (`768×1344` Sparse)** | `8× RTX 5090` | `TP4×CP2` (2× PCIe Gen5 Switch) | `25.87 GiB` | **Real-Time (`RTF 0.966`)** | Production 768p 9:16/16:9 24/7 live broadcast |
| **8-GPU Live (`768×1024` Y3 Dense)** | `8× RTX 5090` | `TP4×CP2` + 8-GPU FP8 VAE | `16.98 GiB` | **Real-Time (`RTF 0.969`)** | `94+ min` drift-free soak (`0/11` seam jumps) |
| **4-GPU Live (`TP4×CP1`, `768×1344`)** | `4× RTX 5090` | `TP4×CP1` (Single Switch, GPUs `0–3`) | `24.84 GiB` | **Buffered / Near-Live (`RTF 2.33`, `10.3 fps`)** | Single-switch 4-GPU buffered streaming (`DiT 7.85 s`, `VAE 1.85 s`, `E2E 9.92 s/w`) |
| **1-GPU Live (`Buffered Streaming`)** | `1× RTX 5090` | `TP1×CP1` + Curve-AdaLN + Gen5 Swap | `18.3–21.6 GiB` | **Buffered Streaming** (`RTF 4.56–7.45`) | 24–32 GiB single-GPU stream testing & pre-buffered playlists |
| **1-GPU Cinema (`2+2/3+3/4+4`)** | `1× RTX 5090` | `TP1×CP1` + LBH-2D + Fix A+B | `20.5–21.6 GiB` | Offline High-Speed (`87–161 s` / 15 s) | One-prompt multi-shot `9+3` cinema & true 1080p |

> [!NOTE]
> **Honest Hardware Boundary**: On a single RTX 5090, full bidirectional H3 DiT runs at `22.64 s` (`640×1152`, `RTF 4.56`) or `36.95 s` (`768×1344`, `RTF 7.45`) per `4.96 s` window. The 1-GPU live mode is explicitly labeled **`buffered_streaming`** (not `< 1.0` real-time). For 4-GPU `< 1.0` real-time 768p live, use **SenseNova-Realita SM120** (`25.07–26.25 fps`, see [realita_sm120.md](./realita_sm120.md)).

### Mandatory PCIe Gen5 Switch Tuning (8-GPU & 4-GPU Nodes)

On non-NVLink PCIe Gen5 Switch servers, **PCIe ACS (Access Control Services)** forces GPU-to-GPU P2P packets up through the CPU root complex, destroying TP4 bandwidth. Disable ACS on PCIe bridges after each boot and verify with `nvidia-smi topo -m` (intra-switch pairs `0–3` and `4–7` MUST report `PIX`, never `PHB`/`SYS`):

```bash
# 1. Inspect current GPU interconnect topology (verify PIX inside 0-3 and 4-7)
nvidia-smi topo -m

# 2. Disable PCIe ACS on all PCIe switch bridges (requires root; resets on reboot)
for bdf in $(lspci -d "*:*:*" | awk '{print $1}'); do
  if setpci -v -s "$bdf" ECAP_ACS+0x6.w >/dev/null 2>&1; then
    sudo setpci -v -s "$bdf" ECAP_ACS+0x6.w=0000
  fi
done

# 3. Recommended steady-state GPU power cap (RTX 5090 nominal TDP is 575 W)
sudo nvidia-smi -pm 1
sudo nvidia-smi -pl 500

# 4. Verify environment, PCIe topology, all 22 SM120 .so libraries, and weights
rh-infinite doctor
```

---

## 2. Launching H3 Live Studio (8-GPU / 4-GPU / 1-GPU)

### 2.1 Recommended: Persistent Model Server + Thin Live Driver (`0.5 s` Hot Attach)

Loading the universal single-file NVFP4 checkpoint (`H3_NVFP4_PATH`, `11.67 GiB`) once in `rh-infinite serve` boots the full 8-GPU stack in **`~49.7 s`** (`5.44 s` DiT load, vs. `89.9 s` legacy INT8c+LoRA) and lets Live Studio, Cinema Studio, and Demo Web attach in `~0.5 s` with zero model reload and `< 0.2 s` cooperative GPU leasing:

```bash
# Terminal 1: Start the persistent 8-GPU H3 model server ONCE (~49.7 s load with H3_NVFP4_PATH)
rh-infinite serve --engine h3 --gpus 8 --host 127.0.0.1 --port 7870

# Terminal 2: Attach 8-GPU Live Driver (768x1344 portrait, Chloe EN)
rh-infinite live --engine h3 --gpus 8 \
  --host-id chloe_neon_en_female \
  --profile 768p_9x16_rt

# Terminal 3: Launch Bilingual Demo Web Studio on port 8000
rh-infinite web --engine h3 --host 0.0.0.0 --port 8000
```

### 2.2 Direct 4-GPU (`TP4×CP1`) & 1-GPU (`Buffered Streaming`) Modes

4-GPU and 1-GPU H3 live modes run directly in-process (no separate `serve` daemon needed):

```bash
# 4-GPU Single-Switch TP4xCP1 live (GPUs 0-3, writes directly to ./outputs/live_studio)
CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine h3 --gpus 4 \
  --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt

# 1-GPU Buffered Streaming (24-32 GiB GPU, bounded <= 21.6 GiB VRAM)
CUDA_VISIBLE_DEVICES=0 rh-infinite live --engine h3 --gpus 1 \
  --host-id chloe_neon_en_female --profile 640p_9x16_rt

# Optional Terminal 2: attach Bilingual Demo Web Studio (-> http://localhost:8000)
rh-infinite web --engine h3 --host 0.0.0.0 --port 8000
```

### 2.3 Multi-Sink Broadcast Egress (OBS / RTMP / RTMPS / SRT / HLS / MP4)

Every live stream encodes once via GPU NVENC H.264 (`cq=14`, `0.5 s` IDR GOP) + `48 kHz` AAC into `FMP4HubServer`, then fans out via `-c copy` fault-isolated subprocesses:

- **OBS Studio / VLC Pull**: Add *Media Source* → uncheck *Local File* → `http://<server-ip>:8000/api/v1/stream.mp4`
- **Hot-Push RTMP / RTMPS (YouTube, Twitch, Douyin, Bilibili)**:
  ```bash
  curl -X POST http://127.0.0.1:8000/api/v1/egress/sinks \
    -H "Content-Type: application/json" \
    -d '{"protocol":"rtmp","url":"rtmp://your-ingest-host/live/YOUR_STREAM_KEY"}'
  ```
- **Hot-Push SRT (WAN broadcast)**:
  ```bash
  curl -X POST http://127.0.0.1:8000/api/v1/egress/sinks \
    -H "Content-Type: application/json" \
    -d '{"protocol":"srt","url":"srt://your-receiver:9000?mode=caller&latency=200000"}'
  ```
- Stream keys and SRT passphrases are automatically redacted (`***`) in telemetry, logs, and `/api/v1/config`.

---

## 3. Single-GPU Seam-Zero Two-Pass (`2+2` / `3+3` / `4+4`) & True 1080p

On a single `1× RTX 5090` (or any 24–32 GiB SM120 GPU), `rh_infinite/h3_infinite/single_gpu/` runs **Curve-AdaLN (`74 MiB`) + `exp4c_g080` NVFP4 (`10.1 GiB`) + Gen5 Pinned Swap (`0.25 s`) + Pure-PyTorch LBH-2D Upscaler (`312 ms`)** with zero ComfyUI dependency and zero server process required.

### Quality Tiers (`--tier 2+2 | 3+3 | 4+4`)

| Tier | Schedule (Pass 1 → Pass 2) | Seam Control | 5 s (`768×1344`) E2E | 15 s (`3×5 s`) E2E | Peak VRAM | When to Use |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **`2+2`** | `512×896` (2) → `768×1344` (2) | Fix A | **`26.3–27.3 s`** (`-31.3%` DiT) | **`87.0–89.5 s`** | `20.4–21.6 GiB` | Fast drafts, rapid storyboard iteration |
| **`3+3`** | `512×896` (3) → `768×1344` (3) | Fix A | **`36.4–38.0 s`** (`-32.2%` vs 6-NFE) | **`123.5–124.9 s`** | `20.4–21.6 GiB` | Sharpness/speed sweet spot (`Lap 41.1–82.9`) |
| **`4+4`** | `512×896` (4) → `768×1344` (4) | **Fix A + Fix B** | **`48.46 s`** (`StCr 0.990`) | **`138.8–161.4 s`** | `20.5–21.6 GiB` | Final multi-shot cinema master (`0.42–1.74 ΔY` seam) |
| **`3+3` 1080p** | `704×1280` (3) → `1056×1920` (3) | Fix A | **`116.26 s`** (`-35.3%` DiT vs 6-NFE) | — | **`28.44 GiB`** | Direct native 1080p output (no downscale) |

### 3.1 Zero-API-Key Single-GPU Smoke Test

Run immediately with the bundled pre-planned storyboard JSON (`examples/prompts/cinema_tiger.json`) — **no LLM API key required**:

```bash
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu \
  --tier 2+2 \
  --storyboard examples/prompts/cinema_tiger.json \
  --no-vlm-guard \
  --out-dir ./outputs/tiger_smoke
```

### 3.2 One-Prompt MasterDirector v4.1 (`9+3` Omni-Reference Cinema)

Set `H3_LLM_API_KEY`, `H3_LLM_BASE_URL`, and `H3_LLM_MODEL` in `.env` (supports OpenAI, OpenRouter, DeepSeek, DashScope, or local vLLM/SGLang):

```bash
# Pure 1-prompt 15s 768p film (0 uploaded refs -> self-bootstraps character & voice anchors!)
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu \
  --tier 4+4 \
  --prompt "A crimson-robed martial artist walks through snow beside a white tiger before leaping across a lantern-lit courtyard" \
  --duration 15 --aspect 768p_9x16 \
  --out-dir ./outputs/white_tiger_4p4

# Fast draft mode (2+2, ~87s for 15s) or single-GPU direct generation with explicit image/audio references:
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine h3 --gpus 1 --tier 2+2 --duration 15 --res 1344x768 \
  --ref-image examples/assets/chloe_neon_en_768x1344.jpg \
  --ref-audio examples/assets/chloe_en.wav \
  --prompt "A host investigates a midnight signal anomaly in a rainy neon studio" \
  --out ./outputs/signal_cinema.mp4

# True 1080p direct output (1056x1920, 3+3 Two-Pass, 28.44 GiB peak VRAM)
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu \
  --tier 3+3 \
  --prompt "Close-up studio portrait in warm golden-hour sunlight with natural conversational delivery" \
  --duration 5 --aspect 1080p_9x16 \
  --out-dir ./outputs/portrait_1080p
```

### 3.3 Running Cinema Against the Resident 8-GPU Server (`~4 s` Reroll)

When `rh-infinite serve --engine h3 --gpus 8` is running, `--backend serve` executes fast 1-pass `4-NFE` / `8-NFE` generation with `O(1)` `HandleStore` branching and `~4 s` single-shot rerolls:

```bash
rh-infinite cinema \
  --backend serve \
  --prompt "An astronaut discovers a glowing blue orchid inside a Martian dome greenhouse" \
  --duration 30 --aspect 768p_16x9 \
  --out-dir ./outputs/mars_8gpu
```

> [!TIP]
> In `v1.0.0`, Two-Pass `2+2` / `3+3` / `4+4` + `LBH-2D` runs on `--backend 1gpu`, while `--backend serve` runs persistent 1-pass `4-NFE`/`8-NFE` rendering on the 8-GPU model server.

---

## 4. Universal Single-File NVFP4-RHT16 Checkpoint (`H3_NVFP4_PATH`)

**RH-H3 Infinite** ships a topology-agnostic single-file Blackwell SM120 NVFP4-RHT16 checkpoint (`rh_h3_infinite_exp4c_g080_nvfp4.safetensors`) that packs Curve-AdaLN, norms, RoPE, patch projections, FP32-merged `token_refiner`, embedded `transformer_config_json`, and all 50 layers of `exp4c_g080`-merged NVFP4-RHT16 linear weights (`[N//128, K//64, 512]` SWIZZLE_32_4_4 tiles):

- **Hugging Face Repo**: [https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights) ([direct file](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/rh_h3_infinite_exp4c_g080_nvfp4.safetensors))
- **Artifact**: `rh_h3_infinite_exp4c_g080_nvfp4.safetensors` — **`11.67 GiB`** (`12.53 GB`, `12,528,603,744 B`, `932` tensors, format `rh_h3_infinite_nvfp4_rht16_v1`)
- **Verified SHA-256**: `26f50280d133f0330defbe8a9389d02112c5e97da9303e73bb825d97e70a32f6`
- **Zero INT8c / Zero LoRA at Inference**: One file natively powers `1 / 4 / 8` GPUs via bit-exact tile slicing (`cos = 1.000000`, `max_diff = 0.000000` vs. online INT8c+LoRA NVFP4):
  - **1-GPU cold load**: **`2.71 s`** (`6.3–6.7×` faster than `17–18.1 s` legacy; peak PyTorch VRAM `20.12 GiB < 24 GiB`)
  - **4-GPU `TP4×CP1` boot**: **`46.7 s`** (`2.92 s` DiT load; **`26.3 s` faster** than `73.0 s` legacy)
  - **8-GPU `serve` boot**: **`49.7 s`** (`5.44 s` DiT load; **`~40 s` / `1.8×` faster** than `89.9 s` legacy)

```bash
# Option A: Download pre-exported single-file checkpoint directly
rh-infinite download --target h3-fp4 --source hf

# Option B: Reproduce the exact checkpoint from H3 INT8c + exp4c_g080 LoRA
rh-infinite quantize --engine h3 \
  --int8c-path ./models/MiniMax-H3-INT8c \
  --lora-dir ./checkpoints/release_v1 \
  --model-root ./models/MiniMax-H3 \
  --output ./models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors

# Verify single-file-only readiness (passes even when H3_INT8C_DIR & H3_LORA_PATH are unset!)
rh-infinite doctor --strict
```

---

## 5. Official `9+3` Adaptive Reference Budgeter

Full `9+3` (`9` images + `3` 17-frame videos + `3` audio clips = `12` active slots) without budgeting inflates sequence length from `39,422` → `70,974` tokens (`2.08×` slower, `+5.33 GiB` VRAM). The built-in adaptive reference budgeter caps auxiliary reference token area automatically:

- **`9-Img + 3-Aud` (Budget ON)**: `32.66 s` DiT (`+6.2%` vs 1-Ref), `20.89 GiB` VRAM (vs `41.97 s` / `22.37 GiB` Budget OFF).
- **`9-Img + 3-Vid(17f) + 3-Aud` (12-Slot Max, Budget ON)**: `38.22 s` DiT (`+24.3%` vs 1-Ref), `21.76 GiB` VRAM (vs `79.61 s` / `27.09 GiB` Budget OFF — **`2.08×` faster and `-5.33 GiB` VRAM**).

For complete numerical tables, see [benchmarks.md](./benchmarks.md).

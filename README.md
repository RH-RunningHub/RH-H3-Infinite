<div align="right">
  <b>English</b> | <a href="./README_ZH.md">简体中文</a>
</div>

<div align="center">

<p align="center">
  <a href="https://www.runninghub.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/runninghub_logo_dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="./docs/assets/runninghub_logo_light.svg" />
      <img alt="RunningHub" src="./docs/assets/runninghub_logo_light.svg" width="240" height="42" />
    </picture>
  </a>
</p>

<h1>RH-H3-Infinite</h1>

<p><b>Unified NVIDIA Blackwell (SM120) Dual-Engine Platform for Real-Time Interactive Audio-Video Livestreaming &amp; Unbounded Single-GPU Long-Video Cinema</b></p>

<p><b>RH-H3 Infinite</b> (8/4/1-GPU Live &amp; 1-GPU <code>2+2 / 3+3 / 4+4</code> Seam-Zero <code>9+3</code> Cinema) &nbsp;·&nbsp; <b>SenseNova-Realita SM120</b> (4-GPU <code>25–26 fps</code> &amp; 8-GPU <code>33–35 fps</code> True 768p Live + 1-GPU <code>5s–60s</code>)</p>

<p align="center"><a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" height="20" /></a>&nbsp;<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg" alt="Python 3.11+" height="20" /></a>&nbsp;<a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-13.0%20%7C%20SM120-76B900.svg" alt="CUDA 13.0 SM120" height="20" /></a>&nbsp;<a href="https://huggingface.co/RunningHubAI"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg" alt="Hugging Face" height="20" /></a>&nbsp;<a href="https://modelscope.cn/organization/RunningHubAI"><img src="https://img.shields.io/badge/ModelScope-Models-624AFF.svg" alt="ModelScope" height="20" /></a></p>

<p>
  <a href="#visual-showcase">Showcase</a> ·
  <a href="#news--hardware-to-engine-selection-matrix">Engine Matrix</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#model-zoo--downloads">Model Zoo</a> ·
  <a href="#quick-start--how-to-run">Quick Start &amp; Run</a> ·
  <a href="#verified-benchmarks">Benchmarks</a> ·
  <a href="./docs/api_reference.md">API Docs</a>
</p>

</div>

---

## Visual Showcase

> Zero binary videos are committed to `.git`. Web-optimized HTML5 previews below are wired for GitHub release `user-attachments` upon first public tag; full high-bitrate masters and `2+2` / `3+3` / `4+4` side-by-side comparisons are hosted on Hugging Face and ModelScope.

<table>
  <tr>
    <td width="50%" align="center">
      <b>RH-H3 Infinite — Crimson Robe &amp; White Tiger (<code>h3-0525</code>)</b><br/>
      <sub>1× RTX 5090 · 768×1344 · 15s Seam-Zero <code>4+4</code> · <code>CUT → CONTINUE → CONTINUE</code> · 21.6 GiB</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_H3_WHITE_TIGER_4P4" width="100%" controls></video>
    </td>
    <td width="50%" align="center">
      <b>RH-H3 Infinite — 2-Ref Cross-CUT Montage &amp; Lip-Sync (<code>h3-0158</code> / <code>h3-0029</code>)</b><br/>
      <sub>1× RTX 5090 · 768p · 15s <code>4+4</code> + <code>9+3</code> MasterDirector v4.1 · Seam 0.42–1.74 ΔY (2-Ref 2.16 ΔY)</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_H3_CROSSCUT_2REF" width="100%" controls></video>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>RH-H3 Infinite — 8-GPU True 768p Real-Time Live Studio</b><br/>
      <sub>8× RTX 5090 PCIe Gen5 Switch (No NVLink) · 768×1344 · Steady <b>RTF 0.966</b> · OBS/RTMP/SRT</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_H3_8GPU_LIVE_768P" width="100%" controls></video>
    </td>
    <td width="50%" align="center">
      <b>SenseNova-Realita SM120 — 4-GPU / 8-GPU <code>25–35 fps</code> True 768p Live</b><br/>
      <sub>4× RTX 5090 (<b>25.1–26.3 fps</b>) &amp; 8× RTX 5090 (<b>32.8–35.0 fps</b>) · <code>TTFF_warm</code> 577–758 ms</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_REALITA_SM120_LIVE" width="100%" controls></video>
    </td>
  </tr>
</table>

> Full high-bitrate masters &amp; ablation comparisons: [Hugging Face Demo Gallery](https://huggingface.co/datasets/RunningHubAI/RH-H3-Infinite-Demos) · [ModelScope Mirror](https://modelscope.cn/datasets/RunningHubAI/RH-H3-Infinite-Demos)

---

## News & Hardware-to-Engine Selection Matrix

### News
- **[2026-12]** Added **Universal Single-File Blackwell SM120 NVFP4-RHT16 Checkpoints** (`rh_h3_infinite_exp4c_g080_nvfp4.safetensors`, `11.67 GiB` &amp; `sensenova_realita_v1_nvfp4.safetensors`, `11.91 GiB`): one topology-agnostic `.safetensors` file per engine runs across **`1 / 4 / 8` GPUs** via exact `[N//128, K//64, 512]` tile slicing with **zero online quantization** and **zero INT8c / LoRA / 135 GB BF16 required at inference** — cutting H3 1-GPU cold load **`6.3–6.7×`** (`17–18.1 s → 2.71 s`), H3 4-GPU boot by **`26.3 s`** (`73.0 s → 46.7 s`), and H3 8-GPU server boot by **`~40 s`** (`89.9 s → 49.7 s`), alongside the new `rh-infinite quantize` CLI.
- **[2026-12]** Released **RH-H3-Infinite v1.0.0** (Apache-2.0): unified `rh_infinite` package + **22 open-source Blackwell SM120 kernels** (`NVFP4-RHT16`, CP2 Sparse Ring DeCo-FP8, TP4/TP8 Qwen3-VL, Switch-Aware 8-GPU Parallel VAE, OpenMP Deflicker), **RH-H3 Infinite** (`8/4/1-GPU` Live + 1-GPU `2+2/3+3/4+4` Seam-Zero + True 1080p + MasterDirector v4.1), **SenseNova-Realita SM120** (`4-GPU 25–26 fps` &amp; `8-GPU 33–35 fps` Live + 1-GPU `5s–60s`), Unified Persistent Model Server (`/dev/shm` IPC), and Bilingual Demo Web Studio.

### Dual-Engine Hardware Selection Matrix (`RTX 5090 32 GiB`, Dual PCIe Gen5 Switch — No NVLink)

| GPU Tier | **RH-H3 Infinite** *(Bidirectional Full-Window)* | **SenseNova-Realita SM120** *(Causal Chunked Streaming)* |
| :--- | :--- | :--- |
| **`1× RTX 5090`** *(24–32 GiB)* | **Offline Seam-Zero Cinema (`2+2 / 3+3 / 4+4` + True 1080p)**: 5s in **`26.3–27.3 s`** (`2+2`), 15s in **`87.0–89.5 s`**, bounded **`20.5–21.6 GiB`** (`ΔVRAM = 0`, 24 GiB GPU compatible, `92.4 MB` Host RAM).<br/>**1-GPU Live**: **Buffered Streaming** (`RTF 4.56–7.45`, honest non-real-time preview/playlist streaming). | **Offline Continuous `5s–60s` Output (`1-Pass b4 + compact`)**: 15s in **`82.64 s`**, 30s in **`141.31 s`**, 60s in **`258.79 s`** (`768×1344`, `2.06×` faster than H3 1-Pass) or **`137.37 s`** (`544×960`, `10.40 fps` E2E). Constant **`28.96 GiB`** (`ΔVRAM = 0`, requires 32 GiB GPU). |
| **`4× RTX 5090`** *(Single Switch)* | **Single-Switch `TP4×CP1` Buffered / Near-Live (`768×1344`)**: **`9.92 s/w`** (`DiT 7.85 s`, `VAE 1.85 s`, **`RTF 2.33` / `10.3 fps`**), `24.84 GiB/GPU` (zero cross-switch comm; non-`<1.0` buffered streaming). | **True 768p Real-Time Live (`TP4×CP1` @ `500 W`)**: **`25.07–26.25 fps`** (`RTF 0.914–0.957`), `TTFF_warm 729–758 ms`, `≤ 21.0 GiB/GPU` full stack — **matches &amp; beats official 8-GPU `LightX2V` at half the cost!** |
| **`8× RTX 5090`** *(Dual Switch)* | **True 768p Real-Time Live (`TP4×CP2` + CP2 Sparse)**: **`RTF 0.966`** (`768×1344`), `CER 0.000`, `94+ min` drift-free `Y3` soak (`0/11` seam jumps, `0.968` BG SSIM), Persistent `0.5 s`-attach server + `4 s` Cinema reroll. | **High-Headroom True 768p Real-Time Live (`TP4×CP2` + Switch-Aware 8-GPU VAE)**: **`32.83–34.95 fps`** (`RTF 0.687–0.731`), `TTFF_warm 577–608 ms`, **9-Img multi-ref at `32.62 fps`**, uncompressed `5fwd+Dense` at `25.65 fps`. |

**When to pick which engine?**
- Pick **RH-H3 Infinite** for **one-prompt multi-shot cinema (`MasterDirector v4.1`)**, full **`9+3` multi-reference control** (12 slots @ `21.76 GiB`), **true 1080p (`1056×1920`)**, **24 GiB single-GPU compatibility**, or **bidirectional 8-GPU 768p livestreaming**.
- Pick **SenseNova-Realita SM120** for **4-GPU cost-effective true 768p real-time live (`25–26 fps`)**, **8-GPU `33–35 fps` `< 610 ms` warm-interactive live**, or **fast `15s–60s` single-GPU talking-head generation**.

---

## Architecture

RH-H3-Infinite is organized into **5 clean, strictly acyclic pillars** (`kernels/` has zero imports from `rh_infinite/`):

```mermaid
flowchart TB
    subgraph P5["5. Unified CLI & Bilingual Demo Web Studio (rh_infinite/cli.py + demo_web/)"]
        WEB["Bilingual Demo Web Studio (ZH / EN)\nLive Studio | Cinema & Single-GPU Output\nEngine Switch: RH-H3 Infinite <-> SenseNova-Realita"]
        CLI["Unified CLI (rh-infinite)\nserve | live | cinema | generate | web | quantize | build-kernels | doctor | download"]
        EGRESS["Fault-Isolated Multi-Sink Egress (common/egress/)\nNVENC H.264 + 48 kHz AAC -> MSE / OBS / RTMP / RTMPS / SRT / HLS / MP4"]
    end

    subgraph P34["3 & 4. Dual-Engine Execution & Shared Live Agent"]
        direction LR
        subgraph P3["3. RH-H3 Infinite (rh_infinite/h3_infinite/)"]
            H3_LIVE["H3 Live (8 / 4 / 1 GPU)\n- 8-GPU TP4xCP2 (768p RTF 0.966)\n- 4-GPU TP4xCP1 (Single Switch)\n- 1-GPU Buffered Streaming (24-32G)"]
            H3_1G["H3 Single-GPU & Cinema (1x RTX 5090)\n- Seam-Zero Two-Pass: 2+2 / 3+3 / 4+4 + 1080p\n- Pure-PyTorch LBH-2D Upscaler\n- MasterDirector v4.1 (9+3 + Cross-CUT 2-Ref)"]
        end
        subgraph P4["4. SenseNova-Realita SM120 (rh_infinite/realita/)"]
            R_LIVE["Realita Live (8 / 4 GPU)\n- 8-GPU TP4xCP2 + Switch-Aware VAE (32.8-35.0 fps)\n- 4-GPU TP4xCP1 + 4-GPU VAE (25.1-26.3 fps)"]
            R_1G["Realita Single-GPU Output (1x RTX 5090)\n- 1-Pass NVFP4 + b4_4fwd + DecoCompact\n- 5s / 15s / 30s / 60s (60s 768p: 258.8s; 544p: 137.4s)"]
        end
        AGENT["Shared Bilingual Live Agent (rh_infinite/agent/)\nHostPackage v2 | LiveEvolutionBrain | MobilityPlanner | RealitaAgent"]
    end

    subgraph P2["2. Unified Decoupled Model Server (rh_infinite/serve/)"]
        SRV["Persistent Model Server (/v1/* + /dev/shm Zero-Copy IPC)\n0.5s Hot Attach | DynamicCanvasManager | HandleStore | CooperativeLease\nEngineAdapter: h3 | realita (8 / 4 / 1 GPU)"]
    end

    subgraph P1["1. Shared Blackwell SM120 Kernels (kernels/ + third_party/)"]
        K_H3["H3 NVFP4 & Native CUDA (19 .so)\nNVFP4-RHT16 | TP4xCP2/CP1 | CP2 DeCo-FP8 Dense & Sparse\nTP8 Qwen3-VL | Dynamic VAE | OpenMP CPU Deflicker"]
        K_R["Realita & Qwen TP4 CUDA (3 .so)\nlibrealita_nvfp4.so | librealita_fused_ops.so | libqwen_tp4_ops.so"]
        K_TP["third_party/deco_attention (Apache-2.0)\nNVIDIA TensorRT-LLM SM120 CuTe-DSL Primitives"]
    end

    WEB --> AGENT
    CLI --> H3_LIVE & H3_1G & R_LIVE & R_1G
    AGENT --> H3_LIVE & R_LIVE
    H3_LIVE & R_LIVE --> EGRESS
    H3_LIVE & H3_1G & R_LIVE & R_1G --> SRV
    SRV --> K_H3 & K_R & K_TP
    H3_1G -. "Direct 1-GPU (--backend 1gpu)" .-> K_H3
    R_1G -. "Direct 1-GPU (--gpus 1)" .-> K_R
```

Deep dive: [docs/architecture.md](./docs/architecture.md) · [kernels/README.md](./kernels/README.md)

---

## Model Zoo & Downloads

Base model weights are **not** bundled in this repository and remain under their respective upstream model licenses (see [License & Third-Party Notices](#license--third-party-notices)). Every path below maps **1:1** to [`.env.example`](./.env.example).

> **Universal Single-File NVFP4 Advantage (Disk Space ~85 GB Total for Both Engines!)**: Simply download the **two universal single-file NVFP4 checkpoints** (`11.67 GiB` + `11.91 GiB`) plus the shared **MiniMax-H3** VAE/Qwen3-VL backbone and **LBH-2D** upscaler. Each single `.safetensors` file natively powers **`1 / 4 / 8` GPUs** with zero online quantization — **no 20 GB INT8c, no 1.4 GB LoRA, no legacy 6-file TP4 shards, and no 135 GB Realita BF16 download required at inference!**

| Component | Role / Precision &amp; Exact Size | `.env.example` Var &amp; Default Path | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **★ RH-H3 Infinite Single-File NVFP4** | **Universal `1/4/8`-GPU NVFP4-RHT16** (`exp4c_g080` LoRA merged, `932` tensors, **`11.67 GiB`** / `12.53 GB`, SHA-256 `26f50280…`) | `H3_NVFP4_PATH`<br/>`./models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors` | [RunningHubAI/RH-H3-Infinite-Weights](https://huggingface.co/RunningHubAI/RH-H3-Infinite-Weights) | [RunningHubAI/RH-H3-Infinite-Weights](https://modelscope.cn/models/RunningHubAI/RH-H3-Infinite-Weights) |
| **★ SenseNova-Realita Single-File NVFP4** | **Universal `1/4/8`-GPU NVFP4-RHT16** (embedded `config.json` + `adaln_b4`/`std`, `844` tensors, **`11.91 GiB`** / `12.79 GB`, SHA-256 `fd7891f5…`) | `REALITA_NVFP4_PATH`<br/>`./models/sensenova_realita_v1_nvfp4.safetensors` | [RunningHubAI/RH-H3-Infinite-Weights](https://huggingface.co/RunningHubAI/RH-H3-Infinite-Weights) | [RunningHubAI/RH-H3-Infinite-Weights](https://modelscope.cn/models/RunningHubAI/RH-H3-Infinite-Weights) |
| **MiniMax-H3 Shared Backbone** | Shared `vae/`, `audio_vae/`, `text_encoder/` (Qwen3-VL-32B), `tokenizer/`, `processor/` (used by both engines) | `H3_MODEL_DIR`<br/>`./models/MiniMax-H3` | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | [MiniMaxAI/MiniMax-H3](https://modelscope.cn/models/MiniMaxAI/MiniMax-H3) |
| **LBH-2D Upscaler** | Pure-PyTorch 2D spatial latent upscaler for Seam-Zero `2+2`/`3+3`/`4+4` &amp; direct 1080p | `H3_UPSCALER_PATH`<br/>`./models/lbh_upscaler_2d.safetensors` | [RunningHubAI/RH-H3-Infinite-Weights](https://huggingface.co/RunningHubAI/RH-H3-Infinite-Weights) | [RunningHubAI/RH-H3-Infinite-Weights](https://modelscope.cn/models/RunningHubAI/RH-H3-Infinite-Weights) |
| **Realita Qwen3-VL PP4 NVFP4** *(optional)* | Pre-quantized 4-GPU Qwen3-VL shards for ultra-low-latency Realita Live (leave unset to fall back to `H3_MODEL_DIR/text_encoder`) | `REALITA_QWEN_NVFP4_DIR`<br/>*(optional)* | Generated via `python -m rh_infinite.realita.core.quantize qwen-pp4` | Generated via `python -m rh_infinite.realita.core.quantize qwen-pp4` |
| **Starter &amp; 7-Host Assets** | Chloe EN + Xiaoman ZH starter assets bundled in [`examples/assets/`](./examples/assets/) (`< 1 MB`); full 7-host studio pack optional | `examples/assets/` *(bundled)* | [RunningHubAI/rh-h3-infinite-assets](https://huggingface.co/datasets/RunningHubAI/RH-H3-Infinite-Assets) | [RunningHubAI/rh-h3-infinite-assets](https://modelscope.cn/datasets/RunningHubAI/RH-H3-Infinite-Assets) |
| *Legacy / Export-Only Sources* *(optional)* | `H3_INT8C_DIR`, `H3_LORA_PATH`, `REALITA_MODEL_DIR` (`SenseTime/SenseNova-Realita-V1.0`), `REALITA_NVFP4_DIR` — **NOT needed at inference**; only needed to re-export via `rh-infinite quantize` | Leave blank in `.env` | [MiniMax-H3-INT8c](https://huggingface.co/RunningHubAI/rh-minimax-h3-hybrid-fl2va-ref2va-b25-49-int8-r-unet) · [exp4c_g080](https://huggingface.co/RunningHubAI/rh-h3-infinite-exp4c-g080) · [Realita V1.0](https://huggingface.co/SenseTime/SenseNova-Realita-V1.0) | [MiniMax-H3-INT8c](https://modelscope.cn/models/RunningHubAI/rh-minimax-h3-hybrid-unet) · [exp4c_g080](https://modelscope.cn/models/RunningHubAI/rh-h3-infinite-exp4c-g080) · [Realita V1.0](https://modelscope.cn/models/SenseTime/SenseNova-Realita-V1.0) |

<details>
<summary><b>Download Commands (Hugging Face / ModelScope) &amp; Self-Export via <code>rh-infinite quantize</code></b></summary>

```bash
# Recommended: Download ONLY the universal single-file NVFP4 checkpoints + shared MiniMax-H3 VAE/Qwen + LBH-2D
rh-infinite download --target h3-fp4 --source hf
rh-infinite download --target realita-fp4 --source hf
rh-infinite download --target h3 --source hf
rh-infinite download --target upscaler --source hf

# Optional: full 7-host studio portrait & voice pack (Chloe EN & Xiaoman ZH are already bundled!)
rh-infinite download --target assets --source hf

# Optional: Reproduce the exact universal single-file NVFP4 checkpoints yourself from upstream sources
rh-infinite quantize --engine h3 \
  --int8c-path ./models/MiniMax-H3-INT8c \
  --lora-dir ./checkpoints/release_v1 \
  --model-root ./models/MiniMax-H3 \
  --output ./models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors

rh-infinite quantize --engine realita \
  --bf16-dir ./models/SenseNova-Realita/transformer_realita \
  --output ./models/sensenova_realita_v1_nvfp4.safetensors
```
</details>

---

## Quick Start & How to Run

### Prerequisites
- **Hardware**: `1× NVIDIA RTX 5090` (32 GiB, Blackwell `sm_120`) for single-GPU Cinema / `5s–60s` output; `4×` or `8× RTX 5090` on a **PCIe Gen5 Switch** node (PCIe ACS disabled — see [docs/h3_live_and_cinema.md](./docs/h3_live_and_cinema.md)) for true 768p real-time live streaming.
- **Software**: Linux x86_64, **CUDA Toolkit 13.0+** (`nvcc` with `-arch=sm_120`), Python **3.11+**, `g++` (C++17 + OpenMP), and `ffmpeg` (`h264_nvenc`, `aac`, `flv`, `mpegts`).

### 1. Install, Build Kernels & Download Single-File Weights (One-Time Setup)

```bash
# Step 1: Clone & install PyTorch (+cu130), pinned diffusers, and rh-h3-infinite
git clone https://github.com/RunningHubAI/RH-H3-Infinite.git
cd RH-H3-Infinite
pip install "torch>=2.10.0" "torchvision" --index-url https://download.pytorch.org/whl/cu130
pip install "diffusers==0.42.0"
pip install -e ".[blackwell,realita]"
cp .env.example .env

# Step 2: Compile all 22 SM120 kernels once (~10 s, dynamic geometry — never recompile!)
CUDA_HOME=/usr/local/cuda-13.0 CUDA_ARCH=sm_120 make kernels

# Step 3: Download universal single-file NVFP4 checkpoints + shared VAE/Qwen + LBH-2D
#         (Use `--source modelscope` inside Mainland China)
rh-infinite download --target h3-fp4 --source hf
rh-infinite download --target realita-fp4 --source hf
rh-infinite download --target h3 --source hf
rh-infinite download --target upscaler --source hf

# Step 4: Verify GPUs, 22 .so kernels, and single-file FP4 weights
rh-infinite doctor --strict
```

### 2. Quick Launch Cheat Sheet (Pick by GPU & Task)

| Hardware | Goal | Command |
| :---: | :--- | :--- |
| **`1× 5090`** | **H3 Cinema Smoke** *(zero API key, `2+2`)* | `CUDA_VISIBLE_DEVICES=0 rh-infinite cinema --backend 1gpu --tier 2+2 --storyboard examples/prompts/cinema_tiger.json --no-vlm-guard` |
| **`1× 5090`** | **H3 One-Prompt Cinema** *(`2+2 / 3+3 / 4+4`)* | `CUDA_VISIBLE_DEVICES=0 rh-infinite cinema --backend 1gpu --tier 4+4 --prompt "Your story..." --duration 15 --aspect 768p_9x16` |
| **`1× 5090`** | **Realita `5s–60s` Output** *(1-line demo)* | `CUDA_VISIBLE_DEVICES=0 rh-infinite generate --engine realita --duration 15 --res 768x1344` |
| **`4× 5090`** | **Realita True 768p Live** *(`25–26 fps`)* | `CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine realita --gpus 4 --host-id chloe_neon_en_female --profile 768p_9x16_rt` |
| **`8× 5090`** | **Realita High-FPS Live** *(`33–35 fps`)* | `rh-infinite live --engine realita --gpus 8 --host-id chloe_neon_en_female --profile 768p_9x16_rt` |
| **`8× 5090`** | **H3 True 768p Live** *(`RTF 0.966`, decoupled)* | Terminal 1: `rh-infinite serve --engine h3 --gpus 8` · Terminal 2: `rh-infinite live --engine h3 --gpus 8` |
| **Any GPU** | **Bilingual Demo Web Studio** *(`:8000`)* | `rh-infinite web --host 0.0.0.0 --port 8000` *(auto-attaches to live stream in `./outputs/live_studio`)* |

---

### 3. Run Recipes by Scenario

#### A. RH-H3 Infinite — Single-GPU Output (`1× RTX 5090`: `2+2 / 3+3 / 4+4` & `5s–60s`)

```bash
# 1. Zero-API-Key instant smoke test (uses bundled storyboard JSON, ~2.7 s cold load, <24 GiB VRAM)
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu --tier 2+2 \
  --storyboard examples/prompts/cinema_tiger.json --no-vlm-guard \
  --out-dir ./outputs/tiger_smoke

# 2. One-Prompt Multi-Shot Cinema (set H3_LLM_API_KEY in `.env`; choose --tier 2+2 | 3+3 | 4+4)
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu --tier 4+4 \
  --prompt "A lone traveler in a crimson cloak walks through a snowy bamboo forest beside a white tiger" \
  --duration 15 --aspect 768p_9x16 \
  --out-dir ./outputs/my_cinema

# 3. Direct 1-Pass Continuous Rollout (5s / 15s / 30s / 60s, constant 21.6 GiB VRAM)
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine h3 --duration 15 --res 768x1344 \
  --ref-image examples/assets/chloe_neon_en_768x1344.jpg \
  --ref-audio examples/assets/chloe_en.wav \
  --prompt "A charismatic host smiles warmly on a rainy neon street" \
  --out ./outputs/h3_15s.mp4
```

#### B. RH-H3 Infinite — Live Studio (`8 / 4 / 1` GPU)

- **8-GPU True 768p Real-Time Live (`RTF 0.966`) — Recommended Decoupled Mode** *(keeps weights hot in VRAM so Live / Web / Cinema reconnect in `0.5 s`)*:

```bash
# Terminal 1 — Start persistent 8-GPU model server ONCE (~49.7 s load with H3_NVFP4_PATH)
rh-infinite serve --engine h3 --gpus 8 --port 7870

# Terminal 2 — Launch live broadcast driver (connects to Terminal 1 in 0.5 s)
rh-infinite live --engine h3 --gpus 8 --host-id chloe_neon_en_female --profile 768p_9x16_rt

# Terminal 3 — Open Bilingual Demo Web Studio -> http://localhost:8000
rh-infinite web --engine h3 --gpus 8 --host 0.0.0.0 --port 8000
```

> Prefer a single process without `serve`? Add `--direct`: `rh-infinite live --engine h3 --gpus 8 --direct --host-id chloe_neon_en_female --profile 768p_9x16_rt`.

- **4-GPU Single-Switch (`TP4×CP1`) & 1-GPU Buffered Streaming** *(single command, runs directly in-process)*:

```bash
# 4-GPU Single-Switch Buffered / Near-Live (GPUs 0-3, RTF 2.33 @ 768x1344)
CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine h3 --gpus 4 \
  --host-id chloe_neon_en_female --profile 768p_9x16_rt

# 1-GPU Buffered Streaming (24-32 GiB GPU, preview / pre-buffered playlist)
CUDA_VISIBLE_DEVICES=0 rh-infinite live --engine h3 --gpus 1 \
  --host-id chloe_neon_en_female --profile 640p_9x16_rt
```

#### C. SenseNova-Realita SM120 — Real-Time Live (`4 / 8` GPU) & Single-GPU (`1× 5090`)

> `rh-infinite live --engine realita` loads `RealitaLiveDriver` directly on the target GPUs — **one command, no `serve` process needed** (do not launch `serve --engine realita` on the same GPUs at the same time).

```bash
# 1. 4-GPU True 768p Real-Time Live (25.1-26.3 fps @ 500 W — beats official 8-GPU baseline!)
CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine realita --gpus 4 \
  --host-id chloe_neon_en_female --profile 768p_9x16_rt --task-mode RefA2VA

# 2. 8-GPU High-Headroom Live (32.8-35.0 fps + Switch-Aware 8-GPU Parallel VAE)
rh-infinite live --engine realita --gpus 8 \
  --host-id chloe_neon_en_female --profile 768p_9x16_rt --task-mode RefA2VA

# Optional Terminal 2 (for either 4-GPU or 8-GPU Realita Live): open Web UI -> http://localhost:8000
rh-infinite web --engine realita --gpus 4 --host 0.0.0.0 --port 8000

# 3. 1-GPU Continuous Output (5s / 15s / 30s / 60s — zero 135 GB BF16 needed!)
#    Quick run (auto-loads bundled examples/prompts/realita_demo.json):
CUDA_VISIBLE_DEVICES=0 rh-infinite generate --engine realita --duration 15 --res 768x1344
#    Custom reference image + voice + prompt (--mode ref2va | refa2v | refa2va):
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine realita --duration 15 --res 768x1344 --mode refa2va \
  --ref-image examples/assets/chloe_neon_en_768x1344.jpg \
  --ref-audio examples/assets/chloe_en.wav \
  --prompt "A charismatic host smiles warmly on a rainy neon street and welcomes viewers" \
  --out ./outputs/realita_15s.mp4
```

#### D. Unified Demo Web Studio & Standalone API Server (`/v1/*`)

- **Demo Web Studio (`rh-infinite web --host 0.0.0.0 --port 8000`)**: Opens the bilingual (EN ⇄ 中文) Live Studio, Cinema (`2+2/3+3/4+4`), and Realita Single-GPU UI at `http://<server-ip>:8000`. Automatically shares `./outputs/live_studio` with `rh-infinite live` (zero extra flags) and supports OBS/VLC pull (`http://<server-ip>:8000/api/v1/stream.mp4`) plus hot-push RTMP/SRT/HLS.
- **Standalone Persistent Model Server (`rh-infinite serve --engine h3|realita --gpus 8|4|1 --port 7870`)**: Exposes `/v1/*` HTTP + POSIX `/dev/shm` zero-copy IPC for custom pipelines and programmatic clients — see [`docs/api_reference.md`](./docs/api_reference.md).

---

## Verified Benchmarks

All figures measured directly on **NVIDIA RTX 5090 (32 GiB, `sm_120`, dual PCIe Gen5 Switch, no NVLink, CUDA 13.0)**. Full ablation tables and reproduction commands live in [`docs/benchmarks.md`](./docs/benchmarks.md).

### 1. Multi-GPU Real-Time Live Streaming (8-GPU & 4-GPU)

| Engine &amp; Configuration | GPUs (Power) | Resolution &amp; Mode | DiT | VAE | Steady Throughput / RTF | `TTFF_warm` / Stability | Peak VRAM / GPU |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| Official `LightX2V` *(baseline)* | `8× 5090` | `768p` (`Ref2VA/A2V/A2VA`) | — | — | `24.78–25.34 fps` (`0.95–0.97`) | — | — |
| **SenseNova-Realita SM120 (`TP4×CP2`)** | **`8× 5090` (`500 W`)** | **`768×1344` (`Ref2VA/A2V/A2VA`)** | `419.8–420.3 ms` | `66.5–97.5 ms` | **`32.83–34.95 fps` (`0.687–0.731`)** | **`577–608 ms`** · 9-Img `32.62 fps` | `15.69–18.16 GiB` |
| **SenseNova-Realita SM120 (`TP4×CP1`)** | **`4× 5090` (`500 W`)** | **`768×1344` (`Ref2VA/A2V/A2VA`)** | `517.1–524.3 ms` | `130.5–153.8 ms` | **`25.07–26.25 fps` (`0.914–0.957`)** | **`729–758 ms`** *(beats 8-GPU baseline!)* | `15.61 GiB` *(full `21.00`)* |
| **RH-H3 Infinite (`TP4×CP2` Sparse)** | **`8× 5090` (`500 W`)** | **`768×1344`** (4-NFE Full Bidir.) | `3.056 s/w` | `1.027 s/w` | **`4.138 s/w` (`RTF 0.966`)** | `7.74 s` click-to-air · **`CER 0.000`** | `25.87 GiB` |
| **RH-H3 Infinite (`TP4×CP2` Y3 Dense)** | **`8× 5090` (`500 W`)** | **`768×1024`** (3:4 Portrait) | `3.354 s/w` | `0.762 s/w` | **`4.116 s/w` (`RTF 0.969`)** | **`0/11` jumps**, `0.968` BG SSIM, `94+ min` | `16.98 GiB` |
| RH-H3 Infinite (`TP4×CP1`) | `4× 5090` | `768×1344` (Single Switch) | `7.85 s/w` | `1.85 s/w` | `9.92 s/w` (`RTF 2.33` · `10.3 fps`) | Buffered / near-live (`Qwen 0.11 s`) | `24.84 GiB` |

### 2. Single-GPU (`1× RTX 5090 @ 450 W`) Two-Pass (`2+2 / 3+3 / 4+4` + 1080p) & `5s–60s` Continuous Output

| Engine &amp; Mode | Resolution | Duration | DiT (+Up) | VAE | **Total E2E** | DiT Peak VRAM (`ΔVRAM`) | Notes / Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **RH-H3 Infinite `2+2`** (`LBH-2D`) | `768×1344` | `5 s` (`119f`) | `21.20 s` | `6.07 s` | **`27.27 s`** (`-31.3%` DiT) | **`20.76 GiB`** | `SFace 0.8762` · **`CER 0.0000`** |
| **RH-H3 Infinite `3+3`** (`LBH-2D`) | `768×1344` | `5 s` (`119f`) | `31.87 s` | `6.08 s` | **`37.95 s`** (`-32.2%` vs 6-NFE) | **`20.76 GiB`** | `SFace 0.8668` · `Lap 41.1` · **`CER 0.0000`** |
| **RH-H3 Infinite `4+4`** (`Fix A+B`, 6-case) | `768×1344` / `1344×768` | `15 s` (`3×5 s`) | `119.9–142.4 s` | `18.5–19.0 s` | **`138.8–161.4 s`** | **`20.5–21.6 GiB`** | Seam Max **`0.42–1.74 ΔY`** · `DoG 1.53–3.04` · `0` flashes |
| **RH-H3 Infinite `2+2` + Agent** | `768p` (8-case) | `15 s` (`360f`) | `68.0 s` | `18.8 s` | **`87.0 s`** *(incl. `0.25 s` swap)* | **`21.38 GiB`** | `SFace 0.382` (`0.659` max) · **`WER 0.0000`** |
| **RH-H3 Infinite `3+3` Direct 1080p** | **`1056×1920`** | `5 s` (`119f`) | `88.06 s` | `28.20 s` | **`116.26 s`** (`-35.3%` vs 6-NFE) | **`28.44 GiB`** | Native 1080p direct output · `CER 0.0000` |
| **RH-H3 Infinite `1-Pass` Rollout** | `768×1344` | `5 / 15 / 30 / 60 s` | `30.6 → 459.5 s` | `6.1 → 74.4 s` | `36.9 / 127.0 / 263.7 / 534.2 s` | **`21.60 GiB` (`Δ=0`)** | 24 GiB GPU ready · **`92.4 MB` Host RAM** |
| **SenseNova-Realita SM120 `1-Pass`** | `768×1344` | `5 / 15 / 30 / 60 s` | `39.7 → 212.5 s` | `3.8 → 46.0 s` | `43.8 /` **`82.6 / 141.3 / 258.8 s`** | `28.96 GiB` (`Δ=0`) | **`2.06×` faster @ 60 s** (`16.47 GiB` Host RAM) |
| **SenseNova-Realita SM120 `1-Pass`** | `544×960` | `5 / 15 / 30 / 60 s` | `19.3 → 99.7 s` | `3.1 → 37.5 s` | `22.6 / 43.3 / 74.5 /` **`137.4 s`** | `28.77 GiB` (`Δ=0`) | **`10.40 fps` E2E** (2.29 min for 60 s!) |

### 3. Universal Single-File NVFP4-RHT16 Cold-Load & Strict-Isolation Verification

Measured from a clean isolated install with **ONLY** the two single-file NVFP4 checkpoints (`rh_h3_infinite_exp4c_g080_nvfp4.safetensors` `11.67 GiB` &amp; `sensenova_realita_v1_nvfp4.safetensors` `11.91 GiB`) + shared `H3_MODEL_DIR` VAE/Qwen + `H3_UPSCALER_PATH` (**zero** INT8c, LoRA, 135 GB BF16, or legacy 6-file shards):

| Engine &amp; Isolated Mode | GPUs | Single-FP4 DiT Load | Total Boot (vs. Legacy) | Steady Performance | Peak VRAM / GPU |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **RH-H3 Infinite `2+2` Cinema** (`768×1344`) | `1× 5090` | **`2.71 s`** *(base `12.20 GiB`)* | **`6.3–6.7×` faster** *(vs. `17–18.1 s`)* | DiT `31.71 s` (`LBH-2D 464 ms`), VAE `9.29 s` | **`20.12 GiB`** (`< 24 GiB`) |
| **RH-H3 Infinite `TP4×CP1` Live** (`768×1344`) | `4× 5090` | **`2.92 s`** (`0.79 s + 2.13 s`) | **`46.7 s`** *(vs. `73.0 s`, **`-26.3 s`**)* | DiT `7.85 s`, VAE `1.86 s`, E2E `9.94 s` (`RTF 2.34`) | `23.73 GiB` |
| **RH-H3 Infinite `serve` (`TP4×CP2`)** (`768×1344`) | `8× 5090` | **`5.44 s`** (`0.81 s + 4.63 s`) | **`49.7 s`** *(vs. `89.9 s`, **`1.8×` faster**)* | W1 `/dev/shm` IPC `36 ms`, DiT `3.07 s` | `15.45–17.20 GiB` |
| **SenseNova-Realita `1-GPU`** (`544×960` 5 s) | `1× 5090` | **`2.38 s`** *(base `10.16 GiB`)* | Zero 135 GB BF16 *(Qwen fallback `0.94 s`)* | DiT `31.20 s`, VAE `11.35 s`, E2E `42.98 s` | `28.85 GiB` |
| **SenseNova-Realita `TP4×CP1` Live** (`640×1152`) | `4× 5090` | **`2.94 s`** (`4.9 GiB/GPU`) | **`41.65 s`** total stack | DiT `420.5 ms`, VAE `131.0 ms`, **`30.82 fps`** (`RTF 0.753`) | `18.04–19.87 GiB` |
| **SenseNova-Realita `TP4×CP2` Live** (`768×1344`) | `8× 5090` | **`4.38 s`** (`4.9 GiB/GPU`) | **`55.06 s`** total stack | 8-GPU Switch-Aware VAE `79.6–108.4 ms`, **`24.69 fps`** (`27.6` peak) | `17.64–23.14 GiB` |

---

## Repository Layout & Documentation

```text
RH-H3-Infinite/
├── .github/                  # CI workflow (ruff + CPU pytest + 0-skip hygiene), Issue/PR templates, SECURITY
├── kernels/                  # Pillar 1: 22 SM120 CUDA/Triton/CuTe-DSL/OpenMP kernels (0 upward imports)
├── third_party/              # Vendored NVIDIA TensorRT-LLM deco_attention (Apache-2.0 LICENSE included)
├── rh_infinite/              # Single installable Python package (`rh-infinite` CLI)
│   ├── common/               #   env_loader, kernel_loader, 3-tier config, physics, multi-sink egress
│   ├── serve/                #   Pillar 2: Persistent model server, /dev/shm IPC, HandleStore, Lease, adapters
│   ├── h3_infinite/          #   Pillar 3: H3 core, 8/4/1-GPU live, 1-GPU 2+2/3+3/4+4 + LBH-2D, MasterDirector v4.1
│   ├── realita/              #   Pillar 4: Realita core, Switch-Aware 4/8-GPU VAE, quantizer, 8/4-GPU live, 1-GPU runner
│   ├── agent/                #   Shared bilingual host-agnostic LiveEvolutionBrain & RealitaAgent
│   └── demo_web/             #   Pillar 5: Zero-CDN bilingual FastAPI + SPA Studio (Live + Cinema + Realita)
├── configs/                  # Default runtime YAML, per-engine YAMLs, 5 aspect profiles, 7 lightweight host YAMLs
├── skills/                   # Official MiniMax-H3 style skills (8 cinema genres + rules)
├── examples/                 # Compact starter assets (<1 MB total) + zero-API-key storyboard & Realita demos
├── docs/                     # Deep technical guides (linked below)
└── tests/                    # Pure-CPU CI unit tests + 0-SKIP open-source hygiene & DAG gate
```

- [System Architecture &amp; Dual-Engine Pareto Boundary](./docs/architecture.md)
- [RH-H3 Infinite Guide: 8/4/1-GPU Live, PCIe ACS Tuning &amp; Single-GPU Cinema](./docs/h3_live_and_cinema.md)
- [SenseNova-Realita SM120 Guide: 8/4-GPU Live, 1-GPU 5s–60s &amp; NVFP4 Quantization](./docs/realita_sm120.md)
- [Verified Reproducible Benchmarks (Suites 1–8)](./docs/benchmarks.md)
- [API Reference (`/v1/*` Model Server &amp; `/api/v1/*` Demo Web Studio)](./docs/api_reference.md)

---

## Roadmap

- [x] **v1.0.0**: Unified 5-pillar package (`rh_infinite`), 22 open-source SM120 kernels (`NVFP4-RHT16`, CP2 Sparse DeCo-FP8, Switch-Aware 8-GPU VAE, OpenMP Deflicker), RH-H3 Infinite (`8/4/1-GPU` Live + 1-GPU Seam-Zero `2+2/3+3/4+4` + True 1080p + MasterDirector v4.1), SenseNova-Realita SM120 (`4/8-GPU` `25–35 fps` Live + 1-GPU `5s–60s`), Persistent Model Server, and Bilingual Demo Web Studio.
- [ ] Prebuilt Linux `sm_120` binary wheels (`pip install rh-h3-infinite`) and official CUDA 13.0 Docker images.
- [ ] Two-Pass `2+2 / 3+3 / 4+4` + `LBH-2D` execution directly on the 8-GPU Persistent Model Server (`--backend serve`).
- [ ] Realita Agent `<d>[Language] ...</d>` direct speech-tag passthrough and multi-GPU Cinema orchestration.
- [ ] ComfyUI custom nodes and native Diffusers pipeline integration.

---

## Citation

If you use **RH-H3-Infinite** or its SM120 kernel suite in your research or production systems, please cite:

```bibtex
@article{runninghub2026rhh3infinite,
  title   = {RH-H3 Infinite: Breaking the Horizon and Hardware Walls for 33B Unified Audio-Video Foundation Models},
  author  = {RunningHub AI Research Team},
  year    = {2026},
  url     = {https://github.com/RunningHubAI/RH-H3-Infinite}
}
```

---

## License & Third-Party Notices

- **Code &amp; Custom SM120 Kernels (`rh_infinite/`, `kernels/`, `configs/`, `examples/`, `docs/`)**: Released under the **[Apache License 2.0](./LICENSE)**.
- **Vendored NVIDIA TensorRT-LLM `deco_attention`**: Located in `third_party/deco_attention/`, licensed under the **[Apache License 2.0](./third_party/deco_attention/LICENSE)** (Copyright NVIDIA Corporation &amp; Affiliates).
- **Upstream Foundation Model Weights (Separate Licenses)**: Neither **MiniMax-H3** checkpoints nor **SenseNova-Realita V1.0** weights are distributed in this repository. Download them separately and comply with their respective upstream model licenses.

See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for complete attributions.

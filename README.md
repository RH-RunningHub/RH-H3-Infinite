<div align="right">
  <b>English</b> | <a href="./README_ZH.md">简体中文</a>
</div>

<div align="center">

<p align="center"><a href="https://www.runninghub.ai"><img src="./docs/assets/runninghub_logo.png" alt="RunningHub" width="260" height="58" /></a></p>

<h1>RH-H3-Infinite</h1>

<p><b>Full-Stack Acceleration &amp; Streaming Platform Built for NVIDIA RTX 5090 (PCIe Gen5 Switch, No NVLink) — Real-Time Interactive Audio-Video Livestreaming &amp; Single-GPU Long-Video Cinema</b></p>

<p><b>RH-H3 Infinite</b> (8× 5090 Switch True 768p Real-Time Live &nbsp;·&nbsp; 1× 5090 Offline Long-Form &amp; True-1080p Two-Pass Cinema &nbsp;·&nbsp; 9-Img + 3-Vid Multi-Ref Director Agent)<br/><b>Compatible &amp; Accelerated: <code>SenseNova-Realita</code></b> (4× 5090 <code>25–26 fps</code> &amp; 8× 5090 <code>33–35 fps</code> True 768p Real-Time Live &nbsp;·&nbsp; 1× 5090 <code>5s–60s</code> Offline Generation)</p>

<p align="center"><a href="https://arxiv.org/abs/2612.24571"><img src="https://img.shields.io/badge/arXiv-2612.24571-b31b1b.svg" alt="arXiv:2612.24571" height="20" /></a>&nbsp;<a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" height="20" /></a>&nbsp;<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg" alt="Python 3.11+" height="20" /></a>&nbsp;<a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/RTX%205090-PCIe%20Gen5%20Switch-76B900.svg" alt="RTX 5090 PCIe Gen5 Switch" height="20" /></a>&nbsp;<a href="https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-FFD21E.svg" alt="Hugging Face Weights" height="20" /></a>&nbsp;<a href="https://modelscope.cn/organization/RunningHubAI"><img src="https://img.shields.io/badge/ModelScope-Models-624AFF.svg" alt="ModelScope" height="20" /></a></p>

<p>
  <a href="https://arxiv.org/abs/2612.24571">Paper (arXiv)</a> ·
  <a href="#visual-showcase">Showcase</a> ·
  <a href="#news--hardware-to-engine-selection-matrix">Engine Matrix</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#model-zoo--downloads">Model Zoo</a> ·
  <a href="#quick-start--how-to-run">Quick Start &amp; Run</a> ·
  <a href="#verified-benchmarks">Benchmarks</a> ·
  <a href="./docs/api_reference.md">API Docs</a> ·
  <a href="#contributors">Contributors</a>
</p>

</div>

---

## Why RH-H3-Infinite?

33B-class **native unified audio-video** foundation models (`MiniMax-H3`) synthesize micro-expressions, lighting physics, ambient soundscapes, and bilingual lip-synced speech in a single joint forward pass — a generational leap beyond legacy TTS + lip-pasting avatars. Yet real-world deployment has been blocked by **two walls**: the **15-second horizon wall** (seam jumps, periodic flicker, identity drift, dialogue repetition, and acoustic noise blow-up under rollout) and the **datacenter NVLink / VRAM wall**.

**RH-H3-Infinite** breaks both walls on consumer **NVIDIA RTX 5090 GPUs without NVLink** — combining 22 custom bare-metal CUDA/Triton/CuTe kernels, 4-NFE self-forcing sliding-window distillation, bounded-memory single-GPU True-1080p cinema, autonomous multi-shot agent planning, and **native compatibility &amp; acceleration for the open-source causal streaming model `SenseNova-Realita`**:

- **First True `1:1` Real-Time `768p` Streaming of a 33B Bidirectional DiT Without NVLink**: On `8× RTX 5090` over **dual PCIe Gen5 Switches**, fused `NVFP4-RHT16` rotation-quantization (**`4.69×`** lower quant overhead, **`+3.72 dB`** PSNR over plain FP4) + mask-driven `TP4×CP2` sparse ring (**`-66.81%`** cross-switch bytes) + `DeCo-FP8` sustains **continuous 10-minute (`600.17 s`) `768×1344` stereo output in `596.1 s` (`RTF 0.966–0.993`)** and **`94+ min`** drift-free `Y3` streaming (`0/11` seam jumps, **`0.00%` EN WER**).
- **Single-GPU Infinite Offline Cinema &amp; Direct True-1080p (`24 GiB` Compatible)**: Squeezes a `90+ GiB` pipeline onto **one consumer GPU** via `Curve-AdaLN` (**`335×`** modulation compression, `24.23 GiB → 74 MiB`) and `0.25 s` pinned staging. Fixed-config `768p` rollouts (`5 s → 60 s+`) stay duration-invariant at **`20.5–21.6 GiB`** (`< 100 MB` host RAM, runnable on 24 GiB cards for offline long-form creation), Two-Pass `2+2 / 3+3` cuts single-GPU DiT time by **`31%+`** (`5 s` in **`27.3 s`**), and a single `32 GiB` RTX 5090 directly renders **native True-1080p (`1056×1920`)** audiovisual cinema (`28.44 GiB`).
- **Native Compatibility with `SenseNova-Realita` — `768p` Real-Time on Half the GPUs**: Drop-in support accelerates `SenseNova-Realita` to **true `768p` real-time across all 6 modes on just `4× RTX 5090` (`25.1–26.3 fps`, `25.68 fps` sustained over 884 chunks — matching &amp; beating the official 8-GPU `LightX2V` baseline at 50% hardware cost)**, scales to **`32.8–35.0 fps` on `8× RTX 5090`** (`< 610 ms` warm TTFF), and speeds up 1-GPU 60 s offline generation by **`2.06×`**.
- **Autonomous `MasterDirector` Cinema Agent &amp; `9+3` Reference Budgeter**: One sentence drives full multi-shot `CUT / CONTINUE` window planning with zero-asset face/voice locking — boosting multi-shot character identity (`SFace`) by **`+31.6%`** with **zero cross-window dialogue repetition** on a 56-video benchmark, while adaptive `9-image + 3-video + 3-audio` budgeting **halves full-load denoising time (`-52.0%`, `79.6 s → 38.2 s`)** and saves **`5.33 GiB` VRAM**.
- **One `~12 GB` Universal Single-File Checkpoint for `1 / 4 / 8` GPUs**: Topology-agnostic `.safetensors` weights run out of the box with zero online quantization and zero 135 GB BF16 / INT8c / LoRA downloads at inference (**`6.3–6.7×`** faster 1-GPU cold boot in **`2.71 s`**).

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
      <sub>1× RTX 5090 · 768p · 15s Two-Pass (<code>4+4</code> steps) + Multi-Ref (<code>9-Img + 3-Vid</code>) MasterDirector v4.1 · Seam 0.42–1.74 ΔY (2-Ref 2.16 ΔY)</sub><br/>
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
      <b>Compatible &amp; Accelerated: SenseNova-Realita — 4/8-GPU <code>25–35 fps</code> True 768p Live</b><br/>
      <sub>4× RTX 5090 (<b>25.1–26.3 fps</b>) &amp; 8× RTX 5090 (<b>32.8–35.0 fps</b>) · <code>TTFF_warm</code> 577–758 ms</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_REALITA_SM120_LIVE" width="100%" controls></video>
    </td>
  </tr>
</table>

> Full high-bitrate masters &amp; ablation comparisons: [Hugging Face Demo Gallery](https://huggingface.co/datasets/RunningHub-Official/RH-H3-Infinite-Demos) · [ModelScope Mirror](https://modelscope.cn/datasets/RunningHubAI/RH-H3-Infinite-Demos)

---

## News & Hardware-to-Engine Selection Matrix

### News
- **[2026-12]** Published our 36-page technical paper on arXiv: **[RH-H3 Infinite: Real-Time and Long-Horizon Audiovisual Generation with a 33B Diffusion Transformer](https://arxiv.org/abs/2612.24571)** ([PDF](https://arxiv.org/pdf/2612.24571)).
- **[2026-12]** Published **Universal Single-File RTX 5090 NVFP4-RHT16 Checkpoints** on Hugging Face: **[RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights)** (`rh_h3_infinite_exp4c_g080_nvfp4.safetensors`, `11.67 GiB` &amp; `sensenova_realita_v1_nvfp4.safetensors`, `11.91 GiB`). One topology-agnostic `.safetensors` file per engine runs across **`1 / 4 / 8` GPUs** via exact `[N//128, K//64, 512]` tile slicing with **zero online quantization** and **zero INT8c / LoRA / 135 GB BF16 required at inference** — cutting H3 1-GPU cold load **`6.3–6.7×`** (`17–18.1 s → 2.71 s`), H3 4-GPU boot by **`26.3 s`** (`73.0 s → 46.7 s`), and H3 8-GPU server boot by **`~40 s`** (`89.9 s → 49.7 s`), alongside the new `rh-infinite quantize` CLI.
- **[2026-12]** Released **RH-H3-Infinite v1.0.0** (Apache-2.0): unified `rh_infinite` package + **22 open-source RTX 5090 PCIe Switch kernels** (`NVFP4-RHT16`, CP2 Sparse Ring DeCo-FP8, TP4/TP8 Qwen3-VL, Switch-Aware 8-GPU Parallel VAE, OpenMP Deflicker), **RH-H3 Infinite** (8-GPU Switch Real-Time Live + 4/1-GPU Buffered Stream + 1-GPU Two-Pass `2+2/3+3/4+4`-Step Seam-Zero &amp; True 1080p Cinema + `9-Img + 3-Vid` MasterDirector v4.1), **native compatibility &amp; acceleration for SenseNova-Realita** (`4-GPU 25–26 fps` &amp; `8-GPU 33–35 fps` Live + 1-GPU `5s–60s`), Unified Persistent Model Server (`/dev/shm` IPC), and Bilingual Demo Web Studio.

### Hardware Selection Matrix (`RTX 5090 32 GiB`, Dual PCIe Gen5 Switch — No NVLink)

| GPU Tier | **RH-H3 Infinite** *(Bidirectional Full-Window)* | **Compatible &amp; Accelerated: SenseNova-Realita** *(Causal Chunked Streaming on RTX 5090)* |
| :--- | :--- | :--- |
| **`1× RTX 5090`** *(24–32 GiB)* | **Offline Seam-Zero Cinema (`2+2 / 3+3 / 4+4` + True 1080p)**: 5s in **`26.3–27.3 s`** (`2+2`), 15s in **`87.0–89.5 s`**, bounded **`20.5–21.6 GiB`** (`ΔVRAM = 0`, 24 GiB GPU compatible, `92.4 MB` Host RAM).<br/>**1-GPU Live**: **Buffered Streaming** (`RTF 4.56–7.45`, honest non-real-time preview/playlist streaming). | **Offline Continuous `5s–60s` Output (`1-Pass b4 + compact`)**: 15s in **`82.64 s`**, 30s in **`141.31 s`**, 60s in **`258.79 s`** (`768×1344`, `2.06×` faster than H3 1-Pass) or **`137.37 s`** (`544×960`, `10.40 fps` E2E). Constant **`28.96 GiB`** (`ΔVRAM = 0`, requires 32 GiB GPU). |
| **`4× RTX 5090`** *(Single Switch)* | **Single-Switch `TP4×CP1` Buffered / Near-Live (`768×1344`)**: **`9.92 s/w`** (`DiT 7.85 s`, `VAE 1.85 s`, **`RTF 2.33` / `10.3 fps`**), `24.84 GiB/GPU` (zero cross-switch comm; non-`<1.0` buffered streaming). | **True 768p Real-Time Live (`TP4×CP1` @ `500 W`)**: **`25.07–26.25 fps`** (`RTF 0.914–0.957`), `TTFF_warm 729–758 ms`, `≤ 21.0 GiB/GPU` full stack — **matches &amp; beats official 8-GPU `LightX2V` at half the cost!** |
| **`8× RTX 5090`** *(Dual Switch)* | **True 768p Real-Time Live (`TP4×CP2` + CP2 Sparse)**: **`RTF 0.966`** (`768×1344`), `CER 0.000`, `94+ min` drift-free `Y3` soak (`0/11` seam jumps, `0.968` BG SSIM), Persistent `0.5 s`-attach server + `4 s` Cinema reroll. | **High-Headroom True 768p Real-Time Live (`TP4×CP2` + Switch-Aware 8-GPU VAE)**: **`32.83–34.95 fps`** (`RTF 0.687–0.731`), `TTFF_warm 577–608 ms`, **9-Img multi-ref at `32.62 fps`**, uncompressed `5fwd+Dense` at `25.65 fps`. |

**When to pick which engine?**
- Pick **RH-H3 Infinite** for **one-prompt multi-shot cinema (`MasterDirector v4.1`)**, full **`9+3` multi-reference control** (12 slots @ `21.76 GiB`), **true 1080p (`1056×1920`)**, **24 GiB single-GPU compatibility**, or **bidirectional 8-GPU 768p livestreaming**.
- Pick **SenseNova-Realita (Compatible &amp; Accelerated on RTX 5090)** for **4-GPU cost-effective true 768p real-time live (`25–26 fps`)**, **8-GPU `33–35 fps` `< 610 ms` warm-interactive live**, or **fast `15s–60s` single-GPU talking-head generation**.

---

## Architecture

RH-H3-Infinite is organized into **5 strictly acyclic pillars** (`kernels/` has zero imports from `rh_infinite/`), specifically co-designed for **`1× / 4× / 8× NVIDIA RTX 5090 (32 GiB)` on PCIe Gen5 Switch servers without NVLink** (intra-switch `TP4` PIX P2P + low-frequency inter-switch `CP2` & Switch-Aware 8-GPU async VAE — **not** a generic SM120 / Blackwell compatibility claim):

<p align="center"><img src="./docs/assets/architecture_en.png" alt="RH-H3-Infinite 5-Pillar Architecture for RTX 5090 PCIe Gen5 Switch" width="100%" /></p>

Deep dive: [docs/architecture.md](./docs/architecture.md) · [kernels/README.md](./kernels/README.md)

---

## Model Zoo & Downloads

Base model weights are **not** bundled in this repository and remain under their respective upstream model licenses (see [License & Third-Party Notices](#license--third-party-notices)). Every path below maps **1:1** to [`.env.example`](./.env.example).

> **Official Hugging Face Weights Repo**: **[https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights)**
>
> **Universal Single-File NVFP4 Advantage (~85 GB Total for Both Engines!)**: Download our **two universal single-file NVFP4 checkpoints** (`11.67 GiB` + `11.91 GiB`) and pair them directly with the official upstream **MiniMax-H3** shared VAE/Qwen3-VL backbone and **LBH-2D** upscaler. Each single `.safetensors` file natively powers **`1 / 4 / 8` RTX 5090 GPUs** with zero online quantization — **no 20 GB INT8c, no 1.4 GB LoRA, no legacy 6-file TP4 shards, and no 135 GB Realita BF16 download required at inference!**

| Component | Role / Precision &amp; Exact Size | `.env.example` Var &amp; Default Path | Hugging Face (Live) | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **★ RH-H3 Infinite Single-File NVFP4** | **Universal `1/4/8`-GPU NVFP4-RHT16** (`exp4c_g080` LoRA merged, `932` tensors, **`11.67 GiB`** / `12.53 GB`, SHA-256 `26f50280…`) | `H3_NVFP4_PATH`<br/>`./models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors` | [RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights) ([file](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/rh_h3_infinite_exp4c_g080_nvfp4.safetensors)) | *Mirror coming soon* |
| **★ SenseNova-Realita Single-File NVFP4** | **Universal `1/4/8`-GPU NVFP4-RHT16** (embedded `config.json` + `adaln_b4`/`std`, `844` tensors, **`11.91 GiB`** / `12.79 GB`, SHA-256 `fd7891f5…`) | `REALITA_NVFP4_PATH`<br/>`./models/sensenova_realita_v1_nvfp4.safetensors` | [RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights) ([file](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/sensenova_realita_v1_nvfp4.safetensors)) | *Mirror coming soon* |
| **MiniMax-H3 Shared Backbone** *(official upstream)* | Shared `vae/`, `audio_vae/`, `text_encoder/` (Qwen3-VL-32B), `tokenizer/`, `processor/` (`rh-infinite download --target h3` skips 60+ GB BF16 DiT) | `H3_MODEL_DIR`<br/>`./models/MiniMax-H3` | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | [MiniMaxAI/MiniMax-H3](https://modelscope.cn/models/MiniMaxAI/MiniMax-H3) |
| **LBH-2D Upscaler** *(official upstream)* | Pure-PyTorch 2D spatial latent upscaler (`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`) for Seam-Zero `2+2`/`3+3`/`4+4` &amp; 1080p | `H3_UPSCALER_PATH`<br/>`./models/lbh_upscaler_2d.safetensors` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://modelscope.cn/models/LBH-123-AI/Minimax_h3_latent_Upscaler) |
| **Realita Qwen3-VL PP4 NVFP4** *(optional)* | Pre-quantized 4-GPU Qwen3-VL shards for ultra-low-latency Realita Live (leave unset to fall back to `H3_MODEL_DIR/text_encoder`) | `REALITA_QWEN_NVFP4_DIR`<br/>*(optional)* | Generated via `python -m rh_infinite.realita.core.quantize qwen-pp4` | Generated via `python -m rh_infinite.realita.core.quantize qwen-pp4` |
| **Starter Host Assets** | Chloe EN + Xiaoman ZH starter assets bundled directly in [`examples/assets/`](./examples/assets/) (`< 1 MB`, ready out of the box) | `examples/assets/` *(bundled)* | Bundled in repo | Bundled in repo |
| *Export-Only Upstream BF16* *(optional)* | `REALITA_MODEL_DIR` (`sensenova/SenseNova-Realita-V1.0`) — **NOT needed at inference**; only needed to re-export via `rh-infinite quantize` | Leave blank in `.env` | [sensenova/SenseNova-Realita-V1.0](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) | [SenseNova-Realita-V1.0](https://modelscope.cn/models/SenseTime/SenseNova-Realita-V1.0) |

<details>
<summary><b>Download Commands (Hugging Face / ModelScope) &amp; Self-Export via <code>rh-infinite quantize</code></b></summary>

```bash
# Recommended: Download ONLY the universal single-file NVFP4 checkpoints + shared MiniMax-H3 VAE/Qwen + LBH-2D
rh-infinite download --target h3-fp4 --source hf
rh-infinite download --target realita-fp4 --source hf
rh-infinite download --target h3 --source hf
rh-infinite download --target upscaler --source hf

# Or download directly with Hugging Face CLI (`pip install huggingface-hub`):
hf download RunningHub-Official/RH-H3-Infinite-Weights \
  rh_h3_infinite_exp4c_g080_nvfp4.safetensors \
  sensenova_realita_v1_nvfp4.safetensors \
  --local-dir ./models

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
- **Hardware Scope (RTX 5090 + PCIe Gen5 Switch Specific — Not Generic SM120)**: Engineered and verified specifically for **`1× NVIDIA RTX 5090` (32 GiB)** single-card generation and **`4×` / `8× NVIDIA RTX 5090`** servers wired via **PCIe Gen5 Switch without NVLink** (intra-switch `PIX` P2P with PCIe ACS disabled — see [docs/h3_live_and_cinema.md](./docs/h3_live_and_cinema.md)). Other SM120 / Blackwell GPUs or non-Switch topologies are **not** guaranteed.
- **Software**: Linux x86_64, **CUDA Toolkit 13.0+** (`nvcc -arch=sm_120` for RTX 5090), Python **3.11+**, `g++` (C++17 + OpenMP), and `ffmpeg` (`h264_nvenc`, `aac`, `flv`, `mpegts`).

### 1. Install, Build Kernels & Download Single-File Weights (One-Time Setup)

```bash
# Step 1: Clone & install PyTorch (+cu130), pinned diffusers, and rh-h3-infinite
git clone https://github.com/RH-RunningHub/RH-H3-Infinite.git
cd RH-H3-Infinite
pip install "torch>=2.10.0" "torchvision" --index-url https://download.pytorch.org/whl/cu130
pip install "diffusers==0.42.0"
pip install -e ".[blackwell,realita]"
cp .env.example .env

# Step 2: Compile all 22 RTX 5090 kernels once (~10 s, dynamic geometry — never recompile!)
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

#### B. RH-H3 Infinite — Live Studio (8-GPU Real-Time Live & 4/1-GPU Buffered Streaming)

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

#### C. Compatible Ecosystem Model: SenseNova-Realita (RTX 5090) — Real-Time Live (`4 / 8` GPU) & Single-GPU (`1× 5090`)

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
| **SenseNova-Realita (RTX 5090) (`TP4×CP2`)** | **`8× 5090` (`500 W`)** | **`768×1344` (`Ref2VA/A2V/A2VA`)** | `419.8–420.3 ms` | `66.5–97.5 ms` | **`32.83–34.95 fps` (`0.687–0.731`)** | **`577–608 ms`** · 9-Img `32.62 fps` | `15.69–18.16 GiB` |
| **SenseNova-Realita (RTX 5090) (`TP4×CP1`)** | **`4× 5090` (`500 W`)** | **`768×1344` (`Ref2VA/A2V/A2VA`)** | `517.1–524.3 ms` | `130.5–153.8 ms` | **`25.07–26.25 fps` (`0.914–0.957`)** | **`729–758 ms`** *(beats 8-GPU baseline!)* | `15.61 GiB` *(full `21.00`)* |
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
| **SenseNova-Realita (RTX 5090) `1-Pass`** | `768×1344` | `5 / 15 / 30 / 60 s` | `39.7 → 212.5 s` | `3.8 → 46.0 s` | `43.8 /` **`82.6 / 141.3 / 258.8 s`** | `28.96 GiB` (`Δ=0`) | **`2.06×` faster @ 60 s** (`16.47 GiB` Host RAM) |
| **SenseNova-Realita (RTX 5090) `1-Pass`** | `544×960` | `5 / 15 / 30 / 60 s` | `19.3 → 99.7 s` | `3.1 → 37.5 s` | `22.6 / 43.3 / 74.5 /` **`137.4 s`** | `28.77 GiB` (`Δ=0`) | **`10.40 fps` E2E** (2.29 min for 60 s!) |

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
├── kernels/                  # Pillar 1: 22 RTX 5090 CUDA/Triton/CuTe-DSL/OpenMP kernels (0 upward imports)
├── third_party/              # Vendored NVIDIA TensorRT-LLM deco_attention (Apache-2.0 LICENSE included)
├── rh_infinite/              # Single installable Python package (`rh-infinite` CLI)
│   ├── common/               #   env_loader, kernel_loader, 3-tier config, physics, multi-sink egress
│   ├── serve/                #   Pillar 2: Persistent model server, /dev/shm IPC, HandleStore, Lease, adapters
│   ├── h3_infinite/          #   Pillar 3: H3 core, 8-GPU real-time live (4/1-GPU buffered), 1-GPU Two-Pass + LBH-2D, MasterDirector v4.1
│   ├── realita/              #   Pillar 4: Compatible Realita core, Switch-Aware 4/8-GPU VAE, quantizer, 8/4-GPU live, 1-GPU runner
│   ├── agent/                #   Shared bilingual host-agnostic LiveEvolutionBrain & RealitaAgent
│   └── demo_web/             #   Pillar 5: Zero-CDN bilingual FastAPI + SPA Studio (Live + Cinema + Realita)
├── configs/                  # Default runtime YAML, per-engine YAMLs, 5 aspect profiles, 7 lightweight host YAMLs
├── skills/                   # Official MiniMax-H3 style skills (8 cinema genres + rules)
├── examples/                 # Compact starter assets (<1 MB total) + zero-API-key storyboard & Realita demos
├── docs/                     # Deep technical guides (linked below)
└── tests/                    # Pure-CPU CI unit tests + 0-SKIP open-source hygiene & DAG gate
```

- [System Architecture &amp; Dual-Engine Pareto Boundary](./docs/architecture.md)
- [RH-H3 Infinite Guide: 8-GPU Real-Time Live (4/1-GPU Buffered), PCIe ACS Tuning &amp; Single-GPU Cinema](./docs/h3_live_and_cinema.md)
- [Compatible SenseNova-Realita (RTX 5090) Guide: 8/4-GPU Live, 1-GPU 5s–60s &amp; NVFP4 Quantization](./docs/realita_sm120.md)
- [Verified Reproducible Benchmarks (Suites 1–8)](./docs/benchmarks.md)
- [API Reference (`/v1/*` Model Server &amp; `/api/v1/*` Demo Web Studio)](./docs/api_reference.md)

---

## Roadmap

- [x] **v1.0.0**: Unified 5-pillar package (`rh_infinite`), 22 open-source RTX 5090 kernels (`NVFP4-RHT16`, CP2 Sparse DeCo-FP8, Switch-Aware 8-GPU VAE, OpenMP Deflicker), RH-H3 Infinite (8-GPU Switch Real-Time Live + 4/1-GPU Buffered Stream + 1-GPU Two-Pass `2+2/3+3/4+4`-Step Seam-Zero &amp; True 1080p + `9-Img + 3-Vid` MasterDirector v4.1), compatible acceleration for SenseNova-Realita (`4/8-GPU` `25–35 fps` Live + 1-GPU `5s–60s`), Persistent Model Server, and Bilingual Demo Web Studio.
- [ ] Prebuilt Linux `sm_120` binary wheels (`pip install rh-h3-infinite`) and official CUDA 13.0 Docker images.
- [ ] Two-Pass `2+2 / 3+3 / 4+4` + `LBH-2D` execution directly on the 8-GPU Persistent Model Server (`--backend serve`).
- [ ] Realita Agent `<d>[Language] ...</d>` direct speech-tag passthrough and multi-GPU Cinema orchestration.
- [ ] ComfyUI custom nodes and native Diffusers pipeline integration.

---

## Contributors

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/None9527">
        <img src="https://github.com/None9527.png?size=96" width="56" height="56" alt="@None9527" /><br/>
        <sub><b>@None9527</b></sub>
      </a>
    </td>
  </tr>
</table>

---

## Citation

Paper: **[arXiv:2612.24571](https://arxiv.org/abs/2612.24571)** ([PDF](https://arxiv.org/pdf/2612.24571))

If you use **RH-H3-Infinite** or its RTX 5090 PCIe Switch kernel suite in your research or production systems, please cite:

```bibtex
@article{li2026rhh3infinite,
  title         = {RH-H3 Infinite: Real-Time and Long-Horizon Audiovisual Generation with a 33B Diffusion Transformer},
  author        = {Li, Haonan and Guo, Linxin and Liang, Hongyuan and Ren, Haojie and Tang, Yu and Tao, Simeng and Wen, Jian and Yang, Hao and Yang, Xiaoya and Yu, Dehai and Yu, Huajian and Zhang, Yihan and Zhang, Zhu and Zhou, Liangjie},
  journal       = {arXiv preprint arXiv:2612.24571},
  year          = {2026},
  eprint        = {2612.24571},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2612.24571}
}
```

---

## License & Third-Party Notices

- **Code &amp; Custom RTX 5090 Kernels (`rh_infinite/`, `kernels/`, `configs/`, `examples/`, `docs/`)**: Released under the **[Apache License 2.0](./LICENSE)**.
- **Vendored NVIDIA TensorRT-LLM `deco_attention`**: Located in `third_party/deco_attention/`, licensed under the **[Apache License 2.0](./third_party/deco_attention/LICENSE)** (Copyright NVIDIA Corporation &amp; Affiliates).
- **Upstream Foundation Model Weights (Separate Licenses)**: Neither **MiniMax-H3** checkpoints nor **SenseNova-Realita V1.0** weights are distributed in this repository. Download them separately and comply with their respective upstream model licenses.

See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for complete attributions.

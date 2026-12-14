# RH-H3-Infinite System Architecture

**RH-H3-Infinite** is an open-source, unified NVIDIA Blackwell (`sm_120`, CUDA 13.0+) platform for **real-time interactive audio-video livestreaming** and **unbounded single-GPU long-video cinema generation**. It consolidates two complementary foundation-model execution paradigms behind one shared SM120 kernel foundation, one decoupled persistent model server, one bilingual live agent, and one unified Demo Web Studio:

1. **RH-H3 Infinite** (`rh_infinite/h3_infinite/`): Stateless bidirectional full-window 33B audio-video DiT (`MiniMax-H3` + `exp4c_g080` LoRA), supporting 8/4/1-GPU live streaming and 1-GPU bounded-VRAM Seam-Zero Two-Pass (`2+2` / `3+3` / `4+4` + true 1080p) `9+3` Cinema.
2. **SenseNova-Realita SM120** (`rh_infinite/realita/`): Causal chunked-streaming 33B audio-video forcing model (`SenseNova-Realita V1.0`), supporting 4-GPU (`25.07–26.25 fps`) and 8-GPU (`32.83–34.95 fps`) true 768p real-time live streaming plus 1-GPU `5s–60s` continuous generation.

---

## 1. Five-Pillar Architecture

```mermaid
flowchart TB
    subgraph P5["Pillar 5: Unified CLI & Bilingual Demo Web Studio (rh_infinite/cli.py + demo_web/)"]
        WEB["Bilingual Demo Web Studio (ZH / EN)\nLive Studio | Cinema & Single-GPU Output\nEngine Switch: RH-H3 Infinite <-> SenseNova-Realita"]
        CLI["Unified CLI (rh-infinite)\nserve | live | cinema | generate | web | quantize | build-kernels | doctor | download"]
        EGRESS["Fault-Isolated Multi-Sink Egress (common/egress/)\nSingle NVENC H.264 + 48 kHz AAC -> MSE / OBS / RTMP / RTMPS / SRT / HLS / MP4"]
    end

    subgraph P34["Pillars 3 & 4: Dual-Engine Execution & Shared Live Agent"]
        direction LR
        subgraph P3["Pillar 3: RH-H3 Infinite (rh_infinite/h3_infinite/)"]
            H3_LIVE["H3 Live (live/)\n- 8-GPU TP4xCP2 (768p RTF 0.966)\n- 4-GPU TP4xCP1 (Single PCIe Switch)\n- 1-GPU Buffered Streaming (24-32G)"]
            H3_1G["H3 Single-GPU & Cinema (single_gpu/ + cinema/)\n- Seam-Zero Two-Pass: 2+2 / 3+3 / 4+4 + 1080p\n- Pure-PyTorch LBH-2D Upscaler\n- MasterDirector v4.1 (9+3 + Cross-CUT 2-Ref)"]
        end
        subgraph P4["Pillar 4: SenseNova-Realita SM120 (rh_infinite/realita/)"]
            R_LIVE["Realita Live (live/)\n- 8-GPU TP4xCP2 + Switch-Aware 8-GPU VAE (32.8-35.0 fps)\n- 4-GPU TP4xCP1 + 4-GPU VAE (25.1-26.3 fps @ 500 W)"]
            R_1G["Realita Single-GPU Output (single_gpu/)\n- 1-Pass NVFP4 + b4_4fwd + DecoCompact\n- 5s / 15s / 30s / 60s (60s 768p in 258.8s; 544p in 137.4s)"]
        end
        AGENT["Shared Bilingual Live Agent (rh_infinite/agent/)\nHostPackage v2 | LiveEvolutionBrain | MobilityPlanner | RealitaAgent"]
    end

    subgraph P2["Pillar 2: Unified Decoupled Model Server (rh_infinite/serve/)"]
        SRV["Persistent Resident Server (/v1/* + /dev/shm Zero-Copy IPC)\n0.5s Client Attach | DynamicCanvasManager | HandleStore | CooperativeLease\nEngineAdapter Registry: H3Adapter | RealitaAdapter (8 / 4 / 1 GPU)"]
    end

    subgraph P1["Pillar 1: Shared Blackwell SM120 Kernels (kernels/ + third_party/)"]
        K_H3["H3 NVFP4 & Native CUDA (19 .so)\nNVFP4-RHT16 GEMM | TP4xCP2/CP1 | CP2 DeCo-FP8 Dense & Sparse\nTP8 Qwen3-VL | Dynamic VAE IO/Geom | OpenMP CPU Deflicker"]
        K_R["Realita & Shared Qwen TP4 CUDA (3 .so)\nlibrealita_nvfp4.so | librealita_fused_ops.so | libqwen_tp4_ops.so"]
        K_TP["third_party/deco_attention (Apache-2.0)\nNVIDIA TensorRT-LLM SM120 tcgen05 CuTe-DSL FP8-PV Primitives"]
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

### Strict Acyclic Dependency Graph

The package graph is strictly acyclic by construction (enforced in CI by `tests/test_opensource_hygiene.py`):

```text
third_party/deco_attention  <--  kernels/ (_lib_resolver.py, 0 imports from rh_infinite)
                                     ^
                                     |
                           rh_infinite.common (env_loader, kernel_loader, config, physics, egress)
                                     ^
                         +-----------+-----------+
                         |                       |
               rh_infinite.h3_infinite   rh_infinite.realita
                         ^                       ^
                         +-----------+-----------+
                                     |
                           rh_infinite.agent
                                     ^
                           rh_infinite.serve (adapters, daemon, client, protocol, lease, handle_store)
                                     ^
                           rh_infinite.demo_web & rh_infinite.cli
```

---

## 2. Pillar 1: Shared Blackwell SM120 Kernel Foundation

All 22 compiled shared libraries (`19` H3 + `3` Realita/Qwen-TP4) live under [`kernels/`](../kernels/README.md), build into `<repo_root>/build/` via `bash kernels/build.sh --all`, and embed `-Wl,-rpath,$ORIGIN` for full relocatability.

### 2.1 Register-Fused `NVFP4-RHT16` GEMM

- **Block-Scaled FP4 (E2M1 + UE4M3 block scale)** via `cuBLASLt` on Blackwell `sm_120` cuts 33B DiT weight footprint from BF16 (`~60 GiB`) to **`~10.1 GiB`** (single GPU) or **`~2.5 GiB/GPU`** under TP4.
- **Online `16×16` Randomized Hadamard Transform (RHT-16)** fused in Triton (`kernels/nvfp4_linear/fused_rht16_triton.py`) and CUDA (`realita_nvfp4.cu`) disperses activation outliers prior to FP4 quantization, achieving **`4.7×`** faster online quantization and **`+3.72 dB` video PSNR** over unrotated FP4.
- **Unified `n_gpus ∈ {4, 8}` TP4 Pipeline**: `nvfp4_engine.cu` maps ranks `d ∈ [0, n_gpus)` into local 4-GPU PCIe Switch groups (`grp = (d // 4) * 4`), keeping high-frequency TP4 AllGather/ReduceScatter strictly inside a single PCIe Gen5 switch (PIX P2P).

### 2.2 Topology-Aware Parallelism (`TP4×CP2` vs. `TP8×CP1`) & CP2 DeCo-FP8 Attention

On consumer/workstation 8× RTX 5090 servers without NVLink, GPUs `0–3` sit on **PCIe Gen5 Switch 0** and GPUs `4–7` sit on **PCIe Gen5 Switch 1**.

- **Why `TP4×CP2` beats `TP8×CP1`**: Naive `TP8×CP1` pushes 400–500 AllReduces per chunk across the inter-switch host root complex, slowing Realita DiT by **`+16.7%` to `+19.4%`** (`493.5 ms` vs. `422.8 ms` @ 450 W). `TP4×CP2` locks every TP4 communication inside its local PCIe switch and performs only low-frequency context-parallel KV exchange across switches, winning **`+13.5%`** end-to-end throughput (`32.60 fps` vs. `28.71 fps`).
- **CP2 Ring DeCo-FP8 (Dense & 2-Chunk Block-Sparse)**: Built on vendored Apache-2.0 NVIDIA TensorRT-LLM CuTe-DSL SM120 FP8-PV primitives (`third_party/deco_attention/`). On `RH-H3 Infinite` `768×1344`, CP2-Aware 2-Chunk Block-Sparse attention (preserving temporal-local neighborhoods + Reference-Sink anchors) cuts attention FLOPs by **`~66%`** and cross-NUMA PCIe DMA by **`~65%`**, pushing full 4-NFE bidirectional 768p DiT from `RTF 1.45` down to **`RTF 0.966`** (`3.056 s` DiT / `4.138 s` E2E per `4.25 s` window).
- **Dynamic Geometry (Zero Recompile)**: All CUDA, Triton, and CuTe-DSL kernels accept dynamic runtime sequence lengths and spatial shapes; `@torch.compile(dynamic=True)` caches inductor/Triton artifacts in `~/.cache/rh_h3_infinite/`, so switching between `9:16`, `16:9`, `3:4`, and `1:1` requires zero recompilation.

### 2.3 Switch-Aware Two-Phase 8-GPU Parallel VAE

Naive cross-GPU `.copy_()` from Switch-1 GPUs (`4–7`) to GPU `0` triggers host-staged synchronous stalls that serialize an 8-GPU tiled VAE (`395.5 ms` NVFP4; `853.2 ms` FP8 after hitting `torch._dynamo` default `recompile_limit=8`).

`rh_infinite/realita/core/vae_parallel.py` implements **Switch-Aware Two-Phase Async Scheduling**:
1. **Phase 1**: Switch-0 GPUs (`0–3`) transfer decoded tiles directly via intra-switch Gen5 P2P while Switch-1 GPUs (`4–7`) execute concurrently and stage outputs via asynchronous pinned D2H buffers.
2. **Phase 2**: Relax `torch._dynamo.config.recompile_limit = 64` so all tile shapes remain captured in CUDA Graphs, while the concurrent FP32 audio VAE runs on GPU `7`'s independent stream (`29.8 ms`).
3. **Result**: **`5.66×–5.83×` speedup** over naive cross-switch gather (`768×1344` NVFP4 drops from `395.5 ms` → **`66.5 ms`** video-only / **`97.5 ms`** audio+video @ 500 W; `2.39 GiB/GPU`).

### 2.4 C++17 OpenMP Causal Spatio-Temporal Deflicker

`kernels/cpu_deflicker/h3_deflicker_cpu.cpp` (`libh3_deflicker_cpu.so`) suppresses ViT-VAE `t % 5 == 0` keyframe dot-impulses by **`11–41×`** with zero spatial blur and zero GPU contention by running causally on CPU OpenMP threads ahead of NVENC muxing.

---

## 3. Pillar 2: Unified Decoupled Model Server (`rh_infinite/serve/`)

Loading a 33B NVFP4 DiT (`2.38–5.44 s` from the universal single-file NVFP4 checkpoints) + 50-layer Qwen3-VL conditioner + parallel FP8/NVFP4 VAE takes `~42–55 s` end-to-end (`49.7 s` on 8-GPU H3 vs. `89.9 s` legacy). `rh_infinite/serve/` decouples weight residency from lightweight drivers and web clients:

- **EngineAdapter Registry (`serve/adapters/`)**: Both `H3Adapter` (`8/4/1 GPU`) and `RealitaAdapter` (`8/4/1 GPU`) plug into one HTTP (`/v1/*`) + zero-copy POSIX `/dev/shm` daemon (`serve/daemon.py`), giving clients **`~0.5 s` hot attach** with zero model reload.
- **Zero-Copy `/dev/shm` Ring Pool (`serve/protocol.py`)**: Pooled fixed-slot shared memory passes decoded RGB frames and stereo 32 kHz / 48 kHz audio arrays between daemon and drivers without pickling or socket copies, with automatic fallback for oversized buffers.
- **Immutable Latent HandleStore (`serve/handle_store.py`)**: Stores compact per-window CPU history latents (`~17 MB/window`) under immutable handle IDs, enabling `O(1)` Cinema branching (`Best-of-2`) and `~4 s` single-shot rerolls without re-rendering prior shots.
- **Cooperative Single-Writer GPU Lease (`serve/lease.py`)**: Allows Live Studio and Cinema/Eval clients to share one resident GPU cluster safely. When Cinema requests a preemptive lease, Live yields cleanly in `<0.2 s` and automatically resumes upon release. Dead local PIDs are reaped automatically.
- **DynamicCanvasManager (`serve/dynamic_canvas.py`)**: LRU-cached NVFP4 runtime stacks permit live aspect-ratio switches (`9:16 ⇄ 16:9 ⇄ 3:4 ⇄ 1:1`) in `~4–8 s` without reloading base weights.

---

## 4. Pillar 3: RH-H3 Infinite — Single-GPU Bounded VRAM, Seam-Zero Fix A+B & MasterDirector v4.1

### 4.1 Single-GPU Bounded-VRAM Execution (`1× RTX 5090`, 24–32 GiB Compatible)

Running a 33B bidirectional model on a single 32 GiB GPU with zero duration-dependent memory growth combines four mechanisms (`rh_infinite/h3_infinite/single_gpu/`):

1. **Rank-8 Continuous Curve AdaLN**: Compresses per-layer modulation parameters from `24.23 GiB` → **`74 MiB`** (`335×` reduction) while remaining resident on GPU.
2. **Merged `exp4c_g080` LoRA + `NVFP4-RHT16` Weights**: Full 50-layer DiT fits in **`10.094 GiB`**.
3. **Whole-Stage PCIe Gen5 Pinned Swapping**: Offloads DiT weights to pinned host memory (`0.245 s` @ `41.2 GB/s`) before launching the single-GPU Rowwise-FP8 Video/Audio VAE (`19.88 fps` @ `768×1344`), then swaps back (`0.198 s` @ `51.0 GB/s`). Over a 60 s generation, swap overhead amortizes to **`0.05%`** (`0.256 s` / `534.17 s`).
4. **Strict $O(S_w)$ Constant Peak VRAM**: Because `RH-H3 Infinite` carries only compact boundary history latents in host RAM (`92.4 MB` for a full 60 s film) rather than persistent KV caches, peak VRAM stays bit-exact at **`21.597 GiB`** (`768×1344`) or **`19.412 GiB`** (`768×1024`) from `15 s` through `60 s` (`ΔVRAM = 0.000 GiB`), making it natively compatible with 24 GiB GPUs as well.

### 4.2 LBH-2D Double-Normalization Contract & Seam-Zero Two-Pass (`2+2` / `3+3` / `4+4`)

`rh_infinite/h3_infinite/single_gpu/lbh_upscaler_2d.py` is a pure-PyTorch + `einops` 2D spatial latent upscaler (zero ComfyUI dependencies) that enforces the empirically verified **Double-Normalization Contract**:

```python
z_in = (z_norm - LATENTS_MEAN) / LATENTS_STD
z_up = lbh_2d_model(z_in, target_hw)
z_out = z_up * LATENTS_STD + LATENTS_MEAN
```

Directly feeding normalized VAE latents $z_{\text{norm}}$ into `2D_Conv_v1` collapses MSE from `0.1258` (Trilinear) to `68.2526`; wrapping with the double-normalization contract cuts latent MSE by **`+40.54%`** (`0.0748`) in just **`312–313 ms`** per 37-latent window (`1.6×` faster than `3D_Conv_v1`).

Across multi-window `CONTINUE` seams, naive two-pass upscaling causes bright boundary flashes (`f=125`, `f=244`). **Seam-Zero Fix A + Fix B** (`rh_infinite/h3_infinite/single_gpu/two_pass.py` and `core/omni_ref.py`) eliminates boundary artifacts:

- **Fix A (`fix_hist_euler=True`, active in `2+2`, `3+3`, `4+4`)**: Pins clean history latent frames strictly before the Pass-1 → LBH-2D spatial upscale handoff so Euler noise residuals cannot corrupt the overlap anchor frames.
- **Fix B (`p2_mild_steps=(0, 1)`, active in `4+4`)**: Relaxes history clamping on the two highest-noise Pass-2 steps (`σ = 0.866, 0.750`) along the `exp4c_g080`-aligned 8-step knot schedule `(1000, 850, 700, 500, 350, 200, 100, 40, 0)`, driving worst-case multi-window seam jump down to **`0.42–1.74 ΔY`** across the 6-case cinema suite with zero visible flashes.

### 4.3 MasterDirector v4.1 (`rh_infinite/h3_infinite/cinema/`)

MasterDirector v4.1 turns a single prompt (plus optional `0–9` images, `0–3` videos, `0–3` audios, `≤12` total) into a multi-shot audio-video film:

1. **Single-Pass Atomic Planning (`≤ 30 s`) / 2-Tier Showrunner → ShotDirector (`> 30 s`)**: Emits `global_bible` (style, reference retention contracts, `banned_terms`, 3D spatial staging) coupled directly to variable-duration `WindowPlan`s (`T ∈ {17, 22, 27, 32, 37}`, `CUT | CONTINUE`).
2. **`< 5 ms` Deterministic Prompt Firewall (`compiler.py`)**: Guarantees strict 1-to-1 binding between `<Picture 1..9>`, `<Video 1..3>`, `<Audio 1..3>`, `<Subject N>`, `(S1..S3)`, and `<d>[Language] ...</d>`, strips audio drone/buzz triggers, and blocks out-of-bounds references or open `<cutoff>` tags across `CUT` boundaries.
3. **Cross-CUT 2-Ref Closed-Loop (`AnchorHarvester`)**: Automatically harvests sharp keyframes and VAD voice clips on character debut into `AssetRegistry`, binding `<Picture 2>` across cuts with dual-color attribution lock to prevent costume/identity drift.
4. **Optional VLM Continuity Guard & Nonlinear Mastering (`guard.py`, `mastering.py`)**: Supports `--no-vlm-guard` for zero-API-key runs and performs J/L-cut equal-power audio crossfading, `-10 dB` BGM auto-ducking, and `-16 LUFS` loudness normalization.

---

## 5. Pillar 4 & Dual-Engine Architectural Pareto Boundary

Why does **RH-H3-Infinite** unify **both** `RH-H3 Infinite` and `SenseNova-Realita SM120` instead of picking only one? Suites 1–8 prove that **stateless bidirectional full-window diffusion** and **causal chunked-streaming KV-cache forcing** occupy strictly complementary sides of the Pareto frontier:

| System Dimension | **RH-H3 Infinite** *(Bidirectional Full-Window)* | **SenseNova-Realita SM120** *(Causal Chunked Streaming)* |
| :--- | :--- | :--- |
| **Multi-GPU Live (4× RTX 5090)** | `TP4×CP1` Buffered / Near-Live (`768×1344`, `9.92 s/w`, `RTF 2.33` / `10.3 fps`, `24.84 GiB/GPU`) | **`25.07–26.25 fps`** (`RTF 0.914–0.957` @ `500 W`, true 768p, beats official 8-GPU LightX2V) |
| **Multi-GPU Live (8× RTX 5090)** | **`RTF 0.966`** (`768×1344` sparse; `94+ min` drift-free `Y3` soak) | **`32.83–34.95 fps`** (`RTF 0.687–0.731`), `TTFF_warm 577–608 ms`, 9-Img `32.62 fps` |
| **Single-GPU 5 s (`768×1344`)** | **`26.32–26.76 s` (`2+2`)** / `36.94 s` (`1-Pass`) — **wins short clips** | `43.78 s` (`1-Pass b4`, amortizes `3.47 s` prefill + 7-chunk warmup) |
| **Single-GPU 15 s / 30 s / 60 s** | `87.0–89.5 s` (`2+2` 15 s) / `534.17 s` (`1-Pass` 60 s) | **`82.64 s` / `141.31 s` / `258.79 s`** (`2.06×` faster at 60 s; `544p` 60 s in **`137.37 s`**) |
| **Single-GPU Peak VRAM & Host RAM** | **`20.55–21.60 GiB`** (24 GiB compatible!) & **`92.4 MB` Host RAM** | `28.96 GiB` (requires 32 GiB GPU) & **`16.47 GiB` Host RAM** (`182×` larger) |
| **Two-Pass Upscaling (`2+2/3+3/4+4`)** | **Native sweet spot** (`0.00 GiB` extra KV; `-31.3%` time; true 1080p in `116.3 s`) | **Structurally incompatible** (dual-resolution RoPE KV needs `~44.8 GiB > 32 GiB` OOM; `4+2` is `18–29%` slower) |
| **Multi-Shot Narrative & `9+3` Refs** | **Superior** (global bidirectional attention executes rapid multi-subject cuts & `9+3` 12-slot load at `21.76 GiB`) | Strong single-subject front-facing identity lock (`SFace 0.32–0.48`), prefers continuous single-camera scenes |

**Rule of Thumb**:
- Choose **RH-H3 Infinite** for **one-prompt multi-shot cinema**, **`9+3` multi-reference control**, **true 1080p**, **24 GiB single-GPU compatibility**, or **bidirectional 8-GPU 768p livestreaming**.
- Choose **SenseNova-Realita SM120** for **4-GPU cost-effective true 768p real-time live (`25–26 fps`)**, **8-GPU ultra-low-latency `< 610 ms` `33–35 fps` live**, or **fast `15s–60s` single-GPU talking-head output**.

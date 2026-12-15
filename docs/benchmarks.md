# Verified Reproducible Benchmarks

All measurements below were collected on an **8× NVIDIA Blackwell RTX 5090 (32 GiB, `sm_120`)** server with a **dual PCIe Gen5 Switch topology (GPUs `0–3` on Switch 0, GPUs `4–7` on Switch 1, zero NVLink)**, CUDA 13.0 (`allow_tf32=False`), `PyTorch +cu130`, and `diffusers==0.42.0`. Single-GPU and 4-GPU suites ran isolated on GPUs `0` and `0–3`; 8-GPU suites ran exclusively on idle GPUs `0–7`; single-GPU `5s/15s/30s/60s` runs executed continuous unextrapolated 60-second end-to-end rollouts. Every `RH-H3 Infinite` run locked the `exp4c_g080` release adapter. **Zero numbers are extrapolated or fabricated.**

---

## 1. Multi-GPU Real-Time Live Streaming Benchmarks (Both Engines)

### 1.1 SenseNova-Realita SM120: 8-GPU (`TP4×CP2`) & 4-GPU (`TP4×CP1`) vs. Official `LightX2V`

| Engine & Stack | GPUs & Topology (Power) | Resolution & Mode | DiT (ms/chunk) | VAE (ms/chunk) | Steady FPS (RTF) | `TTFF_warm` / `TTFF_cold` | Peak VRAM (GiB/GPU) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Official `LightX2V` *(baseline)* | `8× RTX 5090` | `768p` (`Ref2VA / A2V / A2VA`) | — | — | `24.78–25.34 fps` (`0.95–0.97`) | — | — |
| Official `LightX2V` *(baseline)* | `4× RTX 5090` | `544p` *(forced downscale)* | — | — | `27.35–27.77 fps` (`0.86–0.88`) | — | — |
| **Realita SM120 (`TP4×CP2`)** | **`8× RTX 5090` (`500 W`)** | **`768×1344` (`Ref2VA / A2V / A2VA`)** | **`419.8–420.3`** | **`66.5–97.5`** | **`32.83–34.95 fps` (`0.687–0.731`)** | **`577–608 ms`** / `2.33 s` | `15.69–18.16` |
| **Realita SM120 (`TP4×CP2`)** | **`8× RTX 5090` (`500 W`)** | **`1344×768` (`Ref2VA / A2V / A2VA`)** | **`420.1–420.9`** | **`66.6–97.5`** | **`32.79–34.88 fps` (`0.688–0.732`)** | **`578–611 ms`** / `2.34 s` | `15.69–18.16` |
| **Realita SM120 (`TP4×CP2`)** | **`8× RTX 5090` (`450 W`)** | **`768×1344` (`Ref2VA / A2V / A2VA`)** | `422.7–422.9` | `69.9–98.7` | **`32.60–34.50 fps` (`0.696–0.736`)** | `582–614 ms` / `2.32 s` | `15.69–18.16` |
| **Realita SM120 (`TP4×CP2`)** | `8× RTX 5090` (`450 W`) | `544×960` (`RefA2V / A2VA`) | `374.9–376.5` | `56.9–86.5` | **`36.72–39.37 fps` (`0.610–0.654`)** | `517–552 ms` / `2.16 s` | `13.01–15.26` |
| **Realita SM120 (`9-Img` Budget ON)** | `8× RTX 5090` (`500 W`) | `768×1344` (`RefA2VA`, 9 imgs) | **`423.7`** | `97.5` | **`32.62 fps` (`0.736`)** | `610 ms` / `2.37 s` | `17.70–20.08` |
| Realita SM120 (`5fwd + Dense`) | `8× RTX 5090` (`500 W`) | `768×1344` (`RefA2VA`, uncompressed) | `565.2` | `97.5` | `25.65 fps` (`0.936`) | `746 ms` / `2.32 s` | `17.81–20.17` |
| Realita SM120 (`TP8×CP1` ablation) | `8× RTX 5090` (`450 W`) | `768×1344` (`RefA2VA`, cross-switch) | `493.5` *(+16.7%)* | `98.7` | `28.71 fps` (`0.836`) | — | `8.44–10.44` |
| **Realita SM120 (`TP4×CP1`)** | **`4× RTX 5090` (`500 W`)** | **`544×960` (`RefA2VA`)** | **`300.8 ± 1.1`** | **`129.3`** | **`39.53 fps` (`0.607`)** | **`528 ms`** / `1.75 s` | `13.71` |
| **Realita SM120 (`TP4×CP1`)** | **`4× RTX 5090` (`500 W`)** | **`768×1344` (`Ref2VA`)** | **`523.8 ± 0.9`** | **`153.8`** | **`25.09 fps` (`0.957`)** | **`758 ms`** / `2.25 s` | `15.51` |
| **Realita SM120 (`TP4×CP1`)** | **`4× RTX 5090` (`500 W`)** | **`768×1344` (`RefA2V`)** | **`517.1 ± 0.7`** | **`130.5`** | **`26.25 fps` (`0.914`)** | **`729 ms`** / `2.20 s` | `15.50` |
| **Realita SM120 (`TP4×CP1`)** | **`4× RTX 5090` (`500 W`)** | **`768×1344` (`RefA2VA`)** | **`524.3 ± 0.6`** | **`153.8`** | **`25.07 fps` (`0.957`)** | **`752 ms`** / `2.22 s` | `15.61` *(full stack `21.00`)* |
| **Realita SM120 (`TP4×CP1`)** | **`4× RTX 5090` (`500 W`)** | **`1344×768` (`Ref2VA / A2V / A2VA`)** | `520.0–528.1` | `130.8–154.7` | **`24.90–26.07 fps` (`0.921–0.964`)** | `726–757 ms` / `2.2 s` | `15.50–15.61` |

### 1.2 RH-H3 Infinite: 8-GPU (`TP4×CP2`) Real-Time Live Studio (Full 4-NFE Bidirectional DiT)

| Resolution & Host Profile | GPUs & Stack | DiT (s/w) | VAE (s/w) | E2E (s/w) | Steady RTF | Peak VRAM / GPU | Whisper CER | Stability / Click-to-Air |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`768×1344`** (9:16 EN Cyber) | `8× RTX 5090` · NVFP4-RHT16 + CP2 Sparse 2-Chunk FP8 | **`3.056`** | `1.027` | **`4.138`** | **`0.966`** | `25.87 GiB` | **`0.000`** | `7.74 s` click-to-air · `ΔY +0.4` · `0` spikes |
| **`768×1344`** (9:16 ZH Anime) | `8× RTX 5090` · NVFP4-RHT16 + CP2 Sparse 2-Chunk FP8 | **`3.057`** | `1.029` | **`4.141`** | **`0.974`** | `25.87 GiB` | **`0.000`** | `8.07 s` click-to-air · `ΔY +0.2` · `0` spikes |
| **`768×1024`** (3:4 Portrait) | `8× RTX 5090` · NVFP4-RHT16 + Dense DeCo-FP8 + 8-GPU FP8 VAE | `3.354` | **`0.762`** (`133.8 fps`) | `4.116` | **`0.969`** | `16.98 GiB` | **`0.000`** | `Y3`: **`0/11` jumps**, `0.968` BG SSIM, `94+ min` soak |
| **`640×1152`** (9:16 / 16:9 Fast) | `8× RTX 5090` · NVFP4-RHT16 + Hybrid `T=37/27` + fMP4 ULL | `2.48–3.00` | `0.60–0.73` | `3.21–3.79` | **`0.755–0.891`** | `15.9–23.5 GiB` | **`0.000`** | **`5.61–6.46 s`** click-to-air |
| **`768×1344`** (4-GPU `TP4×CP1`) | `4× RTX 5090` · Single Switch NVFP4-RHT16 + 4-GPU FP8 VAE | `7.85` | `1.85` | `9.92` | `2.33` (`10.3 fps`) | `24.84 GiB` | — | Buffered / near-live (`Qwen 0.11 s`; non-`<1.0` real-time) |

---

## 2. Switch-Aware 8-GPU Parallel VAE & 4-GPU Realita Component Ablations

### 2.1 Switch-Aware Two-Phase 8-GPU Parallel VAE (`8× RTX 5090`)

| 8-GPU VAE Mode | Resolution | Tile Split (`B/GPU`) | Naive Cross-Switch (V / AV ms) | Switch-Aware @ `450 W` (V / AV ms) | Switch-Aware @ `500 W` (V / AV ms) | Speedup | Peak VRAM / GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NVFP4 (15-tile)` | `544×960` | `[2,2,2,2,2,2,2,1]` | `318.4 / 350.9` | `56.9 / 86.5` | **`54.3 / 84.9`** | **`5.60×`** | `2.38 GiB` |
| **`NVFP4 (15-tile)`** | **`768×1344`** | **`[2,2,2,2,2,2,2,1]`** | `395.5 / 428.1` | `69.9 / 98.7` | **`66.5 / 97.5`** | **`5.66×`** | **`2.39 GiB`** |
| `NVFP4 (15-tile)` | `1344×768` | `[2,2,2,2,2,2,2,1]` | `395.8 / 428.2` | `70.0 / 99.1` | **`66.6 / 97.5`** | **`5.66×`** | `2.39 GiB` |
| `FP8 (ov=64, 15-tile)` | `544×960` | `[2,2,2,2,2,2,2,1]` | `425.8 / 462.1` | `73.5 / 102.1` | **`71.1 / 102.0`** | **`5.79×`** | `3.45 GiB` |
| `FP8 (ov=64, 28-tile)` | `768×1344` | `[4,4,4,4,3,3,3,3]` | `853.2 / 889.5` | `146.5 / 171.2` | **`141.3 / 168.7`** | **`5.82×`** | `3.34 GiB` |

### 2.2 4-GPU Realita Component Breakdown (`4× RTX 5090`, `768×1344 RefA2VA`)

| Configuration | Power | Effective $S_{\text{comp}}$ | DiT (ms) | VAE (ms) | E2E (ms) | FPS | RTF | DiT Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `5fwd + deco_dense` + `FP8 ov=64 VAE` *(baseline)* | `450 W` | `12,708` | `891.5 ± 0.6` | `271.9` | `1163.4` | `14.61` | `1.642` | `20.10 GiB` |
| `5fwd + deco_dense` + `NVFP4 15t VAE` | `450 W` | `12,708` | `891.5 ± 0.6` | `163.1` | `1054.6` | `16.12` | `1.489` | `20.10 GiB` |
| `5fwd + deco_compact (4L dense)` + `NVFP4 15t VAE` | `450 W` | `5,652` | `734.1 ± 0.6` | `163.1` | `897.2` | `18.95` | `1.267` | `16.35 GiB` |
| `b4_4fwd + deco_compact (L0 dense)` + `FP8 ov=64 VAE` | `450 W` | `5,220` | `568.9 ± 0.8` | `271.9` | `840.8` | `20.22` | `1.187` | `16.09 GiB` |
| `b4_4fwd + deco_compact (L0 dense)` + `NVFP4 15t VAE` | `450 W` | `5,220` | `568.9 ± 0.8` | `163.1` | `732.0` | `23.22` | `1.033` | `16.09 GiB` |
| **`b4_4fwd + deco_compact (L0 dense)` + `NVFP4 15t VAE`** | **`500 W`** | **`5,220`** | **`524.3 ± 0.6`** | **`153.8`** | **`678.1`** | **`25.07`** | **`0.957`** | **`15.61 GiB`** |

---

## 3. Single-GPU (`1× RTX 5090 @ 450 W`) Multi-Resolution & `5s–60s` Continuous Scaling

### 3.1 RH-H3 Infinite Multi-Resolution Matrix (Including 21:9 CinemaScope & True 1080p)

| Resolution (Aspect) | Tokens $S_{37}$ | DiT 4-NFE (s) | DiT 6-NFE (s) | DiT Peak VRAM | 1-GPU FP8 VAE (`119f` s / fps) | VAE Peak VRAM | 5 s Window E2E | 15.0 s (`37+42+42`) E2E (RTF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `640×1152` (9:16) | `28,478` | `18.55` | `28.27` | `18.28 GiB` | `3.85 s` (`30.94 fps`) | `12.50 GiB` | **`22.64 s`** (`5.26 fps`) | **`77.09 s`** (`RTF 5.14`) |
| `768×1024` (3:4) | `30,302` | `20.64` | `30.95` | `18.63 GiB` | `4.24 s` (`28.05 fps`) | `13.51 GiB` | **`25.13 s`** (`4.74 fps`) | **`85.28 s`** (`RTF 5.69`) |
| `768×1344` (9:16) | `39,422` | `30.72` | `46.18` | `20.55 GiB` | `5.99 s` (`19.88 fps`) | `17.57 GiB` | **`36.95 s`** (`3.22 fps`) | **`126.36 s`** (`RTF 8.42`) |
| `1344×768` (16:9) | `39,422` | `30.72` | `46.11` | `20.55 GiB` | `6.00 s` (`19.82 fps`) | `17.57 GiB` | **`36.97 s`** (`3.22 fps`) | **`126.43 s`** (`RTF 8.43`) |
| `1536×672` (21:9) | `39,422` | `30.87` | `46.40` | `20.55 GiB` | `6.90 s` (`17.25 fps`) | `19.60 GiB` | **`38.01 s`** (`3.13 fps`) | **`129.70 s`** (`RTF 8.65`) |
| **`1056×1920` (1080p)** | `76,358` | `90.92` | `136.11` | **`28.21 GiB`** | `28.28 s` *(tiled BF16)* | `14.14 GiB` | **`119.45 s`** (`1.00 fps`) | Two-Pass `3+3`: **`116.26 s`** (5 s) |

### 3.2 Continuous Unextrapolated `5s / 15s / 30s / 60s` Rollout (`1× RTX 5090 @ 450 W`)

| Engine & Resolution | Duration (Frames) | Cum. DiT (s) | Stage Swap (s / %) | Cum. VAE (s) | **Total E2E (s)** | E2E FPS (RTF) | DiT Peak VRAM | VAE Peak VRAM | Host RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RH-H3 Infinite** `768×1344` | `5 s` (`119f`, 1w) | `30.62` | `0.256` (`0.69%`) | `6.06` | **`36.94`** *(-15.6% vs Realita)* | **`3.22`** (`7.45`) | **`20.348 GiB`** | `17.579 GiB` | **`6.8 MB`** |
| **RH-H3 Infinite** `768×1344` | `15 s` (`360f`, 3w) | `108.19` | `0.256` (`0.20%`) | `18.53` | `126.98` | `2.84` (`8.47`) | **`21.597 GiB`** | `17.580 GiB` | **`22.4 MB`** |
| **RH-H3 Infinite** `768×1344` | `30 s` (`720f`, 6w) | `226.24` | `0.256` (`0.10%`) | `37.19` | `263.69` | `2.73` (`8.79`) | **`21.597 GiB` (`Δ=0`)** | `17.580 GiB` | **`45.8 MB`** |
| **RH-H3 Infinite** `768×1344` | `60 s` (`1440f`, 12w) | `459.51` | `0.256` (**`0.05%`**) | `74.40` | `534.17` | `2.70` (`8.90`) | **`21.597 GiB` (`Δ=0`)** | `17.580 GiB` | **`92.4 MB`** |
| RH-H3 Infinite `768×1024` | `5 / 15 / 30 / 60 s` | `19.9 / 69.6 / 144.7 / 294.5` | `0.190` (`0.06%`) | `4.2 / 12.8 / 25.6 / 51.3` | `24.3 / 82.6 / 170.5 / 345.9` | `4.90 → 4.16` | **`19.412 GiB` (`Δ=0`)** | `13.521 GiB` | `5.2 → 70.5 MB` |
| **Realita SM120** `768×1344` | `5 s` (`119f`, 8c/7out) | `39.69` | `0.295` (`0.67%`) | `3.80` | `43.78` | `2.72` (`8.83`) | `28.956 GiB` | **`3.370 GiB`** | `16.40 GiB` |
| **Realita SM120** `768×1344` | `15 s` (`357f`, 22c/21out) | `70.92` | `0.295` (`0.36%`) | `11.43` | **`82.64`** *(`1.54×` faster)* | **`4.32`** (`5.56`) | `28.956 GiB` (`Δ=0`) | **`3.370 GiB`** | `16.41 GiB` |
| **Realita SM120** `768×1344` | `30 s` (`714f`, 43c/42out) | `118.11` | `0.295` (`0.21%`) | `22.90` | **`141.31`** *(`1.87×` faster)* | **`5.05`** (`4.75`) | `28.956 GiB` (`Δ=0`) | **`3.370 GiB`** | `16.43 GiB` |
| **Realita SM120** `768×1344` | `60 s` (`1428f`, 85c/84out) | `212.54` | `0.295` (**`0.11%`**) | `45.96` | **`258.79`** *(`2.06×` faster)* | **`5.52`** (`4.35`) | `28.956 GiB` (`Δ=0`) | **`3.370 GiB`** | `16.47 GiB` |
| **Realita SM120** `544×960` | `5 / 15 / 30 / 60 s` | `19.3 / 33.8 / 55.6 / 99.7` | `0.191` (`0.14%`) | `3.1 / 9.3 / 18.7 / 37.5` | `22.6 / 43.3 / 74.5 /` **`137.4`** | `5.26 →` **`10.40`** | `28.766 GiB` (`Δ=0`) | **`3.195 GiB`** | `9.08 → 9.12 GiB` |

---

## 4. Single-GPU Seam-Zero Two-Pass (`2+2` / `3+3` / `4+4` + True 1080p) & `9+3` Multi-Ref Ablations

### 4.1 Controlled 12-Arm Two-Pass & Upscaler Ablation (`1× RTX 5090 @ 450 W`, `T=37`, `119f = 4.96 s`, Same Seed)

| Arm (Direct Native Output) | Path (Pass 1 → Pass 2) | Upscaler | P1 / Up / P2 | DiT+Up (s) | Speedup | E2E (s) | DiT VRAM | `SFace` (↑) | `Lap` / `DoG` | `CER` (↓) | `StCr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1pass_4nfe_768x1344` *(baseline)* | `768×1344` (4) | None | `0 / 0 / 30.86 s` | `30.86` | `1.00×` | `36.92` | `20.76 GiB` | `0.8468` | `34.2 / 1.557` | **`0.0000`** | `0.970` |
| `1pass_6nfe_768x1344` *(baseline)* | `768×1344` (6) | None | `0 / 0 / 47.03 s` | `47.03` | `1.00×` *(6-step)* | `53.10` | `20.76 GiB` | `0.8652` | `36.2 / 1.619` | **`0.0000`** | `0.982` |
| **`2+2` (`2D_Conv_v1 t1`) ★ Fast** | `512×896` (2) → `768×1344` (2) | `2D_Conv_v1 (t1)` | `5.28 s / 312 ms / 15.61 s` | **`21.20`** | **`1.46×` (`-31.3%`)** | **`27.27`** | `20.76 GiB` | **`0.8762`** | `36.1 / 1.374` | **`0.0000`** | `0.983` |
| `3+3` (Trilinear control) | `512×896` (3) → `768×1344` (3) | Trilinear | `7.95 s / 0 ms / 23.54 s` | `31.49` | `1.49×` *(vs 6)* | `37.58` | `20.76 GiB` | `0.8669` | `57.1† / 1.685` | **`0.0000`** | `0.986` |
| `3+3` (`3D_Conv_v1 fp16`) | `512×896` (3) → `768×1344` (3) | `3D_Conv_v1` | `7.97 s / 501 ms / 23.58 s` | `32.05` | `1.47×` *(vs 6)* | `38.13` | `20.76 GiB` | `0.8661` | `41.2 / 1.441` | **`0.0000`** | `0.987` |
| **`3+3` (`2D_Conv_v1 t1`) ★ Quality** | `512×896` (3) → `768×1344` (3) | **`2D_Conv_v1 (t1)`** | `7.98 s / 313 ms / 23.57 s` | **`31.87`** | **`1.48×` (`-32.2%`)** | **`37.95`** | `20.76 GiB` | **`0.8668`** | **`41.1 / 1.428`** | **`0.0000`** | **`0.986`** |
| `4+4` (`2D_Conv_v1 t1`) Cinema Pro | `512×896` (4) → `768×1344` (4) | `2D_Conv_v1 (t1)` | `10.62 s / 312 ms / 31.45 s` | `42.38` | `1.11×` *(vs 6)* | `48.46` | `20.76 GiB` | `0.8731` | `42.6 / 1.508` | **`0.0000`** | **`0.990`** |
| **`3+3` Direct 1080p ★** | **`704×1280` (3) → `1056×1920` (3)** | **`2D_Conv_v1 (t1)`** | `19.69 s / 600 ms / 67.78 s` | **`88.06`** | **`1.55×` (`-35.3%` vs 6)** | **`116.26`** | **`28.44 GiB`** | **`0.8788`** | `27.8 / 1.479` | **`0.0000`** | **`0.988`** |
| `1pass_4nfe_1056x1920` | `1056×1920` (4) | None | `0 / 0 / 93.30 s` | `93.30` | `1.00×` *(4-step)* | `121.58` | `28.44 GiB` | `0.9040` | `29.6 / 1.406` | **`0.0000`** | `0.985` |

> `†` Trilinear (`Lap=57.1`) exhibits interpolation ringing artifacts verified under 1:1 visual zoom; `2D_Conv_v1 (t1)` delivers clean eyelash & skin micro-texture while running `1.6×` faster than `3D_Conv_v1`.

### 4.2 15 s Multi-Window Seam-Zero Tiers & Public Benchmark Comparison (8-Case Mean, 56 Videos)

| Model & Prompting Strategy (`1× RTX 5090`, 15 s = `3×5 s`) | 15 s E2E | DiT Peak VRAM | `SFace` Mean (Peak) | Face Det. | `Lap` / `DoG` | `T-L1` (↓ stable) | `h3-0029` EN WER (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cloud Baseline `H3-Enhanced` *(10-step Dense)* | Cloud | — | `0.248` (`0.516`) | `84%` | **`88.0 / 3.08`** | `9.09` | **`0.0000`** |
| Cloud Baseline `SD2.5` *(720p)* | Cloud | — | `0.285` (`0.592`) | `80%` | `22.9 / 1.92` | `5.03` | **`0.0000`** |
| **RH-H3 Infinite (`2+2`) + MasterDirector Agent ★** | **`87.0 s`** | **`21.38 GiB`** | **`0.382` (`0.659`)** | **`97%`** | `37.1 / 1.71` | **`3.41`** | **`0.0000`** |
| **RH-H3 Infinite (`4+4` Fix A+B, 6-Case Cinema Suite)** | `138.8–161.4 s` | `20.5–21.6 GiB` | Seam Max `0.42–1.74 ΔY` | `0` flashes | `DoG 1.53–3.04` | — | — |
| Realita SM120 (`1-Pass b4`) + Enhanced Prompt | `94.2 s` | `28.98 GiB` | `0.349` (`0.514`) | `92%` | `74.0 / 2.07` | `6.71` | `3.0000` *(no shot split)* |
| Realita SM120 (`1-Pass b4`) + Agent 3-Segment | `100.4 s` | `28.94 GiB` | **`0.418`** (`0.556`) | **`98%`** | `65.9 / 1.95` | `7.39` | — |

### 4.3 `9+3` Multi-Reference Adaptive Budgeter (`1× RTX 5090 @ 450 W`, `768×1344`, 4-NFE)

| Reference Slot Configuration | Budgeter | $S_{\text{ref}}$ | Total $S_w$ | H3 DiT 4-NFE (s) | vs. 1-Ref | H3 Peak VRAM | Realita 4-GPU DiT (`450 W`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0-Ref` (`T2VA`) | — | `0` | `38,094` | `29.37 ± 0.01` | `-4.5%` | `20.25 GiB` | — |
| `1-Img + 1-Aud` *(live baseline)* | Exact | `1,328` | `39,422` | `30.74 ± 0.01` | `0.0%` | `20.55 GiB` | `565.9 ms` (`18.91 GiB`) |
| `2-Img + 1-Aud` (`Y3` dual anchor) | ON | `1,776` | `39,870` | `31.31 ± 0.03` | `+1.9%` | `20.66 GiB` | `558.9 ms` (`18.76 GiB`) |
| `9-Img + 0-Vid + 3-Aud` | **ON** | `2,880` | `40,974` | **`32.66 ± 0.01`** | **`+6.2%`** | **`20.89 GiB`** | **`584.1 ms` (`19.22 GiB`)** |
| **`9-Img + 3-Vid(17f) + 3-Aud` (12-Slot Max)** | **ON** | **`7,164`** | **`45,258`** | **`38.22 ± 0.02`** | **`+24.3%`** | **`21.76 GiB`** | — |
| `9-Img + 0-Vid + 3-Aud` *(ablation)* | OFF | `10,032` | `48,126` | `41.97 ± 0.01` | `+36.5%` | `22.37 GiB` | `727.7 ms` (`21.76 GiB`) |
| `9-Img + 3-Vid(17f) + 3-Aud` *(ablation)* | OFF | `32,880` | `70,974` | `79.61 ± 0.02` | `+159.0%` (`2.08×` slower) | `27.09 GiB` (`+5.33 G`) | — |

---

## 5. Universal Single-File NVFP4-RHT16 Checkpoints & Isolated Cold-Load Benchmarks

Both engines share a unified SWIZZLE_32_4_4 tiled NVFP4-RHT16 single-file checkpoint format (`[N//128, K//64, 512]` scale tiles) that slices bit-exactly across `tp_size ∈ {1, 2, 4, 8}` with zero online quantization and zero legacy INT8c / LoRA / 135 GB BF16 dependencies at inference time.

### 5.1 Release Checkpoint Manifest & Verification

Official Hugging Face Weights Repo: **[https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights)**

| Checkpoint Filename | Exact Size | Tensors | Format & Embedded Metadata | Verified SHA-256 |
| :--- | :--- | :---: | :--- | :--- |
| [`rh_h3_infinite_exp4c_g080_nvfp4.safetensors`](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/rh_h3_infinite_exp4c_g080_nvfp4.safetensors) | **`11.67 GiB`** (`12.53 GB`, `12,528,603,744 B`) | `932` | `rh_h3_infinite_nvfp4_rht16_v1` (`do_rht=true`, `lora_merged=true`, Curve-AdaLN + `token_refiner` + `transformer_config_json`) | `26f50280d133f0330defbe8a9389d02112c5e97da9303e73bb825d97e70a32f6` |
| [`sensenova_realita_v1_nvfp4.safetensors`](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/sensenova_realita_v1_nvfp4.safetensors) | **`11.91 GiB`** (`12.79 GB`, `12,785,500,428 B`) | `844` | `sensenova_realita_nvfp4_rht16_v1` (`do_rht=true`, embedded `transformer_config_json` + `adaln_b4`/`adaln_std` + all 38 `non_block.*`) | `fd7891f55c82dc2f99ddecadb407620797efd420da0c5b73da6a5a07acb31e5b` |

### 5.2 Strict Single-FP4-Only Isolated E2E Verification (`unset PYTHONPATH`, 22/22 `.so` Built From Scratch)

All 6 GPU runs below executed inside a clean isolated install with `H3_INT8C_DIR`, `H3_LORA_PATH`, `REALITA_MODEL_DIR`, and `REALITA_NVFP4_DIR` explicitly set to nonexistent paths — proving **100% standalone single-file NVFP4 execution** across `1 / 4 / 8` GPUs:

| Isolated Run | GPUs | Single-FP4 DiT Load | Total Boot (vs. Legacy) | Steady Latency & Throughput | Peak VRAM / GPU | Verification |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **H3 1-GPU `2+2` Zero-API-Key Cinema** (`768×1344`) | `1× 5090` | **`2.71 s`** *(base `12.20 GiB`)* | **`6.3–6.7×` faster** *(vs. `17–18.1 s`)* | DiT `31.71 s` (`P1 17.26 s`, `LBH-2D 463.8 ms`, `P2 13.99 s`), VAE `9.29 s` | **`20.12 GiB`** (`< 24 GiB`) | `QA=76.2`, valid AV MP4 |
| **H3 4-GPU `TP4×CP1` Live** (`768×1344`, 4w) | `4× 5090` | **`2.92 s`** (`0.79 s + 2.13 s`) | **`46.7 s`** *(vs. `73.0 s`, **`-26.3 s`**)* | DiT `7.85 s`, VAE `1.86 s`, E2E `9.94 s` (`RTF 2.34`), `seam_mean 1.61` | `23.73 GiB` | Valid photorealistic AV MP4 |
| **H3 8-GPU `serve` (`TP4×CP2`)** (`768×1344`, W0+W1) | `8× 5090` | **`5.44 s`** (`0.81 s + 4.63 s`) | **`49.7 s`** (`52.0 s` HTTP vs. `89.9 s`, **`1.8×`**) | W1 `CONTINUE` via `/dev/shm` (`36 ms` IPC): DiT `3.07 s`, VAE `2.12 s`, Qwen `0.14 s` | `15.45–17.20 GiB` | Valid AV + clean SIGTERM |
| **Realita 1-GPU `Ref2VA`** (`544×960`, 5 s) | `1× 5090` | **`2.38 s`** *(base `10.16 GiB`)* | Zero 135 GB BF16 *(Qwen fallback `0.94 s`)* | DiT `31.20 s` (`3.27 fps`), VAE `11.35 s` (`8.98 fps`), E2E `42.98 s` (`2.37 fps`) | `28.85 GiB` *(VAE `3.29 GiB`)* | Valid photorealistic AV MP4 |
| **Realita 4-GPU `TP4×CP1` Live** (`640×1152`, 10c) | `4× 5090` | **`2.94 s`** (`4.87–4.90 GiB/GPU`) | **`41.65 s`** total stack | DiT `420.5 ms`, VAE `131.0 ms`, E2E `551.5 ms` (**`30.82 fps`**, `31.9` peak, `RTF 0.753`) | `18.04–19.87 GiB` | Valid photorealistic AV MP4 |
| **Realita 8-GPU `TP4×CP2` Live** (`768×1344`, 10c) | `8× 5090` | **`4.38 s`** (`3.38 s + 1.0 s` clone) | **`55.06 s`** total stack | Switch-Aware 8-GPU VAE `79.6–108.4 ms`, DiT `549.5 ms` (`475–533 ms` warm), **`24.69 fps`** (`27.6` peak) | `17.64–23.14 GiB` | Valid photorealistic AV MP4 |

---

## 6. Reproduction Commands

```bash
# 0. Verify hardware, PCIe topology, all 22 SM120 .so kernels, and single-file NVFP4 weights
rh-infinite doctor --strict

# 0b. Optional: Reproduce the universal single-file NVFP4 checkpoints from upstream sources
rh-infinite quantize --engine h3 --output ./models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors
rh-infinite quantize --engine realita --output ./models/sensenova_realita_v1_nvfp4.safetensors

# 1. Single-GPU RH-H3 Infinite Seam-Zero Two-Pass (2+2 / 3+3 / 4+4, zero API key)
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu --tier 2+2 \
  --storyboard examples/prompts/cinema_tiger.json --no-vlm-guard \
  --out-dir ./outputs/bench_h3_2p2

# 2. Single-GPU SenseNova-Realita SM120 (5s / 15s / 30s / 60s)
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine realita --gpus 1 --duration 15 --res 768x1344 --mode refa2va \
  --ref-image examples/assets/chloe_neon_en_768x1344.jpg \
  --ref-audio examples/assets/chloe_en.wav \
  --out ./outputs/bench_realita_15s.mp4

# 3. 4-GPU SenseNova-Realita SM120 Real-Time Live (25.1-26.3 fps @ 500 W)
sudo nvidia-smi -pl 500
CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live \
  --engine realita --gpus 4 --host-id chloe_neon_en_female --profile 768p_9x16_rt

# 4. 8-GPU SenseNova-Realita SM120 Real-Time Live (32.8-35.0 fps)
rh-infinite live --engine realita --gpus 8 --host-id chloe_neon_en_female --profile 768p_9x16_rt

# 5. 8-GPU RH-H3 Infinite Persistent Server + 768p Real-Time Live (RTF 0.966)
rh-infinite serve --engine h3 --gpus 8 --port 7870
rh-infinite live --engine h3 --gpus 8 --host-id chloe_neon_en_female --profile 768p_9x16_rt
```

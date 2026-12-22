# Changelog

## v1.1.0 — Single-Track Agent Refactor, 1080p VFX & Ref2 4-Canvas Residency

### Highlights
- **Single-Track Window-Native Agent (`rh_infinite/agent/`)**:
  - Consolidated legacy dual-track orchestration and compiler forks into unified `LiveAgentRuntime`, `WindowBrain`, `H3PromptCompiler`, `RealitaPromptCompiler`, and `HostRegistry`.
  - Added multi-emotion blending (`EMOTION_ACTIVE_THRESHOLD` / `EMOTION_DRAMATIC_THRESHOLD`), affect bias wiring, rollback history, and non-fantasy realistic guardrails.
  - Added dialogue script-language guard (`_infer_spoken_lang_tag`), baseline voice-mode reset, `BroadcastArbiter` empty-`user_id` normalization/dedup/scenario isolation, Chinese phrase-boundary splitting, sub-beat micro-action variation, and preempted `solo_talk` pivot isolation.
  - Replaced hardcoded `studio` / `indoor studio booth` phrases with scene-aware `_resolve_env_profile` (`outdoor` / `office_or_cafe` / `studio`), deduplicated per-trait `[Shot 1]` injection (`skin_makeup`, `lighting_fx`, `stage_bg`, `outfit`, `prop`), and added bounded `fx_ttl` decay for non-persisted try-on FX.
- **Live Server & Ref2 Performance (`rh_infinite/serve/`, `rh_infinite/demo_web/`)**:
  - Added 4-canvas co-residency for compact sparse Live prefixes (Base + Ref2 warm switching with zero eviction stalls) and split `prepare_media_gpu()` / `finish_gpu_encode()`.
  - Added `1080p_9x16_vfx` & `turbo` profiles, multi-aspect Quick-Cast cropper + VLM `host.yaml` inference, enlarged Ref2 upload panel with quick chips, danmaku playback countdown badges, and `AB-BA` deadlock fix in `demo_web/app.py`.
  - Added `ofa_interp` optical-flow interpolation and `upscale_span` support (`kernels/h3_native/h3_ofa_interp.cpp`, `rh_infinite/common/upscale_span.py`).
- **Release Hygiene**:
  - Added `.gitnexus/` to `.gitignore` and hygiene scan ignores, whitelisted active host voice WAVs (`linxi_yujie_zh.wav`, `yujie_warm_zh.wav`), removed unreferenced local duplicate assets, and sanitized `scripts/eval_live_agent.py`.

## v1.0.0 — Initial Open-Source Release of RH-H3-Infinite

### Highlights
- **Unified Blackwell SM120 Kernel Foundation (`kernels/` + `third_party/deco_attention/`)**:
  - Single-command `kernels/build.sh` (`--all | --h3 | --realita`) compiling all **22** SM120 CUDA C++ & OpenMP C++17 shared libraries into `./build/` with relocatable `$ORIGIN` runpaths and zero hardcoded host paths.
  - Strictly acyclic leaf `kernels/` package with zero-dependency `kernels/_lib_resolver.py` (`resolve_kernel_so`) and parameterized `nvfp4_engine.cu` / `NVFP4LinearPipeline` supporting both 4-GPU (`TP4xCP1`) and 8-GPU (`TP4xCP2`).
  - Full Apache-2.0 §4(a) compliance with `LICENSE`, `third_party/deco_attention/LICENSE`, and `THIRD_PARTY_NOTICES.md`.
- **Unified Decoupled Model Server (`rh_infinite/serve/`)**:
  - Persistent GPU weight residency (`--engine h3|realita --gpus 8|4|1`), `/v1/*` HTTP + `/dev/shm` zero-copy IPC, `HandleStore`, `CooperativeLease`, and LRU zero-recompile `DynamicCanvasManager`.
- **Pillar 3 — RH-H3 Infinite (`rh_infinite/h3_infinite/`)**:
  - Live driver supporting **8-GPU (`TP4xCP2`)**, **4-GPU (`TP4xCP1`)**, and **1-GPU (`Buffered Streaming`)**.
  - Pure-PyTorch + `einops` **LBH-2D Upscaler** (zero ComfyUI dependency) and **Seam-Zero Two-Pass** single-GPU engine (`2+2` / `3+3` / `4+4`, including true 1080p `1056x1920`).
  - **MasterDirector v4.1** (`9+3` multimodal asset orchestration, `<5 ms` deterministic prompt firewall, Cross-`CUT` 2-Ref closed-loop anchor harvesting, and zero-API-key `--storyboard ... --no-vlm-guard` mode).
- **Pillar 4 — SenseNova-Realita SM120 (`rh_infinite/realita/`)**:
  - Unified 2D mesh (`TP4xCP2` 8-GPU, `TP4xCP1` 4-GPU, `TP1xCP1` 1-GPU) with NVFP4-RHT16, DeCo-FP8 asymmetric KV cache, Qwen3-VL 50-layer NVFP4/FP8 encoders, and **Switch-Aware Two-Phase 8-GPU Parallel NVFP4+FP8 VAE**.
  - Unified **4-GPU (`25.1–26.3 fps`) & 8-GPU (`32.8–35.0 fps`)** interactive live driver and **1-GPU (`5s–60s`)** offline generator (`Ref2VA / RefA2V / RefA2VA`).
- **Pillar 5 — Bilingual Demo Web Studio & Unified CLI (`rh_infinite/demo_web/`, `rh_infinite/cli.py`)**:
  - Single `rh-infinite` CLI (`serve`, `live`, `cinema`, `generate`, `web`, `build-kernels`, `doctor`, `download`).
  - Bilingual (`EN ⇄ 中文`) Web Studio with top-bar Engine Switcher (`RH-H3 Infinite ⇄ SenseNova-Realita`), Live Studio, Cinema / Single-GPU Output, and fault-isolated multi-sink egress (MSE / RTMP / SRT / HLS / MP4).

# API Reference: Unified Model Server (`/v1/*`) & Demo Web Studio (`/api/v1/*`)

RH-H3-Infinite exposes two clean HTTP/SSE interfaces:

1. **Unified Persistent Model Server (`rh_infinite/serve/daemon.py`)**: Default `http://127.0.0.1:7870` (`/v1/*`) + zero-copy POSIX `/dev/shm` shared-memory arrays. Keeps heavy Blackwell SM120 weights resident for both `h3` and `realita` across `8 / 4 / 1` GPUs so thin clients attach in `~0.5 s`.
2. **Bilingual Demo Web Studio (`rh_infinite/demo_web/`)**: Default `http://0.0.0.0:8000` (`/api/v1/*`). Serves the zero-CDN bilingual (EN ⇄ ZH) web interface covering **Live Studio**, **RH-H3 Infinite `9+3` Cinema Studio**, and **SenseNova-Realita Single-GPU `5s–60s` Output**, plus real-time **Engine Switching** (`h3` ⇄ `realita`).

---

## 1. Unified Persistent Model Server (`/v1/*`)

Start the server once per machine:

```bash
rh-infinite serve --engine h3 --gpus 8 --host 127.0.0.1 --port 7870
# or:
rh-infinite serve --engine realita --gpus 4 --host 127.0.0.1 --port 7870
```

### Endpoints Overview

| Method | Path | Purpose |
| :---: | :--- | :--- |
| `GET` | `/v1/health` | Engine readiness, active `engine` (`h3`/`realita`), `topology`, GPU VRAM allocation, cached prefixes, active `HandleStore` count/RAM, and current `LeaseStatusResponse`. |
| `POST` | `/v1/lease/acquire` | Acquire the single-writer cooperative GPU lease (`owner`, `role`: `live\|cinema\|eval\|admin`, `preempt: bool`, `timeout_s`). Supports `< 0.2 s` preemption from Live to Cinema. |
| `POST` | `/v1/lease/release` | Release the GPU lease held by `owner`, allowing Live Studio to resume seamlessly. |
| `GET` | `/v1/lease/status` | Inspect current lease holder, role, acquisition timestamp, and `is_preempted` flag. |
| `POST` | `/v1/prefix/encode` | Encode and cache `0-Ref` or official `9+3` multimodal references (`<=9` images, `<=3` videos, `<=3` audios, `<=12` total; `width`/`height` 32-aligned) into a reusable `prefix_id`. |
| `POST` | `/v1/window/generate` | Render a single window/chunk batch (`latent_frames ∈ {17, 22, 27, 32, 37}`, `transition: CUT\|CONTINUE`, `parent_handle_id`, `steps: 4..8`, Realita `mode: ref2va\|refa2v\|refa2va`, `n_chunks`). Returns zero-copy `ShmArrayRef` descriptors (`rgb_shm`, `wav_shm`) + new immutable `handle_id`. |
| `POST` | `/v1/window/abort` | Preempt/abort an in-flight idle window by `abort_id` for ultra-low-latency danmaku response. |
| `POST` | `/v1/handles/release` | Release specific `handle_ids` or all handles owned by `owner` from CPU RAM `HandleStore`. |

### Zero-Copy `/dev/shm` Protocol (`ShmArrayRef`)

`/v1/window/generate` avoids HTTP binary serialization overhead by writing contiguous `uint8` RGB frames and `float32` stereo audio into a pre-faulted POSIX shared memory ring pool (`ShmRingPool`):

```json
{
  "ok": true,
  "handle_id": "h_8f3a1c2e",
  "width": 768,
  "height": 1344,
  "latent_frames": 37,
  "emit_frames": 102,
  "window_s": 4.25,
  "rgb_shm": { "name": "h3rng_ab12cd34_0", "shape": [102, 1344, 768, 3], "dtype": "uint8", "nbytes": 315801600, "pooled": true },
  "wav_shm": { "name": "h3rng_ab12cd34_1", "shape": [2, 136000], "dtype": "float32", "nbytes": 1088000, "pooled": true },
  "sample_rate": 32000,
  "engine": "h3"
}
```

Clients materialize arrays via `rh_infinite.serve.protocol.read_shm_array(ref, unlink=True)` (pooled ring slots are never unlinked by readers; one-shot oversized buffers are unlinked automatically after read).

### Example: Health & Cooperative Lease Check

```bash
curl -s http://127.0.0.1:7870/v1/health | jq .
curl -s -X POST http://127.0.0.1:7870/v1/lease/acquire \
  -H "Content-Type: application/json" \
  -d '{"owner":"cinema_cli","role":"cinema","preempt":true,"timeout_s":10}'
```

---

## 2. Demo Web Studio API (`/api/v1/*`)

Start the unified web studio:

```bash
rh-infinite web --engine h3 --host 0.0.0.0 --port 8000
```

### 2.1 Core Health, Engine Switcher & Live Studio Endpoints

| Method | Path | Purpose |
| :---: | :--- | :--- |
| `GET` | `/` | Bilingual (EN ⇄ ZH) Demo Web Studio SPA (`index.html`, zero external CDN — uses vendored `/static/vendor/hls.min.js`). |
| `GET` | `/api/v1/health` | Web studio version, active `engine` (`h3` \| `realita`), active `gpus` (`1` \| `4` \| `8`), `topology` badge, and `run_dir`. |
| `GET` | `/api/v1/engine` | Query active engine, GPU count, topology badge, and full dual-engine capability catalog. |
| `POST` | `/api/v1/engine` | Switch active engine/GPU tier (`{"engine": "h3"|"realita", "gpus": 1|4|8}`) and enqueue `switch_engine` control event. |
| `GET` | `/api/v1/stream.mp4` | Ultra-low-latency chunked fMP4 stream (`H.264 + 48 kHz AAC`) for Browser MSE, OBS Media Source, and VLC (legacy alias: `/stream.mp4`). |
| `GET` | `/api/v1/status` | Snapshot of active host, `presence_ui`, resolution, telemetry, recent windows, and egress status (legacy alias: `/api/status`). |
| `GET` | `/api/v1/events` | Server-Sent Events (SSE) stream of incremental live telemetry, transcripts, and viewer replies. |
| `GET` | `/api/v1/hosts` | Catalog of all installed `HostPackage`s (`configs/hosts/*/host.yaml`), `assets_installed` flags, profiles, and resolution presets. |
| `GET` | `/api/v1/config` | Effective redacted runtime configuration (stream keys & API keys masked). |
| `POST` | `/api/v1/chat` | Inject viewer danmaku, gift, join, or quiet cue (`type`: `chat\|gift\|silent\|join`, `nickname`, `text`, `gift_name`; alias: `/api/send`). |
| `POST` | `/api/v1/mode` | Switch live broadcast mode (`{"mode": "passive"|"proactive"}`; alias: `/api/mode`). |
| `POST` | `/api/v1/session/persona` | Hot-patch host name, title, scene tag, or presence UI (`< 50 ms`, zero stream interruption). |
| `POST` | `/api/v1/session/switch` | Zero-recompile live switch of `host`, 32-aligned `width`/`height`, custom `ref_image`/`ref_audio`, or `sparse_attn` (`auto\|on\|off`). |
| `POST` | `/api/v1/session/upload?kind=image\|audio` | Upload custom portrait (`.png`/`.jpg`/`.webp`) or reference voice (`.wav`) into the live run directory. |
| `GET` | `/api/v1/egress` | List active multi-sink egress targets (redacted URLs) and recording state. |
| `POST` | `/api/v1/egress/sinks` | Hot-start a zero-re-encode push sink (`protocol`: `rtmp\|rtmps\|srt\|hls`, `url`). Stream keys & passphrases are redacted in responses. |
| `DELETE` | `/api/v1/egress/sinks/{sink_id}` | Cleanly stop and remove an active external push sink. |
| `POST` | `/api/v1/egress/record` | Start or stop clean zero-re-encode MP4 recording (`{"action": "start"|"stop", "filename": "..."}`). |

### 2.2 RH-H3 Infinite Cinema Studio Endpoints (`cinema_api.py`)

| Method | Path | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/v1/model_server/status` | Proxy persistent model server `/v1/health` + cooperative lease status for the Studio UI monitor. |
| `GET` | `/api/v1/cinema/projects` | List all Cinema projects stored under `cinema_root`. |
| `POST` | `/api/v1/cinema/upload?kind=image\|video\|audio` | Upload multimodal `9+3` reference assets for a Cinema storyboard. |
| `POST` | `/api/v1/cinema/plan` | Run MasterDirector v4.1 one-prompt storyboard planning (`prompt`, `aspect_bucket`, `target_duration_s`, `user_assets`, `quality_tier: 2+2\|3+3\|4+4`, `backend: 1gpu\|serve`). |
| `GET` | `/api/v1/cinema/projects/{pid}` | Retrieve full `StoryboardPlan`, `AssetRegistry`, per-window status, and media URLs. |
| `PUT` | `/api/v1/cinema/projects/{pid}/windows/{wid}` | Co-pilot edit of a single window's beat, camera motion, duration (`latent_frames`), `9+3` refs, or override — validated immediately by the `< 5 ms` firewall (`HTTP 400` on invalid slot refs). |
| `POST` | `/api/v1/cinema/projects/{pid}/render` | Launch asynchronous project render (`backend: 1gpu\|serve`, `tier: 2+2\|3+3\|4+4`, optional `bgm_path` & `enable_vlm_guard`). |
| `GET` | `/api/v1/cinema/projects/{pid}/events` | SSE live per-shot render progress and preview URL stream. |
| `POST` | `/api/v1/cinema/projects/{pid}/windows/{wid}/reroll` | Reroll a single shot (`seed`) and losslessly re-assemble the master MP4 (`< 0.8 s` remux). |
| `GET` | `/api/v1/cinema/projects/{pid}/media/{rel_path}` | Serve per-shot MP4 previews, harvested anchor images/WAVs, thumbnails, and the final mastered MP4. |

### 2.3 SenseNova-Realita Single-GPU Output Endpoints (`realita_api.py`)

| Method | Path | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/v1/realita/presets` | Verified resolutions (`544×960`, `768×1344`, `768×1024`, `1344×768`), durations (`5/15/30/60 s`), driving modes (`ref2va/refa2v/refa2va`), and max `6` ref images. |
| `GET` | `/api/v1/realita/jobs` | List active and completed Realita single-GPU render jobs. |
| `POST` | `/api/v1/realita/upload?kind=image\|audio` | Upload reference image(s) (1–6) or voice/driving WAV audio for Realita single-GPU generation. |
| `POST` | `/api/v1/realita/generate` | Queue an async `RealitaSingleGPURunner` job (`prompt`, `duration_s`, 32-aligned `width`/`height`, `mode`, `ref_images`, `ref_audio`/`drive_audio`, `step_mode`, `attn_backend`, `vae_precision`). |
| `GET` | `/api/v1/realita/jobs/{job_id}` | Poll job status (`queued\|running\|done\|error`), E2E timing/VRAM metrics, and `mp4_url`/`wav_url`. |
| `GET` | `/api/v1/realita/jobs/{job_id}/events` | SSE progress stream for a Realita single-GPU render job. |
| `GET` | `/api/v1/realita/jobs/{job_id}/media/{filename}` | Download or stream rendered Realita MP4/WAV artifacts. |

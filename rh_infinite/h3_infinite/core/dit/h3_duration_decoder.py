"""Variable-duration multi-GPU (8/4/1 GPU) CUDA-Graph tiled VAE decoder (`h3_duration_decoder.py`)."""

from __future__ import annotations

import ctypes
import os as _os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib

from .decode_geom import GeomIO, GeomPost
from .h3_decode_graph import DecodeGraph
from .h3_decode_io import fuse_decoder
from .h3_geometry import GEOMETRIES


class DurationIO(GeomIO):
    def __init__(self, height: int, width: int, latent_frames: int) -> None:
        super().__init__(height, width)
        self.LT = latent_frames
        self.duration = ctypes.CDLL(str(resolve_kernel_lib("libh3_decode_duration.so")))
        self.duration.h3_decode_extract_t.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        self.duration.h3_decode_extract_t.restype = ctypes.c_int

    def call(self, name: str, *args, stream=None) -> None:
        if name != "extract":
            return super().call(name, *args, stream=stream)
        if stream is None:
            stream = torch.cuda.current_stream()
        x, y, t, h, w = args
        code = self.duration.h3_decode_extract_t(
            x.data_ptr(), y.data_ptr(), t, h, w, self.LT, self.LH, self.LW, stream.cuda_stream
        )
        if code:
            raise RuntimeError(f"Duration extract CUDA {code}")


class DurationDecoder(DecodeGraph):
    @torch.inference_mode()
    def __init__(
        self,
        vae,
        audio_vae,
        fused_rope: bool = True,
        height: int = 768,
        width: int = 1344,
        shared=None,
        latent_frames: int = 37,
        audio_frames: int = 207,
        output_frames: int = 120,
        encoder: str = "libx264",
        parallel_audio: bool = False,
        overlap_media: bool = False,
        eager_audio: bool = False,
        *,
        n_gpus: int | None = None,
    ) -> None:
        if (height, width) not in GEOMETRIES:
            raise ValueError(f"Unsupported geometry {height}x{width}")
        self.height = height
        self.width = width
        if encoder not in ("libx264", "h264_nvenc"):
            raise ValueError("Unsupported media encoder")
        self.media_encoder = encoder
        self.eager_audio = bool(eager_audio)
        self.parallel_audio = False if self.eager_audio else bool(parallel_audio)
        self.overlap_media = bool(overlap_media)
        assert latent_frames >= 7 and (latent_frames - 2) % 5 == 0
        self.latent_frames = latent_frames
        self.audio_frames = audio_frames
        self.output_frames = output_frames
        self.windows = (latent_frames - 2) // 5
        self.internal_frames = self.windows * 17 + 5
        assert 0 < output_frames <= self.internal_frames
        self.ys, _, _ = vae._split_tiles(height, 256, 64)
        self.xs, _, _ = vae._split_tiles(width, 256, 64)
        self.nx = len(self.xs)
        self.tile_count = len(self.ys) * self.nx
        started = time.perf_counter()
        self.shared_runtime = shared
        if shared is None:
            super().__init__(
                vae,
                audio_vae,
                packed_setup=True,
                transform=fuse_decoder if fused_rope else None,
                prepare_audio=False,
                n_gpus=n_gpus,
            )
        else:
            assert shared.fused_rope == fused_rope
            self.n_gpus = int(getattr(shared, "n_gpus", n_gpus or 8))
            self.vae = vae
            self.audio_vae = audio_vae
            self.operator = shared.operator
            self.pool = shared.pool
            self.replicas = shared.replicas

        assert self.tile_count >= self.n_gpus, f"Geometry {height}x{width} has {self.tile_count} tiles < n_gpus={self.n_gpus}"
        self.aud_dev = min(int(_os.environ.get("H3_AUDIO_DEV", str(self.n_gpus - 1))), self.n_gpus - 1)
        self.aud2_dev = min(int(_os.environ.get("H3_AUDIO2_DEV", str(max(0, self.n_gpus - 2)))), self.n_gpus - 1)
        self.enc_gpu = min(int(_os.environ.get("H3_ENC_GPU", str(self.n_gpus - 1))), self.n_gpus - 1)

        import imageio_ffmpeg
        import soundfile

        self.imageio_ffmpeg = imageio_ffmpeg
        self.soundfile = soundfile
        imageio_ffmpeg.get_ffmpeg_exe()

        self.io = DurationIO(height, width, latent_frames)
        self.post = GeomPost(height, width, self.ys, self.xs)
        self.lock = shared.lock if shared is not None else threading.Lock()
        self.encoder_pool = ThreadPoolExecutor(max_workers=2 if overlap_media else 1)
        self.calls = 0
        self.fused_rope = fused_rope
        self.raw_video = torch.empty((1, 24, latent_frames, height // 16, width // 16), device=0)
        self.raw_audio = torch.empty((2, 32, audio_frames), device=0)
        self.vmean = torch.tensor(vae.config.latents_mean, device=0)
        self.vstd = torch.tensor(vae.config.latents_std, device=0)
        self.amean = torch.tensor(audio_vae.config.latents_mean, device=0)
        self.astd = torch.tensor(audio_vae.config.latents_std, device=0)
        self.normal_audio = torch.empty((2, 32, audio_frames), device=0, dtype=torch.float32)
        self.z = []
        self.tile_store = []
        self.ready = []
        self.post_stream = []
        self.packed = []
        self.clip = []
        self.tail = []
        self.previous = []
        self.rgb = []
        self.invalid = []
        self.tail_ready = []
        self.output_ready = []
        self.task_map = {}
        self.tasks = [[] for _ in range(self.n_gpus)]
        for t in range(self.windows):
            for i in range(self.tile_count):
                rank = (t * self.tile_count + i) % self.n_gpus
                slot = len(self.tasks[rank])
                self.task_map[t, i] = (rank, slot)
                self.tasks[rank].append((t, i))
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                self.z.append(torch.empty((1, 24, latent_frames, height // 16, width // 16), device=d, dtype=torch.bfloat16))
                self.tile_store.append(torch.empty((len(self.tasks[d]), 3, 28, 256, 256), device=d, dtype=torch.bfloat16))
                self.ready.append([torch.cuda.Event() for _ in range(self.windows)])
                self.post_stream.append(torch.cuda.Stream(priority=-1))
        for t in range(self.windows):
            d = t % self.n_gpus
            with torch.cuda.device(d):
                self.packed.append(torch.empty((self.tile_count, 3, 28, 256, 256), device=d, dtype=torch.bfloat16))
                self.clip.append(torch.empty((3, 28, height, width), device=d, dtype=torch.bfloat16))
                self.tail.append(torch.empty((3, 5, height, width), device=d, dtype=torch.bfloat16))
                self.previous.append(torch.empty_like(self.tail[-1]))
                self.rgb.append(torch.empty((22 if t == self.windows - 1 else 17, height, width, 3), device=d, dtype=torch.uint8))
                self.invalid.append(torch.zeros(1, device=d, dtype=torch.int32))
                self.tail_ready.append(torch.cuda.Event())
                self.output_ready.append(torch.cuda.Event())
        self.host_video = torch.empty((self.internal_frames, height, width, 3), dtype=torch.uint8, pin_memory=True)
        self.ingest = torch.cuda.Stream(device=0)
        self.input_ready = torch.cuda.Event()
        if self.eager_audio:
            with torch.cuda.device(self.aud_dev):
                if (
                    shared is not None
                    and getattr(shared, "audio_decoder", None) is not None
                    and getattr(shared, "audio_projection", None) is not None
                ):
                    self.audio_decoder = shared.audio_decoder
                    self.audio_projection = shared.audio_projection
                    self.audio_stream = getattr(shared, "audio_stream", None) or torch.cuda.Stream()
                else:
                    replica = type(audio_vae).from_config(audio_vae.config)
                    replica.load_state_dict(audio_vae.state_dict(), assign=True)
                    self.audio_decoder = replica.decoder.to(self.aud_dev).eval()
                    self.audio_projection = replica.dec_in_proj.to(self.aud_dev).eval()
                    assert next(self.audio_decoder.parameters()).dtype == torch.float32
                    self.audio_stream = torch.cuda.Stream()
                self.audio_z = torch.empty((2, 32, audio_frames), device=self.aud_dev, dtype=torch.float32)
                self.audio_graph = None
                self.audio_in = None
                self.audio_out = None
                self.audio_done = torch.cuda.Event()
                self.host_audio = torch.empty((2, 1, audio_frames * 800), dtype=torch.float32, pin_memory=True)
        elif shared is not None and getattr(shared, "audio_frames", None) == audio_frames:
            for name in [
                "audio_decoder",
                "audio_projection",
                "audio_in",
                "audio_z",
                "audio_stream",
                "audio_out",
                "audio_graph",
                "audio_done",
                "host_audio",
            ]:
                setattr(self, name, getattr(shared, name))
        else:
            with torch.cuda.device(self.aud_dev):
                replica = type(audio_vae).from_config(audio_vae.config)
                replica.load_state_dict(audio_vae.state_dict(), assign=True)
                self.audio_decoder = replica.decoder.to(self.aud_dev).eval()
                self.audio_projection = replica.dec_in_proj.to(self.aud_dev).eval()
                assert next(self.audio_decoder.parameters()).dtype == torch.float32
                self.audio_in = torch.zeros((1, 32, audio_frames), device=self.aud_dev, dtype=torch.float32)
                self.audio_z = torch.empty((2, 32, audio_frames), device=self.aud_dev, dtype=torch.float32)
                self.audio_stream = torch.cuda.Stream()
                self.audio_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.audio_stream):
                    for _ in range(2):
                        self.audio_out = self.audio_decoder(self.audio_projection(self.audio_in)).float()
                self.audio_stream.synchronize()
                self.audio_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.audio_graph, stream=self.audio_stream):
                    self.audio_out = self.audio_decoder(self.audio_projection(self.audio_in)).float()
                self.audio_done = torch.cuda.Event()
                self.host_audio = torch.empty((2,) + tuple(self.audio_out.shape[1:]), dtype=torch.float32, pin_memory=True)
        self.second_audio = None
        if self.parallel_audio:
            with torch.cuda.device(self.aud2_dev):
                replica = type(audio_vae).from_config(audio_vae.config)
                replica.load_state_dict(audio_vae.state_dict(), assign=True)
                decoder = replica.decoder.to(self.aud2_dev).eval()
                projection = replica.dec_in_proj.to(self.aud2_dev).eval()
                inp = torch.zeros((1, 32, audio_frames), device=self.aud2_dev, dtype=torch.float32)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        output = decoder(projection(inp)).float()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = decoder(projection(inp)).float()
                self.second_audio = dict(
                    decoder=decoder,
                    projection=projection,
                    input=inp,
                    output=output,
                    stream=stream,
                    graph=graph,
                    done=torch.cuda.Event(),
                )
        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)
        self.setup_seconds = time.perf_counter() - started
        self.weight_pointers = [[p.data_ptr() for p in r[2].parameters()] for r in self.replicas]
        self.workspace_ready = True

    def release_workspace(self) -> None:
        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)
        for name in ("raw_video", "raw_audio", "normal_audio"):
            setattr(self, name, None)
        if getattr(self, "eager_audio", False):
            self.audio_z = None
        for name in ("z", "tile_store", "packed", "clip", "tail", "previous", "rgb", "invalid"):
            setattr(self, name, [])
        self.workspace_ready = False

    def prepare_workspace(self) -> None:
        if self.workspace_ready:
            return
        H, W, LT, AT = self.height, self.width, self.latent_frames, self.audio_frames
        self.raw_video = torch.empty((1, 24, LT, H // 16, W // 16), device=0)
        self.raw_audio = torch.empty((2, 32, AT), device=0)
        self.normal_audio = torch.empty((2, 32, AT), device=0)
        if getattr(self, "eager_audio", False):
            with torch.cuda.device(self.aud_dev):
                self.audio_z = torch.empty((2, 32, AT), device=self.aud_dev, dtype=torch.float32)
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                self.z.append(torch.empty((1, 24, LT, H // 16, W // 16), device=d, dtype=torch.bfloat16))
                self.tile_store.append(torch.empty((len(self.tasks[d]), 3, 28, 256, 256), device=d, dtype=torch.bfloat16))
        for t in range(self.windows):
            d = t % self.n_gpus
            with torch.cuda.device(d):
                self.packed.append(torch.empty((self.tile_count, 3, 28, 256, 256), device=d, dtype=torch.bfloat16))
                self.clip.append(torch.empty((3, 28, H, W), device=d, dtype=torch.bfloat16))
                self.tail.append(torch.empty((3, 5, H, W), device=d, dtype=torch.bfloat16))
                self.previous.append(torch.empty_like(self.tail[-1]))
                self.rgb.append(torch.empty((22 if t == self.windows - 1 else 17, H, W, 3), device=d, dtype=torch.uint8))
                self.invalid.append(torch.zeros(1, device=d, dtype=torch.int32))
        self.workspace_ready = True

    def _ingest(self, video: torch.Tensor, audio: torch.Tensor) -> None:
        assert video.shape == self.raw_video.shape and audio.shape == self.raw_audio.shape
        assert video.dtype == audio.dtype == torch.float32 and video.is_contiguous() and audio.is_contiguous()
        for value, target in [(video, self.raw_video), (audio, self.raw_audio)]:
            if value.is_cuda:
                with torch.cuda.device(value.device):
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream())
                with torch.cuda.device(0), torch.cuda.stream(self.ingest):
                    self.ingest.wait_event(event)
                    self.operator.copy_peer(target, value, self.ingest)
            else:
                with torch.cuda.device(0), torch.cuda.stream(self.ingest):
                    target.copy_(value, non_blocking=True)
        with torch.cuda.device(0), torch.cuda.stream(self.ingest):
            self.io.call(
                "normalize",
                self.raw_video,
                self.vmean,
                self.vstd,
                self.z[0],
                24,
                self.latent_frames * (self.height // 16) * (self.width // 16),
                1,
                stream=self.ingest,
            )
            self.io.call(
                "normalize_float",
                self.raw_audio,
                self.amean,
                self.astd,
                self.normal_audio,
                32,
                self.audio_frames,
                2,
                stream=self.ingest,
            )
            self.input_ready.record(self.ingest)

    @torch.inference_mode()
    def decode(self, video: torch.Tensor, audio: torch.Tensor, output_dir=None):
        with self.lock:
            started = time.perf_counter()
            self.prepare_workspace()
            self._ingest(video, audio)
            if self.eager_audio:
                with torch.cuda.device(self.aud_dev), torch.cuda.stream(self.audio_stream):
                    self.audio_stream.wait_event(self.input_ready)
                    self.operator.copy_peer(self.audio_z, self.normal_audio, self.audio_stream)
                    out_a = self.audio_decoder(self.audio_projection(self.audio_z)).float()
                    if tuple(out_a.shape) != tuple(self.host_audio.shape):
                        self.host_audio = torch.empty(tuple(out_a.shape), dtype=torch.float32, pin_memory=True)
                    self.host_audio.copy_(out_a, non_blocking=True)
                    self.audio_done.record(self.audio_stream)
                audio_events = [(self.aud_dev, self.audio_done)]
            elif self.parallel_audio:
                a = self.second_audio
                jobs = [
                    (self.aud2_dev, 0, a["stream"], a["input"], a["output"], a["graph"], a["done"]),
                    (self.aud_dev, 1, self.audio_stream, self.audio_in, self.audio_out, self.audio_graph, self.audio_done),
                ]
                for device, channel, stream, inp, output, graph, done in jobs:
                    with torch.cuda.device(device), torch.cuda.stream(stream):
                        stream.wait_event(self.input_ready)
                        self.operator.copy_peer(inp, self.normal_audio[channel : channel + 1], stream)
                        graph.replay()
                        self.host_audio[channel].copy_(output[0], non_blocking=True)
                        done.record(stream)
                audio_events = [(self.aud2_dev, a["done"]), (self.aud_dev, self.audio_done)]
            else:
                with torch.cuda.device(self.aud_dev), torch.cuda.stream(self.audio_stream):
                    self.audio_stream.wait_event(self.input_ready)
                    self.operator.copy_peer(self.audio_z, self.normal_audio, self.audio_stream)
                    for c in range(2):
                        self.audio_in.copy_(self.audio_z[c : c + 1])
                        self.audio_graph.replay()
                        self.host_audio[c].copy_(self.audio_out[0], non_blocking=True)
                    self.audio_done.record(self.audio_stream)
                audio_events = [(self.aud_dev, self.audio_done)]

            def wait_audio():
                for device, event in audio_events:
                    with torch.cuda.device(device):
                        event.synchronize()
                assert torch.isfinite(self.host_audio).all()
                return time.perf_counter() - started

            audio_waiter = self.encoder_pool.submit(wait_audio) if self.overlap_media else None
            queued = [threading.Event() for _ in range(self.windows)]
            producer_queued = [[threading.Event() for _ in range(self.windows)] for _ in range(self.n_gpus)]
            failure: list[BaseException] = []
            times: dict = {}
            outdir = Path(output_dir) if output_dir is not None else None
            if outdir:
                outdir.mkdir(parents=True, exist_ok=False)

            def consume():
                imageio_ffmpeg = self.imageio_ffmpeg
                sf = self.soundfile
                if not self.overlap_media:
                    times["audio_ready_seconds"] = wait_audio()
                writer = None
                if outdir:
                    if not self.overlap_media:
                        sf.write(
                            str(outdir / "audio.wav"),
                            self.host_audio[:, 0, : round(self.output_frames / 24 * 32000)].T.numpy(),
                            32000,
                        )
                    options = (
                        ["-shortest"]
                        if self.media_encoder == "libx264"
                        else [
                            "-preset",
                            "p4",
                            "-rc",
                            "vbr",
                            "-cq",
                            "18",
                            "-b:v",
                            "0",
                            "-bf",
                            "0",
                            "-gpu",
                            str(self.enc_gpu),
                            "-movflags",
                            "+faststart",
                            "-shortest",
                        ]
                    )
                    if self.overlap_media:
                        options = [x for x in options if x != "-shortest"]
                    media_name = "sample-video.mp4" if self.overlap_media else "sample-with-audio.mp4"
                    writer = imageio_ffmpeg.write_frames(
                        str(outdir / media_name),
                        (self.width, self.height),
                        fps=24,
                        codec=self.media_encoder,
                        quality=5 if self.media_encoder == "libx264" else None,
                        pix_fmt_in="rgb24",
                        pix_fmt_out="yuv420p",
                        audio_path=None if self.overlap_media else str(outdir / "audio.wav"),
                        audio_codec="aac",
                        output_params=options,
                    )
                    writer.send(None)
                try:
                    for t in range(self.windows):
                        queued[t].wait()
                        if failure:
                            raise RuntimeError("Producer failed") from failure[0]
                        with torch.cuda.device(t % self.n_gpus):
                            self.output_ready[t].synchronize()
                            assert self.invalid[t].item() == 0, "Nonfinite RGB before encoding"
                        times[f"window_{t}_ready_seconds"] = time.perf_counter() - started
                        if writer:
                            for f in range(t * 17, min((t + 1) * 17 if t < self.windows - 1 else self.internal_frames, self.output_frames)):
                                writer.send(self.host_video[f].numpy())
                finally:
                    if writer:
                        writer.close()
                times["video_encode_ready_seconds"] = time.perf_counter() - started
                if self.overlap_media:
                    times["audio_ready_seconds"] = audio_waiter.result()
                    if outdir:
                        sf.write(
                            str(outdir / "audio.wav"),
                            self.host_audio[:, 0, : round(self.output_frames / 24 * 32000)].T.numpy(),
                            32000,
                        )
                        mux_start = time.perf_counter()
                        command = [
                            imageio_ffmpeg.get_ffmpeg_exe(),
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-nostdin",
                            "-y",
                            "-i",
                            str(outdir / "sample-video.mp4"),
                            "-i",
                            str(outdir / "audio.wav"),
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a:0",
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-shortest",
                            "-movflags",
                            "+faststart",
                            str(outdir / "sample-with-audio.mp4"),
                        ]
                        subprocess.run(command, check=True, capture_output=True)
                        times["mux_seconds"] = time.perf_counter() - mux_start
                        (outdir / "sample-video.mp4").unlink()
                return time.perf_counter() - started

            consumer = self.encoder_pool.submit(consume)

            def enqueue(rank: int):
                with torch.inference_mode(), torch.cuda.device(rank):
                    stream, _, _, x, y, graph = self.replicas[rank]
                    with torch.cuda.stream(stream):
                        stream.wait_event(self.input_ready)
                        if rank:
                            self.operator.copy_peer(self.z[rank], self.z[0], stream)
                        if not self.overlap_media:
                            for device, event in audio_events:
                                if rank == device:
                                    stream.wait_event(event)
                        seen_windows = set()
                        for slot, (t, i) in enumerate(self.tasks[rank]):
                            ys = self.ys
                            xs = self.xs
                            self.io.call(
                                "extract", self.z[rank], x, t * 5, ys[i // self.nx] // 16, xs[i % self.nx] // 16, stream=stream
                            )
                            graph.replay()
                            self.operator.copy_peer(self.tile_store[rank][slot], y[0], stream)
                            if slot + 1 == len(self.tasks[rank]) or self.tasks[rank][slot + 1][0] != t:
                                self.ready[rank][t].record(stream)
                                producer_queued[rank][t].set()
                                seen_windows.add(t)
                        for t in range(self.windows):
                            if t not in seen_windows:
                                self.ready[rank][t].record(stream)
                                producer_queued[rank][t].set()

            def guarded_enqueue(rank: int):
                try:
                    enqueue(rank)
                except BaseException as exc:
                    failure.append(exc)
                    for row in producer_queued:
                        for event in row:
                            event.set()
                    raise

            def schedule():
                futures = [self.pool.submit(guarded_enqueue, d) for d in range(self.n_gpus)]
                for t in range(self.windows):
                    for d in range(self.n_gpus):
                        producer_queued[d][t].wait()
                    if failure:
                        raise RuntimeError("Producer submission failed") from failure[0]
                    post_dev = t % self.n_gpus
                    with torch.cuda.device(post_dev), torch.cuda.stream(self.post_stream[post_dev]):
                        s = self.post_stream[post_dev]
                        for d in range(self.n_gpus):
                            s.wait_event(self.ready[d][t])
                        for i in range(self.tile_count):
                            d, slot = self.task_map[t, i]
                            self.operator.copy_peer(self.packed[t][i], self.tile_store[d][slot], s)
                        self.post.stitch(self.packed[t], self.clip[t], s)
                        for c in range(3):
                            self.operator.copy_peer(self.tail[t][c], self.clip[t][c, 23:28], s)
                        self.tail_ready[t].record(s)
                        if t:
                            s.wait_event(self.tail_ready[t - 1])
                            self.operator.copy_peer(self.previous[t], self.tail[t - 1], s)
                        self.invalid[t].zero_()
                        self.post.temporal_rgb8(
                            self.clip[t],
                            self.previous[t] if t else None,
                            self.rgb[t],
                            self.invalid[t],
                            t == 0,
                            t == self.windows - 1,
                            s,
                        )
                        self.host_video[t * 17 : t * 17 + self.rgb[t].shape[0]].copy_(self.rgb[t], non_blocking=True)
                        self.output_ready[t].record(s)
                        queued[t].set()
                for future in futures:
                    future.result()

            try:
                schedule()
            except BaseException as exc:
                failure.append(exc)
                for event in queued:
                    event.set()
                try:
                    consumer.result()
                except BaseException:
                    pass
                if audio_waiter is not None:
                    try:
                        audio_waiter.result()
                    except BaseException:
                        pass
                raise
            for t in range(self.windows):
                with torch.cuda.device(t % self.n_gpus):
                    self.output_ready[t].synchronize()
            pixel_ready = time.perf_counter() - started
            media_ready = consumer.result()
            self.calls += 1
            return (
                self.host_video,
                self.host_audio[:, 0, :].unsqueeze(0),
                dict(
                    request=self.calls,
                    n_gpus=self.n_gpus,
                    pixel_audio_ready_seconds=max(pixel_ready, times["audio_ready_seconds"]),
                    video_pixel_ready_seconds=pixel_ready,
                    media_ready_seconds=media_ready,
                    parallel_audio=self.parallel_audio,
                    overlap_media=self.overlap_media,
                    total_seconds=time.perf_counter() - started,
                    windows=times,
                    fused_rope=self.fused_rope,
                    weights_reloaded=False,
                    graphs_recaptured=False,
                    video_tiles=self.windows * self.tile_count,
                    output=str(outdir / "sample-with-audio.mp4") if outdir else None,
                ),
            )

    def close(self) -> None:
        self.release_workspace()
        self.encoder_pool.shutdown(wait=True)
        if self.shared_runtime is None:
            super().close()
        else:
            for rank in range(self.n_gpus):
                torch.cuda.synchronize(rank)

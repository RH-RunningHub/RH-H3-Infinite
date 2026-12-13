"""Multi-GPU CUDA-Graph tiled VAE decoder (`h3_decode_graph.py`, supports `n_gpus=8|4|1`)."""

from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from .h3_cuda_attention_adapter import Attention, enable_all_peers


class DecodeGraph:
    def __init__(
        self,
        vae,
        audio_vae,
        packed_setup: bool = False,
        transform=None,
        prepare_audio: bool = True,
        *,
        n_gpus: int | None = None,
    ) -> None:
        started = time.perf_counter()
        if n_gpus is None:
            cnt = torch.cuda.device_count() if torch.cuda.is_available() else 8
            self.n_gpus = 4 if cnt == 4 else (1 if cnt == 1 else min(8, max(1, cnt)))
        else:
            self.n_gpus = int(n_gpus)

        self.vae, self.audio_vae = vae, audio_vae
        self.operator = Attention()
        enable_all_peers(self.operator, n_gpus=self.n_gpus)
        self.pool = ThreadPoolExecutor(max_workers=self.n_gpus)
        self.replicas = []
        self.setup_detail = []
        self.packed_setup = packed_setup
        source = torch.nn.ModuleList([vae.post_quant_conv, vae.decoder])
        packed = {}
        tensors = {}
        offsets = {}
        if packed_setup:
            for p in list(source.parameters()) + list(source.buffers()):
                assert p.device.type == "cpu" and p.is_contiguous()
                tensors.setdefault(p.dtype, []).append(p)
            for dtype, values in tensors.items():
                alignment = 256 // values[0].element_size()
                offset = 0
                layout = []
                for p in values:
                    offset = (offset + alignment - 1) // alignment * alignment
                    layout.append(offset)
                    offset += p.numel()
                packed[dtype] = torch.empty(offset, dtype=dtype, pin_memory=True)
                for p, offset in zip(values, layout):
                    packed[dtype][offset : offset + p.numel()].copy_(p.detach().flatten())
                offsets[dtype] = layout

            def load(rank: int):
                with torch.inference_mode(), torch.cuda.device(rank):
                    stream = torch.cuda.Stream()
                    memo = {}
                    with torch.cuda.stream(stream):
                        for dtype, values in tensors.items():
                            buffer = packed[dtype].to(rank, non_blocking=True)
                            for p, offset in zip(values, offsets[dtype]):
                                view = buffer[offset : offset + p.numel()].view(p.shape)
                                memo[id(p)] = (
                                    torch.nn.Parameter(view, requires_grad=False)
                                    if isinstance(p, torch.nn.Parameter)
                                    else view
                                )
                        modules = copy.deepcopy(source, memo)
                    stream.synchronize()
                    return stream, modules[0].eval(), modules[1].eval()

            preloaded = list(self.pool.map(load, range(self.n_gpus)))
        self.pack_and_load_seconds = time.perf_counter() - started if packed_setup else None
        for rank in range(self.n_gpus):
            begin = time.perf_counter()
            with torch.inference_mode(), torch.cuda.device(rank):
                if packed_setup:
                    stream, conv, decoder = preloaded[rank]
                else:
                    stream = torch.cuda.Stream()
                    conv = copy.deepcopy(vae.post_quant_conv).to(f"cuda:{rank}").eval()
                    decoder = copy.deepcopy(vae.decoder).to(f"cuda:{rank}").eval()
                if transform is not None:
                    transform(decoder)
                x = torch.zeros((1, 24, 7, 16, 16), dtype=conv.weight.dtype, device=rank)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        y = decoder(conv(x))
                stream.synchronize()
                loaded = time.perf_counter()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y = decoder(conv(x))
                stream.synchronize()
                self.replicas.append((stream, conv, decoder, x, y, graph))
                self.setup_detail.append(
                    dict(rank=rank, load_warmup_seconds=loaded - begin, capture_seconds=time.perf_counter() - loaded)
                )
        self.audio = {}
        audio_ranks = ((0, min(4, self.n_gpus - 1)) if self.n_gpus >= 2 else (0,)) if prepare_audio else ()
        for rank in sorted(set(audio_ranks)):
            with torch.inference_mode(), torch.cuda.device(rank):
                replica = type(audio_vae).from_config(audio_vae.config)
                replica.load_state_dict(audio_vae.state_dict(), assign=True)
                self.audio[rank] = (
                    replica.decoder.to(f"cuda:{rank}").eval(),
                    replica.dec_in_proj.to(f"cuda:{rank}").eval(),
                )
                torch.cuda.synchronize()
        self.setup_seconds = time.perf_counter() - started

    @torch.inference_mode()
    def __call__(self, video_latents, audio_latents, graph: bool = True, native_post: bool = False, rgb8: bool = False):
        start = time.perf_counter()
        vae = self.vae
        assert not rgb8 or native_post
        assert tuple(video_latents.shape) == (1, 24, 37, 48, 84), "Fixed 768p/5s geometry"
        device = video_latents.device
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        z = (video_latents * std + mean).to(vae.post_quant_conv.weight.dtype).cpu()
        mean = torch.tensor(self.audio_vae.config.latents_mean, device=audio_latents.device).view(1, -1, 1)
        std = torch.tensor(self.audio_vae.config.latents_std, device=audio_latents.device).view(1, -1, 1)
        az = (audio_latents * std + mean).cpu()
        ys, yh, yo = vae._split_tiles(768, 256, 64)
        xs, xw, xo = vae._split_tiles(1344, 256, 64)
        tasks = [[] for _ in range(self.n_gpus)]
        for t in range(7):
            for iy in range(4):
                for ix in range(7):
                    tasks[(t * 28 + iy * 7 + ix) % self.n_gpus].append((t, iy, ix))

        def worker(rank: int):
            with torch.inference_mode(), torch.cuda.device(rank):
                stream, conv, decoder, x, y, captured = self.replicas[rank]
                with torch.cuda.stream(stream):
                    latent = z.to(f"cuda:{rank}")
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    tiles = {}
                    wall_begin = time.perf_counter() - start
                    for t, iy, ix in tasks[rank]:
                        tile = latent[:, :, t * 5 : t * 5 + 7, ys[iy] // 16 : ys[iy] // 16 + 16, xs[ix] // 16 : xs[ix] // 16 + 16]
                        if graph:
                            x.copy_(tile)
                            captured.replay()
                            tiles[t, iy, ix] = y.clone()
                        else:
                            tiles[t, iy, ix] = decoder(conv(tile))
                    end.record()
                    waveform = None
                    if rank in self.audio:
                        dec, proj = self.audio[rank]
                        channel = 0 if rank == 0 else 1
                        value = az[channel : channel + 1].to(f"cuda:{rank}", next(dec.parameters()).dtype)
                        waveform = dec(proj(value)).float().cpu()
                    stream.synchronize()
                    return (
                        tiles,
                        waveform,
                        dict(
                            rank=rank,
                            tile_ms=begin.elapsed_time(end),
                            cpu_enqueue_start=wall_begin,
                            complete_seconds=time.perf_counter() - start,
                        ),
                    )

        outputs = list(self.pool.map(worker, range(self.n_gpus)))
        core_end = time.perf_counter()
        tiles = {key: value for items, _, _ in outputs for key, value in items.items()}

        if native_post and self.n_gpus >= 7:
            video, post_detail = self.native_post(tiles, rgb8=rgb8)
            a_r1 = min(4, self.n_gpus - 1)
            audio = torch.cat([outputs[0][1], outputs[a_r1][1]], dim=0).permute(1, 0, 2)
            assert (rgb8 or torch.isfinite(video).all()) and torch.isfinite(audio).all()
            return (
                video,
                audio,
                dict(
                    total_seconds=time.perf_counter() - start,
                    tile_audio_seconds=core_end - start,
                    post_seconds=time.perf_counter() - core_end,
                    workers=[x[2] for x in outputs],
                    tile_tasks_per_gpu=[len(t) for t in tasks],
                    graph=graph,
                    native_post=True,
                    rgb8=rgb8,
                    post_detail=post_detail,
                ),
            )

        def stitch_worker(rank: int):
            with torch.inference_mode(), torch.cuda.device(rank):
                stream = self.replicas[rank][0]
                clips = {}
                peer_bytes = 0
                with torch.cuda.stream(stream):
                    for t in range(rank, 7, self.n_gpus):
                        rows = []
                        for iy in range(4):
                            row = []
                            for ix in range(7):
                                source = tiles[t, iy, ix]
                                if source.device.index == rank:
                                    target = source
                                else:
                                    target = torch.empty_like(source, device=rank)
                                    self.operator.copy_peer(target, source, stream)
                                    peer_bytes += source.numel() * source.element_size()
                                row.append(target)
                            rows.append(row)
                        clips[t] = vae._stitch_tiles(rows, yo, xo).cpu()
                    stream.synchronize()
                return clips, peer_bytes

        stitched = list(self.pool.map(stitch_worker, range(self.n_gpus)))
        clips = {k: v for items, _ in stitched for k, v in items.items()}
        chunks = []
        overlap = None
        for t in range(7):
            clip = clips[t]
            for j in range(2):
                chunk = clip[:, :, j * 20 : (j + 1) * 20][:, :, vae.frame_pre_padding :]
                if j == 0:
                    if overlap is not None:
                        chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
                    chunks.append(chunk)
                else:
                    overlap = chunk
        chunks.append(overlap)
        video = torch.cat(chunks, dim=2)
        video = (
            video.float() * torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
            + torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        ).clamp(0, 1)
        a_r1 = min(4, self.n_gpus - 1)
        audio = torch.cat([outputs[0][1], outputs[a_r1][1]], dim=0).permute(1, 0, 2)
        assert video.shape == (1, 3, 124, 768, 1344)
        assert torch.isfinite(video).all() and torch.isfinite(audio).all()
        return (
            video,
            audio,
            dict(
                total_seconds=time.perf_counter() - start,
                tile_audio_seconds=core_end - start,
                post_seconds=time.perf_counter() - core_end,
                workers=[x[2] for x in outputs],
                tile_tasks_per_gpu=[len(t) for t in tasks],
                peer_bytes=sum(x[1] for x in stitched),
                graph=graph,
            ),
        )

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for rank in range(self.n_gpus):
            torch.cuda.synchronize(rank)
        self.replicas.clear()
        self.audio.clear()

    def native_post(self, tiles, rgb8: bool = False):
        from .h3_decode_post import DecodePost

        op = DecodePost()
        begin = time.perf_counter()

        def stitch_worker(rank: int):
            with torch.inference_mode(), torch.cuda.device(rank):
                stream = self.replicas[rank][0]
                with torch.cuda.stream(stream):
                    packed = torch.empty((28, 3, 28, 256, 256), dtype=torch.bfloat16, device=rank)
                    clip = torch.empty((3, 28, 768, 1344), dtype=torch.bfloat16, device=rank)
                    for i in range(28):
                        self.operator.copy_peer(packed[i], tiles[rank, i // 7, i % 7][0], stream)
                    op.stitch(packed, clip, stream)
                    tail = clip[:, 23:28].contiguous()
                    stream.synchronize()
                return clip, tail

        stitched = list(self.pool.map(stitch_worker, range(7)))
        stitch_end = time.perf_counter()
        video = torch.empty(
            (124, 768, 1344, 3) if rgb8 else (1, 3, 124, 768, 1344),
            dtype=torch.uint8 if rgb8 else torch.float32,
            pin_memory=True,
        )

        def temporal_worker(rank: int):
            with torch.inference_mode(), torch.cuda.device(rank):
                stream = self.replicas[rank][0]
                with torch.cuda.stream(stream):
                    clip = stitched[rank][0]
                    tail = None
                    if rank:
                        source = stitched[rank - 1][1]
                        tail = torch.empty_like(source, device=rank)
                        self.operator.copy_peer(tail, source, stream)
                    frames = 22 if rank == 6 else 17
                    if rgb8:
                        rgb = torch.empty((frames, 768, 1344, 3), dtype=torch.uint8, device=rank)
                        invalid = torch.zeros(1, dtype=torch.int32, device=rank)
                        op.temporal_rgb8(clip, tail, rgb, invalid, rank == 0, rank == 6, stream)
                        video[rank * 17 : rank * 17 + frames].copy_(rgb, non_blocking=True)
                    else:
                        rgb = torch.empty((3, frames, 768, 1344), dtype=torch.float32, device=rank)
                        op.temporal_rgb(clip, tail, rgb, rank == 0, rank == 6, stream)
                        for c in range(3):
                            video[0, c, rank * 17 : rank * 17 + frames].copy_(rgb[c], non_blocking=True)
                    stream.synchronize()
                    if rgb8:
                        assert invalid.item() == 0, "Nonfinite decoder output before RGB8 conversion"

        list(self.pool.map(temporal_worker, range(7)))
        return video, dict(stitch_seconds=stitch_end - begin, temporal_rgb_d2h_seconds=time.perf_counter() - stitch_end)

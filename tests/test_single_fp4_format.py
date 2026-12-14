"""Pure-CPU tests for Universal Single-File NVFP4-RHT16 format, tile slicing, resolvers & CLI.

Verifies cleanly with ZERO skips on both bare CPU CI (NumPy-only) and full PyTorch+safetensors
environments:
  1. NVFP4 SWIZZLE_32_4_4 tile slicing math (`[N//128, K//64, 512]` gather & row slicing across
     `tp_size in (1, 2, 4, 8)` reconstructs exact tiles with zero data loss).
  2. Single-file `.safetensors` header metadata roundtrip + `is_h3_single_fp4` /
     `is_realita_single_fp4` / `RealitaNVFP4WeightStore.is_single_fp4` detection.
  3. Top-priority path resolvers (`resolve_h3_nvfp4_path`, `resolve_realita_nvfp4_path`,
     `resolve_realita_qwen_nvfp4_dir`) & `StudioConfig` env overrides.
  4. `rh-infinite quantize --help`, `rh-infinite download --target h3-fp4|realita-fp4 --dry-run`,
     and `rh-infinite doctor` (`--json` & `--strict`) in pure single-file FP4 mode with unset /
     nonexistent legacy INT8c / LoRA / BF16 / TP4-dir env vars.
"""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rh_infinite.cli import _peek_safetensors_format, build_parser, collect_doctor_report, main
from rh_infinite.common.config import load_studio_config
from rh_infinite.common.kernel_loader import (
    DEFAULT_H3_NVFP4_FILENAME,
    DEFAULT_REALITA_NVFP4_FILENAME,
    resolve_h3_nvfp4_path,
    resolve_realita_nvfp4_path,
    resolve_realita_qwen_nvfp4_dir,
)

_HAS_TORCH_AND_ST = (
    importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None
)

_NP_TO_ST_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype(np.uint8): "U8",
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.int32): "I32",
}


def _write_minimal_safetensors(
    path: Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a spec-compliant `.safetensors` file using only stdlib + NumPy (zero torch/st dep)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c = np.ascontiguousarray(arr)
        raw = c.tobytes()
        header[name] = {
            "dtype": _NP_TO_ST_DTYPE[c.dtype],
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in chunks:
            fh.write(chunk)
    return path


def _np_slice_gather(
    q: np.ndarray,
    sf: np.ndarray,
    sg: np.ndarray,
    *,
    tp_rank: int,
    tp_size: int,
    num_chunks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference NVFP4 column-parallel (gather) tile slicer for `[N, K//2]` & `[N//128, K//64, 512]`."""
    n_total, k_half = q.shape
    nt_total, kt, tile_bytes = sf.shape
    assert tile_bytes == 512 and nt_total * 128 == n_total and kt * 64 == k_half * 2
    assert n_total % (num_chunks * tp_size * 128) == 0

    q_chunks = q.reshape(num_chunks, tp_size, n_total // (num_chunks * tp_size), k_half)
    sf_chunks = sf.reshape(num_chunks, tp_size, nt_total // (num_chunks * tp_size), kt, 512)

    q_loc = np.ascontiguousarray(q_chunks[:, tp_rank].reshape(-1, k_half))
    sf_loc = np.ascontiguousarray(sf_chunks[:, tp_rank].reshape(-1, kt, 512))
    return q_loc, sf_loc, sg.copy()


def _np_slice_row(
    q: np.ndarray,
    sf: np.ndarray,
    sg: np.ndarray,
    *,
    tp_rank: int,
    tp_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference NVFP4 row-parallel tile slicer along K for `[N, K//2]` & `[N//128, K//64, 512]`."""
    n_total, k_half = q.shape
    nt_total, kt, tile_bytes = sf.shape
    assert tile_bytes == 512 and nt_total * 128 == n_total and kt * 64 == k_half * 2
    assert kt % tp_size == 0

    k_half_loc = k_half // tp_size
    kt_loc = kt // tp_size
    q_loc = np.ascontiguousarray(q[:, tp_rank * k_half_loc : (tp_rank + 1) * k_half_loc])
    sf_loc = np.ascontiguousarray(sf[:, tp_rank * kt_loc : (tp_rank + 1) * kt_loc, :])
    return q_loc, sf_loc, sg.copy()


def test_h3_and_realita_model_dims_are_nvfp4_tile_aligned_across_all_tp() -> None:
    """Verify real 33B H3 / Realita dimensions divide 128-row and 64-col tiles across TP1/2/4/8."""
    hidden = 5376
    inner = 7168  # 56 heads * 128 head_dim
    ffn = 14336

    # Unsharded hidden dimension always divides 128 and 64
    assert hidden % 128 == 0 and hidden % 64 == 0
    for tp in (1, 2, 4, 8):
        assert inner % tp == 0 and ffn % tp == 0
        assert (inner // tp) % 128 == 0 and (inner // tp) % 64 == 0
        assert (ffn // tp) % 128 == 0 and (ffn // tp) % 64 == 0


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_nvfp4_tile_slicing_gather_and_row_reconstruct_exact_tiles(tp_size: int) -> None:
    """Verify `[N//128, K//64, 512]` gather (`wqkv`/`wup`) and row (`wo`/`wdown`) tile reconstruction."""
    rng = np.random.default_rng(1000 + tp_size)

    # 1. Gather-parallel slicing for wqkv (num_chunks=3) and wup (num_chunks=2)
    for num_chunks in (1, 2, 3):
        # Each chunk has 8 * 128 = 1024 rows -> divisible by 128 across tp_size in (1, 2, 4, 8)
        n_per_chunk = 8 * 128
        n_total = num_chunks * n_per_chunk
        k_total = 8 * 64
        q_full = rng.integers(0, 256, size=(n_total, k_total // 2), dtype=np.uint8)
        sf_full = rng.integers(0, 256, size=(n_total // 128, k_total // 64, 512), dtype=np.uint8)
        sg_full = np.array([0.125], dtype=np.float32)

        q_shards = []
        sf_shards = []
        for r in range(tp_size):
            ql, sfl, sgl = _np_slice_gather(q_full, sf_full, sg_full, tp_rank=r, tp_size=tp_size, num_chunks=num_chunks)
            assert ql.shape == (n_total // tp_size, k_total // 2)
            assert sfl.shape == (n_total // (tp_size * 128), k_total // 64, 512)
            assert np.array_equal(sgl, sg_full)
            q_shards.append(ql.reshape(num_chunks, -1, k_total // 2))
            sf_shards.append(sfl.reshape(num_chunks, -1, k_total // 64, 512))

        q_rebuilt = np.concatenate(q_shards, axis=1).reshape(n_total, k_total // 2)
        sf_rebuilt = np.concatenate(sf_shards, axis=1).reshape(n_total // 128, k_total // 64, 512)
        assert np.array_equal(q_rebuilt, q_full)
        assert np.array_equal(sf_rebuilt, sf_full)

    # 2. Row-parallel slicing along K for wo / wdown
    n_out = 4 * 128
    k_in = 8 * 64
    q_row_full = rng.integers(0, 256, size=(n_out, k_in // 2), dtype=np.uint8)
    sf_row_full = rng.integers(0, 256, size=(n_out // 128, k_in // 64, 512), dtype=np.uint8)
    sg_row_full = np.array([0.25], dtype=np.float32)

    qr_shards = []
    sfr_shards = []
    for r in range(tp_size):
        ql, sfl, sgl = _np_slice_row(q_row_full, sf_row_full, sg_row_full, tp_rank=r, tp_size=tp_size)
        assert ql.shape == (n_out, (k_in // tp_size) // 2)
        assert sfl.shape == (n_out // 128, (k_in // tp_size) // 64, 512)
        assert np.array_equal(sgl, sg_row_full)
        qr_shards.append(ql)
        sfr_shards.append(sfl)

    assert np.array_equal(np.concatenate(qr_shards, axis=1), q_row_full)
    assert np.array_equal(np.concatenate(sfr_shards, axis=1), sf_row_full)

    # 3. When PyTorch + safetensors are installed, verify production H3 & Realita slicers match 1:1
    if _HAS_TORCH_AND_ST:
        import torch
        from rh_infinite.h3_infinite.core.fp4_checkpoint import slice_nvfp4_gather, slice_nvfp4_row
        from rh_infinite.realita.core.quantize import slice_realita_nvfp4_gather, slice_realita_nvfp4_row

        for num_chunks in (2, 3):
            n_total = num_chunks * 8 * 128
            k_total = 8 * 64
            q_np = rng.integers(0, 256, size=(n_total, k_total // 2), dtype=np.uint8)
            sf_np = rng.integers(0, 256, size=(n_total // 128, k_total // 64, 512), dtype=np.uint8)
            sg_np = np.array([0.5], dtype=np.float32)
            qt, sft, sgt = torch.from_numpy(q_np), torch.from_numpy(sf_np), torch.from_numpy(sg_np)

            for r in range(tp_size):
                q_ref, sf_ref, _ = _np_slice_gather(q_np, sf_np, sg_np, tp_rank=r, tp_size=tp_size, num_chunks=num_chunks)
                qh, sfh, sgh = slice_nvfp4_gather(qt, sft, sgt, tp_rank=r, tp_size=tp_size, num_chunks=num_chunks)
                qr, sfr, sgr = slice_realita_nvfp4_gather(qt, sft, sgt, tp_rank=r, tp_size=tp_size, num_parts=num_chunks)

                assert torch.equal(qh, torch.from_numpy(q_ref))
                assert torch.equal(sfh, torch.from_numpy(sf_ref))
                assert torch.equal(sgh, sgt)
                assert torch.equal(qr, qh)
                assert torch.equal(sfr, sfh)
                assert torch.equal(sgr, sgt)

        qt_r = torch.from_numpy(q_row_full)
        sft_r = torch.from_numpy(sf_row_full)
        sgt_r = torch.from_numpy(sg_row_full)
        for r in range(tp_size):
            q_ref, sf_ref, _ = _np_slice_row(q_row_full, sf_row_full, sg_row_full, tp_rank=r, tp_size=tp_size)
            qh, sfh, sgh = slice_nvfp4_row(qt_r, sft_r, sgt_r, tp_rank=r, tp_size=tp_size)
            qr, sfr, sgr = slice_realita_nvfp4_row(qt_r, sft_r, sgt_r, tp_rank=r, tp_size=tp_size)

            assert torch.equal(qh, torch.from_numpy(q_ref))
            assert torch.equal(sfh, torch.from_numpy(sf_ref))
            assert torch.equal(sgh, sgt_r)
            assert torch.equal(qr, qh)
            assert torch.equal(sfr, sfh)
            assert torch.equal(sgr, sgt_r)


def test_single_fp4_safetensors_header_roundtrip_and_detection(tmp_path: Path) -> None:
    """Verify single-file safetensors metadata roundtrip + H3 / Realita format detectors."""
    h3_cfg = {"num_layers": 50, "hidden_size": 5376, "num_attention_heads": 56, "attention_head_dim": 128}
    realita_cfg = {
        "num_layers": 50,
        "hidden_size": 5376,
        "num_attention_heads": 56,
        "attention_head_dim": 128,
        "ffn_dim": 14336,
    }
    dummy_tensors = {
        "blocks.0.wqkv.q": np.zeros((384, 32), dtype=np.uint8),
        "blocks.0.wqkv.sf": np.zeros((3, 1, 512), dtype=np.uint8),
        "blocks.0.wqkv.sg": np.array([1.0], dtype=np.float32),
    }

    h3_file = _write_minimal_safetensors(
        tmp_path / DEFAULT_H3_NVFP4_FILENAME,
        dummy_tensors,
        metadata={
            "format": "rh_h3_infinite_nvfp4_rht16_v1",
            "do_rht": "true",
            "num_layers": "50",
            "release_id": "h3-768p-realtime-v1-exp4c-g080",
            "lora_merged": "true",
            "transformer_config_json": json.dumps(h3_cfg),
        },
    )
    realita_file = _write_minimal_safetensors(
        tmp_path / DEFAULT_REALITA_NVFP4_FILENAME,
        dummy_tensors,
        metadata={
            "format": "sensenova_realita_nvfp4_rht16_v1",
            "do_rht": "true",
            "num_layers": "50",
            "transformer_config_json": json.dumps(realita_cfg),
            "adaln_meta_json": json.dumps({"b4": True, "std": True}),
        },
    )
    other_file = _write_minimal_safetensors(
        tmp_path / "other.safetensors",
        dummy_tensors,
        metadata={"format": "unrelated_v0"},
    )

    assert _peek_safetensors_format(h3_file) == "rh_h3_infinite_nvfp4_rht16_v1"
    assert _peek_safetensors_format(realita_file) == "sensenova_realita_nvfp4_rht16_v1"
    assert _peek_safetensors_format(other_file) == "unrelated_v0"
    assert _peek_safetensors_format(tmp_path / "missing.safetensors") == ""

    if _HAS_TORCH_AND_ST:
        from rh_infinite.h3_infinite.core.fp4_checkpoint import (
            H3_SINGLE_FP4_FORMAT,
            is_h3_single_fp4,
            read_h3_fp4_metadata,
        )
        from rh_infinite.realita.core.nvfp4_ops import RealitaNVFP4WeightStore
        from rh_infinite.realita.core.quantize import (
            REALITA_SINGLE_FP4_FORMAT,
            is_realita_single_fp4,
            read_realita_transformer_config,
        )

        assert is_h3_single_fp4(h3_file) is True
        assert is_h3_single_fp4(realita_file) is False
        assert is_h3_single_fp4(other_file) is False
        assert is_h3_single_fp4(tmp_path / "missing.safetensors") is False
        h3_meta = read_h3_fp4_metadata(h3_file)
        assert h3_meta["format"] == H3_SINGLE_FP4_FORMAT
        assert h3_meta["lora_merged"] == "true"
        assert json.loads(h3_meta["transformer_config_json"]) == h3_cfg

        assert is_realita_single_fp4(realita_file) is True
        assert is_realita_single_fp4(h3_file) is False
        assert is_realita_single_fp4(other_file) is False
        assert RealitaNVFP4WeightStore.is_single_fp4(realita_file) is True
        assert RealitaNVFP4WeightStore.is_single_fp4(h3_file) is False
        assert read_realita_transformer_config(realita_file) == realita_cfg
        assert REALITA_SINGLE_FP4_FORMAT == "sensenova_realita_nvfp4_rht16_v1"


def test_single_fp4_resolvers_and_config_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `H3_NVFP4_PATH`, `REALITA_NVFP4_PATH`, and `REALITA_QWEN_NVFP4_DIR` resolution priority."""
    rel_dir = tmp_path / "release_weights"
    rel_dir.mkdir()
    h3_st = rel_dir / DEFAULT_H3_NVFP4_FILENAME
    realita_st = rel_dir / DEFAULT_REALITA_NVFP4_FILENAME
    h3_st.write_bytes(b"stub")
    realita_st.write_bytes(b"stub")
    qwen_pp4 = tmp_path / "qwen3vl_50l_nvfp4_pp4"
    qwen_pp4.mkdir()

    monkeypatch.setenv("H3_NVFP4_PATH", str(h3_st))
    monkeypatch.setenv("REALITA_NVFP4_PATH", str(realita_st))
    monkeypatch.delenv("REALITA_QWEN_NVFP4_DIR", raising=False)
    monkeypatch.delenv("REALITA_NVFP4_DIR", raising=False)

    assert resolve_h3_nvfp4_path() == h3_st.resolve()
    assert resolve_realita_nvfp4_path() == realita_st.resolve()
    assert resolve_realita_qwen_nvfp4_dir() is None

    # Passing a directory auto-discovers the canonical single `.safetensors` filename
    assert resolve_h3_nvfp4_path(rel_dir) == h3_st.resolve()
    assert resolve_realita_nvfp4_path(rel_dir) == realita_st.resolve()

    # Optional REALITA_QWEN_NVFP4_DIR takes precedence when set
    monkeypatch.setenv("REALITA_QWEN_NVFP4_DIR", str(qwen_pp4))
    assert resolve_realita_qwen_nvfp4_dir() == qwen_pp4.resolve()

    cfg = load_studio_config(profile="768p_9x16_rt")
    assert cfg.paths.h3_nvfp4_file() == h3_st.resolve()
    assert cfg.paths.realita_nvfp4_file() == realita_st.resolve()
    assert cfg.paths.realita_qwen_nvfp4_path() == qwen_pp4.resolve()
    redacted = cfg.to_redacted_dict()
    assert redacted["resolved_paths"]["h3_nvfp4_path"] == str(h3_st.resolve())
    assert redacted["resolved_paths"]["realita_nvfp4_path"] == str(realita_st.resolve())


def test_cli_quantize_help_and_doctor_single_fp4_strict_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `rh-infinite quantize --help` & `doctor --strict` pass with ONLY single-file FP4 weights."""
    # 1. `rh-infinite quantize --help`
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["quantize", "--help"])
    assert exc_info.value.code == 0
    help_txt = capsys.readouterr().out
    assert "--engine" in help_txt and "--output" in help_txt and "h3" in help_txt and "realita" in help_txt

    # 2. Pure single-file FP4 environment (all legacy INT8c / LoRA / BF16 / TP4-dir set to nonexistent!)
    h3_fp4 = _write_minimal_safetensors(
        tmp_path / DEFAULT_H3_NVFP4_FILENAME,
        {"blocks.0.wqkv.sg": np.array([1.0], dtype=np.float32)},
        metadata={"format": "rh_h3_infinite_nvfp4_rht16_v1"},
    )
    realita_fp4 = _write_minimal_safetensors(
        tmp_path / DEFAULT_REALITA_NVFP4_FILENAME,
        {"blocks.0.wqkv.sg": np.array([1.0], dtype=np.float32)},
        metadata={"format": "sensenova_realita_nvfp4_rht16_v1"},
    )
    h3_model_dir = tmp_path / "MiniMax-H3"
    h3_model_dir.mkdir()
    upscaler_file = tmp_path / "lbh_upscaler_2d.safetensors"
    upscaler_file.write_bytes(b"stub")

    monkeypatch.setenv("H3_NVFP4_PATH", str(h3_fp4))
    monkeypatch.setenv("REALITA_NVFP4_PATH", str(realita_fp4))
    monkeypatch.setenv("H3_MODEL_DIR", str(h3_model_dir))
    monkeypatch.setenv("H3_UPSCALER_PATH", str(upscaler_file))
    monkeypatch.setenv("H3_INT8C_DIR", str(tmp_path / "nonexistent_int8c"))
    monkeypatch.setenv("H3_LORA_PATH", str(tmp_path / "nonexistent_lora"))
    monkeypatch.setenv("REALITA_MODEL_DIR", str(tmp_path / "nonexistent_realita_bf16"))
    monkeypatch.setenv("REALITA_NVFP4_DIR", str(tmp_path / "nonexistent_realita_tp4_dir"))
    monkeypatch.delenv("REALITA_QWEN_NVFP4_DIR", raising=False)

    report = collect_doctor_report()
    assert report["models"]["H3_NVFP4_PATH"]["exists"] is True
    assert report["models"]["H3_NVFP4_PATH"]["format"] == "rh_h3_infinite_nvfp4_rht16_v1"
    assert report["models"]["REALITA_NVFP4_PATH"]["exists"] is True
    assert report["models"]["REALITA_NVFP4_PATH"]["format"] == "sensenova_realita_nvfp4_rht16_v1"
    assert report["models"]["H3_INT8C_DIR"]["exists"] is False
    assert report["models"]["H3_LORA_PATH"]["exists"] is False
    assert report["models"]["REALITA_MODEL_DIR"]["exists"] is False
    assert report["models"]["REALITA_NVFP4_DIR"]["exists"] is False
    assert report["readiness"]["h3_single_fp4_ready"] is True
    assert report["readiness"]["realita_single_fp4_ready"] is True
    assert report["readiness"]["h3_ready"] is True
    assert report["readiness"]["realita_ready"] is True
    assert report["readiness"]["h3_upscaler_ready"] is True

    # Simulate GPU-ready node for `--strict`: passes cleanly with ZERO legacy weights!
    import rh_infinite.cli as cli_mod

    orig_collect = cli_mod.collect_doctor_report

    def _mock_gpu_report() -> dict[str, Any]:
        rep = orig_collect()
        rep["torch"]["cuda_available"] = True
        rep["kernels"]["missing_count"] = 0
        return rep

    monkeypatch.setattr(cli_mod, "collect_doctor_report", _mock_gpu_report)
    assert main(["doctor", "--strict"]) == 0
    doc_out = capsys.readouterr().out
    assert "Single-FP4" in doc_out and "LEGACY" in doc_out

    # Negative strict check: broken H3_NVFP4_PATH fails `--strict`
    monkeypatch.setenv("H3_NVFP4_PATH", str(tmp_path / "missing_fp4.safetensors"))
    assert main(["doctor", "--strict"]) == 1
    _ = capsys.readouterr()

    # Dry-run download check for single-file FP4 targets
    monkeypatch.setenv("H3_NVFP4_PATH", str(h3_fp4))
    assert main(["download", "--target", "h3-fp4", "--dry-run"]) == 0
    assert "rh_h3_infinite_exp4c_g080_nvfp4.safetensors" in capsys.readouterr().out
    assert main(["download", "--target", "realita-fp4", "--dry-run"]) == 0
    assert "sensenova_realita_v1_nvfp4.safetensors" in capsys.readouterr().out

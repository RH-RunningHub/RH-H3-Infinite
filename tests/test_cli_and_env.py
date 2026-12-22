"""CPU unit tests for Unified CLI (`rh_infinite.cli`), `.env` loader, `StudioConfig` & `doctor`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rh_infinite import __version__
from rh_infinite.cli import ALL_KERNEL_LIBS, DOWNLOAD_CATALOG, build_parser, collect_doctor_report, main
from rh_infinite.common.config import BUCKET_SPECS, list_profiles, load_studio_config, redact_url
from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present, resolve_repo_root
from rh_infinite.common.kernel_loader import resolve_deco_attention_dir, resolve_model_path


def test_repo_root_and_dotenv_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = resolve_repo_root()
    assert (root / "pyproject.toml").is_file()
    assert __version__ == "1.0.0"

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "export RH_TEST_KEY_A='alpha'",
                'RH_TEST_KEY_B="beta"',
                "RH_TEST_KEY_C=gamma # trailing comment",
                "H3_LLM_MODEL=custom-test-model",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("RH_TEST_KEY_A", raising=False)
    monkeypatch.delenv("RH_TEST_KEY_B", raising=False)
    monkeypatch.delenv("RH_TEST_KEY_C", raising=False)
    monkeypatch.setenv("H3_LLM_MODEL", "existing-env-wins")

    loaded = load_dotenv_if_present(tmp_path, override=False)
    assert loaded == env_file.resolve()
    assert os.environ["RH_TEST_KEY_A"] == "alpha"
    assert os.environ["RH_TEST_KEY_B"] == "beta"
    assert os.environ["RH_TEST_KEY_C"] == "gamma"
    assert os.environ["H3_LLM_MODEL"] == "existing-env-wins"

    # override=True replaces existing variable
    load_dotenv_if_present(tmp_path, override=True)
    assert os.environ["H3_LLM_MODEL"] == "custom-test-model"
    assert get_llm_env()["model"] == "custom-test-model"


def test_studio_config_profiles_precedence_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    profs = list_profiles()
    assert {"768p_9x16_rt", "640p_9x16_rt", "768p_16x9_rt", "768p_3x4_rt", "768p_1x1_rt"}.issubset(set(profs))
    assert "768p_9x16" in BUCKET_SPECS and "1080p_9x16" in BUCKET_SPECS

    c768 = load_studio_config(profile="768p_9x16_rt")
    assert (c768.engine.width, c768.engine.height) == (768, 1344)
    assert c768.sparse_attn.should_enable(768, 1344) is True
    assert c768.audio.sample_rate_out == 48000

    c640 = load_studio_config(profile="640p_9x16_rt")
    assert (c640.engine.width, c640.engine.height) == (640, 1152)
    assert c640.sparse_attn.should_enable(640, 1152) is False
    assert (c640.engine.latent_frames, c640.engine.idle_latent_frames) == (27, 27)
    assert c640.engine.target_text_tokens >= 1344

    c640_turbo = load_studio_config(profile="640p_9x16_turbo")
    assert (c640_turbo.engine.width, c640_turbo.engine.height) == (640, 1152)
    assert c640_turbo.sparse_attn.should_enable(640, 1152) is True
    assert (c640_turbo.engine.latent_frames, c640_turbo.engine.idle_latent_frames) == (27, 22)
    assert c640_turbo.engine.target_text_tokens >= 1344
    assert c640_turbo.encoder.target_fps == 30
    assert c640_turbo.encoder.gop_frames == 30

    c1080_turbo = load_studio_config(profile="1080p_9x16_turbo")
    assert (c1080_turbo.engine.width, c1080_turbo.engine.height) == (640, 1152)
    assert (c1080_turbo.engine.output_width, c1080_turbo.engine.output_height) == (1080, 1920)
    assert c1080_turbo.engine.sr_model == "span_2x"
    assert c1080_turbo.encoder.target_fps == 30
    assert c1080_turbo.encoder.ofa_grid == 4

    c1080_vfx = load_studio_config(profile="1080p_9x16_vfx")
    assert (c1080_vfx.engine.width, c1080_vfx.engine.height) == (640, 1152)
    assert (c1080_vfx.engine.output_width, c1080_vfx.engine.output_height) == (1080, 1920)
    assert c1080_vfx.engine.sr_model == "nvvfx_vsr"
    assert c1080_vfx.engine.sr_quality == "HIGHBITRATE_ULTRA"
    assert c1080_vfx.encoder.target_fps == 30

    monkeypatch.setenv("H3_WEB_PORT", "8899")
    c_env = load_studio_config(profile="768p_9x16_rt")
    assert c_env.web.port == 8899
    c_cli = load_studio_config(profile="768p_9x16_rt", overrides={"web": {"port": 9001}})
    assert c_cli.web.port == 9001

    assert (
        redact_url("rtmp://live-push.example.com/live/super_secret_key_123")
        == "rtmp://live-push.example.com/live/***"
    )
    assert (
        redact_url("srt://host:9000?mode=caller&passphrase=my_secret_pass&latency=200000")
        == "srt://host:9000?mode=caller&passphrase=***&latency=200000"
    )


def test_model_path_and_deco_resolvers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "custom_realita"
    monkeypatch.setenv("REALITA_MODEL_DIR", str(custom))
    assert resolve_model_path("realita") == custom.resolve()

    with pytest.raises(ValueError, match="Unknown model kind"):
        resolve_model_path("nonexistent_kind")

    deco = resolve_deco_attention_dir()
    assert deco.is_dir() and (deco / "LICENSE").is_file()


def test_cli_parser_subcommands_and_flags() -> None:
    parser = build_parser()

    ns_serve = parser.parse_args(["serve", "--engine", "realita", "--gpus", "4", "--port", "7870"])
    assert ns_serve.command == "serve" and ns_serve.engine == "realita" and ns_serve.gpus == 4

    ns_live = parser.parse_args(["live", "--engine", "h3", "--gpus", "8", "--host-id", "chloe_neon_en_female"])
    assert ns_live.command == "live" and ns_live.host_id == "chloe_neon_en_female"

    ns_cin = parser.parse_args(
        ["cinema", "--backend", "1gpu", "--tier", "2+2", "--storyboard", "examples/prompts/cinema_tiger.json", "--no-vlm-guard"]
    )
    assert ns_cin.command == "cinema" and ns_cin.tier == "2+2" and ns_cin.no_vlm_guard is True

    ns_gen = parser.parse_args(
        ["generate", "--engine", "realita", "--gpus", "1", "--duration", "15", "--res", "768x1344", "--mode", "refa2va"]
    )
    assert ns_gen.command == "generate" and ns_gen.duration == 15.0 and ns_gen.mode == "refa2va"

    ns_web = parser.parse_args(["web", "--engine", "h3", "--host", "0.0.0.0", "--port", "8000"])
    assert ns_web.command == "web" and ns_web.port == 8000

    ns_bk = parser.parse_args(["build-kernels", "--all"])
    assert ns_bk.command == "build-kernels"

    ns_dl = parser.parse_args(["download", "--target", "h3", "--source", "modelscope", "--dry-run"])
    assert ns_dl.command == "download" and ns_dl.source == "modelscope" and ns_dl.dry_run is True

    ns_dl_fp4 = parser.parse_args(["download", "--target", "h3-fp4", "--source", "hf", "--dry-run"])
    assert ns_dl_fp4.command == "download" and ns_dl_fp4.target == "h3-fp4"

    ns_q = parser.parse_args(["quantize", "--engine", "h3", "--output", "out.safetensors", "--device", "0"])
    assert ns_q.command == "quantize" and ns_q.engine == "h3" and ns_q.output == "out.safetensors"


def test_doctor_and_download_dry_run_on_cpu(capsys: pytest.CaptureFixture[str]) -> None:
    report = collect_doctor_report()
    assert report["ok"] is True
    assert report["kernels"]["total_expected"] == len(ALL_KERNEL_LIBS) == 22
    assert report["dependencies"]["deco_attention_present"] is True
    assert "chloe_neon_en_female" in report["hosts"]["bundled_ready"]
    assert "xiaoman_beach_9x16" in report["hosts"]["bundled_ready"]
    assert set(DOWNLOAD_CATALOG.keys()) == {"h3-fp4", "realita-fp4", "h3", "realita", "upscaler", "assets"}
    assert "H3_NVFP4_PATH" in report["models"] and "REALITA_NVFP4_PATH" in report["models"]
    assert "readiness" in report

    rc = main(["doctor", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is True and parsed["kernels"]["total_expected"] == 22

    rc_dl = main(["download", "--target", "all", "--source", "hf", "--dry-run"])
    assert rc_dl == 0
    out_dl = capsys.readouterr().out
    assert "MiniMaxAI/MiniMax-H3" in out_dl and "sensenova/SenseNova-Realita-V1.0" in out_dl
    assert "RunningHub-Official/RH-H3-Infinite-Weights" in out_dl
    assert "LBH-123-AI/Minimax_h3_latent_Upscaler" in out_dl
    assert "rh_h3_infinite_exp4c_g080_nvfp4.safetensors" in out_dl
    assert "sensenova_realita_v1_nvfp4.safetensors" in out_dl


def test_ofa_rational_step_planner_zero_drift() -> None:
    from rh_infinite.common.egress.ofa_interp import plan_rational_steps

    prev_in = -1
    out_k = 0
    total_in = 0
    total_out = 0
    # Asymmetric speech (68f) + idle (51f) stream over 200 windows (~8+ minutes)
    for n in [68, 51, 51, 68, 51] * 40:
        ops, prev_in, out_k = plan_rational_steps(prev_in, out_k, n, src_fps=24, dst_fps=30)
        assert len(ops) == n
        chunk_out = sum(len(alphas) + (1 if emit_exact else 0) for _, alphas, emit_exact in ops)
        total_in += n
        total_out += chunk_out
        assert total_out == out_k
        assert abs(total_out / 30.0 - total_in / 24.0) <= (1.0 / 30.0) + 1e-9
    # Verify exact 4:5 rational cadence on first 5 frames (0, 0.8, 1.6, 2.4, 3.2, 4.0)
    ops5, _, ok5 = plan_rational_steps(-1, 0, 5, src_fps=24, dst_fps=30)
    assert ok5 == 6
    assert ops5[0] == (0, [], True)
    assert ops5[1][1] == [pytest.approx(0.8)] and ops5[1][2] is False
    assert ops5[4][1] == [pytest.approx(0.2)] and ops5[4][2] is True


def test_span_weights_resolver(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from rh_infinite.common.upscale_span import resolve_span_weights_path

    p = tmp_path / "custom_span.safetensors"
    monkeypatch.setenv("H3_SPAN_PATH", str(p))
    assert resolve_span_weights_path() == p.resolve()
    explicit = tmp_path / "override.safetensors"
    assert resolve_span_weights_path(explicit) == explicit.resolve()

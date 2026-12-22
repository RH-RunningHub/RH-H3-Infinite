"""Unified Command-Line Interface for RH-H3-Infinite (`rh-infinite`).

Subcommands:
  - `serve`         : Persistent Dual-Engine Model Server (`--engine h3|realita --gpus 8|4|1`)
  - `live`          : Real-Time Interactive Live Broadcast (`--engine h3|realita --gpus 8|4|1`)
  - `cinema`        : RH-H3 Infinite One-Prompt `9+3` Cinema (`--backend 1gpu|serve --tier 2+2|3+3|4+4`)
  - `generate`      : Single-GPU Long-Video Generation (`--engine realita|h3 --duration 5|15|30|60`)
  - `web`           : Bilingual Dual-Engine Demo Web Studio (`RH-H3 Infinite <-> SenseNova-Realita`)
  - `quantize`      : Export universal single-file SM120 NVFP4 weights (`--engine h3|realita --output <file.safetensors>`)
  - `build-kernels` : Compile SM120 CUDA & OpenMP C++ kernels (`--all | --h3 | --realita`)
  - `doctor`        : Hardware, CUDA 13.0/SM120, PCIe ACS, 22 `.so`, deps & `.env` diagnostic check
  - `hosts`         : Host Character Library Management Framework (`list | validate | show | clone`)
  - `download`      : Dual-mirror (`hf` / `modelscope`) Model Zoo & single-file NVFP4 downloader
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from rh_infinite import __version__
from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present, resolve_repo_root
from rh_infinite.common.kernel_loader import (
    resolve_adapter_dir,
    resolve_deco_attention_dir,
    resolve_h3_nvfp4_path,
    resolve_kernel_build_dir,
    resolve_model_path,
    resolve_model_root,
    resolve_output_dir,
    resolve_realita_model_dir,
    resolve_realita_nvfp4_path,
    resolve_realita_qwen_nvfp4_dir,
)

# Exact 22 active `.so` targets built by `kernels/build.sh --all` (19 H3 + 3 Realita)
H3_KERNEL_LIBS: tuple[str, ...] = (
    "libnvfp4_engine.so",
    "libqwen_tp_comm.so",
    "libh3_fused_ops.so",
    "libh3_chain_gemm.so",
    "libh3_lora_int8c.so",
    "libh3_exact_gemm_m128n128.so",
    "libh3_gemm_64_128_64.so",
    "libh3_gemm_bk32.so",
    "libh3_attention.so",
    "libh3_attention_v2h.so",
    "libh3_attention_preg128.so",
    "libh3_attention_768_q192.so",
    "libh3_decode_io.so",
    "libh3_decode_geom.so",
    "libh3_decode_duration.so",
    "libh3_decode_post.so",
    "libh3_deflicker_cpu.so",
    "libh3_int8_pipeline.so",
    "libh3_int8_pipeline_m128n128.so",
)

REALITA_KERNEL_LIBS: tuple[str, ...] = (
    "librealita_nvfp4.so",
    "librealita_fused_ops.so",
    "libqwen_tp4_ops.so",
)

ALL_KERNEL_LIBS: tuple[str, ...] = H3_KERNEL_LIBS + REALITA_KERNEL_LIBS

# Dual-mirror Model Zoo catalog matching `.env.example` 1:1
DOWNLOAD_CATALOG: dict[str, dict[str, Any]] = {
    "h3-fp4": {
        "env_var": "H3_NVFP4_PATH",
        "default_rel": "models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors",
        "filename": "rh_h3_infinite_exp4c_g080_nvfp4.safetensors",
        "hf_repo": "RunningHub-Official/RH-H3-Infinite-Weights",
        "ms_repo": "RunningHub-Official/RH-H3-Infinite-Weights",
        "description": "Universal single-file RH-H3 Infinite NVFP4-RHT16 checkpoint (1/4/8x RTX 5090, LoRA merged, zero INT8c/LoRA needed)",
    },
    "realita-fp4": {
        "env_var": "REALITA_NVFP4_PATH",
        "default_rel": "models/sensenova_realita_v1_nvfp4.safetensors",
        "filename": "sensenova_realita_v1_nvfp4.safetensors",
        "hf_repo": "RunningHub-Official/RH-H3-Infinite-Weights",
        "ms_repo": "RunningHub-Official/RH-H3-Infinite-Weights",
        "description": "Universal single-file SenseNova-Realita NVFP4-RHT16 checkpoint (1/4/8x RTX 5090, embedded AdaLN, zero BF16 needed)",
    },
    "h3": {
        "env_var": "H3_MODEL_DIR",
        "default_rel": "models/MiniMax-H3",
        "hf_repo": "MiniMaxAI/MiniMax-H3",
        "ms_repo": "MiniMaxAI/MiniMax-H3",
        "allow_patterns": [
            "vae/*",
            "audio_vae/*",
            "text_encoder/*",
            "tokenizer/*",
            "processor/*",
            "scheduler/*",
            "audio_scheduler/*",
            "transformer/config.json",
            "model_index.json",
            "modular_model_index.json",
            "configuration.json",
            "LICENSE",
        ],
        "description": "MiniMax-H3 shared VAE / Audio-VAE / Qwen3-VL backbone (skips unused 60+ GB BF16 DiT shards)",
    },
    "realita": {
        "env_var": "REALITA_MODEL_DIR",
        "default_rel": "models/SenseNova-Realita",
        "hf_repo": "sensenova/SenseNova-Realita-V1.0",
        "ms_repo": "SenseTime/SenseNova-Realita-V1.0",
        "description": "Optional export-only SenseNova-Realita V1.0 BF16 source (export single-file NVFP4 via `rh-infinite quantize --engine realita`)",
    },
    "upscaler": {
        "env_var": "H3_UPSCALER_PATH",
        "default_rel": "models/lbh_upscaler_2d.safetensors",
        "filename": "minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
        "hf_repo": "LBH-123-AI/Minimax_h3_latent_Upscaler",
        "ms_repo": "LBH-123-AI/Minimax_h3_latent_Upscaler",
        "description": "Official upstream LBH-2D spatial latent upscaler for Seam-Zero 2+2 / 3+3 / 4+4 & direct 1080p",
    },
    "assets": {
        "env_var": "H3_ASSETS_ROOT",
        "default_rel": "examples/assets",
        "hf_repo": "RunningHub-Official/RH-H3-Infinite-Assets",
        "ms_repo": "RunningHub-Official/RH-H3-Infinite-Assets",
        "description": "Optional multi-host portrait & voice asset packs (Chloe & Xiaoman are already bundled)",
    },
}


def _peek_safetensors_format(path: Path) -> str:
    """Zero-dependency peek into safetensors `__metadata__.format` for CPU-safe doctor checks."""
    if not path.is_file() or path.suffix != ".safetensors":
        return ""
    try:
        with path.open("rb") as fh:
            hdr_len_raw = fh.read(8)
            if len(hdr_len_raw) < 8:
                return ""
            hdr_len = int.from_bytes(hdr_len_raw, "little")
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
                return ""
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            meta = hdr.get("__metadata__") or {}
            return str(meta.get("format", ""))
    except Exception:
        return ""


def _parse_res(res: str) -> tuple[int, int]:
    raw = str(res).strip().lower().replace("*", "x")
    if "x" not in raw:
        raise ValueError(f"Invalid --res {res!r}; expected WxH such as 768x1344 or 544x960")
    w_s, h_s = raw.split("x", 1)
    w, h = int(w_s), int(h_s)
    if w <= 0 or h <= 0 or (w % 32 != 0) or (h % 32 != 0):
        raise ValueError(f"Resolution {w}x{h} must be positive and 32-aligned")
    return w, h


def _check_pcie_acs() -> dict[str, Any]:
    """Best-effort Linux PCIe ACS inspection (non-fatal on macOS / non-root / CPU nodes)."""
    if sys.platform != "linux":
        return {"supported": False, "status": "skipped", "detail": f"non-Linux host ({sys.platform})"}
    lspci = shutil.which("lspci")
    if not lspci:
        return {"supported": False, "status": "skipped", "detail": "lspci not installed"}
    try:
        proc = subprocess.run([lspci, "-vvv"], capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return {"supported": True, "status": "unknown", "detail": "requires elevated privileges for ACS caps"}
        acs_enabled = 0
        acs_disabled = 0
        for line in proc.stdout.splitlines():
            if "ACSCtl:" in line:
                if "SrcValid+" in line or "ReqRedir+" in line or "CmpltRedir+" in line:
                    acs_enabled += 1
                else:
                    acs_disabled += 1
        if acs_enabled == 0 and acs_disabled == 0:
            return {"supported": True, "status": "unknown", "detail": "no ACSCtl entries visible (run as root to verify)"}
        if acs_enabled > 0:
            return {
                "supported": True,
                "status": "warn",
                "detail": f"{acs_enabled} PCIe bridge(s) have ACS enabled (disable ACS for peak P2P Switch bandwidth)",
            }
        return {"supported": True, "status": "ok", "detail": f"ACS disabled on {acs_disabled} visible bridge(s)"}
    except Exception as exc:
        return {"supported": True, "status": "unknown", "detail": str(exc)}


def collect_doctor_report() -> dict[str, Any]:
    """Run comprehensive CPU-safe + GPU-aware environment diagnostics."""
    from kernels._lib_resolver import resolve_kernel_so
    from rh_infinite.agent.grounding import list_hosts_metadata

    repo_root = resolve_repo_root()
    build_dir = resolve_kernel_build_dir()

    # 1. Python & OS
    py_info = {
        "version": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "rh_infinite_version": __version__,
        "repo_root": str(repo_root),
    }

    # 2. PyTorch / CUDA / SM120 / GPUs
    torch_info: dict[str, Any] = {
        "installed": False,
        "version": "",
        "cuda_version": "",
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "sm120_ready": False,
    }
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            torch_info["installed"] = True
            torch_info["version"] = str(torch.__version__)
            torch_info["cuda_version"] = str(getattr(torch.version, "cuda", "") or "")
            torch_info["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                n = torch.cuda.device_count()
                torch_info["gpu_count"] = n
                gpus_list = []
                all_sm120 = n > 0
                for i in range(n):
                    props = torch.cuda.get_device_properties(i)
                    cc = f"{props.major}.{props.minor}"
                    if props.major < 12:
                        all_sm120 = False
                    gpus_list.append(
                        {
                            "index": i,
                            "name": props.name,
                            "compute_capability": cc,
                            "vram_gib": round(props.total_memory / (1024**3), 2),
                        }
                    )
                torch_info["gpus"] = gpus_list
                torch_info["sm120_ready"] = all_sm120
        except Exception as exc:
            torch_info["error"] = str(exc)

    # 3. PCIe ACS status
    pcie_acs = _check_pcie_acs()

    # 4. Compiled SM120 kernels (all 22 .so targets)
    found_libs: list[str] = []
    missing_libs: list[str] = []
    for lib in ALL_KERNEL_LIBS:
        try:
            p = resolve_kernel_so(lib)
            if p.is_file():
                found_libs.append(lib)
            else:
                missing_libs.append(lib)
        except FileNotFoundError:
            missing_libs.append(lib)
    kernels_info = {
        "build_dir": str(build_dir),
        "total_expected": len(ALL_KERNEL_LIBS),
        "found_count": len(found_libs),
        "missing_count": len(missing_libs),
        "h3_found": sum(1 for x in H3_KERNEL_LIBS if x in found_libs),
        "h3_expected": len(H3_KERNEL_LIBS),
        "realita_found": sum(1 for x in REALITA_KERNEL_LIBS if x in found_libs),
        "realita_expected": len(REALITA_KERNEL_LIBS),
        "missing": missing_libs,
    }

    # 5. Key dependencies (`deco_attention`, `sensenova_realita`, `diffusers`, `fastapi`)
    deco_dir = resolve_deco_attention_dir()
    deps_info = {
        "deco_attention_dir": str(deco_dir),
        "deco_attention_present": deco_dir.is_dir() and (deco_dir / "LICENSE").is_file(),
        "sensenova_realita_installed": importlib.util.find_spec("sensenova_realita") is not None,
        "diffusers_installed": importlib.util.find_spec("diffusers") is not None,
        "einops_installed": importlib.util.find_spec("einops") is not None,
        "fastapi_installed": importlib.util.find_spec("fastapi") is not None,
        "uvicorn_installed": importlib.util.find_spec("uvicorn") is not None,
    }

    # 6. Model paths & `.env` configuration (redacted!)
    model_checks: dict[str, dict[str, Any]] = {}

    h3_fp4 = resolve_h3_nvfp4_path()
    model_checks["H3_NVFP4_PATH"] = {
        "path": str(h3_fp4),
        "exists": h3_fp4.is_file(),
        "env_set": bool(os.environ.get("H3_NVFP4_PATH", "").strip()),
        "tier": "primary",
        "format": _peek_safetensors_format(h3_fp4) if h3_fp4.is_file() else "",
        "size_gb": round(h3_fp4.stat().st_size / (1024**3), 2) if h3_fp4.is_file() else 0.0,
    }

    realita_fp4 = resolve_realita_nvfp4_path()
    model_checks["REALITA_NVFP4_PATH"] = {
        "path": str(realita_fp4),
        "exists": realita_fp4.is_file(),
        "env_set": bool(os.environ.get("REALITA_NVFP4_PATH", "").strip()),
        "tier": "primary",
        "format": _peek_safetensors_format(realita_fp4) if realita_fp4.is_file() else "",
        "size_gb": round(realita_fp4.stat().st_size / (1024**3), 2) if realita_fp4.is_file() else 0.0,
    }

    for kind, env_key in (
        ("h3", "H3_MODEL_DIR"),
        ("h3_upscaler", "H3_UPSCALER_PATH"),
    ):
        p = resolve_model_path(kind)
        model_checks[env_key] = {
            "path": str(p),
            "exists": p.exists(),
            "env_set": bool(os.environ.get(env_key, "").strip()),
            "tier": "shared",
        }

    qwen_nvfp4 = resolve_realita_qwen_nvfp4_dir()
    model_checks["REALITA_QWEN_NVFP4_DIR"] = {
        "path": str(qwen_nvfp4) if qwen_nvfp4 is not None else "",
        "exists": bool(qwen_nvfp4 is not None and qwen_nvfp4.is_dir()),
        "env_set": bool(os.environ.get("REALITA_QWEN_NVFP4_DIR", "").strip()),
        "tier": "optional",
    }

    for kind, env_key in (
        ("h3_lora", "H3_LORA_PATH"),
        ("h3_int8c", "H3_INT8C_DIR"),
        ("realita", "REALITA_MODEL_DIR"),
        ("realita_nvfp4", "REALITA_NVFP4_DIR"),
    ):
        p = resolve_model_path(kind)
        model_checks[env_key] = {
            "path": str(p),
            "exists": p.exists(),
            "env_set": bool(os.environ.get(env_key, "").strip()),
            "tier": "legacy",
        }

    h3_single_fp4_ready = bool(model_checks["H3_NVFP4_PATH"]["exists"] and model_checks["H3_MODEL_DIR"]["exists"])
    h3_legacy_ready = bool(model_checks["H3_MODEL_DIR"]["exists"] and model_checks["H3_LORA_PATH"]["exists"])
    realita_single_fp4_ready = bool(
        model_checks["REALITA_NVFP4_PATH"]["exists"] and model_checks["H3_MODEL_DIR"]["exists"]
    )
    realita_legacy_ready = bool(
        (model_checks["REALITA_NVFP4_DIR"]["exists"] or model_checks["REALITA_MODEL_DIR"]["exists"])
        and model_checks["H3_MODEL_DIR"]["exists"]
    )
    readiness = {
        "h3_single_fp4_ready": h3_single_fp4_ready,
        "h3_legacy_ready": h3_legacy_ready,
        "h3_ready": h3_single_fp4_ready or h3_legacy_ready,
        "h3_upscaler_ready": bool(model_checks["H3_UPSCALER_PATH"]["exists"]),
        "realita_single_fp4_ready": realita_single_fp4_ready,
        "realita_legacy_ready": realita_legacy_ready,
        "realita_ready": realita_single_fp4_ready or realita_legacy_ready,
        "single_fp4_mode": h3_single_fp4_ready or realita_single_fp4_ready,
    }

    llm = get_llm_env()
    env_info = {
        "dotenv_present": (repo_root / ".env").is_file() or (Path.cwd() / ".env").is_file(),
        "H3_LLM_API_KEY_set": bool(llm["api_key"] and llm["api_key"] != "your-openai-compatible-api-key"),
        "H3_LLM_BASE_URL": llm["base_url"],
        "H3_LLM_MODEL": llm["model"],
        "H3_SERVER_URL": os.environ.get("H3_SERVER_URL", "http://127.0.0.1:7870"),
        "H3_OUTPUT_DIR": str(resolve_output_dir()),
        "CUDA_HOME": os.environ.get("CUDA_HOME", "/usr/local/cuda-13.0"),
        "CUDA_ARCH": os.environ.get("CUDA_ARCH", "sm_120"),
    }

    # 7. Host asset readiness
    hosts = list_hosts_metadata()
    hosts_ready = [h["host_id"] for h in hosts if h.get("assets_installed")]
    hosts_external = [h["host_id"] for h in hosts if not h.get("assets_installed")]

    return {
        "ok": True,
        "python": py_info,
        "torch": torch_info,
        "pcie_acs": pcie_acs,
        "kernels": kernels_info,
        "dependencies": deps_info,
        "models": model_checks,
        "readiness": readiness,
        "env": env_info,
        "hosts": {
            "total": len(hosts),
            "bundled_ready": hosts_ready,
            "external_downloadable": hosts_external,
        },
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_doctor_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        py = report["python"]
        th = report["torch"]
        kr = report["kernels"]
        dp = report["dependencies"]
        ev = report["env"]
        hs = report["hosts"]
        rd = report["readiness"]

        print(f"=== RH-H3-Infinite Doctor v{py['rh_infinite_version']} ===")
        print(f"Python       : {py['version']} ({py['platform']})")
        print(f"Repo Root    : {py['repo_root']}")
        if th["installed"]:
            cuda_str = f"CUDA {th['cuda_version']}" if th["cuda_version"] else "CPU-only build"
            gpu_str = f"{th['gpu_count']} GPU(s)" if th["cuda_available"] else "0 CUDA GPUs available"
            sm_tag = "SM120 OK" if th["sm120_ready"] else ("CPU mode" if not th["cuda_available"] else "Non-SM120")
            print(f"PyTorch/CUDA : torch {th['version']} | {cuda_str} | {gpu_str} | {sm_tag}")
            for g in th["gpus"]:
                print(f"  - GPU {g['index']}: {g['name']} (cc {g['compute_capability']}, {g['vram_gib']} GiB)")
        else:
            print("PyTorch/CUDA : [WARN] torch not installed (CPU-only CLI mode)")

        acs = report["pcie_acs"]
        print(f"PCIe ACS     : [{acs['status'].upper()}] {acs['detail']}")
        print(
            f"SM120 Kernels: {kr['found_count']}/{kr['total_expected']} .so present in {kr['build_dir']} "
            f"(H3 {kr['h3_found']}/{kr['h3_expected']}, Realita {kr['realita_found']}/{kr['realita_expected']})"
        )
        if kr["missing"]:
            print("  Missing .so: run `rh-infinite build-kernels --all` on a CUDA 13.0 SM120 node")
        print(
            f"Packages     : deco_attention={'OK' if dp['deco_attention_present'] else 'MISSING'} | "
            f"sensenova_realita={'OK' if dp['sensenova_realita_installed'] else 'not installed'} | "
            f"diffusers={'OK' if dp['diffusers_installed'] else 'not installed'} | "
            f"fastapi={'OK' if dp['fastapi_installed'] else 'not installed'}"
        )
        print(
            f"Single-FP4   : H3={'OK' if rd['h3_single_fp4_ready'] else 'not configured'} | "
            f"Realita={'OK' if rd['realita_single_fp4_ready'] else 'not configured'} | "
            f"Upscaler={'OK' if rd['h3_upscaler_ready'] else 'MISSING'}"
        )
        print("Models (.env):")
        for k, m in report["models"].items():
            tier = m.get("tier", "shared")
            if m["exists"]:
                extra = f" ({m['size_gb']} GiB, fmt={m['format']})" if m.get("format") else ""
                mark = "OK"
            elif tier == "optional":
                extra = " (optional; falls back to H3_MODEL_DIR/text_encoder)"
                mark = "OPT"
            elif tier == "legacy":
                extra = " (optional / export-only legacy fallback)"
                mark = "LEGACY"
            else:
                extra = ""
                mark = "MISSING"
            print(f"  - {k:<22} [{mark:<7}] {m['path'] or '<unset>'}{extra}")
        print(
            f"LLM & Server : H3_LLM_API_KEY={'SET' if ev['H3_LLM_API_KEY_set'] else 'UNSET'} | "
            f"H3_LLM_BASE_URL={ev['H3_LLM_BASE_URL']} | H3_LLM_MODEL={ev['H3_LLM_MODEL']} | "
            f"H3_SERVER_URL={ev['H3_SERVER_URL']}"
        )
        print(
            f"Host Assets  : {len(hs['bundled_ready'])}/{hs['total']} ready ({', '.join(hs['bundled_ready']) or 'none'})"
        )
        if hs["external_downloadable"]:
            print(
                f"  Optional   : {', '.join(hs['external_downloadable'])} "
                f"(install with `rh-infinite download --target assets`)"
            )

    if args.strict:
        models = report["models"]
        # Validate explicitly configured single-file NVFP4 & shared backbone paths;
        # legacy export-only env vars (H3_INT8C_DIR, H3_LORA_PATH, REALITA_MODEL_DIR, REALITA_NVFP4_DIR)
        # are NEVER required when single-file FP4 weights are configured.
        weights_ok = True
        if models["H3_NVFP4_PATH"]["env_set"]:
            weights_ok = weights_ok and models["H3_NVFP4_PATH"]["exists"] and models["H3_MODEL_DIR"]["exists"]
        if models["REALITA_NVFP4_PATH"]["env_set"]:
            weights_ok = weights_ok and models["REALITA_NVFP4_PATH"]["exists"] and models["H3_MODEL_DIR"]["exists"]
        if models["H3_UPSCALER_PATH"]["env_set"]:
            weights_ok = weights_ok and models["H3_UPSCALER_PATH"]["exists"]
        ok = (
            report["torch"]["cuda_available"]
            and report["kernels"]["missing_count"] == 0
            and report["dependencies"]["deco_attention_present"]
            and weights_ok
        )
        return 0 if ok else 1
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from rh_infinite.serve.daemon import run_serve_daemon

    run_serve_daemon(
        engine=args.engine,
        gpus=args.gpus,
        host=args.host,
        port=args.port,
        config_path=args.config,
        qwen_max_len=args.qwen_max_len,
        init_width=args.init_width,
        init_height=args.init_height,
    )
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    eng = args.engine.strip().lower()
    out_dir = Path(args.out_dir) if args.out_dir else (resolve_output_dir() / "live_studio")
    out_dir.mkdir(parents=True, exist_ok=True)
    gov_preset = str(args.governance).strip() if getattr(args, "governance", None) else ""
    llm_url = str(args.llm_base_url).strip() if getattr(args, "llm_base_url", None) else ""
    llm_model = str(args.llm_model).strip() if getattr(args, "llm_model", None) else ""
    llm_thinking = str(args.llm_thinking).strip() if getattr(args, "llm_thinking", None) else ""

    if eng == "h3":
        from rh_infinite.common.config import load_studio_config
        from rh_infinite.h3_infinite.live.driver import run_live_driver

        agent_ov: dict[str, Any] = {"mode": args.mode}
        if gov_preset:
            agent_ov["governance_preset"] = gov_preset
        if llm_url:
            agent_ov["llm_base_url"] = llm_url
        if llm_model:
            agent_ov["llm_model"] = llm_model
        if llm_thinking:
            agent_ov["llm_thinking"] = llm_thinking

        overrides: dict[str, Any] = {
            "engine": {
                "backend": "h3",
                "gpus": int(args.gpus),
                "host": args.host_id,
                "profile": args.profile,
                "seed": int(args.seed),
                "pace_realtime": not bool(args.no_pace),
            },
            "agent": agent_ov,
            "egress": {
                "hls_enabled": bool(args.hls),
                "record_mp4": bool(args.record_mp4),
            },
        }
        if args.width > 0 and args.height > 0:
            if "vfx" in str(args.profile or "").lower():
                from rh_infinite.common.config import vfx_1080p_geometry

                rw, rh, ow, oh = vfx_1080p_geometry(args.width, args.height)
                overrides["engine"]["width"] = rw
                overrides["engine"]["height"] = rh
                overrides["engine"]["output_width"] = ow
                overrides["engine"]["output_height"] = oh
            else:
                overrides["engine"]["width"] = int(args.width)
                overrides["engine"]["height"] = int(args.height)
        else:
            if args.width > 0:
                overrides["engine"]["width"] = int(args.width)
            if args.height > 0:
                overrides["engine"]["height"] = int(args.height)
        if args.ref_image:
            overrides["engine"]["ref_image"] = args.ref_image
        if args.ref_audio:
            overrides["engine"]["ref_audio"] = args.ref_audio

        cfg = load_studio_config(profile=args.profile, overrides=overrides)
        run_live_driver(
            cfg,
            out_dir=out_dir,
            gpus=int(args.gpus),
            model_server_url=args.server_url,
            direct=bool(args.direct or int(args.gpus) < 8),
            max_windows=args.max_windows,
        )
        return 0

    # SenseNova-Realita Live (8-GPU TP4xCP2 or 4-GPU TP4xCP1)
    if int(args.gpus) == 1:
        print(
            "[ERROR] SenseNova-Realita real-time live requires `--gpus 4` (25-26 fps) or `--gpus 8` (33-35 fps). "
            "For 1-GPU output, run `rh-infinite generate --engine realita --gpus 1 ...`.",
            file=sys.stderr,
        )
        return 2

    from rh_infinite.realita.live.driver import RealitaLiveConfig, RealitaLiveDriver

    rcfg = RealitaLiveConfig(
        gpus=int(args.gpus),
        host=args.host_id,
        profile=args.profile,
        width=int(args.width),
        height=int(args.height),
        task_mode=args.task_mode,
        mode=args.mode,
        ref_image=args.ref_image or "",
        ref_audio=args.ref_audio or "",
        drive_audio=args.drive_audio or "",
        out_dir=out_dir,
        governance=gov_preset,
        llm_base_url=llm_url,
        llm_model=llm_model,
        llm_thinking=(llm_thinking or "off"),
        max_chunks=int(args.max_chunks or 0),
        no_pace=bool(args.no_pace),
        record_mp4=bool(args.record_mp4),
        hls=bool(args.hls),
        rtmp_urls=list(args.rtmp or []),
        srt_urls=list(args.srt or []),
        seed=int(args.seed),
    )
    driver = RealitaLiveDriver(rcfg)
    res = driver.run()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_cinema(args: argparse.Namespace) -> int:
    from rh_infinite.h3_infinite.cinema.director import CinemaDirector, CinemaLLMClient
    from rh_infinite.h3_infinite.cinema.runner import CinemaRunner
    from rh_infinite.h3_infinite.cinema.schema import StoryboardPlan

    if not args.storyboard and not args.prompt:
        print("[ERROR] Specify either `--storyboard <json>` or `--prompt \"...\"`.", file=sys.stderr)
        return 2

    out_root = Path(args.out_dir) if args.out_dir else (resolve_output_dir() / "cinema_projects")
    out_root.mkdir(parents=True, exist_ok=True)

    enable_vlm = not bool(args.no_vlm_guard)
    llm_client = None
    if args.prompt or enable_vlm:
        try:
            llm_client = CinemaLLMClient()
        except Exception as exc:
            if args.prompt:
                print(
                    f"[ERROR] `--prompt` requires LLM credentials (set H3_LLM_API_KEY in `.env`), "
                    f"or use `--storyboard examples/prompts/cinema_tiger.json --no-vlm-guard` for zero-API-key runs: {exc}",
                    file=sys.stderr,
                )
                return 2
            enable_vlm = False

    if args.storyboard:
        sb_path = Path(args.storyboard)
        if not sb_path.is_file():
            sb_path = resolve_repo_root() / args.storyboard
        if not sb_path.is_file():
            print(f"[ERROR] Storyboard JSON not found: {args.storyboard}", file=sys.stderr)
            return 2
        plan = StoryboardPlan.load(sb_path)
        if hasattr(plan.spec, "quality_tier"):
            plan.spec.quality_tier = args.tier
        if args.no_vlm_guard:
            plan.spec.enable_vlm_guard = False
        if args.no_best_of_2:
            plan.spec.enable_best_of_2 = False
    else:
        director = CinemaDirector(llm=llm_client)
        plan = director.plan_project(
            args.prompt,
            aspect_bucket=args.aspect,
            target_duration_s=float(args.duration),
            lang=args.lang,
            style_skill=args.style_skill,
            enable_best_of_2=not bool(args.no_best_of_2),
            enable_vlm_guard=enable_vlm,
            steps=8 if args.tier == "4+4" else (6 if args.tier == "3+3" else 4),
        )
        if hasattr(plan.spec, "quality_tier"):
            plan.spec.quality_tier = args.tier

    proj_dir = out_root / f"{plan.spec.project_id}_{time.strftime('%Y%m%d_%H%M%S')}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    plan.save(proj_dir / "storyboard.json")

    runner = CinemaRunner(
        backend=args.backend,
        tier=args.tier,
        model_server_url=args.server_url,
        llm_client=llm_client if enable_vlm else None,
        enable_vlm_guard=enable_vlm,
    )
    res = runner.render_project(
        plan,
        proj_dir,
        max_windows=args.max_windows,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    eng = args.engine.strip().lower()
    width, height = _parse_res(args.res)
    out_dir = resolve_output_dir() / "generate"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (out_dir / f"{eng}_{width}x{height}_{int(args.duration)}s_{int(time.time())}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load starter demo JSON fallback if prompt/refs omitted (zero-friction `make generate`)
    prompt = (args.prompt or "").strip()
    global_prompt = (args.global_prompt or "").strip()
    ref_images = [Path(p) for p in (args.ref_image or [])]
    ref_audio = Path(args.ref_audio) if args.ref_audio else None
    drive_audio = Path(args.drive_audio) if args.drive_audio else None

    demo_path = Path(args.demo_json) if args.demo_json else (resolve_repo_root() / "examples" / "prompts" / "realita_demo.json")
    if (not prompt or not ref_images) and demo_path.is_file():
        demo = json.loads(demo_path.read_text(encoding="utf-8"))
        if not prompt:
            prompt = str(demo.get("prompt", "")).strip()
        if not ref_images and demo.get("ref_images"):
            repo = resolve_repo_root()
            for rp in demo["ref_images"]:
                cand = Path(rp) if Path(rp).is_absolute() else (repo / rp)
                if cand.is_file():
                    ref_images.append(cand)
        if ref_audio is None and args.mode == "refa2va" and demo.get("ref_audio"):
            cand = resolve_repo_root() / demo["ref_audio"]
            if cand.is_file():
                ref_audio = cand

    if eng == "realita":
        from rh_infinite.realita.single_gpu.runner import RealitaSingleGPUConfig, RealitaSingleGPURunner

        mode_map = {"ref2va": "Ref2VA", "refa2v": "RefA2V", "refa2va": "RefA2VA"}
        rcfg = RealitaSingleGPUConfig(
            duration_s=float(args.duration),
            width=width,
            height=height,
            task_mode=mode_map[args.mode],
            prompt=prompt or "A person smiling warmly toward the camera in soft natural lighting.",
            global_prompt=global_prompt or prompt,
            ref_images=ref_images,
            ref_audio=ref_audio,
            drive_audio=drive_audio,
            out_path=out_path,
            step_mode=args.step_mode,
            attn_backend=args.attn_backend,
            vae_precision=args.vae_precision,
            device=int(args.device),
            seed=int(args.seed),
        )
        runner = RealitaSingleGPURunner(rcfg)
        res = runner.run()
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        return 0

    # RH-H3 Infinite single-GPU 1-pass or two-pass generation
    from rh_infinite.h3_infinite.single_gpu.two_pass import H3TwoPassEngine

    engine = H3TwoPassEngine()
    try:
        res = engine.render_one_pass_rollout(
            prompt=prompt or "A cinematic scene with natural lighting and coherent motion.",
            width=width,
            height=height,
            duration_s=float(args.duration),
            ref_images=[str(p) for p in ref_images],
            ref_audio=str(ref_audio) if ref_audio else None,
            out_path=out_path,
            tier=args.tier,
            seed=int(args.seed),
        )
    finally:
        engine.close()
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    from rh_infinite.demo_web.app import run_web_server

    run_web_server(
        engine=args.engine,
        gpus=args.gpus,
        host=args.host,
        port=args.port,
        run_dir=args.run_dir,
        cinema_root=args.cinema_root,
        realita_root=args.realita_root,
        model_server_url=args.model_server_url,
    )
    return 0


def _cmd_build_kernels(args: argparse.Namespace) -> int:
    repo = resolve_repo_root()
    script = repo / "kernels" / "build.sh"
    if not script.is_file():
        print(f"[ERROR] Kernel build script not found at {script}", file=sys.stderr)
        return 2

    mode_flag = "--all"
    if args.h3 and not args.realita:
        mode_flag = "--h3"
    elif args.realita and not args.h3:
        mode_flag = "--realita"

    env = dict(os.environ)
    if args.cuda_home:
        env["CUDA_HOME"] = args.cuda_home
    if args.cuda_arch:
        env["CUDA_ARCH"] = args.cuda_arch
    if args.jobs:
        env["JOBS"] = str(args.jobs)

    cmd = ["bash", str(script), mode_flag]
    print(f"[rh-infinite] Running: {' '.join(cmd)} (CUDA_ARCH={env.get('CUDA_ARCH', 'sm_120')})", flush=True)
    proc = subprocess.run(cmd, cwd=str(repo), env=env)
    return int(proc.returncode)


def _cmd_quantize(args: argparse.Namespace) -> int:
    """Export a universal single-file SM120 NVFP4-RHT16 `.safetensors` checkpoint (`1 / 4 / 8`-GPU)."""
    eng = args.engine.strip().lower()
    if eng == "h3":
        from rh_infinite.h3_infinite.core.fp4_checkpoint import export_h3_single_fp4

        out_path = Path(args.output).expanduser().resolve() if args.output else resolve_h3_nvfp4_path()
        int8c_path = (
            Path(args.int8c_path).expanduser().resolve()
            if args.int8c_path
            else resolve_model_path("h3_int8c")
        )
        lora_dir = Path(args.lora_dir).expanduser().resolve() if args.lora_dir else resolve_adapter_dir()
        model_root = Path(args.model_root).expanduser().resolve() if args.model_root else resolve_model_root()
        res = export_h3_single_fp4(
            int8c_path=int8c_path,
            lora_dir=lora_dir,
            model_root=model_root,
            output_path=out_path,
            device=int(args.device),
            do_rht=not bool(args.no_rht),
        )
        print(json.dumps(res if isinstance(res, dict) else {"output_path": str(res)}, ensure_ascii=False, indent=2, default=str))
        return 0

    from rh_infinite.realita.core.quantize import export_realita_single_fp4

    out_path = Path(args.output).expanduser().resolve() if args.output else resolve_realita_nvfp4_path()
    if args.bf16_dir:
        bf16_dir = Path(args.bf16_dir).expanduser().resolve()
    else:
        base = resolve_realita_model_dir()
        sub = base / "transformer_realita"
        bf16_dir = sub if sub.is_dir() else base
    adaln_dir = Path(args.adaln_dir).expanduser().resolve() if args.adaln_dir else None
    res = export_realita_single_fp4(
        bf16_transformer_dir=bf16_dir,
        output_path=out_path,
        adaln_dir=adaln_dir,
        do_rht=not bool(args.no_rht),
        device=int(args.device),
    )
    print(json.dumps(res if isinstance(res, dict) else {"output_path": str(res)}, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_hosts(args: argparse.Namespace) -> int:
    """Host Character Library Management Framework CLI (`rh-infinite hosts ...`)."""
    from rh_infinite.agent.grounding import get_default_registry

    reg = get_default_registry()
    act = args.hosts_action

    if act == "list":
        rows = reg.list_metadata(include_invalid=bool(args.include_invalid))
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return 0
        print(f"=== RH-Infinite Host Library ({len(rows)} host(s)) ===")
        for h in rows:
            v_tag = "VALID" if h.get("valid", True) else "INVALID"
            a_tag = "assets=OK" if h.get("assets_installed") else "assets=MISSING"
            print(
                f"  - {h['host_id']:<28} [{v_tag:<7}] {h.get('language','?'):<2}/{h.get('gender','?'):<6} "
                f"{h.get('width',0)}x{h.get('height',0)} | {a_tag:<14} | {h.get('name','')} — {h.get('display_title','')}"
            )
        return 0

    if act == "validate":
        reports = [reg.validate(args.host_id)] if args.host_id else reg.validate_all()
        all_ok = all(r.valid for r in reports)
        if args.json:
            print(json.dumps({"all_valid": all_ok, "reports": [r.to_dict() for r in reports]}, ensure_ascii=False, indent=2))
        else:
            for r in reports:
                mark = "OK" if r.valid else "FAIL"
                sz = f"{r.image_size[0]}x{r.image_size[1]}" if r.image_size else "none"
                print(
                    f"  [{mark:<4}] {r.host_id:<28} img={r.image_exists}({sz}) aud={r.audio_exists}(ch={r.audio_channels}) "
                    f"errs={len(r.errors)} warns={len(r.warnings)}"
                )
                for e in r.errors:
                    print(f"         ERROR: {e}")
                for w in r.warnings:
                    print(f"         WARN : {w}")
            print(f"Summary: {sum(1 for r in reports if r.valid)}/{len(reports)} valid")
        return 0 if (all_ok or not args.strict) else 1

    if act == "show":
        try:
            pkg = reg.load(args.host_id)
        except FileNotFoundError:
            print(f"[ERROR] Host not found: {args.host_id}", file=sys.stderr)
            return 1
        rep = reg.validate(pkg)
        if args.json:
            print(json.dumps({"host": pkg.to_yaml_dict(), "validation": rep.to_dict()}, ensure_ascii=False, indent=2))
        else:
            import yaml

            print(yaml.safe_dump(pkg.to_yaml_dict(), allow_unicode=True, sort_keys=False, width=120))
        return 0

    if act == "clone":
        ov: dict[str, Any] = {}
        if args.name:
            ov.setdefault("persona", {})["name"] = args.name
        if args.display_title:
            ov["display_title"] = args.display_title
        try:
            pkg = reg.clone(args.src_host_id, args.new_host_id, overrides=ov or None, persist=True)
        except Exception as exc:
            print(f"[ERROR] Clone failed: {exc}", file=sys.stderr)
            return 1
        print(f"[hosts] Cloned {args.src_host_id} -> {pkg.host_id} ({pkg.source_path})")
        return 0

    return 2


def _cmd_download(args: argparse.Namespace) -> int:
    targets = list(DOWNLOAD_CATALOG.keys()) if args.target == "all" else [args.target]
    source = args.source.strip().lower()
    repo_root = resolve_repo_root()

    for tgt in targets:
        spec = DOWNLOAD_CATALOG[tgt]
        repo_id = spec["hf_repo"] if source == "hf" else spec["ms_repo"]
        filename = spec.get("filename")
        env_override = os.environ.get(spec["env_var"], "").strip()
        if args.out_dir:
            dst = Path(args.out_dir).expanduser().resolve()
            if len(targets) > 1 and not filename:
                dst = dst / tgt
            elif filename and dst.suffix != ".safetensors":
                dst = dst / filename
        elif env_override:
            p = Path(env_override).expanduser()
            dst = p.resolve() if p.is_absolute() else (repo_root / p).resolve()
        else:
            dst = (repo_root / spec["default_rel"]).resolve()

        print(f"[download] target={tgt} | source={source} | repo={repo_id} -> {dst}", flush=True)
        print(f"           {spec['description']}", flush=True)
        if args.dry_run:
            continue

        if filename:
            target_dir = dst.parent if dst.suffix == ".safetensors" else dst
            target_dir.mkdir(parents=True, exist_ok=True)
            allow_patterns: list[str] | None = [filename, f"{filename}.sha256"]
        else:
            target_dir = dst
            target_dir.mkdir(parents=True, exist_ok=True)
            allow_patterns = list(spec["allow_patterns"]) if spec.get("allow_patterns") else None

        if source == "hf":
            try:
                from huggingface_hub import snapshot_download

                dl_kwargs: dict[str, Any] = {"repo_id": repo_id, "local_dir": str(target_dir)}
                if allow_patterns is not None:
                    dl_kwargs["allow_patterns"] = allow_patterns
                snapshot_download(**dl_kwargs)
            except ImportError:
                print(
                    f"[HINT] `huggingface_hub` not installed. Run:\n"
                    f"  pip install huggingface-hub && hf download {repo_id} --local-dir {target_dir}",
                    file=sys.stderr,
                )
                return 1
        else:
            try:
                from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

                dl_kwargs = {"model_id": repo_id, "local_dir": str(target_dir)}
                if allow_patterns is not None:
                    dl_kwargs["allow_patterns"] = allow_patterns
                ms_snapshot_download(**dl_kwargs)
            except ImportError:
                print(
                    f"[HINT] `modelscope` not installed. Run:\n"
                    f"  pip install modelscope && modelscope download --model {repo_id} --local_dir {target_dir}",
                    file=sys.stderr,
                )
                return 1

        if filename and dst.suffix == ".safetensors":
            fetched = target_dir / filename
            if fetched.is_file() and fetched.resolve() != dst.resolve():
                shutil.copy2(fetched, dst)
                print(f"[download] Materialized {dst} from {fetched}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rh-infinite",
        description="RH-H3 Infinite & SenseNova-Realita SM120 — Unified Dual-Engine Real-Time Live & Long-Video CLI",
    )
    parser.add_argument("--version", action="version", version=f"rh-infinite {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. serve
    p_srv = sub.add_parser("serve", help="Start persistent dual-engine Model Server (8/4/1 GPU)")
    p_srv.add_argument("--engine", default="h3", choices=["h3", "realita"])
    p_srv.add_argument("--gpus", type=int, default=8, choices=[1, 4, 8])
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7870)
    p_srv.add_argument("--config", default=None)
    p_srv.add_argument("--qwen-max-len", type=int, default=6144)
    p_srv.add_argument("--init-width", type=int, default=768)
    p_srv.add_argument("--init-height", type=int, default=1344)
    p_srv.set_defaults(func=_cmd_serve)

    # 2. live
    p_live = sub.add_parser("live", help="Run real-time interactive live broadcast (H3 or Realita)")
    p_live.add_argument("--engine", default="h3", choices=["h3", "realita"])
    p_live.add_argument("--gpus", type=int, default=8, choices=[1, 4, 8])
    p_live.add_argument("--host-id", "--host", dest="host_id", default="chloe_neon_en_female")
    p_live.add_argument("--profile", default="1080p_9x16_vfx")
    p_live.add_argument("--mode", default="passive", choices=["passive", "proactive"])
    p_live.add_argument(
        "--governance",
        default=None,
        help="Governance compliance preset (e.g. douyin_live, cn_live_strict, open_creative) or YAML path",
    )
    p_live.add_argument("--llm-base-url", default=None, help="Override OpenAI-compatible LLM base URL")
    p_live.add_argument("--llm-model", default=None, help="Override LLM model identifier")
    p_live.add_argument("--llm-thinking", default=None, choices=["off", "on", "auto"], help="LLM thinking mode")
    p_live.add_argument("--out-dir", default=None)
    p_live.add_argument("--server-url", default=None)
    p_live.add_argument("--direct", action="store_true", help="Run engine in-process without persistent serve daemon")
    p_live.add_argument("--max-windows", type=int, default=None)
    p_live.add_argument("--max-chunks", type=int, default=0)
    p_live.add_argument("--width", type=int, default=0)
    p_live.add_argument("--height", type=int, default=0)
    p_live.add_argument("--ref-image", default="")
    p_live.add_argument("--ref-audio", default="")
    p_live.add_argument("--drive-audio", default="")
    p_live.add_argument("--task-mode", default="RefA2VA", choices=["Ref2VA", "RefA2V", "RefA2VA"])
    p_live.add_argument("--no-pace", action="store_true")
    p_live.add_argument("--record-mp4", action="store_true")
    p_live.add_argument("--hls", action="store_true")
    p_live.add_argument("--rtmp", action="append", default=[])
    p_live.add_argument("--srt", action="append", default=[])
    p_live.add_argument("--seed", type=int, default=42)
    p_live.set_defaults(func=_cmd_live)

    # 3. cinema
    p_cin = sub.add_parser("cinema", help="RH-H3 Infinite One-Prompt 9+3 Cinema (2+2 / 3+3 / 4+4)")
    p_cin.add_argument("--backend", default="1gpu", choices=["1gpu", "serve"])
    p_cin.add_argument("--tier", default="3+3", choices=["2+2", "3+3", "4+4"])
    p_cin.add_argument("--prompt", default=None)
    p_cin.add_argument("--storyboard", default=None, help="Pre-planned storyboard JSON (zero API key required)")
    p_cin.add_argument("--no-vlm-guard", action="store_true", help="Disable VLM continuity guard (zero API key)")
    p_cin.add_argument("--no-best-of-2", action="store_true")
    p_cin.add_argument("--aspect", default="768p_16x9")
    p_cin.add_argument("--duration", type=float, default=30.0)
    p_cin.add_argument("--lang", default=None, choices=["zh", "en"])
    p_cin.add_argument("--style-skill", default=None)
    p_cin.add_argument("--out-dir", default=None)
    p_cin.add_argument("--server-url", default=None)
    p_cin.add_argument("--max-windows", type=int, default=None)
    p_cin.add_argument("--seed", type=int, default=42)
    p_cin.set_defaults(func=_cmd_cinema)

    # 4. generate
    p_gen = sub.add_parser("generate", help="Single-GPU 5s-60s audio-video generation (Realita or H3)")
    p_gen.add_argument("--engine", default="realita", choices=["realita", "h3"])
    p_gen.add_argument("--gpus", type=int, default=1, choices=[1])
    p_gen.add_argument("--duration", type=float, default=15.0)
    p_gen.add_argument("--res", default="768x1344", help="Output resolution WxH (e.g. 544x960, 768x1344, 1344x768)")
    p_gen.add_argument("--mode", default="ref2va", choices=["ref2va", "refa2v", "refa2va"])
    p_gen.add_argument("--prompt", default=None)
    p_gen.add_argument("--global-prompt", default=None)
    p_gen.add_argument("--ref-image", action="append", default=[])
    p_gen.add_argument("--ref-audio", default=None)
    p_gen.add_argument("--drive-audio", default=None)
    p_gen.add_argument("--demo-json", default=None)
    p_gen.add_argument("--out", default=None)
    p_gen.add_argument("--tier", default="3+3", choices=["2+2", "3+3", "4+4"])
    p_gen.add_argument("--step-mode", default="b4_4fwd")
    p_gen.add_argument("--attn-backend", default="deco_compact")
    p_gen.add_argument("--vae-precision", default="nvfp4", choices=["nvfp4", "fp8"])
    p_gen.add_argument("--device", type=int, default=0)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=_cmd_generate)

    # 5. web
    p_web = sub.add_parser("web", help="Launch bilingual dual-engine Demo Web Studio")
    p_web.add_argument("--engine", default="h3", choices=["h3", "realita"])
    p_web.add_argument("--gpus", type=int, default=None, choices=[1, 4, 8])
    p_web.add_argument("--host", default="0.0.0.0")
    p_web.add_argument("--port", type=int, default=8000)
    p_web.add_argument("--run-dir", default=None)
    p_web.add_argument("--cinema-root", default=None)
    p_web.add_argument("--realita-root", default=None)
    p_web.add_argument("--model-server-url", default=None)
    p_web.set_defaults(func=_cmd_web)

    # 6. quantize
    p_q = sub.add_parser(
        "quantize",
        help="Export universal single-file SM120 NVFP4-RHT16 weights (1/4/8-GPU compatible)",
    )
    p_q.add_argument("--engine", required=True, choices=["h3", "realita"], help="Target engine to export")
    p_q.add_argument(
        "--output",
        "-o",
        default=None,
        help="Destination `.safetensors` file path (defaults to H3_NVFP4_PATH or REALITA_NVFP4_PATH)",
    )
    p_q.add_argument("--device", type=int, default=0, help="CUDA device index for NVFP4-RHT16 quantization")
    p_q.add_argument("--int8c-path", default=None, help="[H3] Source INT8c UNet file/dir (default: H3_INT8C_DIR)")
    p_q.add_argument("--lora-dir", default=None, help="[H3] Source exp4c_g080 LoRA dir (default: H3_LORA_PATH)")
    p_q.add_argument("--model-root", default=None, help="[H3] Source MiniMax-H3 dir (default: H3_MODEL_DIR)")
    p_q.add_argument(
        "--bf16-dir",
        "--src",
        dest="bf16_dir",
        default=None,
        help="[Realita] Source BF16 transformer_realita directory (default: REALITA_MODEL_DIR/transformer_realita)",
    )
    p_q.add_argument(
        "--adaln-dir",
        default=None,
        help="[Realita] Optional directory containing precomputed adaln_cache*.pt tables",
    )
    p_q.add_argument("--no-rht", action="store_true", help="[Realita] Disable RHT-16 rotation (not recommended)")
    p_q.set_defaults(func=_cmd_quantize)

    # 7. build-kernels
    p_bk = sub.add_parser("build-kernels", help="Compile Blackwell SM120 CUDA & OpenMP C++ kernels")
    grp = p_bk.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="Build all 22 H3 + Realita kernels (default)")
    grp.add_argument("--h3", action="store_true", help="Build 19 RH-H3 Infinite kernels only")
    grp.add_argument("--realita", action="store_true", help="Build 3 SenseNova-Realita SM120 kernels only")
    p_bk.add_argument("--cuda-home", default=None)
    p_bk.add_argument("--cuda-arch", default=None)
    p_bk.add_argument("--jobs", type=int, default=8)
    p_bk.set_defaults(func=_cmd_build_kernels)

    # 8. doctor
    p_doc = sub.add_parser("doctor", help="Check Python, CUDA 13.0/SM120, PCIe ACS, 22 .so kernels, deps & .env")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON diagnostics")
    p_doc.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if CUDA, compiled kernels, or configured single-file NVFP4 weights are missing",
    )
    p_doc.set_defaults(func=_cmd_doctor)

    # 9. hosts (Host Character Library Management Framework)
    p_hosts = sub.add_parser("hosts", help="Manage Host Character Library (list, validate, show, clone)")
    h_sub = p_hosts.add_subparsers(dest="hosts_action", required=True)
    p_hl = h_sub.add_parser("list", help="List all hosts in the character library")
    p_hl.add_argument("--json", action="store_true")
    p_hl.add_argument("--include-invalid", action="store_true")
    p_hl.set_defaults(func=_cmd_hosts)

    p_hv = h_sub.add_parser("validate", help="Validate one or all HostPackage v2 configs & assets")
    p_hv.add_argument("host_id", nargs="?", default=None)
    p_hv.add_argument("--json", action="store_true")
    p_hv.add_argument("--strict", action="store_true", help="Exit non-zero if any host fails validation")
    p_hv.set_defaults(func=_cmd_hosts)

    p_hs = h_sub.add_parser("show", help="Show full YAML/JSON specification for a host")
    p_hs.add_argument("host_id")
    p_hs.add_argument("--json", action="store_true")
    p_hs.set_defaults(func=_cmd_hosts)

    p_hc = h_sub.add_parser("clone", help="Clone an existing host into a new validated HostPackage v2")
    p_hc.add_argument("src_host_id")
    p_hc.add_argument("new_host_id")
    p_hc.add_argument("--name", default=None)
    p_hc.add_argument("--display-title", default=None)
    p_hc.set_defaults(func=_cmd_hosts)

    # 10. download
    p_dl = sub.add_parser("download", help="Download single-file NVFP4 weights, base models, upscaler, or host assets")
    p_dl.add_argument(
        "--target",
        required=True,
        choices=["h3-fp4", "realita-fp4", "h3", "realita", "upscaler", "assets", "all"],
    )
    p_dl.add_argument("--source", default="hf", choices=["hf", "modelscope"])
    p_dl.add_argument("--out-dir", default=None)
    p_dl.add_argument("--dry-run", action="store_true")
    p_dl.set_defaults(func=_cmd_download)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

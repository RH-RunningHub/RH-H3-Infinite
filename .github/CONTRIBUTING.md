# Contributing to RH-H3-Infinite

Thank you for your interest in contributing to **RH-H3-Infinite**!

## Development Setup

```bash
# 1. Install PyTorch with CUDA 13.0 (for Blackwell SM120 GPUs) or CPU wheel for CI tests
pip install -e ".[dev]"

# 2. Optional: install pre-commit hooks (ruff, <1 MB file size guard, private-key check)
pre-commit install
```

## Architecture Boundaries

Please preserve the clean 5-pillar dependency graph:

1. `kernels/` is a strictly acyclic leaf package — **never** import `rh_infinite` inside `kernels/`. Use `kernels._lib_resolver.resolve_kernel_so()` to locate compiled `.so` files.
2. `rh_infinite/common/` holds shared env/config/kernel-loader/physics/egress primitives used by all upper layers.
3. `rh_infinite/serve/` provides the unified decoupled persistent model server (`/v1/*` + `/dev/shm` IPC).
4. `rh_infinite/h3_infinite/` and `rh_infinite/realita/` implement the two inference engines independently.
5. `rh_infinite/demo_web/` and `rh_infinite/cli.py` expose the bilingual UI and unified `rh-infinite` CLI.

## Required Checks Before Opening a PR

```bash
ruff check rh_infinite kernels tests
pytest tests/ -v
```

For CUDA kernel changes, also verify compilation on Blackwell (`sm_120`):

```bash
CUDA_HOME=/usr/local/cuda-13.0 CUDA_ARCH=sm_120 bash kernels/build.sh --all
```

## Licensing

All contributions are licensed under the Apache License 2.0 (see `LICENSE`). Never commit model weights, `.env` files, API keys, private hostnames, or files larger than 1 MB.

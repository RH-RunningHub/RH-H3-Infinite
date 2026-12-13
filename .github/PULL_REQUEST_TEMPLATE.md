## Summary

<!-- Describe what this PR changes and why. -->

## Component(s) Touched

- [ ] `kernels/` (SM120 CUDA / CuTe-DSL / Triton)
- [ ] `rh_infinite/common/` or `rh_infinite/serve/`
- [ ] `rh_infinite/h3_infinite/`
- [ ] `rh_infinite/realita/`
- [ ] `rh_infinite/agent/` or `rh_infinite/demo_web/` or `rh_infinite/cli.py`
- [ ] `configs/`, `examples/`, `docs/`, or `tests/`

## Verification Checklist

- [ ] `ruff check rh_infinite kernels tests` passes
- [ ] `pytest tests/` passes (including `tests/test_opensource_hygiene.py`)
- [ ] No files > 1 MB, no secrets, no hardcoded machine paths
- [ ] `kernels/` has zero imports from `rh_infinite`
- [ ] If CUDA or GPU runtime code changed: `bash kernels/build.sh --all` and target GPU smoke test verified

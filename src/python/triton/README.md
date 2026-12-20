# python_triton

Python engine implementation (`kamerton-engine-python_triton`) with project-owned Triton GPU kernels over PyTorch/ROCm. Registry status is `preview` (`spec/engines.json`); build and test success is not numerical or device qualification.

## Execution routes

- **`gpu_triton` (`provider_id: "project_owned_triton"`, `target_id: "gpu"`, `device_id: "hip_gpu0"`, `materialization_permission: "forbid"`):** **GPU-only** route executing project-owned Triton kernels in FP32 and BF16 compute/storage with FP32 master weights and FP32 accumulation (`src/python/triton/src/kamerton_triton/engine/capability/capability_identity.py`, `src/python/triton/src/kamerton_triton/runner/_registered_routes.py`).
- `python_triton` has no CPU execution route. CPU-only tests (`-m "not rocm"`) exercise host admission, serialization, architecture boundary checks, optimizer port contracts, and structural boundary doubles without launching GPU kernels.

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs:** `capabilities`, `init`, `forward`, `backward`, `backward-from-cache`, `apply-optimizer`, `train-step`, `train`, `reset-neurons`, and `dump-activations`, plus framed `--session` execution for `forward` and `train` (`src/python/triton/src/kamerton_triton/runner/__main__.py`, `src/python/triton/src/kamerton_triton/runner/ordinary_session.py`).
- **Refused verbs and dtypes:** Public `inspect` and `selftest` requests publish `operation_not_implemented` with exit code `1` (`src/python/triton/src/kamerton_triton/runner/unimplemented_operations.py`); `forward`, `backward`, `backward-from-cache`, and `train-step` also refuse `diagnostic_capture` with `operation_not_implemented` (exit code `1`). Requests declaring `fp16` refuse with exit code `2` (`fp16_not_in_training_recipe`), and unregistered verbs refuse with exit code `2` before reading a request file.

## Hardware, toolchain pins, and environment

- **Pins:** Python `3.14` (`.python-version`, `src/python/triton/pyproject.toml`), `torch 2.15.0+rocm10.2.0`, `triton 3.9.0+git0a6e13e6.rocm10.2.0`, `rocm 10.2.0`, `rocm-sdk-core 10.2.0`, `rocm-sdk-device-gfx1151 10.2.0`, `rocm-sdk-device-gfx1201 10.2.0`, `rocm-sdk-libraries 10.2.0`, and `numpy 2.5.5` (`requirements/python_triton-rocm-runtime.lock.txt`; wheel build recipe in `tools/quality/triton-rocm-wheel/python_triton-rocm-wheel-build.md`, referenced by its original path `requirements/python_triton-rocm-wheel-build.txt` in the untouched runtime lock header, and wheel URL list in `tools/quality/triton-rocm-wheel/python_triton-rocm-wheel-sources.urls`).
- **GPU execution:** Live kernel execution (`-m rocm`) requires a live AMD ROCm GPU visible to PyTorch/HIP (`src/python/triton/src/kamerton_triton/_internal/capability_runtime.py`).
- **Tile tuning and gate environment (`src/python/triton/src/kamerton_triton/_internal/tile_choices.py`, `src/python/triton/python-triton-gate-environment.json`):** Setting `KAMERTON_TRITON_TILE_TUNING=1` lets Triton time candidate dense `tl.dot` tiles and save choices under `KAMERTON_TUNING_STORE` (default `${XDG_CACHE_HOME:-~/.cache}/kamerton`, subdirectory `triton-tile-choices/`, keyed by device identity, HIP runtime, kernel release, Triton version, kernel source key, and candidate list); otherwise launches read saved choices or use each kernel's default tile. Registered test gates clear route-altering PyTorch and Triton environment variables (including `PYTORCH_HIP_ALLOC_CONF`, `PYTORCH_ALLOC_CONF`, and `PYTORCH_NO_HIP_MEMORY_CACHING` per `src/python/triton/python-triton-gate-environment.json`) and point `TRITON_CACHE_DIR` at a per-run empty cache directory.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine python_triton
./kamerton build --engine python_triton
./kamerton test --engine python_triton
./kamerton test --engine python_triton --route cpu --no-gpu
./kamerton check --family python --comparison-ref main
```

Set `KAMERTON_ANSWERS_ROOT` when golden reference answers are stored outside the checkout. Build and test success is not numerical or device qualification.

## Known limitations

- **GPU-only portability:** `python_triton` has no CPU execution route.
- **Single-GPU and target-scoped evidence:** Execution targets one ROCm GPU per process; contraction-sensitive expectations in `src/python/triton/hardware-debt-registry.json` record `gfx1151` measurement evidence on `torch 2.15.0+rocm10.2.0` and `triton 3.9.0+git0a6e13e6.rocm10.2.0`.
- **Unimplemented preview verbs:** Public `inspect` and `selftest` return `operation_not_implemented` (exit code `1`).

## Help wanted

- Column-block scheduling on grid axis 0 and runtime compute-unit occupancy floors for Triton kernels.
- Multi-target AMD GPU qualification and public `inspect` / `selftest` runner verb implementations.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-python-triton.html`.

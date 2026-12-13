# python_jax

Python/JAX engine implementation (`kamerton-engine-python_jax`) with compiled graph execution and `jax.grad` differentiation with `custom_vjp` operator precision boundaries. Registry status is `preview` (`spec/engines.json`); build and test success is not numerical or device qualification.

## Execution routes

- **`gpu_jax` (`provider_id: "project_owned_jax"`, `target_id: "gpu"`, `device_id: "hip_gpu0"`):** AMD ROCm GPU route (`kDLROCM`, FP32 and BF16 compute/storage with FP32 master weights and FP32 accumulation).
- **`cpu_jax` (`provider_id: "project_owned_jax"`, `target_id: "cpu"`, `device_id: "cpu"`):** Host CPU route (`kDLCPU`). Selecting `cpu_jax` sets `jax_platforms` to `"cpu"` before backend initialization so the process creates no GPU client (`src/python/jax/src/kamerton_jax/_internal/execution_device.py`).
- Both routes execute one pure-JAX GRAPH-001 definition (`src/python/jax/src/kamerton_jax/engine/_differentiable_graph.py`) through `jax.grad` for direct backward passes and restored-cache `backward-from-cache` (`src/python/jax/src/kamerton_jax/engine/differentiation/autodiff_configuration.py`). Each process serves one admitted route; mismatched routes or device classes fail closed without cross-device fallback.

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs:** `capabilities`, `init`, `forward`, `backward`, `backward-from-cache`, `apply-optimizer`, `train-step`, `train`, `reset-neurons`, and `dump-activations`, plus framed `--session` execution for `forward` and `train` (`src/python/jax/src/kamerton_jax/runner/__main__.py`, `src/python/jax/src/kamerton_jax/runner/ordinary_session.py`).
- **Refused verbs and dtypes:** Public `inspect` and `selftest` requests publish `operation_not_implemented` with exit code `1` (`src/python/jax/src/kamerton_jax/runner/_ordinary_errors.py`); `forward`, `backward`, `backward-from-cache`, `train-step`, and `train` also refuse `diagnostic_capture` with `operation_not_implemented` (exit code `1`). Requests declaring `fp16` refuse with exit code `2` (`fp16_not_in_training_recipe`), and unrecognized verbs refuse with exit code `2` before opening a request file.

## Hardware, toolchain pins, and environment

- **Pins:** Python `3.14` (`.python-version`, `src/python/jax/pyproject.toml`), `jax 0.12.1`, `jaxlib 0.12.1`, `jax-rocm10-plugin 0.12.1.post1`, `jax-rocm10-pjrt 0.12.1.post1`, `ml-dtypes 0.7.0`, `opt-einsum 3.4.0`, and `scipy 1.18.1` (`requirements/python_jax-rocm-runtime.lock.txt`), with NumPy `2.5.5` (`NUMERICS-001` reference pin) and host test tools pinned in `requirements/quality.lock.txt`.
- **GPU execution:** `gpu_jax` runs on the selected HIP device (`hip_gpu0`, `kDLROCM` storage in `src/python/jax/src/kamerton_jax/_internal/execution_device.py`); `amdgpu` driver binding is checked as part of the tuning-store identity (`src/python/jax/src/kamerton_jax/_internal/autotune_runtime.py`), where a mismatch disables persistent caching with one stderr line under `tuning` and refuses under `replay`.
- **GPU allocator defaults (`src/python/jax/src/kamerton_jax/__init__.py`):** Before JAX initializes a device client, `kamerton_jax` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` when unset and sets `XLA_PYTHON_CLIENT_MEM_FRACTION=0.25` when neither `XLA_PYTHON_CLIENT_MEM_FRACTION` nor `XLA_CLIENT_MEM_FRACTION` is set. Setting any of those variables explicitly in the environment overrides these defaults without dual-key conflict.
- **Saved tuning and replay (`src/python/jax/src/kamerton_jax/_internal/compilation.py`, `src/python/jax/src/kamerton_jax/_internal/autotune_runtime.py`, `src/python/jax/src/kamerton_jax/_internal/autotune_policy.py`):** `KAMERTON_TUNING_PHASE` selects `tuning` (default) or `replay` once per process; `KAMERTON_TUNING_STORE` selects the absolute cache root (default `${XDG_CACHE_HOME:-~/.cache}/kamerton`, storing namespaces under `<store>/jax-autotune/`). The store root itself must be absolute, owner-owned, symlink-free, and not group- or other-writable; `<store>/jax-autotune/` additionally requires owner-only (`0700`) permissions. Under `replay`, missing saved choices or an untrusted store fail closed without falling back to retuning; under `tuning`, an unusable store leaves persistent caching unassessed (one stderr line) while autotuning stays on.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine python_jax
./kamerton build --engine python_jax
./kamerton test --engine python_jax
./kamerton test --engine python_jax --route cpu --no-gpu
./kamerton check --family python --comparison-ref main
```

Set `KAMERTON_ANSWERS_ROOT` when golden reference answers are stored outside the checkout. Build and test success is not numerical or device qualification.

## Known limitations

- **Single-GPU scope:** `python_jax` runs on one CPU or one ROCm GPU per process (`src/python/jax/src/kamerton_jax/_internal/autotune_runtime.py` admits a single selected ROCm device); multi-GPU and distributed execution are outside scope.
- **XLA CPU subnormal flushing:** XLA's CPU runtime executes float32 arithmetic with flush-to-zero and denormals-are-zero. The bit-exact q8 optimizer codec preserves float32 subnormals through integer/float64 steps by entering a scoped `jax.enable_x64()` block on every route (`src/python/jax/src/kamerton_jax/optimizer/device_program/programs.py`, `src/python/jax/src/kamerton_jax/_internal/optimizer_step_adapter.py`, `src/python/jax/src/kamerton_jax/_internal/optimizer_reset_adapter.py`).
- **Unimplemented preview verbs:** Public `inspect` and `selftest` return `operation_not_implemented` (exit code `1`).
- **GPU-marked tests:** Device tests marked `-m rocm` require a live AMD ROCm GPU; CPU-only test runs deselect `-m rocm` tests.

## Help wanted

- Whole-step compiled training with state donation and a single multi-tensor optimizer compilation with one device-status read.
- Weight-orientation A/B measurements, instruction-level capture evidence, and multi-target AMD GPU qualification.
- Public `inspect` and `selftest` protocol verb implementations.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-python-jax.html`.

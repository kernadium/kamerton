# python_iree

Python engine implementation (`kamerton-engine-python_iree`) compiling project-defined StableHLO graphs through IREE. Registry status is `preview` (`spec/engines.json`); build and test success is not numerical or device qualification.

## Execution routes

- **`rocm_hip` (`provider_id: "iree_hip"`, `target_id: "gpu"`, `device_id: "hip_gpu0"`, HAL driver `hip`):** Compiles StableHLO with `--iree-hal-target-device=hip`, `--iree-dispatch-creation-enable-split-reduction`, and `--iree-rocm-target=<isa>` for the single AMD GPU ISA detected from KFD topology (or explicitly selected with `KAMERTON_IREE_HIP_TARGET`) (`src/python/iree/src/kamerton_iree/kernels/execution_target.py`, `src/python/iree/src/kamerton_iree/kernels/runtime_identity.py`).
- **`llvm_cpu` (`provider_id: "iree_local_task"`, `target_id: "cpu"`, `device_id: "cpu"`, HAL driver `local-task`):** Compiles StableHLO with `--iree-hal-target-device=local`, `--iree-hal-local-target-device-backends=llvm-cpu`, `--iree-llvmcpu-target-cpu=host`, and `--iree-opt-data-tiling` without opening the HIP driver or reading `ROCM_PATH`.
- Both ordinary routes require `configuration_id: "python_iree_test"` and `materialization_permission: "none"`, and each process selects one execution target with no cross-device fallback (`src/python/iree/src/kamerton_iree/runner/ordinary_route.py`). Direct bundle inspection runs via `python -m kamerton_iree.runner --bundle-dir <DIR> [--route local_task|hip] [--compile]`.
- **BF16 compute disclosure:** Exported BF16 StableHLO modules request BF16 dot products with F32 accumulation (`allow_imprecise_accumulation = false`); until executable evidence shows the lowered device instructions, this route is described as requested BF16 products with F32 accumulation (not native BF16).

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs:** `capabilities`, `init`, `forward`, `backward`, `backward-from-cache`, `apply-optimizer`, `train-step`, and `train`, plus framed `--session` execution for `forward` and `train` (`src/python/iree/src/kamerton_iree/runner/__main__.py`, `src/python/iree/src/kamerton_iree/runner/ordinary_session.py`).
- **Refused verbs and dtypes:** `reset-neurons`, `dump-activations`, `inspect`, and `selftest` publish `operation_not_implemented` with exit code `1`. Requests declaring `fp16` refuse with exit code `2` (`fp16_not_in_training_recipe`), and unrecognized verbs refuse with exit code `2` before reading a request file.

## Hardware, toolchain pins, and environment

- **Pins:** Python `3.14` (`.python-version`, `src/python/iree/pyproject.toml`), `iree-base-compiler 3.14.0`, `iree-base-runtime 3.14.0`, and `ml-dtypes 0.7.0` (`requirements/python_iree-runtime.lock.txt`), with NumPy `2.5.5` (`NUMERICS-001` reference pin) and host test tools pinned in `requirements/quality.lock.txt`.
- **Sibling `python_jax` interpreter (`src/python/iree/src/kamerton_iree/engine/jax_exported/exporter_bridge.py`):** `python_iree` does not author standalone StableHLO kernels; it invokes the lockfile-verified sibling `python_jax` interpreter (`kamerton_jax.runner.stablehlo_export`) to export StableHLO MLIR bundles before compiling them with IREE. Either bootstrap `build/quality/python_jax/runtime`, keep the sibling pinned runtime beside `sys.prefix`, or set `KAMERTON_JAX_PYTHON` to a lockfile-verified `python_jax` runtime.
- **GPU execution and `ROCM_PATH`:** `rocm_hip` requires one AMD GPU ISA detected from `/sys/class/kfd/kfd/topology/nodes` (or explicitly selected with `KAMERTON_IREE_HIP_TARGET`) and an existing ROCm deployment directory under `ROCM_PATH` (`src/python/iree/src/kamerton_iree/kernels/runtime_identity.py`). HIP deployment metadata (`.info/version`) uses `ROCM_PATH` (the standard SDK installation if unset). Only uppercase `ROCM_PATH` is accepted and must name an existing absolute SDK directory; case variants, empty values or values containing NUL, CR, LF, or `;`, and missing or escaped files refuse without fallback. CPU-only execution and imports do not read `ROCM_PATH`. Selected deployment metadata is not proof of which HIP library the runtime loaded, does not redirect the runtime loader or change compiler options, and does not grant numerical or device qualification; integrated coverage retains its separately authenticated deployment restrictions.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine python_jax
./kamerton setup --engine python_iree
# Needed only for the final check of the whole Python family:
./kamerton setup --engine python_triton
./kamerton build --engine python_iree
./kamerton test --engine python_iree
./kamerton check --family python --comparison-ref main
```

Set `KAMERTON_ANSWERS_ROOT` when golden reference answers are stored outside the checkout. In `spec/quality-gates.json`, the registered `python_iree` `test` gate is GPU-scoped because it executes the full test tree including ROCm GPU tests. Build and test success is not numerical or device qualification.

## Limitations and known issues

- **Sibling `python_jax` exporter requirement:** Exporting StableHLO bundles requires a lockfile-verified sibling `python_jax` runtime (`src/python/iree/src/kamerton_iree/engine/jax_exported/exporter_bridge.py`).
- **Unimplemented protocol verbs:** `reset-neurons`, `dump-activations`, `inspect`, and `selftest` return `operation_not_implemented` (exit code `1`).
- **Subnormal flush-to-zero disclosures (`src/python/iree/src/kamerton_iree/kernels/execution_target.py`):** `llvm_cpu` declares FTZ/DAZ on both `fp32` and `bf16` dispatches; `rocm_hip` declares BF16 subnormal flush-to-zero.
- **`DeviceArray.to_host()` race on GPU:** IREE's own device-to-host read, `DeviceArray.to_host()`, races on its host-memory registration; the observed versions and failure details are recorded in the IREE `DeviceArray.to_host()` entry on the [findings page](../../../tools/docs-site/content/findings.md). The engine reads device results through a staging buffer instead (`src/python/iree/src/kamerton_iree/_internal/iree_hal_api.py`), which avoids the race; code that calls `to_host()` directly remains exposed.

## Help wanted

- Standalone StableHLO lowering without the sibling `python_jax` interpreter.
- Implementing `reset-neurons`, `dump-activations`, `inspect`, and `selftest`.
- Split-reduction and batched contraction tuning, and multi-target AMD GPU qualification.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-python-iree.html`.

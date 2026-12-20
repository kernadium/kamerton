# mojo (`mojo_cpu_scalar_bf16` and `mojo_gpu_max_bf16`)

Native Mojo MAX CPU and GPU engine implementations (`kamerton-engine-mojo`). Registry status in `spec/engines.json` is `preview`; build and unit-test success is not numerical or multi-device qualification.

## Matrix multiply classification and execution routes

- **`mojo_cpu_scalar_bf16` (CPU route):** Admits `engine_id: "mojo"`, `backend_id: "cpu_scalar"`, `provider_id: "project_owned_scalar"`, `target_id: "cpu"`, `device_id: "host_cpu"`, FP32 master and accumulation, FP32 or BF16 compute matching storage, and `materialization_permission: "forbid"` (`src/mojo/kamerton_mojo/runner/graph/graph_engine.mojo`). Multiply source is **the framework's own kernel library** (Modular MAX `linalg.matmul[target="cpu"]` in `src/mojo/kamerton_mojo/kernels/modular_matrix_multiplication.mojo`). Non-matmul operators (RMSNorm, SwiGLU, SiLU, residual addition, loss, and optimizer/reset steps) share single-source kernel math (`src/mojo/kamerton_mojo/kernels/core/`) and dispatch across physical CPU cores (`dispatch_cpu_ranges`/`dispatch_cpu_work` in `src/mojo/kamerton_mojo/kernels/core/cpu_dispatch.mojo`) with per-worker x86 MXCSR FTZ/DAZ clear and restore.
- **`mojo_gpu_max_bf16` (GPU route):** Admits `engine_id: "mojo"`, `backend_id: "gpu_max"`, `provider_id: "project_owned_max"`, `configuration_id: "mojo_gpu_max_<compute>"` (`bf16` or `fp32`), `target_id: "gpu"`, `device_id: "hip_gpu0"`, FP32 master and accumulation, FP32 or BF16 compute matching storage, and `materialization_permission: "forbid"` (`src/mojo/kamerton_mojo/engine/max_gpu/max_gpu_execution_routes.mojo`). Multiply source is **the framework's own kernel library** (Modular MAX `linalg.matmul[target="gpu"]`), compiling native AMDGPU kernels directly into `kamerton-engine-mojo` without `rocBLAS`, `hipBLASLt`, `OpenBLAS`, or `MKL`.

## Supported and refused protocol verbs

- **Implemented ordinary CLI verbs (`kamerton-engine-mojo <verb> --request <req> --report <rep>`):** `capabilities`, `init`, `forward` (single-pass and `forward_sequence_control`), `backward`, `backward-from-cache`, `apply-optimizer`, `train-step`, `train`, `reset-neurons`, and `dump-activations`.
- **Framed session verbs (`kamerton-engine-mojo <verb> --session --report <rep>`):** `forward` (with `forward_sequence_control`) and `train` (contiguous and cyclic `train_sequence_control`).
- **Refused verbs, dtypes, and routes:** Public `inspect` and `selftest` requests refuse with exit code `1` and `reason_code: "operation_not_implemented"` (`public_evidence_or_diagnostic_route_not_implemented` in `src/mojo/kamerton_mojo/runner/dispatch/operation_dispatch.mojo`). Requests naming `fp16` refuse at admission with exit code `2` and `reason_code: "fp16_not_in_training_recipe"` (`src/mojo/kamerton_mojo/runner/operation_failure.mojo`). Unrecognized execution routes refuse with exit code `1` (`operation_not_implemented`).

## Hardware and toolchain requirements

- **Toolchain pins:** Mojo `1.2.0` (`Mojo 1.2.0 (2016d0cd)`), Modular MAX `26.7.0`, Rust canonical JSON formatter shim (`src/rust/Cargo.lock`), C17 toolchain (`clang-tidy`, `clang-format`), `mblack` (using its default 80-character width), and ROCm SDK.
- **Telemetry opt-outs:** `./kamerton` builds, tests, and checks force `MODULAR_TELEMETRY_ENABLED=false` and `MAX_SERVE_DISABLE_TELEMETRY=1` in every native child process (`tools/quality/src/kamerton_build/process_environment.py`), overriding caller shell values. Set both variables when invoking `mojo` directly outside `./kamerton`.
- **CPU execution:** Standard x86_64 Linux host. CPU operator dispatch (`parallelize` across physical cores) and `linalg.matmul[target="cpu"]` run on Modular MAX's internal CPU runtime worker pool.
- **GPU execution:** Requires a compatible AMD GPU exposed through `/dev/kfd` and `/dev/dri` (tested on an AMD Radeon 8060S, `gfx1151`).
  - `src/mojo/Makefile` evaluates `ROCM_PATH` once (reading `ROCM_PATH` when set or querying `hipconfig --rocmpath` from `PATH`) and stops with an error if the result is empty or not an existing directory. Set `export ROCM_PATH=/usr/local/rocm` when cross-locating ROCm.
  - `src/mojo/Makefile` reads `MOJO_MAX_TARGET_ACCELERATOR` when set and otherwise detects `gfx_target_version` from `/sys/class/kfd/kfd/topology/nodes` without opening a GPU device. Override `MOJO_MAX_TARGET_ACCELERATOR=<arch>` when building for another target.
  - Startup device visibility validation (`src/mojo/kamerton_mojo/runner/device/visibility_mapping.mojo`) requires a single visible HIP device (`count <= 0` refuses with `no_compatible_hip_gpu_device_visible`; `count > 1` refuses with `max_single_visible_device_mapping_required`).
  - Launch and GPU test entry paths (`run_native_engine_process`, `run_session`, `query_max_visible_device_count`, and `open_max_gpu_device_context`, all delegating to `kamerton_mojo_max_gpu_apply_default_memory_policy` in `src/mojo/native/max_gpu_memory_policy.h`) default `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0` when unset so Modular MAX AsyncRT does not reserve 90% of GTT upfront; set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` explicitly in the environment to override.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --family mojo
./kamerton build --family mojo
./kamerton test --family mojo
./kamerton check --family mojo --comparison-ref main
```

For targeted native diagnostics via `make -f src/mojo/Makefile`, configure `KAMERTON_SHARED_TOOLS_ROOT` and `KAMERTON_ANSWERS_ROOT` as documented in the [root README](../../README.md) (or run through `./kamerton`). Every Mojo compile and run enforces `--Werror` by default (`MOJO_WERROR_FLAGS ?= --Werror` in `src/mojo/Makefile`); when evaluating a newer Mojo compiler before fixing new warnings, pass `MOJO_WERROR_FLAGS=` to `make -f src/mojo/Makefile` as the single temporary off-switch.

## Kept numerical boundaries and known limitations

- **Modular MAX CPU matrix worker subnormal flushing (`src/mojo/kamerton_mojo/kernels/native_cpu_matrix_storage.mojo`):** Modular MAX's AsyncRT CPU worker threads enable x86 MXCSR FTZ/DAZ. Non-matmul CPU kernels clear and restore MXCSR per worker (`src/mojo/kamerton_mojo/kernels/core/cpu_dispatch.mojo`), whereas `linalg.matmul[target="cpu"]` runs with FTZ/DAZ enabled and flushes subnormal inputs and subnormal results to zero.
- **8-byte unpacked host tensor slots (`src/mojo/kamerton_mojo/data_type/tensor_view.mojo`, `src/mojo/kamerton_mojo/engine/state.mojo`, `src/mojo/kamerton_mojo/engine/model_engine.mojo`):** Resident compute buffers on `CpuComputeBackend[dtype]` (`src/mojo/kamerton_mojo/engine/cpu_compute_backend.mojo`) use native `Scalar[dtype]` elements, while unpacked `TensorView` storage, decoded parameters, and returned host `output_bits`/`loss_bits` store every element code (including 2-byte BF16 values) in 8-byte `UInt64` slots. Between training steps, the optimizer moments use 4-byte FP32 words, or 1-byte 8-bit codes with 4-byte FP32 scales (`src/mojo/kamerton_mojo/optimizer/state.mojo`).
- **`use_tf32=True` in `src/mojo/kamerton_mojo/kernels/modular_matrix_multiplication.mojo`:** Modular MAX `26.7.0` implements `use_tf32=False` only on NVIDIA SM100 matmul dispatch and fails `gfx1151` AMDGPU compilation when set to `False`, so `src/mojo/kamerton_mojo/kernels/modular_matrix_multiplication.mojo` keeps `use_tf32=True`. No output comparison between `True` and `False` is possible on this toolchain; AMD RDNA 3.5 has no documented TF32 instruction.
- **`@no_inline` scalar IEEE binary32 helpers (`src/mojo/kamerton_mojo/data_type/ordered_fp32.mojo`):** Preserved intentionally to maintain strict IEEE binary32 operation ordering and rounding boundaries across both JIT and AOT builds (floating-point contraction disabled via `--fp-mode contract=off`).
- **Ordered single-thread FP32 loss reductions (`src/mojo/kamerton_mojo/kernels/core/loss_kernels.mojo`, `src/mojo/kamerton_mojo/engine/max_gpu/max_gpu_loss_launch.mojo`):** Independent loss elementwise evaluations run across device threads, while cross-element FP32 loss summations execute on a single thread in ascending index order to guarantee bit-exact IEEE binary32 summation order.
- **Resident prediction memory reuse (`ModelPredictionOwner[Backend]` in `src/mojo/kamerton_mojo/engine/model_prediction.mojo`):** One device-generic prediction owner caches packed weights and FP32 scratch per loaded parameter generation on `CpuComputeBackend` and pre-allocates activation device buffers and pinned host buffers once at load and `adopt()` on `MaxGpuComputeBackend`, performing zero per-step device allocation on GPU prediction (Modular MAX runtime dispatch performs host allocations per step) while preserving atomic rollback on `adopt()`. Cached export and training-step paths allocate graph-history buffers per call.

## Help wanted

- **Batch-1 CPU matmul runtime threading tuning:** Exposing or tuning MAX's internal CPU matmul worker count for small batch-1 workloads.
- **Device-resident buffer reuse in cached forward and training loops:** Extending pre-allocated activation scratch and fused multi-tensor AdamW launches to the full training graph while preserving rollback semantics.
- **Multi-device GPU topology mapping and public preview verbs:** Adding multi-GPU partition scheduling and link qualification beyond the single-visible-device guard, and activating public `inspect` and `selftest` verbs.

See the [engine documentation guide](../../tools/docs-site/content/engines.md). After building the local documentation, this engine's page is `build/docs-site/engine-mojo.html`.

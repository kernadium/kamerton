# Julia engine

The preview engine `julia` has one launcher, `kamerton-engine-julia`. A request selects Julia Enzyme + OpenBLAS on the CPU, Julia Reactant on the CPU, or Julia Reactant on the GPU. All three use the `Kamerton` package. A GPU request does not fall back to the CPU. A build or a passing unit test is not a speed or accuracy result.

## Execution routes and matrix multiply classification

- **Julia Reactant on the CPU** (`reactant_xla`, provider `reactant_project_owned_cpu_optimizer`): resident BF16 prediction and AdamW32 training use the XLA CPU client. The engine checks the device that produced the result; execution on the CPU is not evidence of GPU execution.
- **Julia Reactant GPU route (`reactant_xla`, `provider_id: "reactant_project_owned_optimizer"`, `device_id: "gfx1151"`, `target_id: "native"`, `materialization_permission: "none"`):** Supports `bf16` compute and storage with FP32 master weights and FP32 accumulation (`src/julia/Kamerton/src/configuration.jl`). The shipping runner executes through the unified generic `AbstractArray{T}` compute core (`src/julia/Kamerton/src/compute/`, `src/julia/Kamerton/ext/compute/`) on `ReactantComputeBackend("rocm")`, using `Reactant.Ops.dot_general` (`F32_F32_F32`), `optimization_barrier` + `ignore_derivatives`, pre-inline `Reactant.Compiler.enzyme_pass`, `xla_allow_excess_precision = false`, single-compile `ComputePredictionOwner`, and whole-step compiled `ComputeTrainOwner` with `donated_args = :auto` and in-step conditional rollback. Capability checks audit compiled matrix-multiply modules via `matmul_probes`.
- **Julia Enzyme + OpenBLAS CPU route (`cpu_blas`, `provider_id: "julia_project_owned_blas"`, `device_id: "cpu"`):** The CPU backend uses OpenBLAS for matrix products and Enzyme for training. It supports FP32 and BF16 inputs with FP32 accumulation. For BF16 it calls OpenBLAS's BF16 entry point when available; otherwise it widens the inputs and calls the FP32 entry point. CPU inference and training do not require a GPU. Hand-written `EnzymeRules` reverse definitions in `src/julia/Kamerton/ext/compute/enzyme_cpu_rules.jl` are restricted to the named primitive/stage operations `compute_cast`, `compute_activation_store`, `compute_param_quantize_f32`, `compute_stop_gradient`, `compute_linear_f32`, `compute_linear_vjp_scalar`, `_compute_bound_linear_vjp_scalar`, `_compute_swiglu_vjp_scalar`, and `_compute_rms_norm_vjp_scalar`.
- **Parent launch and startup authentication:** `src/julia/Kamerton/bin/reactant.jl` handles the Reactant branch of the launcher, validates the request and spawns a route-scoped child that owns the pinned environment, loader settings, and session lifecycle. Startup observation authenticates runtime platform, device identity (`gfx1151` via HIP target query on ROCm or host identity on CPU), loaded HIP library paths, GPU allocator state, and autotune routing before executing requests; mismatched targets refuse without silent fallback.

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs:** `capabilities`, `init`, `forward` (including forward-session sequences), `backward`, `backward-from-cache`, `apply-optimizer`, `train-step`, `train`, `reset-neurons`, `dump-activations`, and `selftest`, plus framed `--session` execution (forward sequences and cyclic training chunks on both GPU and CPU routes).
- **Refused verbs, routes, and dtypes:** `inspect` refuses with exit code `1` (`operation_not_implemented`). FP16 requests refuse with exit code `2` (`fp16_not_in_training_recipe`). FP32 compute is available on CPU BLAS, not on the GPU route.

## Hardware and toolchain requirements

- **Toolchain pins:** Julia `1.13.4`, `Reactant` `0.2.312`, `Reactant_jll` `0.0.451+0`, `Enzyme` `0.13.220`, `EnzymeCore` `0.8.29`, `SHA` `1.0.0`, and quality tools `JuliaFormatter` `2.14.12`, `Aqua` `0.8.19`, `JET` `0.13.6`, `CoverageTools` `1.4.2`.
- **CPU execution and threading:** Linux host. The shared thread launcher (`src/julia/Kamerton/src/configuration/kamerton-julia-threads.in`) resolves default `JULIA_NUM_THREADS` from allowed physical cores read from `/proc/self/status` and `/sys/devices/system/cpu` (falling back to allowed logical CPUs when sysfs topology is unavailable, honoring an explicit `JULIA_NUM_THREADS` override, and failing closed when `/proc/self/status` lacks a valid `Cpus_allowed_list`).
- **GPU execution and `ROCM_PATH`:** Requires an AMD `gfx1151` GPU exposed through `/dev/kfd` and `/dev/dri`. Both CMake native builds (`src/cpp/configuration/cmake/rocm_toolchain.cmake`) and Reactant ROCm child launches (`src/julia/Kamerton/src/reactant_backend.jl`) use `ROCM_PATH` and use the standard SDK installation when `ROCM_PATH` is unset, refusing invalid explicit selections without falling back to another SDK path. CMake requires an existing absolute directory without semicolons or newlines. The Reactant ROCm child refuses any case-variant `ROCM_PATH` environment key (such as `rocm_path`, whether alone or duplicated) and requires an existing absolute directory whose requested and canonical paths contain no whitespace, colons, semicolons, or NUL bytes; the four required runtime library SONAMEs (`libhsa-runtime64.so.1`, `libamdhip64.so.7`, `libhipblaslt.so.1`, `librocblas.so.5`) must resolve to regular files inside that canonical SDK root. Only the Reactant ROCm child preloads those libraries. Package setup, CPU-only children, and package imports need no ROCm SDK. Loaded HIP library paths are authenticated against the selected SDK; a configured root is not evidence of device execution or numerical qualification.
- **GPU allocator launch defaults:** `kamerton-engine-julia` defaults unset or empty `XLA_REACTANT_GPU_PREALLOCATE` to `false` and `XLA_REACTANT_GPU_MEM_FRACTION` to `0.25`; `bin/reactant.jl` and the Reactant child launcher populate unset entries with those same defaults. Setting either variable to a valid value before launch overrides the default. Because pinned `Reactant 0.2.312` caches both `XLA_REACTANT_GPU_PREALLOCATE` and `XLA_REACTANT_GPU_MEM_FRACTION` during module `__init__`, ROCm GPU client selection refuses if either variable is missing, invalid, or differs from its cached import value.
- **Autotune cache and replay settings:** `KAMERTON_TUNING_PHASE` (`tuning` default or `replay`) and `KAMERTON_TUNING_STORE` (absolute path) control persistent XLA autotune cache read/update policy. When `KAMERTON_TUNING_STORE` is unset or empty, the store uses `$XDG_CACHE_HOME/kamerton` when `XDG_CACHE_HOME` is set (an empty or relative `XDG_CACHE_HOME` errors) or `$HOME/.cache/kamerton` when `XDG_CACHE_HOME` is unset; `reactant-autotune` is always appended beneath that store.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine julia
./kamerton build --engine julia
./kamerton test --engine julia
./kamerton check --family julia --comparison-ref main
```

When running native Julia test entry points directly outside `./kamerton`, set `KAMERTON_ANSWERS_ROOT` when golden fixtures live outside the checkout, along with `JULIA_PKG_OFFLINE=true` and `JULIA_LOAD_PATH=@:@stdlib`:

- **Host-only suites (no GPU or ROCm SDK required):** `src/julia/Kamerton/test/shared_runtests.jl`, `src/julia/Kamerton/test/reactant_host_runtests.jl`, `src/julia/Kamerton/test/calibrated/cpu_enzyme_runtests.jl` (with `REACTANT_GPU=none REACTANT_GPU_VERSION=none`), and `src/julia/Kamerton/test/reactant/runtests.jl` (registered in `spec/quality-gates.json` as a CPU suite with `REACTANT_GPU=none REACTANT_GPU_VERSION=none KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=cpu`).
- **ROCm GPU device suite:** `src/julia/Kamerton/test/reactant/rocm_runtests.jl` requires a live `gfx1151` GPU, pinned ROCm SDK, and `KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=rocm` (registered in `spec/quality-gates.json` with `REACTANT_GPU` and `REACTANT_GPU_VERSION` unset and `XLA_REACTANT_GPU_PREALLOCATE=false`).

## Kept numerical boundaries and known limitations

- **Explicit numerical coverage gaps (`src/julia/Kamerton/test/numerical_coverage_gaps.json`):** `numeric_coverage_complete` is `false`. The ledger records specific toy-input and helper checks without input-bound tolerance assets (including a 1-ULP CPU-route difference on one toy normal-valued first-moment/decayed-master primitive, stable-SiLU extreme/subnormal derivatives, and custom cross-entropy/optimizer helper cases), while authenticated canonical roster comparisons retain their calibrated bounds.
- **Runtime XLA autotune route inspection:** ROCm startup inspects the `.hip_fatbin` offload bundle headers in `Reactant_jll.libReactantExtra` at runtime. When the observed chip matches no offload bundle processor (nor a `-generic` code object), ROCm autotune level resolves to `0` (`chip_not_supported_by_reactant_prebuilt_library`) and replay does not require AOT autotune hits; on chips matched by the library's offload inventory, ROCm runs at autotune level `3` (`chip_supported_by_reactant_prebuilt_library`), and when code objects are unreadable the level-0 exception is withheld so autotuning stays enabled at level `3` (`reactant_prebuilt_library_code_objects_unreadable`).
- **Reactant CPU subnormals:** XLA can turn small FP32 operands or results into signed zero during arithmetic even though their bytes are preserved when copied. This describes the Reactant CPU route, not OpenBLAS or the GPU. The CPU route admits AdamW32; a training configuration that needs quantized optimizer state is refused before that state is uploaded.
- **Other backends:** The direct BF16 OpenBLAS path can flush very small numbers. On ROCm the runner checks conversion, elementwise addition and multiplication, and matrix products for subnormal preservation (`src/julia/Kamerton/ext/compute/reactant_backward_barriers.jl`). Reproduce CPU BLAS measurements with the same kernel set and thread count.
- **Diagnostic capture preparation:** Backward and training-step diagnostic capture groups execute through the unified capture paths in `src/julia/Kamerton/ext/runner/reactant_runner_{backward,cache,training}.jl` over `src/julia/Kamerton/src/compute/`.

## Help wanted

- **Backend-measured weight orientation and broader qualification:** Measuring optimal weight layout per backend (CPU vs ROCm), qualifying GPU targets beyond `gfx1151`, and activating the public `inspect` verb.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md).

# cpp_kokkos

C++23 engine built on Kokkos `5.3.1` and Kokkos Kernels `5.3.0` (`kamerton-engine-cpp_kokkos`), compiling the same source tree for AMD GPU (`Kokkos::HIP`, default) or host CPU (`Kokkos::OpenMP`, via `KAMERTON_KOKKOS_EXECUTION_SPACE=OpenMP`). Registry status is `preview` (`spec/engines.json`; CMake project version `0.1.0`); build and unit-test success is not numerical or device qualification.

## Execution routes and matrix multiply classification

- **Registered GPU routes (`KAMERTON_KOKKOS_EXECUTION_SPACE=HIP`, default):**
  - **`cpp_kokkos_rocm_gfx1151_fp32` (`provider_id: "project_owned_kokkos"`):** FP32 master weights, compute, accumulation, and storage.
  - **`cpp_kokkos_rocm_gfx1151_bf16` (`provider_id: "project_owned_kokkos"`):** BF16 compute and storage using real 16-bit `Kokkos::Experimental::bhalf_t` (`!KOKKOS_BHALF_T_IS_FLOAT`, `sizeof == 2`) with FP32 master weights and FP32 accumulation.
  - Both require `backend_id: "kokkos_hip"`, `target_id: "gpu"`, `device_id: "gfx1151"`, and `materialization_permission: "forbid"` (`src/cpp/kokkos/resources/registration-proposal.json`, `src/cpp/kokkos/source/runner/dispatch.cpp`).
- **OpenMP CPU routes (`KAMERTON_KOKKOS_EXECUTION_SPACE=OpenMP`, prospective unregistered build):**
  - **`cpp_kokkos_openmp_cpu_fp32` and `cpp_kokkos_openmp_cpu_bf16` (`provider_id: "project_owned_kokkos"`):** `backend_id: "kokkos_openmp"`, `target_id: "cpu"`, `device_id: "openmp_cpu"`, and `materialization_permission: "forbid"` (`src/cpp/kokkos/resources/registration-proposal-openmp.json`).
- Requests outside the compiled build's two admitted tuples fail closed with exit code `2` (`invalid_execution`, or `fp16_not_in_training_recipe` when any execution dtype is `fp16`).
- **Matrix multiplications and kernels:** Matrix multiplications and dense projections widen operands into one session-reused FP32 `DeviceProductWorkspace` and execute through `KokkosBlas::gemm` from Kokkos Kernels `5.3.0` (`src/cpp/kokkos/source/backend/matrix_multiplication.cpp`, selecting `kokkos_kernels_rocblas` on HIP or `kokkos_kernels_host_blas` on OpenMP host BLAS), storing each output once with persistent non-finite checks. Elementwise operations, RMSNorm, losses, and optimizer steps (`adamw32` and `hybrid_blockwise_adamw8bit`) run as project-owned Kokkos parallel kernels from the same source. `library_accelerated` and `native_matrix_core_on_this_device` both report `not_claimed` (`src/cpp/kokkos/source/engine/capabilities.cpp`).
- **Runtime target check:** During `capabilities`, the selected `Kokkos::HIP` context queries `hipGetDeviceProperties` and requires exact `gcnArchName == "gfx1151"` equality without suffix normalization; on `Kokkos::OpenMP`, the runtime queries `Kokkos::OpenMP::concurrency()` and host CPU name with exact `device_id == "openmp_cpu"` equality. An empty or mismatched runtime architecture refuses with exit code `5` (`target_identity_not_observed`, `src/cpp/kokkos/source/runner/capability/private_capability_application.cpp`).

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs:** `capabilities`, `init`, `forward`, `backward`, `backward-from-cache`, `apply-optimizer`, `train-step`, `train`, `reset-neurons`, and `dump-activations`, plus framed ordinary sessions (`forward` and `train` via `--session --report`, including fixed-horizon and cyclic `train_sequence_control` training sessions; one-shot `train` refuses `train_sequence_control` with exit code `2` and `invalid_operation_shape`).
- **Refused preview verbs:** Public `inspect` (after configuration admission) and `selftest` refuse with exit code `1` (`operation_not_implemented`, `src/cpp/kokkos/source/runner/application/application.cpp`). Private fixture checks run through internal CTest targets without activating the public `selftest` verb.

## Hardware and toolchain requirements

- **Language and compilers:** Kokkos engine, backend, optimizer, and runner targets compile as C++23 (`cxx_std_23`, `CMAKE_CXX_EXTENSIONS OFF`, `-fno-fast-math`, with `-ffp-contract=fast-honor-pragmas` on Clang and `-ffp-contract=off` on GCC); backend-free shared C++ family libraries and host-only tests build as C++26 (`cxx_std_26`). GPU builds use the ROCm LLVM HIP compiler selected via `ROCM_PATH` with `GPU_TARGETS=gfx1151`; OpenMP CPU builds use the system `g++` compiler matching the Kokkos `5.3.1` OpenMP prefix.
- **Kokkos package pin:** `src/cpp/kokkos/CMakeLists.txt` requires `find_package(Kokkos 5.3.1 EXACT CONFIG REQUIRED)` before `find_package(KokkosKernels 5.3.0 EXACT CONFIG REQUIRED)`, validating `kokkos_check(DEVICES HIP ARCH AMD_GFX1151)` when `KAMERTON_KOKKOS_EXECUTION_SPACE=HIP` (default) or `kokkos_check(DEVICES OpenMP)` (refusing HIP-enabled packages) when `KAMERTON_KOKKOS_EXECUTION_SPACE=OpenMP`. Set `Kokkos_ROOT` and `KokkosKernels_ROOT` to the matching Kokkos `5.3.1` and Kokkos Kernels `5.3.0` installation prefixes; there is no default location. For `KAMERTON_KOKKOS_EXECUTION_SPACE=OpenMP`, prospective caller variables `KAMERTON_KOKKOS_OPENMP_ROOT` and `KAMERTON_KOKKOS_KERNELS_OPENMP_ROOT` (CMake cache or environment variables) take precedence over `Kokkos_ROOT` and `KokkosKernels_ROOT` when set (failing closed without fallback if invalid) so a HIP-first `Kokkos_ROOT` does not shadow the OpenMP prefixes, and fall back to `Kokkos_ROOT` and `KokkosKernels_ROOT` when unset.
- **CMake presets (`src/cpp/kokkos/CMakePresets.json`):** `rocm10-gfx1151-strict` (Debug, GPU), `rocm10-gfx1151-release` (Release, GPU), `gate-device` (GPU Debug with clang-tidy), `openmp-cpu-strict` (Debug, CPU OpenMP), and `openmp-cpu-release` (Release, CPU OpenMP), plus build presets `format` (`cpp_kokkos_format_check`) and `lint` (`cpp_kokkos_tidy_check`).
- **`ROCM_PATH`:** Ordinary builds and the Kokkos presets use `ROCM_PATH` for the pinned SDK's installation directory (see the default in [the shared toolchain](../configuration/cmake/rocm_toolchain.cmake)). Set an absolute existing path before `doctor`, `build`, or native CMake commands. This changes location, not the required SDK/compiler versions, GPU target, or numerical rules. An invalid explicit path refuses without fallback. Reconfigure an existing build directory with `cmake --fresh` after changing the SDK or compiler. Integrated coverage authenticates its fixed ROCm root separately (`spec/decisions/COV-001.json`); setting `ROCM_PATH` does not authorize another coverage SDK.
- **GPU execution:** Device execution requires an AMD `gfx1151` GPU exposed through `/dev/kfd` and `/dev/dri`. Host-only admission and protocol CTest targets carry no `device` label and run without GPU access (`ctest -LE device`).

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine cpp_kokkos
./kamerton build --engine cpp_kokkos
./kamerton test --engine cpp_kokkos
./kamerton check --family cpp --comparison-ref main
```

When running native CTest targets directly outside `./kamerton`, configure `KAMERTON_ANSWERS_ROOT` when golden fixtures are stored outside the checkout. All presets and registered gates treat compiler and `clang-tidy` warnings as errors (`KAMERTON_WARNINGS_AS_ERRORS=ON`); pass `-DKAMERTON_WARNINGS_AS_ERRORS=OFF` to `cmake` only for local diagnosis when inspecting multiple warnings at once (never for commits or registered gates). Build and test success is not numerical or device qualification.

## Kept numerical boundaries and known limitations

- **Selected single-backend builds:** Each configured build targets either `kokkos_hip` (`gfx1151`) or `kokkos_openmp` (`openmp_cpu`) from the same source tree via `KAMERTON_KOKKOS_EXECUTION_SPACE`; `kokkos_openmp` remains prospective (`registered: false`) and is not installed in `spec/cpp-package-layout.json`.
- **Strict target-name matching:** `capabilities` checks exact `gcnArchName == "gfx1151"` on HIP or `device_id == "openmp_cpu"` on OpenMP without stripping feature suffixes; a runtime architecture carrying a suffix refuses with exit code `5` (`target_identity_not_observed`).
- **Widened FP32 matrix products via Kokkos Kernels:** Graph matrix multiplications and dense projections widen operands to FP32 in a session-sized `DeviceProductWorkspace` and call `KokkosBlas::gemm` (`src/cpp/kokkos/source/backend/matrix_multiplication.cpp`), summing in library order before one rounded store.
- **Synchronous kernel completion and finite checks:** Checked kernels fence the active Kokkos execution space and read back persistent non-finite status words (`src/cpp/kokkos/source/backend/backend_execution_internal.hpp`); cyclic `train` sessions defer scalar loss download until `FINISH` while still fencing each optimizer step.
- **Unimplemented preview verbs:** Public `inspect` and `selftest` refuse with `operation_not_implemented` (exit code `1`).
- **Topology cache slots:** On HIP, `capabilities` retains `multiProcessorCount`, `warpSize`, and `sharedMemPerBlock` from `hipGetDeviceProperties` while all six L1/L2/LLC cache capacity and line-size slots stay `not_exposed`. On OpenMP, all nine hardware topology slots (including `compute_unit_count`) stay `not_exposed`, while active `Kokkos::OpenMP().concurrency()` is recorded strictly as runtime configuration evidence (`runtime_device.openmp_concurrency`, `src/cpp/kokkos/source/backend/runtime_capability.cpp`).

## Help wanted

- **Broader hardware qualification and public verbs:** Qualifying additional GPU targets beyond `gfx1151`, registering the OpenMP CPU route once benchmarked, and activating public `inspect` and `selftest` runner verbs.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-cpp-kokkos.html`.

# cpp_hip

C++26 and HIP GPU engine implementation (`kamerton-engine-cpp_hip`). Registry status is preview (`0.1.0`); build and unit-test success is not numerical or multi-device qualification.

## Execution routes and matrix multiply classification

- **`cpp_hip_rocm_gfx1151_bf16` (`provider_id: "hipblaslt"`):** BF16 compute and storage with FP32 master weights and FP32 accumulation. Matrix multiplications dispatch exclusively through AMD `hipBLASLt` (**vendor library called directly**; scalar-equivalent `1x1x1` products normalize transpose flags to `TN` for `hipBLASLt`, and shapes `hipBLASLt` cannot solve fail closed with `provider_problem_unsupported` with no fallback library), while elementwise, RMSNorm, loss, and optimizer kernels are project-owned HIP kernels.
- The route requires `backend_id: "rocm_hip"`, `target_id: "gpu"`, `device_id: "gfx1151"`, and `materialization_permission: "forbid"` (`source/backend/hip_device/hip_execution_routes.hpp`). Startup authenticates the runtime GPU architecture (`gcnArchName`) and refuses mismatched targets rather than falling back to CPU execution. FP32 GPU execution is not implemented and fails closed with `invalid_execution`.

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs:** `capabilities`, `init`, `forward`, `backward`, `backward-from-cache`, `apply-optimizer`, `train-step`, `train`, `reset-neurons`, and `dump-activations`, plus framed ordinary-session execution.
- **Refused preview verbs:** Public `inspect` and `selftest` requests refuse with exit code `1` (`operation_not_implemented`). Private fixture checks run through internal CTest targets without activating the public `selftest` verb.

## Hardware and toolchain requirements

- **Language and compilers:** Host and shared C++ targets build as C++26 (`cxx_std_26`, `CXX_EXTENSIONS OFF`); HIP device translation units build as HIP C++23 (`HIP_STANDARD 23`). Standalone host presets in `src/cpp/hip/CMakePresets.json` (`clang-strict`, `gcc-strict`, `clang-sanitizers`, `clang-tidy`; preset display names reference Clang 23 and GCC 16) invoke plain `clang++` and `g++` from `PATH`. Device presets (`hip-gfx1151-hard-seam`, `hip-gfx1151-release`; preset display name ROCm `10.2.0`) use the ROCm LLVM toolchain selected via `ROCM_PATH` with `CMAKE_HIP_ARCHITECTURES=gfx1151`.
- **GPU execution:** Requires an AMD `gfx1151` GPU exposed through `/dev/kfd` and `/dev/dri` (tested on an AMD Radeon 8060S). Device kernels use no HIP hostcall buffer, verified by the registered CTest `"Should request no HIP hostcall buffer when cpp_hip device kernels are built"` (`tests/backend/device_hostcall_census.cmake`).
- **`ROCM_PATH`:** Ordinary builds and the HIP GPU presets use `ROCM_PATH` for the pinned SDK's installation directory (see the default in [the shared toolchain](../configuration/cmake/rocm_toolchain.cmake)). Set an absolute existing path before `doctor`, `build`, or native CMake commands. This changes location, not the required SDK/compiler versions, GPU target or numerical rules. An invalid explicit path refuses without fallback. Reconfigure an existing build directory with `cmake --fresh` after changing the SDK or compiler. Standalone Clang/GCC host presets keep their own compilers. Integrated coverage authenticates its fixed ROCm root separately; setting `ROCM_PATH` does not authorize another coverage SDK.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine cpp_hip
./kamerton build --engine cpp_hip
./kamerton test --engine cpp_hip
./kamerton check --family cpp --comparison-ref main
```

When running native CTest targets directly outside `./kamerton`, configure `KAMERTON_ANSWERS_ROOT` when golden fixtures are stored outside the checkout. All presets and registered gates treat compiler and `clang-tidy` warnings as errors (`KAMERTON_WARNINGS_AS_ERRORS=ON`); pass `-DKAMERTON_WARNINGS_AS_ERRORS=OFF` to `cmake` only for local diagnosis when inspecting multiple warnings at once (never for commits or registered gates). Build/test success is not numerical or device qualification.

## Kept numerical boundaries and known limitations

- **Single-target route pin:** `hip_execution_routes` admits only `backend_id: "rocm_hip"` with `device_id: "gfx1151"`, `compile_target: "gfx1151"`, and `materialization_permission: "forbid"`, while ROCm `10.2.0` appears as the preset display name in `src/cpp/hip/CMakePresets.json` and integrated coverage pins its fixed SDK in `spec/decisions/COV-001.json`; mismatched GPU architectures fail closed at startup, and the live ROCm toolchain version check runs at the first `hipBLASLt` preparation (`source/backend/matrix_multiplication/hipblaslt_matrix_route.cpp`), covering the single BF16 route.
- **Narrow FP32-store weight-gradient widths (`< 8`):** On ROCm `10.2.0` / `gfx1151`, `hipBLASLt` provides no FP32-store weight-gradient method for non-scalar shapes with logical output columns below `8` (models with `input_width`, `model_width`, or `intermediate_width` below `8`). Backward, cached-backward, and training requests for those models are refused at admission with `invalid_operation_shape` (exit `2`) before `READY` or device execution, and direct provider calls fail closed with `DeviceBackendErrorCode::provider_problem_unsupported` naming the width `< 8` limit and exact product shape with no fallback library. All benchmark profiles and calibrated tolerance scenarios execute directly through `hipBLASLt`.
- **Unimplemented preview verbs:** Public `inspect` and `selftest` remain refused until their public contracts are activated.
- **Strict IEEE binary32 ordering and non-finite checks:** Project-owned kernels maintain explicit reduction ordering, non-contracted device elementwise and reduction paths where specified, and persistent device non-finite status words checked before publication.
- **Stream synchronization granularity:** Vendor BF16 matrix products synchronize on the stream only on an unseen product evidence line and on `hipBLASLt` launches with a nonzero workspace, while resident optimizer steps batch status and parameter-copy completion once per step; resident prediction and training passes remain bounded by pass-end status and result completion rather than full multi-step pipelining.

## Help wanted

- **Launch tuning and `hipBLASLt` narrow-width coverage:** Tuning launch geometry across elementwise and reduction kernels and enabling narrow (`< 8`) FP32-store weight-gradient shapes if ROCm `hipBLASLt` adds methods for them.
- **Broader hardware qualification and public verbs:** Adding qualified routes beyond `gfx1151` and activating public `inspect` and `selftest` runner verbs.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-cpp-hip.html`.

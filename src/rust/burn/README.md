# rust_burn

Rust implementation built on Burn (`kamerton-engine-rust_burn`) with independently checked autodiff across CPU Flex and AMD ROCm GPU routes. Registry status is `preview` (`spec/engines.json`); build and unit-test success is not numerical or device qualification.

## Execution routes and design

- **`rust_burn_flex_bf16` and `rust_burn_flex_fp32` (`backend_id: "burn_flex"`, `provider_id: "burn"`, `target_id: "cpu"`, `device_id: "cpu_host"`, `materialization_permission: "forbid"`):** Host CPU routes via Burn's Flex backend (`cpu` feature: `burn/simd`, `burn/rayon`, `burn/x86-v4` enabling `burn-flex/x86-v4` -> `gemm/x86-v4` runtime-CPUID-dispatched AVX-512F FP32 microkernels with AVX2/FMA and scalar fallbacks, `rayon 1.12.0`), with FP32 master weights and FP32 accumulation (`src/rust/burn/src/runner/process/execution.rs`). When `RAYON_NUM_THREADS` is unset, admitting a CPU request or session sizes rayon's global pool to the physical cores allowed to the process (`src/rust/burn/src/runner/process/cpu_workers.rs`); an explicit `RAYON_NUM_THREADS` is preserved.
- **`rust_burn_rocm_bf16` (`backend_id: "burn_rocm"`, `provider_id: "burn"`, `target_id: "hip"`, `device_id: "hip_device_0"`, `materialization_permission: "forbid"`):** AMD ROCm GPU route via Burn's CubeCL/ROCm backend (`rocm` and `fusion` features: `burn 0.22.1`, `burn-cubecl 0.22.1`, `burn-fusion 0.22.1`, `cubecl-hip 0.11.4` with the `cpp` compiler feature, `cubek 0.3.1`, and vendored `cubecl-hip-sys 7.14.6085003`). Offers BF16 compute and storage with FP32 master weights and FP32 accumulation only; no FP32 ROCm route is offered.
- **Autodiff and optimizers:** Both routes run Burn's autodiff (`burn/autodiff`, checked against independent manual references in tests) and support `adamw32` and `hybrid_blockwise_adamw8bit`. Each process serves one admitted route without cross-device fallback.

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs (`src/rust/burn/src/runner/process/application.rs`):** `capabilities`, `init`, `forward`, `dump-activations`, `backward`, `backward-from-cache`, `apply-optimizer`, `reset-neurons`, `train-step`, `train`, and `selftest` (executes the six common selftest fixtures under `cpu` or `rocm` with numerical verdicts marked unresolved).
- **Framed load-once sessions and per-step transfers:** Supports persistent ordinary `--session` execution for `forward` sequence requests (`forward_sequence_control`) and `train` (including cyclic `train_sequence_control` sessions). During cyclic `train` `RUN`, scalar loss stays resident on device (`0` scalar loss downloads during `RUN`, `1` at `FINISH`), while step pairs are decoded once at `OPEN` and uploaded from the host on each step (`2` host-to-device graph uploads for `input` and `target`, plus `1 + P` cohort-activity mask uploads per step — once for age advancement and once per parameter tensor `P` — whenever a `freeze_selection` is supplied, as required by `train`, plus `2` one-time q8 codebook uploads cached via `OnceCell` on the first `hybrid_blockwise_adamw8bit` step; `src/rust/burn/src/kernels/transfer_observation.rs`, `src/rust/burn/src/backend_adapter/optimizer/program_cache.rs`).
- **Refused verbs, roles, and dtypes:** Public `inspect` refuses with `operation_not_implemented` (exit code `1`). On `backward`, `backward-from-cache`, and `train-step`, admission pairs `diagnostic_capture_selection` input with `diagnostic_capture` output (declaring only one is a usage error, exit code `2`), and admitting a request carrying `diagnostic_capture_selection` refuses with `operation_not_implemented` (exit code `1`). Requests declaring `fp16` refuse with `fp16_not_in_training_recipe` (exit code `2`), and non-offered routes or `allow_substitution: true` refuse with exit code `2`.

## Hardware, toolchain pins, and environment

- **Toolchain pins:** Rust `1.100.1` (`src/rust/rust-toolchain.toml`, edition `2024`, MSRV `1.97.1`), `burn 0.22.1`, `burn-cubecl 0.22.1`, `burn-fusion 0.22.1`, `cubecl-hip 0.11.4`, `cubek 0.3.1`, vendored `cubecl-hip-sys 7.14.6085003` (`vendor/cubecl-hip-sys-7.14.6085003`), `rayon 1.12.0`, and host build dependency `tracel-llvm-bundler 23.1.0-4` (`xtask` feature suppresses network downloads; `src/rust/burn/Cargo.toml`, `src/rust/Cargo.toml`). Across the Rust family, `spec/quality-gates.json` pins `node ==26.14.0` for `./kamerton doctor` (`chromium-browser` at the floor in `spec/quality-gates.json` is required by `./kamerton doctor` only for `rust_educational` and `rust_optimized` WebAssembly checks; `tools/quality/src/kamerton_build/doctor.py`).
- **LLVM build prerequisite ([LLVM-BUNDLE.md](../cubecl/LLVM-BUNDLE.md)):** Native builds with `rocm` enabled authenticate the pinned Linux x86-64 Tracel LLVM `23.1.0-4` tree through explicit absolute `XDG_DATA_HOME` (`KAMERTON_LLVM_DATA_HOME` under `./kamerton`) and `KAMERTON_LLVM_BUNDLE_CACHE` (`src/rust/runner_support/build_support/llvm_bundle.rs`); missing or modified prerequisites fail the build without network fallback.
- **GPU execution and `ROCM_PATH`:** `burn_rocm` requires an AMD ROCm GPU. Runtime HIP compilation authenticates explicit `ROCM_PATH` and requires `hipconfig` in `PATH` to resolve inside that SDK (`src/rust/native_inputs/src/hip_compilation_inputs.rs`).
- **CubeCL environment root (`src/rust/burn/src/runner/process/tuning_root.rs`, `src/rust/runner_support/src/tuning_store.rs`):** `rust_burn` is built without Burn's `autotune` or persistent CubeCL tuning-cache features (`src/rust/burn/Cargo.toml`), so it declares no saved tuning choices in `benchmarks/tuning-choice-roots.json`. When `KAMERTON_TUNING_STORE` is set and the request selects `burn_rocm`, `rust_burn` still points CubeCL's `environment.path` to `<KAMERTON_TUNING_STORE>/burn-cubecl-autotune` before starting the ROCm device so CubeCL never falls back to a workspace or user cache directory; CPU Flex routes leave CubeCL and `KAMERTON_TUNING_STORE` untouched. An unusable store (relative, `..`, symlink component, non-directory, unwritable, or library already configured elsewhere) refuses with exit code `2`.
- **Stored answers:** Set `KAMERTON_ANSWERS_ROOT` when golden reference answers live outside the checkout.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine rust_burn
./kamerton build --engine rust_burn
./kamerton test --engine rust_burn
```

Registered `./kamerton test --engine rust_burn` gates build and test `--features cpu,fusion,rocm` together (`spec/quality-gates.json`, `development.route: "mixed"` without per-command CPU/GPU route splitting). As an unregistered convenience on a CPU-only host without a GPU, run Flex CPU unit tests from `src/rust` so `src/rust/.cargo/config.toml` applies:

```sh
(cd src/rust && cargo +1.100.1 test -p kamerton-burn --no-default-features --features cpu --lib)
```

## Known limitations

- **ROCm route offers BF16 only:** `burn_rocm` admits only `rust_burn_rocm_bf16`; FP32 GPU execution is not offered.
- **Activation cache persistence for Burn autodiff (`src/rust/burn/src/engine/graph_execution/graph_forward/cache_codec/inventory.rs`):** Persisted caches store Burn's exact cached primitive outputs (`16 + 22 * block_count`, plus `5` when `output_bias` is enabled) so `backward-from-cache` restores Burn's autodiff graph without re-running forward kernels.
- **Single-device scope and unimplemented roles:** Runs on one host CPU or one HIP device (`hip_device_0`). Public `inspect` and `diagnostic_capture` are refused (`operation_not_implemented`), and per-scenario numerical claims follow [what is verified, and known limits](../../../tools/docs-site/content/limitations.md).

## Help wanted

- Evaluating `fusion` on/off behavior and warm repeatability on `burn_rocm`, and qualifying AMD ROCm GPUs.
- Adding a declared CPU/GPU command split in `spec/quality-gates.json` if CPU-only `./kamerton test --engine rust_burn --route cpu --no-gpu` gating is desired.
- Implementing public `inspect` and `diagnostic_capture` protocol publication.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-rust-burn.html`.

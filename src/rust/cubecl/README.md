# rust_cubecl

Rust GPU implementation authoring project-owned CubeCL compute kernels over AMD HIP (`kamerton-engine-rust_cubecl`). Registry status is `preview` (`spec/engines.json`); build and unit-test success is not numerical or device qualification.

## Execution routes and matrix multiply classification

- **`rust_cubecl_cubecl_hip_fp32` and `rust_cubecl_cubecl_hip_bf16` (`backend_id: "cubecl_hip"`, `provider_id: "project_owned_cubecl"`, `target_id: "hip"`, `device_id: "hip_device_0"`, `materialization_permission: "forbid"`):** **GPU-only** routes built under the `hip` feature (`cubecl/hip`, `cubecl/hip-cpp`, `cubecl-hip-sys`), with FP32 master weights and FP32 accumulation (`src/rust/cubecl/src/runner/process/protocol/execution_resolution.rs`).
- **Matrix multiply and kernels:** Forward and reverse projections dispatch through CubeK (`cubek 0.3.1`) with an explicitly pinned strategy (`pinned_strategy_no_autotune` in capability evidence, `src/rust/cubecl/src/runner/process/capability/capability_evidence.rs`), while elementwise, RMSNorm, loss, and optimizer kernels (`adamw32` and `hybrid_blockwise_adamw8bit`) are project-owned CubeCL kernels.
- **No shipped CPU route:** CubeCL's `cpu` feature is a `dev-dependencies`-only test double for unit tests (`src/rust/cubecl/Cargo.toml`); no CPU execution identity is accepted at the process boundary. On `wasm32`, `kamerton-cubecl` compiles to an empty library.

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs (`src/rust/cubecl/src/runner/process/application.rs`, `src/rust/cubecl/src/lib.rs`):** `capabilities`, `init`, `forward`, `dump-activations`, `backward`, `backward-from-cache`, `apply-optimizer`, `reset-neurons`, `train-step`, `train`, and `inspect` (read-only over authenticated parameters, activation caches, gradient snapshots, diagnostic captures, and optimizer state).
- **Framed load-once sessions and per-step transfers:** Supports persistent ordinary `--session` execution for `forward` sequence requests (`forward_sequence_control`) and `train` (including cyclic `train_sequence_control` sessions). During cyclic `train` `RUN`, scalar loss stays resident on device (`0` scalar loss downloads during `RUN`, `1` at `FINISH`, with `2` pass-status reads per step for forward and backward), while step pairs are decoded once at `OPEN` and uploaded from the host on each step (`2` host-to-device graph uploads per `mean_squared_error` step for `input` and `target` or `3` per `softmax_cross_entropy` step for `input`, class index, and backward selected indicator, plus `1` active-cohort mask upload per step, plus `2` q8 codebook uploads per step under `hybrid_blockwise_adamw8bit` — `3`/`4` total uploads per `adamw32` step and `5`/`6` per `hybrid_blockwise_adamw8bit` step; `src/rust/cubecl/src/kernels/transfer_observation.rs`).
- **Refused verbs, roles, dtypes, and capability predicates:** Public `selftest` prepares the common fixtures on device and refuses at the public dispatcher with `operation_not_implemented` (exit code `1`) because no public numerical provider is active, or exits with code `5` if capability admission fails first (`src/rust/cubecl/src/runner/process/selftest/selftest_application.rs`). On `backward`, `backward-from-cache`, and `train-step`, declaring both the optional `diagnostic_capture_selection` input and `diagnostic_capture` output refuses with `operation_not_implemented` (exit code `1`), whereas declaring only one of the pair is a usage error (exit code `2`); unserved optional roles and unserved `inspect` evidence groups also refuse with `operation_not_implemented` (exit code `1`). Requests declaring `fp16` refuse with `fp16_not_in_training_recipe` (exit code `2`), and non-HIP or mismatched execution identities refuse with exit code `2` without fallback. Missing target observation, a failed host scalar-semantics battery (`init`, `selftest`), or an absent dtype storage witness (`forward`, `backward`) refuse with exit code `5` (`src/rust/cubecl/src/lib.rs`).

## Hardware, toolchain pins, and environment

- **Toolchain pins:** Rust `1.100.1` (`src/rust/rust-toolchain.toml`, edition `2024`, MSRV `1.97.1`), `cubecl 0.11.4`, `cubek 0.3.1`, `half 2.7.1`, vendored `cubecl-hip-sys 7.14.6085003` (`vendor/cubecl-hip-sys-7.14.6085003`), and host build dependency `tracel-llvm-bundler 23.1.0-4` (`xtask` feature suppresses network downloads; `src/rust/cubecl/Cargo.toml`, `src/rust/Cargo.toml`). Across the Rust family, `spec/quality-gates.json` pins `node ==26.14.0` for `./kamerton doctor` (`chromium-browser` at the floor in `spec/quality-gates.json` is required by `./kamerton doctor` only for `rust_educational` and `rust_optimized` WebAssembly checks; `tools/quality/src/kamerton_build/doctor.py`).
- **LLVM build prerequisite ([LLVM-BUNDLE.md](LLVM-BUNDLE.md)):** Native builds authenticate the pinned Linux x86-64 Tracel LLVM `23.1.0-4` tree through explicit absolute `XDG_DATA_HOME` (`KAMERTON_LLVM_DATA_HOME` under `./kamerton`) and `KAMERTON_LLVM_BUNDLE_CACHE` (`src/rust/runner_support/build_support/llvm_bundle.rs`); missing or modified prerequisites fail the build without network fallback.
- **GPU execution and `ROCM_PATH`:** Requires an AMD ROCm GPU. Runtime HIP C++/HIPRTC compilation authenticates explicit `ROCM_PATH` and requires `hipconfig` in `PATH` to resolve inside that SDK (`src/rust/native_inputs/src/hip_compilation_inputs.rs`).
- **CubeCL tuning root (`src/rust/cubecl/src/runner/process/tuning_root.rs`, `src/rust/runner_support/src/tuning_store.rs`):** When `KAMERTON_TUNING_STORE` is set, `rust_cubecl` points CubeCL's `environment.path` to `<KAMERTON_TUNING_STORE>/cubecl-autotune` at process startup before any CubeCL runtime starts. An unusable store (relative, `..`, symlink component, non-directory, unwritable, or library already configured elsewhere) refuses with exit code `2`.
- **Stored answers:** Set `KAMERTON_ANSWERS_ROOT` when golden reference answers live outside the checkout.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton setup --engine rust_cubecl
./kamerton build --engine rust_cubecl
./kamerton test --engine rust_cubecl
```

As an unregistered convenience on a CPU-only host without a GPU, run the dev-only CubeCL CPU unit test double from `src/rust` so `src/rust/.cargo/config.toml` applies. This build needs the LLVM bundle too, so set `XDG_DATA_HOME` and `KAMERTON_LLVM_BUNDLE_CACHE` first, as [LLVM-BUNDLE.md](LLVM-BUNDLE.md) describes:

```sh
(cd src/rust && cargo +1.100.1 test -p kamerton-cubecl --lib)
```

## Known limitations

- **GPU-only portability:** No shipped CPU route exists; CPU kernels exist only as dev-only test doubles.
- **BF16 widening buffers and HIPRTC compilation:** BF16 persistent stores are 2-byte encodings, while per-operator widening buffers use 4-byte allocations (`src/rust/cubecl/src/lib.rs`). The selected `hip` route compiles via HIP C++/HIPRTC (`cubecl/hip-cpp`, `-O3` without an explicit no-contraction/denormal-mode option; see [LLVM-BUNDLE.md](LLVM-BUNDLE.md)).
- **Single-device scope and unserved public roles:** Runs on a single HIP device (`hip_device_0`); public `diagnostic_capture` publication and public `selftest` result projection are refused (`operation_not_implemented`).

## Help wanted

- Running the GPU accuracy checks on AMD GPUs other than gfx1151.
- Fusing BF16 rounding into producing kernel epilogues instead of separate four-byte widening buffers (`src/rust/cubecl/src/lib.rs`).
- Activating public `diagnostic_capture` publication, public `selftest` result projection, and any additional `inspect` evidence groups.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-rust-cubecl.html`.

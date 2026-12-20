# rust_educational

Readable Rust CPU numerical implementation (`kamerton-engine-rust_educational`). Registry status is `preview` (`spec/engines.json`); build and unit-test success is not numerical or device qualification.

## Execution routes and design role

- **`rust_educational_cpu_scalar_fp32` and `rust_educational_cpu_scalar_bf16` (`backend_id: "cpu_scalar"`, `provider_id: "project_owned_scalar"`, `target_id: "cpu"`, `device_id: "host_cpu"`, `materialization_permission: "forbid"`):** CPU-only scalar routes with FP32 master weights, FP32 accumulation, and explicit rounding and finiteness checks (`src/rust/educational/src/runner/protocol/execution_resolution.rs`). Every matrix multiply, RMSNorm, activation, and loss kernel is written in plain loops directly inside `kamerton-educational`.
- **Optimizers and shared family crates:** Supports `adamw32` and `hybrid_blockwise_adamw8bit` through the shared host optimizer (`kamerton-host-optimizer`), alongside shared Rust-family crates for contracts, configuration, cryptography, determinism, diagnostics, data types, host parameters, host runner plumbing, runner support, and TensorPack codecs (`src/rust/educational/Cargo.toml`, `src/rust/Cargo.toml`).
- **WebAssembly target:** Also compiles to `wasm32-unknown-unknown` through `src/rust/wasm/Cargo.toml` (`kamerton-wasm`, default `educational` feature) and provides the host memory-boundary binary `kamerton-memory` (`src/rust/wasm/src/bin/kamerton-memory.rs`).

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs (`src/rust/educational/src/runner/application.rs`):** `capabilities`, `init`, `forward`, `dump-activations`, `backward`, `backward-from-cache`, `apply-optimizer`, `reset-neurons`, `train-step`, `train`, and `selftest` (executes the six common selftest fixtures and reports exact non-numerical results with numerical evidence marked unresolved).
- **Framed load-once sessions:** Supports persistent ordinary `--session` execution for `forward` sequence requests (`forward_sequence_control`) and `train` (including cyclic `train_sequence_control` sessions).
- **Refused verbs, roles, and dtypes:** Public `inspect` refuses with `operation_not_implemented` (exit code `1`). On `backward`, `backward-from-cache`, and `train-step`, declaring both the optional `diagnostic_capture_selection` input and `diagnostic_capture` output refuses with `operation_not_implemented` (exit code `1`); declaring only one of the pair is a usage error (exit code `2`). Requests declaring `fp16` refuse with `fp16_not_in_training_recipe` (exit code `2`), and unrecognized or mismatched execution identities refuse with exit code `2` without substitution.

## Hardware and toolchain requirements

- **Hardware and compile-time target check:** CPU-only; no GPU or vendor numerical library is required. Capability evidence enforces `x86_64-unknown-linux-gnu` or `wasm32-unknown-unknown` at compile time (`src/rust/educational/src/runner/capability/capability_result.rs`).
- **Toolchain pins:** Rust `1.100.1` (`src/rust/rust-toolchain.toml`, components `clippy` and `rustfmt`, targets `x86_64-unknown-linux-gnu` and `wasm32-unknown-unknown`; edition `2024`, MSRV `1.97.1` in `src/rust/Cargo.toml` and `src/rust/educational/Cargo.toml`).
- **Family test tools:** The Rust family pins `node ==26.14.0` and `chromium-browser` at the floor in `spec/quality-gates.json` for `./kamerton doctor --engine rust_educational` (`tools/quality/src/kamerton_build/doctor.py`) and registered WebAssembly gate checks. Using `kamerton-educational` as a native Rust library or executable requires neither Node nor Chromium.
- **Telemetry and stored answers:** Rust/Cargo do not enable a toolchain telemetry service (`spec/quality-gates.json`). Golden reference tests read external answers through `KAMERTON_ANSWERS_ROOT` (`tools/docs-site/content/install.md`); missing or modified answers fail closed.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton doctor --engine rust_educational
./kamerton setup --engine rust_educational
./kamerton build --engine rust_educational
./kamerton test --engine rust_educational
./kamerton check --engine rust_educational --comparison-ref main
```

## Known limitations and numerical boundaries

- **Single-threaded scalar teaching design:** Clarity and auditability come first. Operations execute in plain scalar loops without SIMD tiling or multi-threading; this engine makes no speed or allocation-free claim.
- **CPU-only and single-threaded WebAssembly scope:** There is no GPU execution route, and `wasm32-unknown-unknown` runs single-threaded.
- **Unimplemented public roles:** Public `inspect` and public `diagnostic_capture` publication are refused (`operation_not_implemented`). Per-scenario numerical claims follow [what is verified, and known limits](../../../tools/docs-site/content/limitations.md).

## Help wanted

- Implementing public `inspect` and `diagnostic_capture` publication.
- Broadening CPU architecture and platform verification beyond Linux x86-64 and `wasm32-unknown-unknown`.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-rust-educational.html`.

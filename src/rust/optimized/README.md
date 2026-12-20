# rust_optimized

Rust CPU numerical implementation with runtime-selected portable SIMD output lanes and tiled matrix multiplication (`kamerton-engine-rust_optimized`). Registry status is `preview` (`spec/engines.json`); build and unit-test success is not numerical or device qualification.

## Execution routes and matrix multiply classification

- **`rust_optimized_cpu_portable_bf16` and `rust_optimized_cpu_portable_fp32` (`backend_id: "cpu_native"`, `provider_id: "project_owned_portable"`, `target_id: "cpu"`, `device_id: "host_cpu"`, `materialization_permission: "forbid"`):** CPU-only routes with FP32 master weights and FP32 accumulation (`src/rust/optimized/src/engine/execution.rs`).
- **SIMD lanes and threading:** Project-owned output-tiled matrix multiplication (`OutputTilePlan` supporting whole-row, single-row column, and 2D disjoint output tiles without implicit operand packing), using runtime architecture-selected portable SIMD lanes via `pulp 0.22.3` (`x86-v3`, `x86-v4`; lane width `1` means scalar and is observable in capability evidence) and a worker pool via `rayon-core 1.13.0` sized to the physical cores allowed to the process (`src/rust/optimized/src/runner/state.rs`, `1` worker on `wasm32`).
- **Optimizers and WebAssembly target:** Supports `adamw32` and `hybrid_blockwise_adamw8bit` through the shared `kamerton-host-optimizer` crate (`src/rust/optimized/Cargo.toml`, `src/rust/Cargo.toml`) and compiles to `wasm32-unknown-unknown` through `src/rust/wasm/Cargo.toml` (`--no-default-features --features optimized`).

## Supported and refused protocol verbs

- **Implemented ordinary runner verbs (`src/rust/optimized/src/runner.rs`):** `capabilities`, `init`, `forward`, `dump-activations`, `backward`, `backward-from-cache`, `apply-optimizer`, `reset-neurons`, `train-step`, `train`, and `selftest` (executes the six common selftest fixtures with numerical rows marked `no_evidence`).
- **Framed sessions and in-memory API:** Supports persistent `--session` execution for `forward` sequence requests (`forward_sequence_control`) and `train` (including cyclic `train_sequence_control` sessions) as well as in-memory execution (`execute_in_memory`, `execute_envelope`, `MemoryTrainingSession`).
- **Refused verbs, roles, and dtypes:** Public `inspect` refuses with `operation_not_implemented` (exit code `1`). On `backward`, `backward-from-cache`, and `train-step`, declaring both the optional `diagnostic_capture_selection` input and `diagnostic_capture` output refuses with `operation_not_implemented` (exit code `1`); declaring only one of the pair is a usage error (exit code `2`). Requests declaring `fp16` refuse with `fp16_not_in_training_recipe` (exit code `2`), and non-offered execution identities refuse with exit code `2` without substitution.

## Hardware and toolchain requirements

- **Hardware and verified platforms:** CPU-only; no GPU or vendor numerical library is required. Nothing in `rust_optimized` restricts compilation to Linux x86-64 (`pulp` selects SIMD lanes or scalar lane width `1` at run time); verified repository targets are Linux x86-64 and `wasm32-unknown-unknown`.
- **Toolchain pins:** Rust `1.100.1` (`src/rust/rust-toolchain.toml`, components `clippy` and `rustfmt`, targets `x86_64-unknown-linux-gnu` and `wasm32-unknown-unknown`; edition `2024`, MSRV `1.97.1`), `pulp 0.22.3`, and `rayon-core 1.13.0` (`src/rust/optimized/Cargo.toml`, `src/rust/Cargo.toml`).
- **Family test and qualification tools:** The Rust family pins `node ==26.14.0` and `chromium-browser` at the floor in `spec/quality-gates.json` for `./kamerton doctor --engine rust_optimized` (`tools/quality/src/kamerton_build/doctor.py`) and registered WebAssembly checks. Ten registered test commands in `spec/quality-gates.json` run with the optional Cargo feature `qualification` (`--features qualification`), using `KAMERTON_TEST_CANONICAL_INTERPRETER` (`.venv/bin/python`) and external fixtures through `KAMERTON_ANSWERS_ROOT`.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton doctor --engine rust_optimized
./kamerton setup --engine rust_optimized
./kamerton build --engine rust_optimized
./kamerton test --engine rust_optimized
./kamerton check --engine rust_optimized --comparison-ref main
```

## Repeated ordinary prediction

`engine::ResidentPredictionOwner` prepares private fixed-shape activation and RMS buffers once.
Bind inputs with `bind_input`, allocate a caller-owned output with `allocate_output`, then call
`predict_into` repeatedly. Only a completely successful graph copies its stored output into that
destination and advances the completed-forward count. An error leaves caller output unchanged;
private scratch is overwritten by the next execution. `predict` remains the owning convenience API:
each returned output is independent of subsequent calls and parameter adoption.

For batch B, model width W, intermediate width I, output width O and storage size S (two bytes for
BF16, four for FP32), private logical payload is
`S * B * (3*W + 2*I + O) + 4*B*max(W,I,O) + 16*B` bytes, excluding model/input stores,
allocator/struct overhead and scheduling resources. The reusable caller output adds `S*B*O` bytes.
Extent arithmetic and allocations are checked, including on WASM. Buffers are private to each
owner; no borrowed workspace output, pooling or persistent activation cache is exposed.

This reuses the same matrix associations, arithmetic, producing-store checks and BF16 rounding as
ordinary graph execution. Training retains its owning forward/backward caches. Scheduler jobs and
the owning convenience API can still allocate; no allocation-free or measured speedup claim follows.

## Known limitations

- **CPU-only and single-threaded WebAssembly scope:** No GPU execution route is offered; `wasm32-unknown-unknown` runs with a single worker (`1`).
- **Unimplemented public roles:** Public `inspect` and public `diagnostic_capture` publication are refused (`operation_not_implemented`).
- **Verification scope:** Per-scenario numerical claims follow [what is verified, and known limits](../../../tools/docs-site/content/limitations.md).

## Help wanted

- Cache-blocked large-batch matrix multiplication and reducing per-step allocations on the training path.
- Broadening CPU architecture verification beyond Linux x86-64 and `wasm32-unknown-unknown`.
- Implementing public `inspect` and `diagnostic_capture` protocol publication.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-rust-optimized.html`.

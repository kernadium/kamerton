# dotnet_educational

Readable C#/.NET CPU numerical implementation. Registry status is preview; build and unit-test success is not numerical or device qualification.

See [ModelGuide.md](ModelGuide.md) for a debugger walkthrough of the residual SwiGLU object model, contiguous storage views, AdamW update law, and shared family mechanisms.

## Execution routes and design role

- **`dotnet_educational_cpu_scalar_fp32` and `dotnet_educational_cpu_scalar_bf16` (`cpu_scalar`, provider `project_owned_scalar`):** CPU-only scalar routes written in plain loops with explicit rounding and finiteness boundaries. Every matrix multiply, normalization, activation, loss, and optimizer law lives directly inside `Kamerton.Educational`.
- **Optimizers:** Supports `adamw32`, `hybrid_blockwise_adamw8bit`, and both optional Muon variants (`muon_hybrid32` and `muon_hybrid_blockwise8bit`).
- **Shared family packages:** Protocol contracts, data types, diagnostics, optimizer-state plumbing, PRNG primitives, runner support, snapshot authentication, and TensorPack codecs live in shared `.NET` libraries (`Kamerton.Contracts`, `Kamerton.DataTypes`, `Kamerton.Diagnostics`, `Kamerton.OptimizerSupport`, `Kamerton.RandomNumberGeneration`, `Kamerton.RunnerSupport`, `Kamerton.SnapshotArtifacts`, `Kamerton.TensorPack`) and count as one implementation and one evidence vote across `dotnet_educational` and `dotnet_optimized`. Kernels and optimizer update laws remain engine-owned.

## Supported and refused protocol verbs

- **Implemented ordinary verbs:** `capabilities`, `init`, `forward`, `dump-activations`, `backward`, `backward-from-cache`, `apply-optimizer`, `reset-neurons`, `train-step`, and `train`.
- **Framed load-once sessions:** Supports persistent ordinary sessions for `forward` and `train` (including cyclic `train_sequence_control` sessions).
- **Refused preview routes:** `inspect`, ordinary `selftest` calls without prepared selftest fixture resources, and optional `diagnostic_capture` / `diagnostic_capture_selection` capture roles refuse explicitly with `operation_not_implemented`.

## Hardware and toolchain requirements

- **Hardware:** Linux x86-64 CPU-only; no GPU or native numerical library is required.
- **Toolchain pins:** .NET SDK `11.0.100` (`global.json`, `rollForward: disable`, `net11.0`, C# 15 without preview features) and CSharpier `1.4.2` (pinned in `.config/dotnet-tools.json`).
- **Telemetry opt-outs:** Set `DOTNET_CLI_TELEMETRY_OPTOUT=1` (reported by `./kamerton doctor`), `DOTNET_SDK_VULNERABILITY_CHECK_DISABLE=true`, and `ORT_DISABLE_TELEMETRY=1` in your shell; `./kamerton` forwards those settings and forces `DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=true` and `DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1` for every native child.
- **Stored answers:** Conformance and stored-answer tests read external reference fixtures through `KAMERTON_ANSWERS_ROOT` (documented in `tools/docs-site/content/install.md`). Missing or modified answers fail closed.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton doctor --engine dotnet_educational
./kamerton setup --engine dotnet_educational
./kamerton build --engine dotnet_educational
./kamerton test --engine dotnet_educational
./kamerton check --family dotnet --comparison-ref main
```

## Known limitations and numerical boundaries

- **Single-threaded scalar teaching design:** Clarity and debugger inspection come first. Operations run in plain scalar loops and allocate intermediate tensors per step; this engine makes no speed claim.
- **Project-owned BF16 conversion:** .NET's built-in `System.Numerics.BFloat16` preserves NaN payload bits and double-rounds when converting `double` via `float`. Both `.NET` engines therefore use a project-owned BF16 converter in `Kamerton.DataTypes`.
- **CPU-only scope:** There is no GPU execution route. Per-scenario numerical verification scope follows the [engine documentation guide](../../../tools/docs-site/content/engines.md) and release check report.

## Help wanted

- Broadening CPU architecture and platform verification beyond Linux x86-64.
- Implementing the `inspect` and `diagnostic_capture` protocol routes.
- Keeping [ModelGuide.md](ModelGuide.md) aligned with the residual SwiGLU implementation.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-dotnet-educational.html`.
